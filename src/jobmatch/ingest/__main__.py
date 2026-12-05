"""Command-line entry point for ingestion.

  uv run python -m jobmatch.ingest seed-skills        # load the skill vocabulary
  uv run python -m jobmatch.ingest sync               # sync every source that's due
  uv run python -m jobmatch.ingest sync --source jobicy --force --no-llm

Scheduling: this is a plain command, run on a schedule by cron (locally)
or by the host's cron-job feature in production (Phase 8). Each source's
min_sync_interval keeps us within its terms however often the schedule
fires. Why not an in-process scheduler like APScheduler? A cron'd command
has no long-running state to babysit, a crash only affects one run, and
the schedule lives in the platform config where it's visible.

Exit code: 0 if every source succeeded or was skipped, 1 otherwise, so the
scheduler can alert on failures.
"""

import argparse
import logging
import sys

from sqlalchemy.orm import Session

from jobmatch.config import get_settings
from jobmatch.db.session import get_engine
from jobmatch.ingest.connectors import all_connectors
from jobmatch.ingest.http import make_http_client
from jobmatch.ingest.skills import sync_vocabulary
from jobmatch.ingest.sync import SyncDeps, SyncOptions, backfill_extractions, sync_all
from jobmatch.llm.factory import make_embedder, make_llm
from jobmatch.logging_config import configure_logging

logger = logging.getLogger("jobmatch.ingest")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jobmatch.ingest")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("seed-skills", help="load skills_vocabulary.json into the skills table")
    sync = commands.add_parser("sync", help="sync job sources")
    sync.add_argument("--source", action="append", help="only this source (repeatable)")
    sync.add_argument("--force", action="store_true", help="ignore the minimum sync interval")
    sync.add_argument("--no-llm", action="store_true", help="skip LLM extraction")
    sync.add_argument("--max-extractions", type=int, default=200, help="LLM calls per source")
    extract = commands.add_parser(
        "extract", help="run queued LLM extractions without fetching (catch-up / backfill)"
    )
    extract.add_argument("--max-per-source", type=int, default=50)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)

    with Session(get_engine()) as session:
        if args.command == "seed-skills":
            count = sync_vocabulary(session)
            session.commit()
            logger.info("skill vocabulary loaded", extra={"skills": count})
            return 0

        if args.command == "extract":
            llm = make_llm(settings)
            if llm is None:
                parser.error("no LLM configured (set JOBMATCH_GROQ_API_KEY)")
            totals = backfill_extractions(session, llm, args.max_per_source)
            logger.info(
                "extraction backfill finished",
                extra={
                    "extracted": totals.extracted,
                    "cache_hits": totals.extraction_cache_hits,
                    "failed": totals.failed,
                    "input_tokens": totals.input_tokens,
                    "output_tokens": totals.output_tokens,
                    "cost_usd": float(totals.cost_usd),
                },
            )
            return 1 if totals.failed else 0

        connectors = all_connectors()
        if args.source:
            unknown = set(args.source) - {c.name for c in connectors}
            if unknown:
                parser.error(f"unknown source(s): {', '.join(sorted(unknown))}")
            connectors = [c for c in connectors if c.name in args.source]

        with make_http_client() as http:
            deps = SyncDeps(
                http=http,
                llm=None if args.no_llm else make_llm(settings),
                embedder=make_embedder(settings),
            )
            options = SyncOptions(
                force=args.force,
                max_extractions_per_source=args.max_extractions,
                max_age_days=settings.job_max_age_days,
            )
            report = sync_all(session, connectors, deps, options)

        # Read the run statuses while the session is still open. (The first
        # real run crashed here: after the session closed, the committed
        # IngestRun objects could no longer load their attributes.)
        failed = [run for run in report.runs if run.status == "failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
