"""Save the metrics of real sync runs to evals/results/ (JSON + Markdown).

  uv run python -m jobmatch.evals.ingest_report --since 2026-12-05T15:50:00Z

Every number comes straight from the database (`ingest_runs` and the jobs
tables), stamped with the git commit and the time, so README figures can
always be traced back to a real run.
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from jobmatch.db.models import IngestRun, Source
from jobmatch.db.session import get_engine

RESULTS_DIR = Path("evals/results")

# Index-wide stats after the run: plain SQL, one number each.
STATS_SQL = {
    "active_jobs": "SELECT count(*) FROM jobs WHERE status = 'active'",
    "active_unique_jobs": (
        "SELECT count(*) FROM jobs WHERE status = 'active' AND duplicate_of_id IS NULL"
    ),
    "duplicates_marked": "SELECT count(*) FROM jobs WHERE duplicate_of_id IS NOT NULL",
    "companies": "SELECT count(*) FROM companies",
    "jobs_extracted": "SELECT count(*) FROM jobs WHERE extraction_hash = content_hash",
    "jobs_with_embedding": "SELECT count(DISTINCT job_id) FROM job_embeddings",
    "jobs_with_any_skill": "SELECT count(DISTINCT job_id) FROM job_skills",
    "jobs_with_salary": "SELECT count(*) FROM jobs WHERE salary_min IS NOT NULL",
    "jobs_with_seniority": "SELECT count(*) FROM jobs WHERE seniority IS NOT NULL",
    "jobs_with_remote_type": "SELECT count(*) FROM jobs WHERE remote_type IS NOT NULL",
}


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


def collect(session: Session, since: datetime) -> dict[str, Any]:
    runs = session.execute(
        select(IngestRun, Source.name)
        .join(Source, Source.id == IngestRun.source_id)
        .where(IngestRun.started_at >= since)
        .order_by(IngestRun.id)
    ).all()
    run_rows = []
    for run, source_name in runs:
        duration = (run.finished_at - run.started_at).total_seconds() if run.finished_at else None
        run_rows.append(
            {
                "source": source_name,
                "status": run.status,
                "complete_listing": run.complete_listing,
                "duration_s": round(duration, 1) if duration is not None else None,
                **{
                    name: getattr(run, name)
                    for name in (
                        "fetched",
                        "new",
                        "updated",
                        "unchanged",
                        "expired",
                        "duplicates",
                        "extracted",
                        "extraction_cache_hits",
                        "embedded",
                        "failed",
                        "input_tokens",
                        "output_tokens",
                    )
                },  # fmt: skip
                "cost_usd": float(run.cost_usd),
                "error": run.error,
            }
        )
    stats = {name: session.scalar(text(sql)) for name, sql in STATS_SQL.items()}
    return {"runs": run_rows, "index": stats}


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Ingestion run: {report['generated_at']}",
        "",
        f"Commit `{report['commit']}`. Runs started at or after {report['since']}. "
        f"Command: `{report['command']}`.",
        "",
        "| Source | Status | Fetched | New | Extracted | Embedded | Dupes | Failed | "
        "Tokens in/out | Cost (USD) | Duration (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["runs"]:
        lines.append(
            f"| {r['source']} | {r['status']} | {r['fetched']} | {r['new']} | {r['extracted']} | "
            f"{r['embedded']} | {r['duplicates']} | {r['failed']} | "
            f"{r['input_tokens']}/{r['output_tokens']} | {r['cost_usd']:.4f} | {r['duration_s']} |"
        )
    lines += ["", "## Index after the run", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in report["index"].items()]
    if report.get("notes"):
        lines += ["", "## Notes", "", report["notes"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", required=True, help="ISO time; include runs started after it")
    parser.add_argument("--command", default="python -m jobmatch.ingest sync")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    since = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
    now = datetime.now(UTC)
    with Session(get_engine()) as session:
        report = {
            "suite": "ingestion",
            "generated_at": now.isoformat(timespec="seconds"),
            "commit": git_commit(),
            "since": since.isoformat(),
            "command": args.command,
            "notes": args.notes,
            **collect(session, since),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / f"ingestion_{now:%Y%m%d_%H%M%S}_{report['commit']}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    stem.with_suffix(".md").write_text(to_markdown(report))
    print(f"wrote {stem}.json and {stem}.md")


if __name__ == "__main__":
    main()
