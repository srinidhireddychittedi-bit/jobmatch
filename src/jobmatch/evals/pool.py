"""Build the judging pool for the search eval.

Relevance labels can't be computed; someone has to read jobs. Reading the
whole index per query is impossible, so we use "pooling" (the method used
by the TREC evaluations): for each query, take the top N results from
every retrieval mode and judge only that union. Anything outside the pool
counts as not relevant. Consequence: the eval is fair between the modes
compared here, but can't say whether a better system would find jobs that
none of them did. docs/evals.md states this limit.

  uv run python -m jobmatch.evals.pool --top 10 > /tmp/pool.txt
"""

import argparse
import json
from pathlib import Path

from sqlalchemy.orm import Session

from jobmatch.config import get_settings
from jobmatch.db.session import get_engine
from jobmatch.evals.search_eval import QUERIES_PATH, job_keys, run_modes
from jobmatch.llm.factory import make_embedder, make_reranker
from jobmatch.search.service import SearchServices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--order-out", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    args = parser.parse_args()

    settings = get_settings()
    services = SearchServices(
        embedder=make_embedder(settings), llm=None, reranker=make_reranker(settings)
    )
    queries = json.loads(args.queries.read_text())["queries"]
    order: dict[str, list[str]] = {}
    with Session(get_engine()) as session:
        for query in queries:
            pooled: dict[int, dict[str, int]] = {}
            for mode, ids in run_modes(session, services, query["text"], args.top).items():
                for rank, job_id in enumerate(ids, start=1):
                    pooled.setdefault(job_id, {})[mode] = rank
            keys = job_keys(session, list(pooled))
            ordered = sorted(pooled, key=lambda j: (min(pooled[j].values()), j))
            print(f"\n## {query['id']} [{query['kind']}] {query['text']}")
            for number, job_id in enumerate(ordered, start=1):
                info = keys[job_id]
                print(f"{number}. {info.title[:80]} [{(info.company or '')[:25]}]")
            order[query["id"]] = [keys[job_id].key for job_id in ordered]
    # The order is saved so labels written as pool numbers can be mapped back to job keys.
    args.order_out.write_text(json.dumps(order, indent=1))


if __name__ == "__main__":
    main()
