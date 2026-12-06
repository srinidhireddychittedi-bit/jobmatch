"""Search relevance eval: fulltext vs vector vs hybrid (vs hybrid + rerank).

  uv run python -m jobmatch.evals.search_eval

Inputs (committed, see docs/evals.md for how the labels were made):
  evals/data/search_queries.json   the queries
  evals/data/search_labels.json    {query id: {"source:external_id": grade}}

Query understanding is OFF, so this measures retrieval only (no LLM call,
free and repeatable). Labels are keyed by "source:external_id", not by the
database id, so they survive a re-created database.
"""

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from jobmatch.config import get_settings
from jobmatch.db.models import Company, Job, Source
from jobmatch.db.session import get_engine
from jobmatch.evals import results
from jobmatch.evals.metrics import (
    mean,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from jobmatch.llm.factory import make_embedder, make_reranker
from jobmatch.search.service import SearchRequest, SearchServices, search

QUERIES_PATH = Path("evals/data/search_queries.json")
LABELS_PATH = Path("evals/data/search_labels.json")
K = 10
# Name -> (mode, rerank). "hybrid_rerank" needs the cross-encoder.
SYSTEMS = {
    "fulltext": ("fulltext", False),
    "vector": ("vector", False),
    "hybrid": ("hybrid", False),
    "hybrid_rerank": ("hybrid", True),
}


@dataclass
class JobKey:
    key: str  # "source:external_id"
    title: str
    company: str | None
    location: str | None


def job_keys(session: Session, job_ids: list[int]) -> dict[int, JobKey]:
    rows = session.execute(
        select(Job.id, Source.name, Job.external_id, Job.title, Company.name, Job.location)
        .join(Source, Source.id == Job.source_id)
        .outerjoin(Company, Company.id == Job.company_id)
        .where(Job.id.in_(job_ids))
    )
    return {r[0]: JobKey(f"{r[1]}:{r[2]}", r[3], r[4], r[5]) for r in rows}


def run_modes(
    session: Session, services: SearchServices, text: str, limit: int
) -> dict[str, list[int]]:
    """Top `limit` job ids per system for one query (used to build the judging pool)."""
    out = {}
    for name, (mode, wants_rerank) in SYSTEMS.items():
        if wants_rerank and services.reranker is None:
            continue
        request = SearchRequest(
            query=text,
            mode=mode,
            rerank=wants_rerank,
            understand=False,
            limit=limit,
        )
        out[name] = [r.id for r in search(session, request, services).results]
    return out


def evaluate(session: Session, services: SearchServices) -> dict[str, Any]:
    queries = json.loads(QUERIES_PATH.read_text())["queries"]
    labels: dict[str, dict[str, int]] = json.loads(LABELS_PATH.read_text())["labels"]
    id_of = {key: job_id for job_id, key in _all_keys(session).items()}

    per_query: list[dict[str, Any]] = []
    for query in queries:
        # Labels are stored by "source:external_id"; results come back as database ids.
        grades = {
            id_of[key]: grade for key, grade in labels.get(query["id"], {}).items() if key in id_of
        }
        row: dict[str, Any] = {
            "id": query["id"],
            "kind": query["kind"],
            "text": query["text"],
            "n_relevant": sum(1 for grade in grades.values() if grade >= 1),
        }
        for name, (mode, wants_rerank) in SYSTEMS.items():
            if wants_rerank and services.reranker is None:
                continue
            request = SearchRequest(
                query=query["text"],
                mode=mode,
                rerank=wants_rerank,
                understand=False,
                limit=K,
            )
            response = search(session, request, services)
            ids = [r.id for r in response.results]
            row[name] = {
                "ndcg@10": ndcg_at_k(ids, grades, K),
                "recall@10": recall_at_k(ids, grades, K),
                "mrr": reciprocal_rank(ids, grades, min_grade=2),
                "precision@10": precision_at_k(ids, grades, K, min_grade=2),
                "latency_ms": response.latency_ms,
            }
        per_query.append(row)

    summary: dict[str, Any] = {}
    for name in SYSTEMS:
        rows = [q[name] for q in per_query if name in q and q["n_relevant"] > 0]
        if not rows:
            continue
        summary[name] = {
            metric: mean([r[metric] for r in rows])
            for metric in ("ndcg@10", "recall@10", "mrr", "precision@10")
        }
        summary[name]["median_latency_ms"] = statistics.median(r["latency_ms"] for r in rows)
        summary[name]["queries_scored"] = len(rows)
    ndcg_by_kind = {
        kind: {
            name: mean([q[name]["ndcg@10"] for q in per_query if q["kind"] == kind and name in q])
            for name in summary
        }
        for kind in sorted({q["kind"] for q in per_query})
    }
    # Is a gap in NDCG@10 real or noise? (paired over the same queries)
    comparisons = {}
    for first, second in [
        ("hybrid", "fulltext"),
        ("hybrid", "vector"),
        ("hybrid_rerank", "hybrid"),
    ]:
        scored = [q for q in per_query if first in q and second in q and q["n_relevant"] > 0]
        if scored:
            diff, low, high = paired_bootstrap(
                [q[first]["ndcg@10"] for q in scored], [q[second]["ndcg@10"] for q in scored]
            )
            comparisons[f"{first} - {second}"] = {"diff": diff, "ci95": [low, high]}
    return {
        "summary": summary,
        "ndcg_by_kind": ndcg_by_kind,
        "ndcg_differences": comparisons,
        "queries": per_query,
    }


def _all_keys(session: Session) -> dict[int, str]:
    """database id -> "source:external_id" for every active job."""
    rows = session.execute(
        select(Job.id, Source.name, Job.external_id)
        .join(Source, Source.id == Job.source_id)
        .where(Job.status == "active")
    )
    return {job_id: f"{source}:{external_id}" for job_id, source, external_id in rows}


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Search relevance eval: {report['generated_at']}",
        "",
        f"Commit `{report['commit']}`. Command: `python -m jobmatch.evals.search_eval`. "
        f"{report['n_queries']} queries, {report['n_judged']} judged (query, job) pairs, "
        f"{report['n_relevant_pairs']} of them relevant. Index: {report['active_jobs']} "
        "active jobs. "
        "Query understanding off (retrieval only). Labels: see docs/evals.md. "
        "Recall counts grade >= 1 as relevant; MRR and Precision@10 count only grade 2.",
        "",
        "## Mean over scored queries",
        "",
    ]
    rows = [
        [
            name,
            s["queries_scored"],
            results.fmt(s["ndcg@10"]),
            results.fmt(s["recall@10"]),
            results.fmt(s["mrr"]),
            results.fmt(s["precision@10"]),
            s["median_latency_ms"],
        ]
        for name, s in report["summary"].items()
    ]
    lines += results.table(
        ["System", "Queries", "NDCG@10", "Recall@10", "MRR", "Precision@10", "Median latency (ms)"],
        rows,
    )
    lines += ["", "## NDCG@10 by query kind", ""]
    systems = list(report["summary"])
    lines += results.table(
        ["Kind", *systems],
        [
            [kind, *[results.fmt(v.get(s)) for s in systems]]
            for kind, v in report["ndcg_by_kind"].items()
        ],
    )
    lines += [
        "",
        "## NDCG@10 differences (paired bootstrap, 95% interval over queries)",
        "",
    ]
    lines += results.table(
        ["Comparison", "Mean difference", "95% interval", "Distinguishable from 0?"],
        [
            [
                name,
                results.fmt(v["diff"]),
                f"[{results.fmt(v['ci95'][0])}, {results.fmt(v['ci95'][1])}]",
                "yes" if v["ci95"][0] > 0 or v["ci95"][1] < 0 else "no",
            ]
            for name, v in report["ndcg_differences"].items()
        ],
    )
    lines += ["", "## Per query (NDCG@10)", ""]
    lines += results.table(
        ["Query", "Kind", "Relevant", *systems],
        [
            [
                f"{q['id']} {q['text']}",
                q["kind"],
                q["n_relevant"],
                *[results.fmt(q[s]["ndcg@10"]) if s in q else "n/a" for s in systems],
            ]
            for q in report["queries"]
        ],
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    argparse.ArgumentParser().parse_args()
    settings = get_settings()
    services = SearchServices(
        embedder=make_embedder(settings), llm=None, reranker=make_reranker(settings)
    )
    labels = json.loads(LABELS_PATH.read_text())["labels"]
    with Session(get_engine()) as session:
        body = evaluate(session, services)
        active = session.scalar(select(func.count()).select_from(Job).where(Job.status == "active"))
        session.rollback()  # search() logs to query_log; an eval must not leave rows behind
    report = results.stamp(
        "search",
        n_queries=len(body["queries"]),
        n_judged=sum(len(v) for v in labels.values()),
        n_relevant_pairs=sum(1 for v in labels.values() for g in v.values() if g >= 1),
        active_jobs=active,
        rerank_model=settings.rerank_model,
        embedding_model=settings.embedding_model,
        **body,
    )
    stem = results.save(report, to_markdown(report))
    print(f"wrote {stem}.json and {stem}.md")


if __name__ == "__main__":
    main()
