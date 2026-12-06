"""Recommendation eval: does the ranking + personalisation beat plain similarity?

  uv run python -m jobmatch.evals.recs_eval            # score (needs the label file)
  uv run python -m jobmatch.evals.recs_eval --pool F   # list jobs that still need a label

Three systems are compared for each of 8 synthetic candidate profiles
(evals/data/recs_profiles.json):

  vector_only   nearest jobs to the profile embedding (the obvious baseline)
  cold_start    the recommender from the profile alone (3 candidate
                generators + 6 features + baseline weights + company cap)
  personalised  the same, after simulated feedback (below)

Simulated feedback: from the cold-start top 20, the first 3 jobs labelled
grade 2 are "saved" and the first 3 labelled grade 0 are "dismissed". Those
6 jobs are removed from every system's list and from the scoring, so the
three are compared on the same unseen jobs.

Everything runs inside one transaction that is rolled back at the end: the
eval creates users and interactions but leaves nothing in the database.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from jobmatch.config import get_settings
from jobmatch.db.models import Interaction, Job, JobSkill, Source, User
from jobmatch.db.session import get_engine
from jobmatch.evals import results
from jobmatch.evals.metrics import mean, ndcg_at_k, paired_bootstrap, precision_at_k
from jobmatch.llm.embeddings import Embedder
from jobmatch.llm.factory import make_embedder
from jobmatch.profile.parsing import CandidateProfile
from jobmatch.profile.store import profile_text, save_profile
from jobmatch.ranking.recommend import recommend
from jobmatch.search.filters import SearchFilters, filter_conditions
from jobmatch.search.retrieval import vector_ids

PROFILES_PATH = Path("evals/data/recs_profiles.json")
LABELS_PATH = Path("evals/data/recs_labels.json")
K = 10
FEEDBACK_POOL = 20  # cold-start results the simulated user "looks at"
FEEDBACK_EACH = 3  # saves, and dismisses
SYSTEMS = ("vector_only", "cold_start", "personalised")


@dataclass
class ProfileRun:
    name: str
    cold_top: list[int]  # cold-start top FEEDBACK_POOL, before any feedback
    saved: list[int]
    dismissed: list[int]
    lists: dict[str, list[int]]  # system -> top K ids (feedback jobs removed)


def _keys(session: Session) -> dict[int, str]:
    rows = session.execute(
        select(Job.id, Source.name, Job.external_id).join(Source, Source.id == Job.source_id)
    )
    return {job_id: f"{source}:{external}" for job_id, source, external in rows}


def choose_feedback(
    cold_top: Sequence[int], grades: dict[int, int]
) -> tuple[list[int], list[int]] | None:
    """Pick the simulated saves/dismisses, or None while the cold-start list lacks labels."""
    if any(job_id not in grades for job_id in cold_top):
        return None
    saved = [j for j in cold_top if grades[j] == 2][:FEEDBACK_EACH]
    dismissed = [j for j in cold_top if grades[j] == 0][:FEEDBACK_EACH]
    return saved, dismissed


def run_profile(
    session: Session,
    embedder: Embedder,
    name: str,
    profile: CandidateProfile,
    grades: dict[int, int],
) -> ProfileRun:
    user = User(email=f"eval-{name}@example.invalid")
    session.add(user)
    session.flush()
    save_profile(session, user.id, profile)

    cold_top = [r.id for r in recommend(session, user.id, embedder, limit=FEEDBACK_POOL).results]
    feedback = choose_feedback(cold_top, grades)
    if feedback is None:  # labels missing: only the first round can be listed
        vector = _vector_only(session, embedder, profile, [], K)
        return ProfileRun(name, cold_top, [], [], {"vector_only": vector})
    saved, dismissed = feedback
    for job_id in saved:
        session.add(Interaction(user_id=user.id, job_id=job_id, type="save"))
    for job_id in dismissed:
        session.add(Interaction(user_id=user.id, job_id=job_id, type="dismiss"))
    session.flush()

    acted = saved + dismissed
    return ProfileRun(
        name,
        cold_top,
        saved,
        dismissed,
        {
            "vector_only": _vector_only(session, embedder, profile, acted, K),
            "cold_start": [
                r.id
                for r in recommend(session, user.id, embedder, limit=K, personalised=False).results
            ],
            "personalised": [r.id for r in recommend(session, user.id, embedder, limit=K).results],
        },
    )


def _vector_only(
    session: Session, embedder: Embedder, profile: CandidateProfile, acted: list[int], limit: int
) -> list[int]:
    """The baseline: nearest jobs to the embedded profile text (the text the recommender uses)."""
    vector = embedder.embed_documents([profile_text(profile)])[0]
    conditions = filter_conditions(SearchFilters(), datetime.now(UTC))
    if acted:
        conditions.append(Job.id.not_in(acted))
    return vector_ids(session, vector, embedder.model_name, conditions, limit)


def load_labels() -> dict[str, dict[str, int]]:
    if not LABELS_PATH.exists():
        return {}
    return json.loads(LABELS_PATH.read_text())["labels"]  # type: ignore[no-any-return]


def run_all(session: Session, embedder: Embedder) -> list[ProfileRun]:
    profiles = json.loads(PROFILES_PATH.read_text())
    labels = load_labels()
    id_of = {key: job_id for job_id, key in _keys(session).items()}
    runs = []
    for name, data in profiles.items():
        grades = {id_of[k]: g for k, g in labels.get(name, {}).items() if k in id_of}
        runs.append(run_profile(session, embedder, name, CandidateProfile(**data), grades))
    return runs


def evaluate(session: Session, embedder: Embedder) -> dict[str, Any]:
    labels = load_labels()
    id_of = {key: job_id for job_id, key in _keys(session).items()}
    per_profile = []
    for run in run_all(session, embedder):
        grades = {id_of[k]: g for k, g in labels[run.name].items() if k in id_of}
        row: dict[str, Any] = {
            "profile": run.name,
            "saved": len(run.saved),
            "dismissed": len(run.dismissed),
        }
        for system in SYSTEMS:
            ids = run.lists[system]
            row[system] = {
                "ndcg@10": ndcg_at_k(ids, grades, K),
                "precision@10": precision_at_k(ids, grades, K, min_grade=2),
                "unlabelled_in_top10": sum(1 for i in ids if i not in grades),
            }
        per_profile.append(row)
    summary = {
        system: {
            metric: mean([r[system][metric] for r in per_profile])
            for metric in ("ndcg@10", "precision@10")
        }
        for system in SYSTEMS
    }
    differences = {}
    for first, second in [("cold_start", "vector_only"), ("personalised", "cold_start")]:
        diff, low, high = paired_bootstrap(
            [r[first]["ndcg@10"] for r in per_profile],
            [r[second]["ndcg@10"] for r in per_profile],
        )
        differences[f"{first} - {second}"] = {"diff": diff, "ci95": [low, high]}
    return {"summary": summary, "ndcg_differences": differences, "profiles": per_profile}


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Recommendation eval: {report['generated_at']}",
        "",
        f"Commit `{report['commit']}`. Command: `python -m jobmatch.evals.recs_eval`. "
        f"{len(report['profiles'])} synthetic profiles, {report['n_judged']} judged "
        f"(profile, job) pairs, index of {report['active_jobs']} active jobs "
        f"({report['jobs_with_skills']} with LLM-extracted skills). Feedback is simulated "
        "(3 saves, 3 dismisses taken from the cold-start list by label); those 6 jobs are "
        "excluded from every system. Labels: see docs/evals.md.",
        "",
        "## Mean over profiles",
        "",
    ]
    lines += results.table(
        ["System", "NDCG@10", "Precision@10 (grade 2)"],
        [
            [s, results.fmt(v["ndcg@10"]), results.fmt(v["precision@10"])]
            for s, v in report["summary"].items()
        ],
    )
    lines += ["", "## Differences in NDCG@10 (paired bootstrap, 95% interval over profiles)", ""]
    lines += results.table(
        ["Comparison", "Mean difference", "95% interval", "Distinguishable from 0?"],
        [
            [
                n,
                results.fmt(v["diff"]),
                f"[{results.fmt(v['ci95'][0])}, {results.fmt(v['ci95'][1])}]",
                "yes" if v["ci95"][0] > 0 or v["ci95"][1] < 0 else "no",
            ]
            for n, v in report["ndcg_differences"].items()
        ],
    )
    lines += ["", "## Per profile (NDCG@10)", ""]
    lines += results.table(
        ["Profile", "Saved", "Dismissed", *SYSTEMS],
        [
            [
                p["profile"],
                p["saved"],
                p["dismissed"],
                *[results.fmt(p[s]["ndcg@10"]) for s in SYSTEMS],
            ]
            for p in report["profiles"]
        ],
    )
    return "\n".join(lines) + "\n"


def pool(session: Session, embedder: Embedder, order_out: Path) -> None:
    """Print the jobs that still need a label, numbered per profile."""
    labels = load_labels()
    keys = _keys(session)
    id_of = {key: job_id for job_id, key in keys.items()}
    titles = {job_id: title for job_id, title in session.execute(select(Job.id, Job.title))}
    order: dict[str, list[str]] = {}
    for run in run_all(session, embedder):
        known = {id_of[k] for k in labels.get(run.name, {}) if k in id_of}
        wanted = list(run.cold_top)
        for ids in run.lists.values():
            wanted += ids
        todo = [j for j in dict.fromkeys(wanted) if j not in known]
        order[run.name] = [keys[j] for j in todo]
        print(f"\n## {run.name} ({len(todo)} to label)")
        for number, job_id in enumerate(todo, start=1):
            print(f"{number}. {titles[job_id][:80]}")
    order_out.write_text(json.dumps(order, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, help="write unlabelled job order here and list them")
    args = parser.parse_args()
    embedder = make_embedder(get_settings())
    with Session(get_engine()) as session:
        if args.pool:
            pool(session, embedder, args.pool)
        else:
            body = evaluate(session, embedder)
            active = session.scalar(
                select(func.count()).select_from(Job).where(Job.status == "active")
            )
            skills = session.scalar(select(func.count(func.distinct(JobSkill.job_id))))
            report = results.stamp(
                "recommendations",
                n_judged=sum(len(v) for v in load_labels().values()),
                active_jobs=active,
                jobs_with_skills=skills,
                **body,
            )
            stem = results.save(report, to_markdown(report))
            print(f"wrote {stem}.json and {stem}.md")
        session.rollback()  # leave no eval users, interactions or logs behind


if __name__ == "__main__":
    main()
