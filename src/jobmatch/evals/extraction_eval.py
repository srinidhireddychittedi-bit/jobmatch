"""Extraction eval: how often does the LLM extract the right facts from a posting?

  uv run python -m jobmatch.evals.extraction_eval --sample 30 --out /tmp/sample.json
      pick the postings to label (seeded, so the pick is repeatable)
  uv run python -m jobmatch.evals.extraction_eval
      run the real extraction prompt on the labelled postings and score it

The gold labels (evals/data/extraction_gold.json) were written by reading
the same text the model sees (`build_messages`), before the model was run on
these postings. The eval calls the LLM directly and never writes to the
extraction cache or the jobs table.

What is scored, per posting:
  seniority, remote_type, employment_type   exact match; null counts as an answer
  salary_min / salary_max / salary_currency exact match (numbers as written)
  required_skills                           precision/recall after mapping names to
                                            the shared skill vocabulary (ingest/skills.py)
"""

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.config import get_settings
from jobmatch.db.models import Job, Source
from jobmatch.db.session import get_engine
from jobmatch.evals import results
from jobmatch.ingest.enrich import payload_to_raw
from jobmatch.ingest.extraction import PROMPT_VERSION, JobExtraction, build_messages
from jobmatch.ingest.skills import SkillMatcher
from jobmatch.ingest.text import html_to_text
from jobmatch.llm.factory import make_llm
from jobmatch.llm.pricing import estimate_cost_usd
from jobmatch.llm.structured import StructuredOutputError, generate_structured

GOLD_PATH = Path("evals/data/extraction_gold.json")
CATEGORICAL = ("seniority", "remote_type", "employment_type")
SALARY = ("salary_min", "salary_max", "salary_currency")
# Postings that probably state pay, to make sure the sample has some (see sample()).
PAY_HINT = re.compile(r"(€|\$|£|\bEUR\b|\bUSD\b|\bGBP\b|salary|gehalt|\d\s?k\b)", re.IGNORECASE)


def sample(session: Session, total: int, with_pay: int, seed: int = 7) -> list[dict[str, Any]]:
    """`total` postings: `with_pay` of them mention pay, the rest are a plain random draw.

    Why enrich: only ~12% of postings state a salary, so a plain sample of 30 would
    contain ~3 and say nothing about salary extraction. The report says the sample is enriched.
    """
    rows = session.execute(
        select(Job.id, Source.name, Job.external_id, Job.source_payload)
        .join(Source, Source.id == Job.source_id)
        .where(Job.status == "active", Job.source_payload.is_not(None))
        .order_by(Job.id)
    ).all()
    eligible = []
    for _job_id, source, external_id, payload in rows:
        raw = payload_to_raw(payload)
        text = html_to_text(raw.description_html)
        if 300 <= len(text) <= 3200:  # short enough to be read in full when labelling
            posting = json.loads(build_messages(raw)[1]["content"].split("\n", 1)[1])
            eligible.append((f"{source}:{external_id}", posting, bool(PAY_HINT.search(text))))
    rng = random.Random(seed)
    paying = [e for e in eligible if e[2]]
    chosen = rng.sample(paying, min(with_pay, len(paying)))
    rest = [e for e in eligible if e not in chosen]
    chosen += rng.sample(rest, total - len(chosen))
    return [{"key": key, "posting": posting} for key, posting, _ in chosen]


def _skill_ids(matcher: SkillMatcher, names: list[str]) -> tuple[set[int], int]:
    ids, unmatched = set(), 0
    for name in names:
        skill_id = matcher.match(name)
        if skill_id is None:
            unmatched += 1
        else:
            ids.add(skill_id)
    return ids, unmatched


def evaluate(session: Session) -> dict[str, Any]:
    settings = get_settings()
    llm = make_llm(settings)
    if llm is None:
        raise SystemExit("No LLM configured (JOBMATCH_GROQ_API_KEY).")
    gold = json.loads(GOLD_PATH.read_text())["gold"]
    matcher = SkillMatcher(session)
    payloads = {
        f"{source}:{external_id}": payload
        for source, external_id, payload in session.execute(
            select(Source.name, Job.external_id, Job.source_payload).join(
                Source, Source.id == Job.source_id
            )
        )
    }

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    tokens_in = tokens_out = 0
    cost = 0.0
    for key, expected in gold.items():
        raw = payload_to_raw(payloads[key])
        started = time.perf_counter()
        try:
            result = generate_structured(llm, build_messages(raw), JobExtraction)
        except StructuredOutputError as exc:
            tokens_in += exc.usage.input_tokens
            tokens_out += exc.usage.output_tokens
            failures.append({"key": key, "error": str(exc)[:200]})
            continue
        except Exception as exc:  # network, rate limit...: counted, not hidden
            failures.append({"key": key, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            continue
        latency = time.perf_counter() - started
        got = result.value
        tokens_in += result.usage.input_tokens
        tokens_out += result.usage.output_tokens
        cost += estimate_cost_usd(result.model, result.usage)

        gold_ids, _ = _skill_ids(matcher, expected["required_skills"])
        pred_ids, unmatched = _skill_ids(matcher, got.required_skills)
        row: dict[str, Any] = {
            "key": key,
            "latency_s": round(latency, 2),
            "attempts": result.attempts,
            "output_tokens": result.usage.output_tokens,
            "skills_tp": len(gold_ids & pred_ids),
            "skills_fp": len(pred_ids - gold_ids),
            "skills_fn": len(gold_ids - pred_ids),
            "skills_unmatched": unmatched,
            "wrong": {},
        }
        for field in (*CATEGORICAL, *SALARY):
            if field in expected["skip"]:
                row[field] = None  # ambiguous in the text: not scored (see the gold file note)
                continue
            want, have = expected[field], getattr(got, field)
            row[field] = want == have
            if want != have:
                row["wrong"][field] = {"gold": want, "model": have}
        rows.append(row)

    return {
        "model": llm.model,
        "prompt_version": PROMPT_VERSION,
        "n_gold": len(gold),
        "n_scored": len(rows),
        "failures": failures,
        "fields": _field_scores(rows, gold),
        "skills": _skill_scores(rows),
        "tokens": {
            "input": tokens_in,
            "output": tokens_out,
            "output_per_posting": round(tokens_out / max(1, len(rows) + len(failures)), 1),
        },
        "cost_usd": round(cost, 5),
        "median_latency_s": statistics.median(r["latency_s"] for r in rows) if rows else None,
        "postings": rows,
    }


def _field_scores(rows: list[dict[str, Any]], gold: dict[str, Any]) -> dict[str, Any]:
    scores = {}
    for field in (*CATEGORICAL, *SALARY):
        scored = [r for r in rows if r[field] is not None]
        stated = [r for r in scored if gold[r["key"]][field] is not None]
        unstated = [r for r in scored if gold[r["key"]][field] is None]
        scores[field] = {
            "accuracy": sum(r[field] for r in scored) / len(scored) if scored else None,
            "n_scored": len(scored),
            # When the posting states it, how often is the model right?
            "correct_when_stated": (
                f"{sum(r[field] for r in stated)}/{len(stated)}" if stated else "n/a"
            ),
            # When the posting does NOT state it, how often does the model make something up?
            "invented_when_unstated": (
                f"{sum(not r[field] for r in unstated)}/{len(unstated)}" if unstated else "n/a"
            ),
        }
    return scores


def _skill_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["skills_tp"] for r in rows)
    fp = sum(r["skills_fp"] for r in rows)
    fn = sum(r["skills_fn"] for r in rows)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "predicted_names_not_in_vocabulary": sum(r["skills_unmatched"] for r in rows),
    }


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Extraction eval: {report['generated_at']}",
        "",
        f"Commit `{report['commit']}`. Command: `python -m jobmatch.evals.extraction_eval`. "
        f"Model `{report['model']}`, prompt `{report['prompt_version']}`. "
        f"{report['n_scored']} of {report['n_gold']} labelled postings scored "
        f"({len(report['failures'])} failed). The sample is enriched with postings that "
        "mention pay (see docs/evals.md). Gold labels were written by Claude (an AI "
        "assistant), not a human.",
        "",
        "## Fields",
        "",
    ]
    lines += results.table(
        ["Field", "Scored", "Accuracy", "Correct when stated", "Invented when not stated"],
        [
            [
                f,
                s["n_scored"],
                results.fmt(s["accuracy"]),
                s["correct_when_stated"],
                s["invented_when_unstated"],
            ]
            for f, s in report["fields"].items()
        ],
    )
    s = report["skills"]
    lines += [
        "",
        "## Required skills (mapped to the shared vocabulary)",
        "",
        f"Precision {results.fmt(s['precision'])}, recall {results.fmt(s['recall'])}, "
        f"F1 {results.fmt(s['f1'])} (tp {s['tp']}, fp {s['fp']}, fn {s['fn']}). "
        f"{s['predicted_names_not_in_vocabulary']} predicted names were not in the vocabulary "
        "and are ignored on the model side.",
        "",
        "## Cost",
        "",
        f"Tokens in/out: {report['tokens']['input']}/{report['tokens']['output']} "
        f"({report['tokens']['output_per_posting']} output tokens per posting). "
        f"Estimated cost ${report['cost_usd']}. Median latency {report['median_latency_s']} s.",
    ]
    if report["failures"]:
        lines += ["", "## Failures", ""]
        lines += [f"- `{f['key']}`: {f['error']}" for f in report["failures"]]
    wrong = [(p["key"], p["wrong"]) for p in report["postings"] if p["wrong"]]
    if wrong:
        lines += ["", "## Wrong fields", ""]
        lines += [f"- `{key}`: {json.dumps(w, ensure_ascii=False)}" for key, w in wrong]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, help="pick this many postings to label")
    parser.add_argument("--with-pay", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with Session(get_engine()) as session:
        if args.sample:
            picked = sample(session, args.sample, args.with_pay)
            args.out.write_text(json.dumps(picked, ensure_ascii=False, indent=1))
            print(f"wrote {len(picked)} postings to {args.out}")
            return
        report = results.stamp("extraction", **evaluate(session))
    stem = results.save(report, to_markdown(report))
    print(f"wrote {stem}.json and {stem}.md")


if __name__ == "__main__":
    main()
