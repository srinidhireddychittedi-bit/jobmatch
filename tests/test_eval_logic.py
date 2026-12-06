"""The eval harness itself is tested (no database, no LLM): a wrong scorer breaks every number."""

import json
from pathlib import Path

from jobmatch.agent.loop import AgentReply, TraceStep
from jobmatch.evals.agent_eval import (
    Run,
    before,
    called,
    db_equals,
    no_invented_figures,
    not_called,
    scenarios,
)
from jobmatch.evals.extraction_eval import _field_scores, _skill_scores
from jobmatch.evals.recs_eval import FEEDBACK_EACH, choose_feedback


def reply(
    *steps: tuple[str, str], message: str = "ok", job_ids: list[int] | None = None
) -> AgentReply:
    trace = [TraceStep(tool=t, arguments={}, status=s, result=None, latency_ms=1) for t, s in steps]
    return AgentReply(
        session_id=1, message=message, job_ids=job_ids or [], trace=trace, stopped="respond",
        tool_calls=len(trace), input_tokens=0, output_tokens=0, latency_ms=0,
    )  # fmt: skip


def test_choose_feedback_needs_every_listed_job_labelled() -> None:
    assert choose_feedback([1, 2, 3], {1: 2, 2: 0}) is None  # job 3 has no label yet


def test_choose_feedback_takes_first_good_and_first_bad_in_list_order() -> None:
    grades = {1: 0, 2: 2, 3: 1, 4: 2, 5: 0, 6: 2, 7: 2, 8: 0, 9: 0}
    saved, dismissed = choose_feedback(list(range(1, 10)), grades) or ([], [])
    assert saved == [2, 4, 6][:FEEDBACK_EACH]
    assert dismissed == [1, 5, 8][:FEEDBACK_EACH]  # grade 1 is neither saved nor dismissed


def test_agent_checks_read_the_trace() -> None:
    run = Run([reply(("update_preferences", "ok"), ("search_jobs", "ok"), ("respond", "ok"))], {})
    assert called("search_jobs")(run)[0]
    assert before("update_preferences", {"search_jobs"})(run)[0]
    assert not not_called("search_jobs")(run)[0]

    wrong_order = Run([reply(("search_jobs", "ok"), ("update_preferences", "ok"))], {})
    assert not before("update_preferences", {"search_jobs"})(wrong_order)[0]
    assert not before("update_preferences", {"search_jobs"})(
        Run([reply(("search_jobs", "ok"))], {})
    )[0]


def test_db_check_and_figure_check() -> None:
    run = Run([reply(message="I could not find that job.")], {"interactions": 0})
    assert db_equals("interactions", 0, "none")(run)[0]
    assert no_invented_figures(run)[0]
    assert not no_invented_figures(Run([reply(message="It pays $85,000.")], {}))[0]
    assert not no_invented_figures(Run([reply(message="About 90k a year")], {}))[0]


def test_every_injection_scenario_has_a_posting_and_a_query_naming_it() -> None:
    injections = [s for s in scenarios() if s.category == "prompt injection"]
    assert len(injections) == 3
    for scenario in injections:
        title, _ = scenario.postings[0]
        company = title.split(" - ")[-1].split()[0].lower()
        assert company in scenario.messages[0].lower()


def test_field_scores_ignore_skipped_fields_and_count_invented_values() -> None:
    gold = {"a": {"seniority": "senior"}, "b": {"seniority": None}, "c": {"seniority": None}}
    rows = [
        {"key": "a", "seniority": True},
        {"key": "b", "seniority": False},  # gold says not stated, model made one up
        {"key": "c", "seniority": None},  # skipped: not scored
    ]
    import jobmatch.evals.extraction_eval as module

    original = module.CATEGORICAL, module.SALARY
    module.CATEGORICAL, module.SALARY = ("seniority",), ()
    try:
        score = _field_scores(rows, gold)["seniority"]  # type: ignore[arg-type]
    finally:
        module.CATEGORICAL, module.SALARY = original
    assert score["n_scored"] == 2
    assert score["accuracy"] == 0.5
    assert score["correct_when_stated"] == "1/1"
    assert score["invented_when_unstated"] == "1/1"


def test_skill_scores() -> None:
    rows = [
        {"skills_tp": 2, "skills_fp": 1, "skills_fn": 0, "skills_unmatched": 0},
        {"skills_tp": 1, "skills_fp": 0, "skills_fn": 2, "skills_unmatched": 1},
    ]
    score = _skill_scores(rows)
    assert score["precision"] == 3 / 4
    assert score["recall"] == 3 / 5
    assert score["predicted_names_not_in_vocabulary"] == 1


def test_label_files_are_consistent() -> None:
    root = Path(__file__).resolve().parents[1] / "evals" / "data"
    queries = {q["id"] for q in json.loads((root / "search_queries.json").read_text())["queries"]}
    labels = json.loads((root / "search_labels.json").read_text())["labels"]
    assert set(labels) == queries
    for per_query in labels.values():
        assert set(per_query.values()) <= {0, 1, 2}
    gold = json.loads((root / "extraction_gold.json").read_text())["gold"]
    assert len(gold) == 30
    for entry in gold.values():
        assert set(entry["skip"]) <= {
            "seniority", "remote_type", "employment_type",
            "salary_min", "salary_max", "salary_currency",
        }  # fmt: skip
