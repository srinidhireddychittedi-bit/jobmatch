"""Ranking logic without a database: features, weights, personalisation, diversity, explanations."""

from datetime import timedelta
from typing import Any

import pytest

from jobmatch.db.models import Job
from jobmatch.llm.base import LLMError
from jobmatch.profile.parsing import CandidateProfile
from jobmatch.ranking.explain import Explanation, explain, summarise, template_summary
from jobmatch.ranking.features import (
    FEATURES,
    UNKNOWN,
    Candidate,
    JobFeatures,
    freshness,
    location_fit,
    salary_fit,
    semantic_fit,
    seniority_fit,
    skill_fit,
)
from jobmatch.ranking.scoring import (
    AFFINITY_WEIGHT,
    BASELINE_WEIGHTS,
    MIN_INTERACTIONS,
    cap_per_company,
    personalise,
    weighted_score,
)
from tests.factories import NOW
from tests.fakes import FakeLLM
from tests.test_profile import profile_json


def profile(**overrides: Any) -> CandidateProfile:
    return CandidateProfile.model_validate(profile_json(**overrides))


# --- Features ----------------------------------------------------------------------------


def test_semantic_fit_rescales_the_measured_band() -> None:
    assert semantic_fit(0.50) == 0.0
    assert semantic_fit(0.65) == pytest.approx(0.5)
    assert semantic_fit(0.90) == 1.0
    assert semantic_fit(None) == UNKNOWN


def test_skill_fit_is_share_of_required_skills() -> None:
    assert skill_fit({1, 2, 3, 4}, {1, 2, 9}) == 0.5
    assert skill_fit(set(), {1}) == UNKNOWN  # skills not extracted


@pytest.mark.parametrize(
    ("job", "user", "expected"),
    [("senior", "senior", 1.0), ("lead", "senior", 0.5), ("junior", "senior", 0.0)],
)
def test_seniority_fit(job: str, user: str, expected: float) -> None:
    assert seniority_fit(job, user) == expected
    assert seniority_fit(None, user) == UNKNOWN


def test_location_fit() -> None:
    remote_lover = profile(remote_preference="remote", locations=["Germany"])
    office_lover = profile(remote_preference="onsite", locations=["Germany"])
    nowhere = profile(remote_preference=None, locations=[])

    assert location_fit(Job(remote_type="remote", location="USA"), remote_lover) == 1.0
    assert location_fit(Job(remote_type="remote", location="USA"), office_lover) == 0.7
    assert location_fit(Job(remote_type="onsite", location="Munich"), office_lover) == 1.0
    assert location_fit(Job(remote_type="onsite", location="Munich"), remote_lover) == 0.6
    assert location_fit(Job(remote_type="onsite", location="Paris"), office_lover) == 0.0
    assert location_fit(Job(remote_type="onsite", location="Paris"), nowhere) == UNKNOWN
    # No stated preference at all: a remote job gets no bonus over any other.
    assert location_fit(Job(remote_type="remote", location="USA"), nowhere) == UNKNOWN


def test_salary_fit() -> None:
    wants_70k = profile(salary_floor=70000, salary_currency="EUR")
    assert salary_fit(Job(salary_max=80000, currency="EUR"), wants_70k) == 1.0
    assert salary_fit(Job(salary_max=52500, currency="EUR"), wants_70k) == pytest.approx(0.5)
    assert salary_fit(Job(salary_max=30000, currency="EUR"), wants_70k) == 0.0
    assert salary_fit(Job(salary_max=80000, currency="USD"), wants_70k) == UNKNOWN  # no FX
    assert salary_fit(Job(), wants_70k) == UNKNOWN


def test_freshness_halves_every_two_weeks() -> None:
    assert freshness(NOW, NOW) == 1.0
    assert freshness(NOW - timedelta(days=14), NOW) == pytest.approx(0.5)
    assert freshness(None, NOW) == UNKNOWN


def test_seniority_is_inferred_from_years_when_not_stated() -> None:
    def level(years: float | None) -> str | None:
        return Candidate(profile(seniority=None, years_experience=years), set(), []).seniority

    assert [level(y) for y in (1, 3, 7, 12, None)] == ["junior", "mid", "senior", "lead", None]


# --- Scoring and personalisation ------------------------------------------------------------


def test_baseline_weights_sum_to_one_and_cover_every_feature() -> None:
    assert sum(BASELINE_WEIGHTS.values()) == pytest.approx(1.0)
    assert set(BASELINE_WEIGHTS) == set(FEATURES)


def test_contributions_sum_to_the_score() -> None:
    values = dict.fromkeys(FEATURES, 0.5)
    assert sum(weighted_score(values, BASELINE_WEIGHTS).values()) == pytest.approx(0.5)


def features(**overrides: float) -> dict[str, float]:
    values = dict.fromkeys(FEATURES, 0.5)
    values.update(overrides)
    return values


def test_too_few_interactions_keep_the_baseline() -> None:
    weights = personalise([features()] * (MIN_INTERACTIONS - 1), [], [features()], False)
    assert not weights.personalised
    assert weights.values == BASELINE_WEIGHTS


def test_feature_separating_likes_from_dismissals_gains_weight() -> None:
    # This user saves jobs where they have the skills and dismisses ones where they don't;
    # location doesn't separate the two groups.
    liked = [features(skills=1.0, location=0.5)] * 4
    rejected = [features(skills=0.0, location=0.5)] * 4

    weights = personalise(liked, rejected, pool=[features()], has_affinity=False)

    assert weights.personalised
    assert weights.factors["skills"] > 1
    assert weights.factors["location"] == 1.0
    assert weights.values["skills"] > BASELINE_WEIGHTS["skills"]
    assert sum(weights.values.values()) == pytest.approx(1.0, abs=1e-3)


def test_weight_changes_are_bounded() -> None:
    liked = [features(salary=1.0)] * 500
    rejected = [features(salary=0.0)] * 500
    weights = personalise(liked, rejected, [features()], False)
    assert weights.factors["salary"] == 3.0  # MAX_FACTOR


def test_saved_jobs_add_an_affinity_weight() -> None:
    weights = personalise([features()] * 3, [], [features()], has_affinity=True)
    assert weights.values["affinity"] == AFFINITY_WEIGHT
    assert sum(weights.values.values()) == pytest.approx(1.0, abs=1e-3)


# --- Diversity ---------------------------------------------------------------------------------


def test_cap_per_company() -> None:
    ranked = [1, 2, 3, 4, 5]
    company = {1: 10, 2: 10, 3: 10, 4: 20, 5: None}

    assert cap_per_company(ranked, company, cap=2, limit=4) == [1, 2, 4, 5]
    # Not enough other jobs: the skipped one fills the gap rather than leaving it empty.
    assert cap_per_company(ranked, company, cap=1, limit=4) == [1, 4, 5, 2]


# --- Explanations ------------------------------------------------------------------------------


def job_features(**values: float) -> JobFeatures:
    job = Job(
        title="Backend Engineer",
        seniority="senior",
        remote_type="remote",
        location="EMEA",
        salary_max=90000,
        currency="EUR",
        posted_at=NOW,
    )
    return JobFeatures(
        job=job,
        values=features(**values),
        similarity=0.7,
        saved_similarity=None,
        matched_skills=["python", "django"],
        missing_skills=["kafka"],
        required_count=3,
    )


def test_explanation_states_the_facts_behind_the_score() -> None:
    item = job_features(semantic=0.8, skills=2 / 3, seniority=1.0, location=1.0, salary=1.0,
                        freshness=1.0)  # fmt: skip
    contributions = weighted_score(item.values, BASELINE_WEIGHTS)

    result = explain(item, contributions, profile(), "senior", ["profile", "skills"])

    assert result.reasons[0] == "Closely matches your profile"  # biggest contribution first
    assert "You have 2 of 3 required skills" in result.reasons
    assert result.missing_skills == ["kafka"]
    assert result.concerns == []
    assert result.found_by == ["similar to your profile", "shares skills with you"]


def test_explanation_lists_concerns() -> None:
    item = job_features(skills=0.0, seniority=0.0, location=0.0, salary=0.2)
    item.missing_skills = ["kafka", "scala", "spark"]
    item.job.remote_type, item.job.location, item.job.salary_max = "onsite", "Tokyo", 40000

    result = explain(item, {}, profile(), "junior", [])

    assert "You have 0 of 3 required skills" in result.concerns
    assert "In Tokyo, outside your locations" in result.concerns
    assert any("below your 70,000" in concern for concern in result.concerns)


EXPLANATION = Explanation(
    matched_skills=["python"],
    missing_skills=["kafka"],
    required_skill_count=2,
    reasons=["You have 1 of 2 required skills"],
    concerns=[],
    found_by=[],
)


def test_summary_without_llm_is_the_template() -> None:
    text, method, _ = summarise(None, "Backend Engineer", EXPLANATION)
    assert method == "template"
    assert text == template_summary(EXPLANATION)
    assert "kafka" in text


def test_llm_summary_is_used_when_grounded() -> None:
    llm = FakeLLM([{"summary": "You know Python; learning Kafka would close the gap."}])
    text, method, _ = summarise(llm, "Backend Engineer", EXPLANATION)
    assert method == "llm"
    assert text.startswith("You know Python")


def test_llm_summary_inventing_a_skill_is_rejected() -> None:
    # Kubernetes is nowhere in the facts: the summary is discarded.
    llm = FakeLLM([{"summary": "Great fit: Python and Kubernetes match perfectly."}])
    text, method, _ = summarise(llm, "Backend Engineer", EXPLANATION)
    assert method == "template"
    assert "Kubernetes" not in text


def test_llm_failure_falls_back_to_the_template() -> None:
    text, method, _ = summarise(FakeLLM([LLMError("429")]), "Backend Engineer", EXPLANATION)
    assert method == "template"
