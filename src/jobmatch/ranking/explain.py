"""Why a job was recommended, built from the same numbers that ranked it.

Facts first, words second:
  - `explain()` turns features and skill lists into short sentences with
    plain templates. Deterministic, free, and always true to the ranking.
  - `summarise()` optionally asks the LLM to phrase those facts as two
    friendly sentences. It is given ONLY the facts, and its reply is
    checked: if it names a skill that isn't in the matched or missing
    lists (an invented requirement), the reply is thrown away and the
    template text is used instead.
"""

import json
import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict

from jobmatch.ingest.skills import skill_key
from jobmatch.llm.base import LLMClient, LLMError, Usage
from jobmatch.llm.structured import StructuredOutputError, generate_structured
from jobmatch.profile.parsing import CandidateProfile, find_skill_names
from jobmatch.ranking.features import JobFeatures

logger = logging.getLogger(__name__)

MAX_REASONS = 4
FOUND_BY_TEXT = {
    "profile": "similar to your profile",
    "skills": "shares skills with you",
    "saved": "similar to jobs you saved",
}


class Explanation(BaseModel):
    matched_skills: list[str]  # the user has these; required ones first
    missing_skills: list[str]  # required by the job, not in the user's profile
    required_skill_count: int  # 0 = the job's skills haven't been extracted yet
    reasons: list[str]  # strongest contributions to the score, best first
    concerns: list[str]  # features that pulled the score down
    found_by: list[str]  # which candidate generators found this job


def explain(
    features: JobFeatures,
    contributions: dict[str, float],
    profile: CandidateProfile,
    user_seniority: str | None,
    found_by: list[str],
) -> Explanation:
    job = features.job
    values = features.values
    reasons: list[tuple[float, str]] = []  # (contribution, sentence), sorted later
    concerns: list[str] = []

    def reason(feature: str, text: str) -> None:
        reasons.append((contributions.get(feature, 0.0), text))

    if values["semantic"] >= 0.6:
        reason("semantic", "Closely matches your profile")

    have, need = len(features.matched_skills), features.required_count
    if need:
        have_required = need - len(features.missing_skills)
        text = f"You have {have_required} of {need} required skills"
        if values["skills"] >= 0.5:
            reason("skills", text)
        else:
            concerns.append(text)
    elif have:
        reason("skills", f"Mentions {have} of your skills")

    if job.seniority and user_seniority:
        if values["seniority"] == 1.0:
            reason("seniority", f"{job.seniority.capitalize()} role, matching your level")
        elif values["seniority"] == 0.0:
            concerns.append(f"{job.seniority.capitalize()} role; your level is {user_seniority}")

    if values["location"] == 1.0:
        if job.remote_type == "remote":
            preferred = ", as you prefer" if profile.remote_preference == "remote" else ""
            reason("location", f"Remote{preferred}")
        else:
            reason("location", f"In {job.location}, one of your locations")
    elif values["location"] == 0.0:
        concerns.append(f"In {job.location}, outside your locations")

    top = job.salary_max or job.salary_min
    if top and profile.salary_floor:
        if values["salary"] == 1.0:
            reason("salary", f"Pays up to {top:,} {job.currency or ''}".rstrip())
        elif values["salary"] < 0.5:
            concerns.append(
                f"Pays up to {top:,} {job.currency or ''}, below your {profile.salary_floor:,}"
            )

    if job.posted_at is not None:
        if values["freshness"] >= 0.7:
            reason("freshness", "Posted recently")
        elif values["freshness"] <= 0.2:
            concerns.append("Posted over a month ago; it may be filled")

    if values.get("affinity", 0.0) >= 0.6:
        reason("affinity", "Similar to jobs you saved")

    reasons.sort(key=lambda item: -item[0])
    return Explanation(
        matched_skills=features.matched_skills,
        missing_skills=features.missing_skills,
        required_skill_count=need,
        reasons=[text for _, text in reasons[:MAX_REASONS]],
        concerns=concerns,
        found_by=[FOUND_BY_TEXT[source] for source in found_by],
    )


# --- Optional LLM phrasing ------------------------------------------------------------


class Summary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str


SUMMARY_PROMPT = """\
You explain to a job seeker, in at most two short sentences, why a job was recommended
to them. Use ONLY the facts given. Do not add skills, requirements, or claims that are
not in the facts. Mention missing skills as things to learn or highlight, not as failures.
"""


def template_summary(explanation: Explanation) -> str:
    """The no-LLM version: the facts, joined."""
    parts = []
    if explanation.reasons:
        parts.append("; ".join(explanation.reasons) + ".")
    if explanation.missing_skills:
        parts.append("Skills to brush up on: " + ", ".join(explanation.missing_skills) + ".")
    return " ".join(parts)


def summarise(
    llm: LLMClient | None, job_title: str, explanation: Explanation
) -> tuple[str, Literal["llm", "template"], Usage]:
    if llm is None:
        return template_summary(explanation), "template", Usage()
    facts = {"job_title": job_title, **explanation.model_dump()}
    messages = [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": f"Facts (JSON):\n{json.dumps(facts)}"},
    ]
    try:
        result = generate_structured(llm, messages, Summary)
    except (LLMError, StructuredOutputError) as exc:
        logger.warning("explanation summary fell back to template", extra={"error": str(exc)})
        return template_summary(explanation), "template", Usage()

    invented = invented_skills(result.value.summary, explanation, job_title)
    if invented:
        logger.warning("LLM summary named skills not in the facts", extra={"skills": invented})
        return template_summary(explanation), "template", result.usage
    return result.value.summary, "llm", result.usage


def invented_skills(summary: str, explanation: Explanation, job_title: str) -> list[str]:
    """Vocabulary skills the summary mentions that the facts don't contain."""
    allowed = {
        skill_key(s)
        for s in [
            *explanation.matched_skills,
            *explanation.missing_skills,
            *find_skill_names(job_title),
        ]
    }
    return [name for name in find_skill_names(summary) if skill_key(name) not in allowed]
