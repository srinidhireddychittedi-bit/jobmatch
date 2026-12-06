"""How well one job fits one candidate, as six numbers between 0 and 1.

Each feature is a small pure function, so it can be tested on its own and
explained in one sentence. When the data needed for a feature is missing
(most postings don't state a salary; many have no extracted skills yet),
the feature is UNKNOWN = 0.5: "no evidence either way", so a job is neither
rewarded nor punished for what its posting didn't say.
"""

from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.db.models import Job, JobEmbedding, JobSkill, Skill
from jobmatch.profile.parsing import CandidateProfile
from jobmatch.search.locations import location_matches

FEATURES = ("semantic", "skills", "seniority", "location", "salary", "freshness")
UNKNOWN = 0.5

# Cosine similarity between a profile and job postings (bge-small, both
# embedded as documents) is squeezed into a narrow band. Measured on the
# real index on 2026-12-05 for 4 sample profiles: median ~0.57-0.59,
# top 1% ~0.68-0.72, best ~0.73-0.79. Rescaling 0.55..0.75 to 0..1 spreads
# that band over the full range, so the feature carries signal.
SIMILARITY_FLOOR = 0.55
SIMILARITY_CEILING = 0.75

SENIORITY_ORDER = ["intern", "junior", "mid", "senior", "lead", "principal"]
FRESHNESS_HALF_LIFE_DAYS = 14.0


@dataclass
class Candidate:
    """Everything ranking needs about the candidate, loaded once per request."""

    profile: CandidateProfile
    skill_ids: set[int]
    vector: list[float]

    @property
    def seniority(self) -> str | None:
        """The stated seniority, or one inferred from years of experience."""
        if self.profile.seniority:
            return self.profile.seniority
        years = self.profile.years_experience
        if years is None:
            return None
        if years < 2:
            return "junior"
        if years < 5:
            return "mid"
        return "senior" if years < 10 else "lead"


@dataclass
class JobFeatures:
    job: Job
    values: dict[str, float]
    similarity: float | None  # raw cosine similarity to the profile
    saved_similarity: float | None  # raw cosine similarity to the user's saved jobs
    matched_skills: list[str] = field(default_factory=list)  # required first
    missing_skills: list[str] = field(default_factory=list)  # required, user lacks them
    required_count: int = 0


# --- The six features (pure functions) ------------------------------------------------


def semantic_fit(similarity: float | None) -> float:
    if similarity is None:  # job has no embedding yet
        return UNKNOWN
    scaled = (similarity - SIMILARITY_FLOOR) / (SIMILARITY_CEILING - SIMILARITY_FLOOR)
    return min(1.0, max(0.0, scaled))


def skill_fit(required: set[int], user_skills: set[int]) -> float:
    """Share of the job's required skills the candidate has."""
    if not required:
        return UNKNOWN  # skills not extracted for this job (yet)
    return len(required & user_skills) / len(required)


def seniority_fit(job_level: str | None, user_level: str | None) -> float:
    """1 for the same level, 0.5 one level apart, 0 further apart."""
    if job_level is None or user_level is None:
        return UNKNOWN
    gap = abs(SENIORITY_ORDER.index(job_level) - SENIORITY_ORDER.index(user_level))
    return {0: 1.0, 1: 0.5}.get(gap, 0.0)


def location_fit(job: Job, profile: CandidateProfile) -> float:
    preference = profile.remote_preference
    if preference is None and not profile.locations:
        # The candidate said nothing about where: location can't favour any job. Found by
        # the Phase 7 eval: without this, every remote job got 1.0 and every other job 0.5,
        # a bonus for remote roles nobody asked for (evals/results/recommendations_*).
        return UNKNOWN
    if job.remote_type == "remote":
        # A remote job fits anyone, but someone who wants an office fits it a bit less.
        return 1.0 if preference in (None, "remote") else 0.7
    if not profile.locations:
        return UNKNOWN
    if location_matches(job.location, profile.locations):
        # In the right place; slightly less good if they asked for remote.
        return 0.6 if preference == "remote" else 1.0
    if job.remote_type is None and not job.location:
        return UNKNOWN
    return 0.0


def salary_fit(job: Job, profile: CandidateProfile) -> float:
    """1 if the top of the range meets the floor; falls to 0 at half the floor."""
    floor = profile.salary_floor
    top = job.salary_max or job.salary_min
    if floor is None or top is None:
        return UNKNOWN
    if profile.salary_currency and job.currency and profile.salary_currency != job.currency:
        return UNKNOWN  # no currency conversion: don't compare EUR with USD
    if top >= floor:
        return 1.0
    return max(0.0, 1.0 - 2.0 * (floor - top) / floor)


def freshness(posted_at: datetime | None, now: datetime) -> float:
    """Halves every 14 days: today 1.0, two weeks old 0.5, a month old ~0.23."""
    if posted_at is None:
        return UNKNOWN
    age_days = max(0.0, (now - posted_at).total_seconds() / 86400)
    return float(0.5 ** (age_days / FRESHNESS_HALF_LIFE_DAYS))


# --- Loading the data for many jobs at once ---------------------------------------------


def compute_features(
    session: Session,
    candidate: Candidate,
    job_ids: list[int],
    model_name: str,
    now: datetime,
    saved_vector: list[float] | None = None,
) -> dict[int, JobFeatures]:
    """Features for every job in `job_ids`, with a fixed number of queries (not one per job)."""
    if not job_ids:
        return {}
    jobs = {job.id: job for job in session.scalars(select(Job).where(Job.id.in_(job_ids)))}

    # Similarities computed in Postgres: 1 - cosine distance.
    distance = JobEmbedding.embedding.cosine_distance(candidate.vector)
    columns = [JobEmbedding.job_id, (1 - distance).label("similarity")]
    if saved_vector is not None:
        saved_distance = JobEmbedding.embedding.cosine_distance(saved_vector)
        columns.append((1 - saved_distance).label("saved_similarity"))
    similarities = {
        row.job_id: row
        for row in session.execute(
            select(*columns).where(
                JobEmbedding.job_id.in_(job_ids), JobEmbedding.model_name == model_name
            )
        )
    }

    # Each job's skills: (skill id, name, required?)
    skills: dict[int, list[tuple[int, str, bool]]] = {}
    for job_id, skill_id, name, is_required in session.execute(
        select(JobSkill.job_id, JobSkill.skill_id, Skill.name, JobSkill.required)
        .join(Skill, Skill.id == JobSkill.skill_id)
        .where(JobSkill.job_id.in_(job_ids))
        .order_by(Skill.name)
    ):
        skills.setdefault(job_id, []).append((skill_id, name, is_required))

    result = {}
    for job_id, job in jobs.items():
        job_skills = skills.get(job_id, [])
        # If extraction marked nothing as required, treat every listed skill as required.
        required = {s for s, _, req in job_skills if req} or {s for s, _, _ in job_skills}
        have = candidate.skill_ids
        row = similarities.get(job_id)
        similarity = float(row.similarity) if row is not None else None
        saved = (
            float(row.saved_similarity) if row is not None and saved_vector is not None else None
        )
        result[job_id] = JobFeatures(
            job=job,
            values={
                "semantic": semantic_fit(similarity),
                "skills": skill_fit(required, candidate.skill_ids),
                "seniority": seniority_fit(job.seniority, candidate.seniority),
                "location": location_fit(job, candidate.profile),
                "salary": salary_fit(job, candidate.profile),
                "freshness": freshness(job.posted_at, now),
            },
            similarity=similarity,
            saved_similarity=saved,
            # Required skills first, so the explanation leads with what matters most.
            matched_skills=[n for s, n, _ in job_skills if s in required and s in have]
            + [n for s, n, _ in job_skills if s not in required and s in have],
            missing_skills=[n for s, n, _ in job_skills if s in required and s not in have],
            required_count=len(required),
        )
    return result
