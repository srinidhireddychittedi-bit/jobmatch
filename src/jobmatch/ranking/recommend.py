"""Recommendations for one user, start to finish.

  1. Load the profile; embed it.
  2. Read interactions: liked (save/apply) and rejected (dismiss) jobs.
     Jobs the user already acted on are never recommended again.
  3. Candidate generation: profile vector + skill overlap + similar-to-saved.
  4. Features for candidates AND for the liked/rejected jobs.
  5. Weights: baseline, or personalised from interactions.
  6. Score, sort, cap jobs per company, explain the top N.

Cold start: a user with no interactions gets steps 1, 3 (without "saved")
and the baseline weights: ranking from the profile alone.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.db.models import Company, Interaction, Job, Source
from jobmatch.llm.embeddings import Embedder
from jobmatch.profile.store import excluded_keywords, load_profile, profile_text, user_skill_ids
from jobmatch.ranking.candidates import generate, mean_embedding
from jobmatch.ranking.explain import Explanation, explain
from jobmatch.ranking.features import Candidate, compute_features, semantic_fit
from jobmatch.ranking.scoring import (
    BASELINE_WEIGHTS,
    cap_per_company,
    personalise,
    weighted_score,
)
from jobmatch.search.filters import SearchFilters, filter_conditions

POSITIVE = ("save", "apply")
NEGATIVE = ("dismiss",)
DEFAULT_COMPANY_CAP = 2


class ProfileMissingError(Exception):
    """The user has no saved profile yet, so there's nothing to match against."""


class RecommendedJob(BaseModel):
    id: int
    title: str
    company: str | None
    location: str | None
    remote_type: str | None
    seniority: str | None
    salary_min: int | None
    salary_max: int | None
    currency: str | None
    posted_at: datetime | None
    url: str
    source: str
    attribution: str | None
    score: float
    contributions: dict[str, float]  # weight * feature value; they sum to `score`
    features: dict[str, float]  # raw feature values, 0..1 (0.5 = unknown)
    explanation: Explanation


class RecommendationsResponse(BaseModel):
    user_id: int
    mode: Literal["cold_start", "baseline", "personalised"]
    weights: dict[str, float]
    weight_factors: dict[str, float]  # how personalisation changed each baseline weight
    interactions_used: dict[str, int]  # {"positive": n, "negative": n}
    candidates_considered: int
    results: list[RecommendedJob]


@dataclass
class UserInteractions:
    positive: list[int]
    negative: list[int]

    @property
    def acted_on(self) -> list[int]:
        return self.positive + self.negative


def latest_interactions(session: Session, user_id: int) -> UserInteractions:
    """Each job's MOST RECENT save/apply/dismiss wins (saved, then dismissed = dismissed).

    Views are ignored: a view says the title caught their eye, not that the job fits.
    """
    rows = session.execute(
        select(Interaction.job_id, Interaction.type)
        .where(Interaction.user_id == user_id, Interaction.type.in_(POSITIVE + NEGATIVE))
        .order_by(Interaction.created_at, Interaction.id)
    )
    latest: dict[int, str] = {}
    for job_id, kind in rows:
        latest[job_id] = kind  # later rows overwrite earlier ones
    return UserInteractions(
        positive=[job for job, kind in latest.items() if kind in POSITIVE],
        negative=[job for job, kind in latest.items() if kind in NEGATIVE],
    )


def load_candidate(session: Session, user_id: int, embedder: Embedder) -> Candidate:
    profile = load_profile(session, user_id)
    if profile is None:
        raise ProfileMissingError(user_id)
    # Embedded as a document (no query prefix): it's compared with job
    # documents, like with like. See SIMILARITY_FLOOR in features.py.
    return Candidate(
        profile=profile,
        skill_ids=user_skill_ids(session, user_id),
        vector=embedder.embed_documents([profile_text(profile)])[0],
    )


def recommend(
    session: Session,
    user_id: int,
    embedder: Embedder,
    *,
    limit: int = 10,
    company_cap: int = DEFAULT_COMPANY_CAP,
    personalised: bool = True,
    now: datetime | None = None,
) -> RecommendationsResponse:
    now = now or datetime.now(UTC)

    # 1. Profile.
    candidate = load_candidate(session, user_id, embedder)
    profile = candidate.profile

    # 2. Interactions.
    interactions = latest_interactions(session, user_id)
    use_history = personalised and bool(interactions.acted_on)
    saved_vector = (
        mean_embedding(session, interactions.positive, embedder.model_name) if use_history else None
    )

    # 3. Candidates: active, unique jobs the user hasn't acted on.
    # Hard exclusions: the user's "never show me" words, then jobs already acted on.
    conditions = filter_conditions(
        SearchFilters(exclude_keywords=excluded_keywords(session, user_id)), now
    )
    if interactions.acted_on:
        conditions.append(Job.id.not_in(interactions.acted_on))
    found_by = generate(
        session,
        profile_vector=candidate.vector,
        skill_ids=candidate.skill_ids,
        saved_vector=saved_vector,
        model_name=embedder.model_name,
        conditions=conditions,
    )

    # 4. Features.
    features = compute_features(
        session,
        candidate,
        [*found_by, *interactions.acted_on],
        embedder.model_name,
        now,
        saved_vector=saved_vector,
    )
    if saved_vector is not None:
        for item in features.values():
            item.values["affinity"] = semantic_fit(item.saved_similarity)

    # 5. Weights.
    pool = [features[job_id].values for job_id in found_by if job_id in features]
    if use_history:
        weights = personalise(
            positives=[features[j].values for j in interactions.positive if j in features],
            negatives=[features[j].values for j in interactions.negative if j in features],
            pool=pool,
            has_affinity=saved_vector is not None,
        )
    else:
        weights = personalise([], [], pool, has_affinity=False)  # returns the baseline
    mode: Literal["cold_start", "baseline", "personalised"] = (
        "personalised"
        if weights.personalised
        else ("cold_start" if not interactions.acted_on else "baseline")
    )

    # 6. Score, sort, diversify.
    contributions = {
        job_id: weighted_score(features[job_id].values, weights.values)
        for job_id in found_by
        if job_id in features
    }
    scores = {job_id: sum(parts.values()) for job_id, parts in contributions.items()}
    ranked = sorted(scores, key=lambda job_id: (-scores[job_id], job_id))
    company_of = {job_id: features[job_id].job.company_id for job_id in ranked}
    top = cap_per_company(ranked, company_of, company_cap, limit)

    names = _display_names(session, top)
    results = []
    for job_id in top:
        item = features[job_id]
        company, source, attribution = names[job_id]
        job = item.job
        results.append(
            RecommendedJob(
                id=job.id,
                title=job.title,
                company=company,
                location=job.location,
                remote_type=job.remote_type,
                seniority=job.seniority,
                salary_min=job.salary_min,
                salary_max=job.salary_max,
                currency=job.currency,
                posted_at=job.posted_at,
                url=job.url,
                source=source,
                attribution=attribution,
                score=round(scores[job_id], 4),
                contributions={k: round(v, 4) for k, v in contributions[job_id].items()},
                features={k: round(v, 3) for k, v in item.values.items()},
                explanation=explain(
                    item, contributions[job_id], profile, candidate.seniority, found_by[job_id]
                ),
            )
        )

    return RecommendationsResponse(
        user_id=user_id,
        mode=mode,
        weights=weights.values,
        weight_factors=weights.factors,
        interactions_used={"positive": weights.positives, "negative": weights.negatives},
        candidates_considered=len(found_by),
        results=results,
    )


def _display_names(
    session: Session, job_ids: list[int]
) -> dict[int, tuple[str | None, str, str | None]]:
    """job id -> (company name, source name, source attribution)."""
    rows = session.execute(
        select(Job.id, Company.name, Source.name, Source.attribution)
        .join(Source, Source.id == Job.source_id)
        .outerjoin(Company, Company.id == Job.company_id)
        .where(Job.id.in_(job_ids))
    )
    return {job_id: (company, source, attribution) for job_id, company, source, attribution in rows}


def explain_job(
    session: Session, user_id: int, job_id: int, embedder: Embedder, now: datetime | None = None
) -> tuple[str, Explanation]:
    """Explanation for a single job (for the "why this job?" summary).

    Uses the baseline weights: personalised weights depend on the whole
    candidate pool, and the facts (skills, concerns) don't depend on weights;
    only the order of the reasons does.
    """
    candidate = load_candidate(session, user_id, embedder)
    features = compute_features(
        session, candidate, [job_id], embedder.model_name, now or datetime.now(UTC)
    )
    if job_id not in features:
        raise LookupError(job_id)
    item = features[job_id]
    contributions = weighted_score(item.values, BASELINE_WEIGHTS)
    return item.job.title, explain(
        item, contributions, candidate.profile, candidate.seniority, found_by=[]
    )
