"""Stage 2: score candidates with a transparent weighted sum, then personalise.

  score = Σ weight[f] * feature[f]      (weights sum to 1, features in 0..1)

Why a hand-set linear model as the baseline:
  - every point of a job's score can be traced to one feature, so the
    explanation shown to the user is exactly what the ranking used;
  - it needs no training data, and there is none yet (no users);
  - it's the yardstick any learned model must beat in the Phase 7 eval.

Personalisation (per-user weight adjustment) learns from the user's own
saves, applies and dismisses: features that separate the jobs they liked
from the jobs they rejected get more weight FOR THEM. A learning-to-rank
model (LightGBM LambdaRank) is the next step once there are enough
interactions to train and evaluate it on.
"""

import math
from dataclasses import dataclass, field
from statistics import fmean

from jobmatch.ranking.features import FEATURES

BASELINE_WEIGHTS: dict[str, float] = {
    "semantic": 0.35,  # overall fit of role and experience: the strongest single signal
    "skills": 0.25,  # can they do the job: required-skill coverage
    "location": 0.15,  # a perfect job in the wrong city is not a match
    "seniority": 0.10,
    "freshness": 0.10,  # old postings are often filled already
    "salary": 0.05,  # rarely stated, so usually UNKNOWN; small weight
}

# Personalisation settings.
MIN_INTERACTIONS = 3  # fewer than this: too little evidence, stay on baseline
LEARNING_RATE = 2.0  # how strongly a feature's liked-vs-rejected gap moves its weight
SHRINKAGE = 10  # with n interactions, trust the evidence n / (n + 10): 3 -> 23%, 30 -> 75%
MAX_FACTOR = 3.0  # a weight can change at most 3x up or down
AFFINITY_WEIGHT = 0.15  # "similar to jobs you saved", only once the user has saved some


@dataclass
class Weights:
    values: dict[str, float]
    personalised: bool = False
    positives: int = 0
    negatives: int = 0
    # Multiplier applied to each baseline weight, for the explanation ("skills x1.6").
    factors: dict[str, float] = field(default_factory=dict)


def weighted_score(values: dict[str, float], weights: dict[str, float]) -> dict[str, float]:
    """Each feature's contribution (weight * value). The score is their sum."""
    return {name: weights[name] * values[name] for name in weights if name in values}


def personalise(
    positives: list[dict[str, float]],
    negatives: list[dict[str, float]],
    pool: list[dict[str, float]],
    has_affinity: bool,
) -> Weights:
    """Adjust the baseline weights from the user's interactions.

    For each feature: gap = (mean over liked jobs) - (mean over rejected jobs).
    With no rejections, the candidate pool stands in for "an average job"
    (and the same for no likes). A positive gap means this user's liked
    jobs score higher on that feature than the jobs they turn down, so the
    feature predicts what they want: its weight grows, exp(rate * gap).

    Shrinkage keeps a handful of clicks from swinging the ranking: the
    gap is scaled by n / (n + SHRINKAGE).
    """
    n = len(positives) + len(negatives)
    if n < MIN_INTERACTIONS or not pool:
        return Weights(dict(BASELINE_WEIGHTS), positives=len(positives), negatives=len(negatives))

    confidence = n / (n + SHRINKAGE)
    values: dict[str, float] = {}
    factors: dict[str, float] = {}
    for name in FEATURES:
        liked = fmean(v[name] for v in positives) if positives else fmean(v[name] for v in pool)
        rejected = fmean(v[name] for v in negatives) if negatives else fmean(v[name] for v in pool)
        factor = math.exp(LEARNING_RATE * confidence * (liked - rejected))
        factor = min(MAX_FACTOR, max(1 / MAX_FACTOR, factor))
        factors[name] = round(factor, 3)
        values[name] = BASELINE_WEIGHTS[name] * factor

    if has_affinity:
        # Similarity to saved jobs gets a fixed share; the rest is scaled to fit.
        total = sum(values.values())
        values = {name: (1 - AFFINITY_WEIGHT) * w / total for name, w in values.items()}
        values["affinity"] = AFFINITY_WEIGHT
    else:
        total = sum(values.values())
        values = {name: w / total for name, w in values.items()}

    return Weights(
        values={name: round(w, 4) for name, w in values.items()},
        personalised=True,
        positives=len(positives),
        negatives=len(negatives),
        factors=factors,
    )


def cap_per_company(
    ranked: list[int], company_of: dict[int, int | None], cap: int, limit: int
) -> list[int]:
    """Diversity: at most `cap` jobs per company in the first `limit` results.

    Greedy: walk the ranked list, skip a job once its company has `cap`
    already. If that leaves fewer than `limit`, skipped jobs fill the gap in
    their original order (better a third job from one company than an empty slot).
    Jobs with no known company are never capped.

    Simpler than MMR (maximal marginal relevance), which trades relevance
    against similarity to results already picked: a per-company cap fixes the
    actual problem in the data (in the real index on 2026-12-05, one employer
    had 51 active postings and five others 22-40 each) and is obvious to explain.
    """
    picked: list[int] = []
    skipped: list[int] = []
    per_company: dict[int, int] = {}
    for job_id in ranked:
        if len(picked) == limit:
            break
        company = company_of.get(job_id)
        if company is not None and per_company.get(company, 0) >= cap:
            skipped.append(job_id)
            continue
        if company is not None:
            per_company[company] = per_company.get(company, 0) + 1
        picked.append(job_id)
    return picked + skipped[: limit - len(picked)]
