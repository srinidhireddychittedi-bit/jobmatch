"""Save and load a user's (corrected) CandidateProfile.

Stored twice, on purpose (see docs/schema.md):
  - user_profiles.resume_json: the whole validated profile, for display and editing.
  - real columns + user_skills rows: what ranking filters and joins on.
Both are written in the same transaction, so they can't disagree.

The resume file and its raw text are NOT stored: only the profile the user
approved. Less personal data kept, less to leak.
"""

import re
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jobmatch.db.models import Skill, UserProfile, UserSkill
from jobmatch.ingest.skills import SkillMatcher
from jobmatch.profile.parsing import CandidateProfile

# When a resume lists a skill twice under different names ("Postgres",
# "PostgreSQL"), keep the higher level.
_LEVEL_ORDER = {None: 0, "beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}


@dataclass
class SavedProfile:
    profile: CandidateProfile
    matched_skills: list[str]  # canonical names now in user_skills
    unmatched_skills: list[str]  # not in the vocabulary: kept in resume_json only


def save_profile(session: Session, user_id: int, profile: CandidateProfile) -> SavedProfile:
    columns = {
        "resume_json": profile.model_dump(mode="json"),
        "target_titles": profile.target_titles,
        "years_experience": (
            Decimal(str(round(profile.years_experience, 1)))
            if profile.years_experience is not None
            else None
        ),
        "locations": profile.locations,
        "remote_preference": profile.remote_preference,
        "salary_floor": profile.salary_floor,
        "salary_currency": profile.salary_currency,
    }
    # Upsert: the first save creates the row, later saves replace it.
    statement = insert(UserProfile).values(user_id=user_id, **columns)
    session.execute(
        statement.on_conflict_do_update(index_elements=[UserProfile.user_id], set_=columns)
    )

    # Skills: map each name to the shared vocabulary, then replace the user's rows.
    matcher = SkillMatcher(session)
    best: dict[int, tuple[str | None, float | None]] = {}
    unmatched = []
    for skill in profile.skills:
        skill_id = matcher.match(skill.name)
        if skill_id is None:
            unmatched.append(skill.name)
            continue
        current = best.get(skill_id)
        if current is None or _LEVEL_ORDER[skill.level] > _LEVEL_ORDER[current[0]]:
            best[skill_id] = (skill.level, skill.years)

    session.execute(delete(UserSkill).where(UserSkill.user_id == user_id))
    session.add_all(
        UserSkill(
            user_id=user_id,
            skill_id=skill_id,
            level=level,
            years=Decimal(str(round(years, 1))) if years is not None else None,
        )
        for skill_id, (level, years) in best.items()
    )
    session.flush()

    names = session.scalars(select(Skill.name).where(Skill.id.in_(best)).order_by(Skill.name))
    return SavedProfile(profile, list(names), unmatched)


def load_profile(session: Session, user_id: int) -> CandidateProfile | None:
    row = session.get(UserProfile, user_id)
    if row is None or row.resume_json is None:
        return None
    return CandidateProfile.model_validate(row.resume_json)


def user_skill_ids(session: Session, user_id: int) -> set[int]:
    return set(session.scalars(select(UserSkill.skill_id).where(UserSkill.user_id == user_id)))


# Seniority words, removed from the embedded text (see profile_text).
_SENIORITY_WORDS = re.compile(
    r"\b(senior|sr|junior|jr|lead|staff|principal|intern|mid-level|mid)\b\.?", re.IGNORECASE
)


def profile_text(profile: CandidateProfile) -> str:
    """The text embedded to represent the candidate: the role first, then skills.

    Phrased like a job title + requirements, because it is compared with
    embeddings of job postings.

    Seniority words are left out on purpose. In a spot check on the real
    index (2026-12-05, one backend-engineer profile) "Senior" dominated the
    similarity: "Senior UX/UI Designer" scored above most senior backend
    roles, and only 10 of the top 20 were backend-type roles; without
    seniority words, 16. Seniority still counts, through its own feature
    (ranking/features.py), so it isn't counted twice.
    """

    def strip(text: str) -> str:
        return " ".join(_SENIORITY_WORDS.sub(" ", text).split())

    roles = profile.target_titles or [t for t in [profile.current_title] if t]
    parts = [
        ", ".join(strip(role) for role in roles),
        strip(profile.headline),
        "Skills: " + ", ".join(skill.name for skill in profile.skills),
    ]
    return "\n".join(part for part in parts if part)


def excluded_keywords(session: Session, user_id: int) -> list[str]:
    """The user's "never show me" words (set via the agent's update_preferences tool)."""
    row = session.get(UserProfile, user_id)
    return list(row.excluded_keywords) if row is not None else []
