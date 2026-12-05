"""User, profile, interaction and recommendation endpoints.

TEMPORARY: until authentication lands in Phase 6, the user is named by the
`user_id` in the path, so anyone can act as anyone. Phase 6 replaces the
path parameter with the user from the JWT. Don't deploy this publicly before then.

Profile flow (the user stays in control of what's stored):
  1. POST /users/{id}/resume   -> parsed DRAFT profile, nothing saved
  2. the user reviews and corrects it
  3. PUT  /users/{id}/profile  -> the corrected profile is saved
"""

from typing import Annotated, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, EmailStr
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from jobmatch.api.deps import DbSession, EmbedderDep, LLMDep
from jobmatch.db.models import Interaction, Job, User
from jobmatch.profile.parsing import CandidateProfile, parse_resume
from jobmatch.profile.resume_text import MAX_FILE_BYTES, ResumeError, extract_text
from jobmatch.profile.store import load_profile, save_profile
from jobmatch.ranking.explain import Explanation, summarise
from jobmatch.ranking.recommend import (
    ProfileMissingError,
    RecommendationsResponse,
    explain_job,
    recommend,
)

router = APIRouter(prefix="/users", tags=["users"])


class CreateUser(BaseModel):
    email: EmailStr


class UserOut(BaseModel):
    id: int
    email: str


class ResumeDraft(BaseModel):
    profile: CandidateProfile
    parsed_by: Literal["llm", "rules"]
    note: str


class SavedProfileOut(BaseModel):
    profile: CandidateProfile
    matched_skills: list[str]
    unmatched_skills: list[str]


class InteractionIn(BaseModel):
    job_id: int
    type: Literal["view", "save", "apply", "dismiss"]


class InteractionOut(BaseModel):
    id: int


class SummaryOut(BaseModel):
    job_id: int
    summary: str
    method: Literal["llm", "template"]
    explanation: Explanation


def _require_user(db: DbSession, user_id: int) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")
    return user


@router.post("", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(body: CreateUser, db: DbSession) -> UserOut:
    """Create a user (temporary: replaced by sign-up with a password in Phase 6)."""
    exists = db.scalar(select(User.id).where(func.lower(User.email) == body.email.lower()))
    if exists is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "A user with this email already exists.")
    user = User(email=body.email)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two sign-ups racing: the unique index decides
        db.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, "A user with this email already exists."
        ) from None
    return UserOut(id=user.id, email=user.email)


@router.post("/{user_id}/resume", response_model=ResumeDraft)
def upload_resume(
    user_id: int, db: DbSession, llm: LLMDep, file: Annotated[UploadFile, File()]
) -> ResumeDraft:
    """Parse a PDF or DOCX resume into a DRAFT profile. Nothing is saved.

    Review the draft, fix anything wrong, then save it with PUT /users/{id}/profile.
    The file itself is never stored.
    """
    _require_user(db, user_id)
    # Read one byte past the limit: if we get it, the file is too big,
    # and we never hold more than limit + 1 bytes in memory.
    data = file.file.read(MAX_FILE_BYTES + 1)
    try:
        text = extract_text(data, file.filename or "", file.content_type)
    except ResumeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    result = parse_resume(text, llm)
    note = (
        "Parsed by the AI model. Please check every field before saving."
        if result.method == "llm"
        else "The AI model is unavailable, so only skills and years of experience "
        "were detected. Please fill in the rest before saving."
    )
    return ResumeDraft(profile=result.profile, parsed_by=result.method, note=note)


@router.put("/{user_id}/profile", response_model=SavedProfileOut)
def put_profile(user_id: int, profile: CandidateProfile, db: DbSession) -> SavedProfileOut:
    """Save the (reviewed) profile. Replaces any previous profile."""
    _require_user(db, user_id)
    saved = save_profile(db, user_id, profile)
    db.commit()
    return SavedProfileOut(
        profile=saved.profile,
        matched_skills=saved.matched_skills,
        unmatched_skills=saved.unmatched_skills,
    )


@router.get("/{user_id}/profile", response_model=CandidateProfile)
def get_profile(user_id: int, db: DbSession) -> CandidateProfile:
    _require_user(db, user_id)
    profile = load_profile(db, user_id)
    if profile is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No profile yet. Upload a resume first.")
    return profile


@router.post(
    "/{user_id}/interactions", response_model=InteractionOut, status_code=status.HTTP_201_CREATED
)
def add_interaction(user_id: int, body: InteractionIn, db: DbSession) -> InteractionOut:
    """Record view / save / apply / dismiss. Saves, applies and dismisses train personalisation."""
    _require_user(db, user_id)
    if db.get(Job, body.job_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    interaction = Interaction(user_id=user_id, job_id=body.job_id, type=body.type)
    db.add(interaction)
    db.commit()
    return InteractionOut(id=interaction.id)


@router.get("/{user_id}/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    user_id: int,
    db: DbSession,
    embedder: EmbedderDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    company_cap: Annotated[int, Query(ge=1, le=10)] = 2,
    personalised: bool = True,
) -> RecommendationsResponse:
    """Jobs ranked for this user, each with its score breakdown and explanation.

    `personalised=false` returns the baseline ranking, to compare the two.
    """
    _require_user(db, user_id)
    try:
        return recommend(
            db,
            user_id,
            embedder,
            limit=limit,
            company_cap=company_cap,
            personalised=personalised,
        )
    except ProfileMissingError:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Save a profile first (upload a resume)."
        ) from None


@router.get("/{user_id}/recommendations/{job_id}/summary", response_model=SummaryOut)
def get_summary(
    user_id: int, job_id: int, db: DbSession, embedder: EmbedderDep, llm: LLMDep
) -> SummaryOut:
    """A short "why this job?" text. Facts are computed; the LLM only phrases them."""
    _require_user(db, user_id)
    try:
        title, explanation = explain_job(db, user_id, job_id, embedder)
    except ProfileMissingError:
        raise HTTPException(status.HTTP_409_CONFLICT, "Save a profile first.") from None
    except LookupError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.") from None
    summary, method, _usage = summarise(llm, title, explanation)
    return SummaryOut(job_id=job_id, summary=summary, method=method, explanation=explanation)
