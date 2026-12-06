"""User, profile, interaction and recommendation endpoints.

All routes act on the signed-in user (api/auth.py): the user comes from the
JWT, never from the URL, so one user cannot read or change another's data.

Profile flow (the user stays in control of what's stored):
  1. POST /users/{id}/resume   -> parsed DRAFT profile, nothing saved
  2. the user reviews and corrects it
  3. PUT  /users/{id}/profile  -> the corrected profile is saved
"""

from typing import Annotated, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel

from jobmatch.api.auth import CurrentUserId
from jobmatch.api.deps import DbSession, EmbedderDep, LLMDep
from jobmatch.api.jobs import JobCard, load_cards
from jobmatch.db.models import Interaction, Job
from jobmatch.profile.parsing import CandidateProfile, parse_resume
from jobmatch.profile.resume_text import MAX_FILE_BYTES, ResumeError, extract_text
from jobmatch.profile.store import load_profile, save_profile
from jobmatch.ranking.explain import Explanation, summarise
from jobmatch.ranking.recommend import (
    ProfileMissingError,
    RecommendationsResponse,
    explain_job,
    latest_interactions,
    recommend,
)

router = APIRouter(prefix="/me", tags=["me"])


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


@router.post("/resume", response_model=ResumeDraft)
def upload_resume(
    user_id: CurrentUserId, db: DbSession, llm: LLMDep, file: Annotated[UploadFile, File()]
) -> ResumeDraft:
    """Parse a PDF or DOCX resume into a DRAFT profile. Nothing is saved.

    Review the draft, fix anything wrong, then save it with PUT /users/{id}/profile.
    The file itself is never stored.
    """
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


@router.put("/profile", response_model=SavedProfileOut)
def put_profile(
    user_id: CurrentUserId, profile: CandidateProfile, db: DbSession
) -> SavedProfileOut:
    """Save the (reviewed) profile. Replaces any previous profile."""
    saved = save_profile(db, user_id, profile)
    db.commit()
    return SavedProfileOut(
        profile=saved.profile,
        matched_skills=saved.matched_skills,
        unmatched_skills=saved.unmatched_skills,
    )


@router.get("/profile", response_model=CandidateProfile)
def get_profile(user_id: CurrentUserId, db: DbSession) -> CandidateProfile:
    profile = load_profile(db, user_id)
    if profile is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No profile yet. Upload a resume first.")
    return profile


@router.post("/interactions", response_model=InteractionOut, status_code=status.HTTP_201_CREATED)
def add_interaction(user_id: CurrentUserId, body: InteractionIn, db: DbSession) -> InteractionOut:
    """Record view / save / apply / dismiss. Saves, applies and dismisses train personalisation."""
    if db.get(Job, body.job_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    interaction = Interaction(user_id=user_id, job_id=body.job_id, type=body.type)
    db.add(interaction)
    db.commit()
    return InteractionOut(id=interaction.id)


@router.get("/saved", response_model=list[JobCard])
def get_saved(user_id: CurrentUserId, db: DbSession) -> list[JobCard]:
    """Jobs the user saved or applied to, newest first (a later dismiss removes a job)."""
    return load_cards(db, list(reversed(latest_interactions(db, user_id).positive)))


@router.get("/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    user_id: CurrentUserId,
    db: DbSession,
    embedder: EmbedderDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    company_cap: Annotated[int, Query(ge=1, le=10)] = 2,
    personalised: bool = True,
) -> RecommendationsResponse:
    """Jobs ranked for this user, each with its score breakdown and explanation.

    `personalised=false` returns the baseline ranking, to compare the two.
    """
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


@router.get("/recommendations/{job_id}/summary", response_model=SummaryOut)
def get_summary(
    user_id: CurrentUserId, job_id: int, db: DbSession, embedder: EmbedderDep, llm: LLMDep
) -> SummaryOut:
    """A short "why this job?" text. Facts are computed; the LLM only phrases them."""
    try:
        title, explanation = explain_job(db, user_id, job_id, embedder)
    except ProfileMissingError:
        raise HTTPException(status.HTTP_409_CONFLICT, "Save a profile first.") from None
    except LookupError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.") from None
    summary, method, _usage = summarise(llm, title, explanation)
    return SummaryOut(job_id=job_id, summary=summary, method=method, explanation=explanation)
