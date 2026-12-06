"""Recommendations end to end on a real database, and the user API.

Vectors are pinned so "semantic similarity" is controlled: the profile text
starts with "Backend Engineer", so any job whose text contains "Backend" is
a near-perfect semantic match, and everything else is (pseudo-random) far away.
"""

from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.api.app import create_app
from jobmatch.api.deps import get_llm, get_search_services
from jobmatch.db.models import Interaction, Job, JobSkill, Skill, User
from jobmatch.db.session import get_session
from jobmatch.ingest.skills import sync_vocabulary
from jobmatch.profile.parsing import CandidateProfile
from jobmatch.profile.store import save_profile
from jobmatch.ranking.recommend import ProfileMissingError, recommend
from jobmatch.ranking.scoring import BASELINE_WEIGHTS
from jobmatch.search.service import SearchServices
from tests.factories import NOW, make_company, make_source, make_user, sign_in
from tests.fakes import FakeEmbedder, FakeLLM, unit_vector
from tests.resume_files import RESUME_LINES, make_pdf
from tests.test_profile import profile_json
from tests.test_search import add_job

DIM = 384


def embedder() -> FakeEmbedder:
    return FakeEmbedder(pinned={"Backend": unit_vector(DIM, 0)})


def skill_id(db: Session, name: str) -> int:
    found = db.scalar(select(Skill.id).where(Skill.name == name))
    assert found is not None
    return found


def give_skills(db: Session, job: Job, names: list[str]) -> None:
    db.add_all(JobSkill(job_id=job.id, skill_id=skill_id(db, n), required=True) for n in names)
    db.flush()


@pytest.fixture
def world(db: Session) -> dict[str, Any]:
    """A user with a saved profile and a small, deliberately varied set of jobs."""
    sync_vocabulary(db)
    user = make_user(db)
    save_profile(
        db,
        user.id,
        CandidateProfile.model_validate(
            profile_json(
                skills=[
                    {"name": "Python", "level": "expert", "years": 8},
                    {"name": "Django", "level": None, "years": None},
                ],
                locations=["Germany"],
            )
        ),
    )
    source = make_source(db, attribution="Jobs via Source")
    acme = make_company(db, "Acme")
    emb = embedder()

    def job(title: str, **values: Any) -> Job:
        values.setdefault("remote_type", "remote")
        return add_job(db, source, emb, title=title, description="A role.", **values)

    jobs = {
        # Semantic match, the right skills and level: should come first.
        "best": job("Backend Engineer", seniority="senior", company_id=acme.id),
        # Not semantically close, but needs exactly the user's skills.
        "skills_only": job("Data Platform Role", seniority="senior"),
        # Two more Acme backend jobs: the per-company cap allows only one more.
        "acme2": job("Backend Developer", company_id=acme.id),
        "acme3": job("Backend Lead", company_id=acme.id),
        "far": job("Pastry Chef", remote_type="onsite", location="Lyon"),
        "old": job("Backend Platform", posted_at=NOW - timedelta(days=90)),
    }
    give_skills(db, jobs["best"], ["python", "django"])
    give_skills(db, jobs["skills_only"], ["python", "django"])
    return {"user": user, "source": source, "jobs": jobs, "embedder": emb}


def run(db: Session, world: dict[str, Any], **kwargs: Any) -> Any:
    return recommend(db, world["user"].id, world["embedder"], now=NOW, **kwargs)


def ids(response: Any) -> list[int]:
    return [r.id for r in response.results]


def test_cold_start_ranks_from_the_profile(db: Session, world: dict[str, Any]) -> None:
    jobs = world["jobs"]
    response = run(db, world, limit=10)

    assert response.mode == "cold_start"
    assert response.weights == BASELINE_WEIGHTS
    assert ids(response)[0] == jobs["best"].id
    # Found by the skill-overlap generator although it isn't semantically close.
    skills_only = next(r for r in response.results if r.id == jobs["skills_only"].id)
    assert "shares skills with you" in skills_only.explanation.found_by
    assert skills_only.explanation.matched_skills == ["django", "python"]
    # The score is exactly the sum of the contributions shown to the user.
    top = response.results[0]
    assert top.score == pytest.approx(sum(top.contributions.values()), abs=1e-3)
    assert top.attribution == "Jobs via Source"


def test_old_and_far_jobs_rank_below_fresh_matching_ones(
    db: Session, world: dict[str, Any]
) -> None:
    jobs = world["jobs"]
    order = ids(run(db, world, limit=10, company_cap=5))
    assert order.index(jobs["acme2"].id) < order.index(jobs["old"].id)  # freshness
    assert order[-1] == jobs["far"].id  # wrong role, onsite in Lyon


def test_company_cap_limits_one_employer(db: Session, world: dict[str, Any]) -> None:
    jobs = world["jobs"]
    acme = {jobs["best"].id, jobs["acme2"].id, jobs["acme3"].id}

    capped = ids(run(db, world, limit=4, company_cap=2))
    uncapped = ids(run(db, world, limit=4, company_cap=5))

    assert len(acme & set(capped)) == 2
    assert len(acme & set(uncapped)) == 3


def interact(db: Session, user: User, job: Job, kind: str) -> None:
    db.add(Interaction(user_id=user.id, job_id=job.id, type=kind))
    db.flush()


def test_acted_on_jobs_are_not_recommended_again(db: Session, world: dict[str, Any]) -> None:
    jobs, user = world["jobs"], world["user"]
    interact(db, user, jobs["best"], "save")
    interact(db, user, jobs["acme2"], "dismiss")
    interact(db, user, jobs["acme3"], "view")  # a view is not a decision

    order = ids(run(db, world, limit=10, company_cap=5))

    assert jobs["best"].id not in order and jobs["acme2"].id not in order
    assert jobs["acme3"].id in order


def test_interactions_personalise_the_weights(db: Session, world: dict[str, Any]) -> None:
    jobs, user = world["jobs"], world["user"]
    interact(db, user, jobs["best"], "save")
    interact(db, user, jobs["skills_only"], "apply")
    interact(db, user, jobs["far"], "save")
    interact(db, user, jobs["far"], "dismiss")  # latest decision wins: dismissed

    personalised = run(db, world)
    baseline = run(db, world, personalised=False)

    assert personalised.mode == "personalised"
    assert personalised.interactions_used == {"positive": 2, "negative": 1}
    assert personalised.weights != BASELINE_WEIGHTS
    assert "affinity" in personalised.weights  # "similar to jobs you saved" switched on
    assert personalised.weight_factors["skills"] > 1  # liked jobs had the skills, dismissed didn't
    assert baseline.mode == "baseline"
    assert baseline.weights == BASELINE_WEIGHTS


def test_no_profile_means_no_recommendations(db: Session) -> None:
    user = make_user(db)
    with pytest.raises(ProfileMissingError):
        recommend(db, user.id, embedder())


# --- API ---------------------------------------------------------------------------------------


@pytest.fixture
def client(db: Session) -> Iterator[TestClient]:
    sync_vocabulary(db)

    def use_test_session() -> Iterator[Session]:
        yield db

    app = create_app()
    app.dependency_overrides[get_session] = use_test_session
    app.dependency_overrides[get_search_services] = lambda: SearchServices(
        embedder=embedder(), llm=None, reranker=None
    )
    app.dependency_overrides[get_llm] = lambda: None
    yield TestClient(app)


def test_profile_flow_upload_review_save_recommend(
    client: TestClient, db: Session, world: dict[str, Any]
) -> None:
    created = client.post(
        "/auth/signup", json={"email": "Ada@Example.com", "password": "correct horse"}
    )
    assert created.status_code == 201
    client.headers["Authorization"] = f"Bearer {created.json()['access_token']}"

    # No profile yet.
    assert client.get("/me/recommendations").status_code == 409

    # 1. Upload: a draft comes back (rules fallback: the LLM is off in this test).
    files = {"file": ("cv.pdf", make_pdf(RESUME_LINES), "application/pdf")}
    draft = client.post("/me/resume", files=files)
    assert draft.status_code == 200
    body = draft.json()
    assert body["parsed_by"] == "rules"
    assert client.get("/me/profile").status_code == 404  # nothing saved yet

    # 2-3. The user corrects the draft, then saves it.
    profile = body["profile"] | {
        "target_titles": ["Backend Engineer"],
        "headline": "Backend engineer",
        "seniority": "senior",
    }
    saved = client.put("/me/profile", json=profile)
    assert saved.status_code == 200
    assert "python" in saved.json()["matched_skills"]

    recommendations = client.get("/me/recommendations", params={"limit": 3})
    assert recommendations.status_code == 200
    assert recommendations.json()["mode"] == "cold_start"
    assert len(recommendations.json()["results"]) == 3

    best = world["jobs"]["best"].id
    assert client.post(
        "/me/interactions", json={"job_id": best, "type": "save"}
    ).status_code == 201  # fmt: skip
    summary = client.get(f"/me/recommendations/{best}/summary")
    assert summary.status_code == 200
    assert summary.json()["method"] == "template"


def test_resume_upload_with_llm(client: TestClient, db: Session) -> None:
    llm = FakeLLM([profile_json()])
    client.app.dependency_overrides[get_llm] = lambda: llm  # type: ignore[attr-defined]
    sign_in(client, make_user(db))

    files = {"file": ("cv.pdf", make_pdf(RESUME_LINES), "application/pdf")}
    body = client.post("/me/resume", files=files).json()

    assert body["parsed_by"] == "llm"
    assert body["profile"]["target_titles"] == ["Backend Engineer"]
    # The resume text reached the LLM as quoted data.
    assert "Senior Backend Engineer" in llm.calls[0][1]["content"]


def test_interaction_needs_a_real_job_and_type(client: TestClient, db: Session) -> None:
    sign_in(client, make_user(db))
    url = "/me/interactions"
    assert client.post(url, json={"job_id": 999999, "type": "save"}).status_code == 404
    assert client.post(url, json={"job_id": 1, "type": "love"}).status_code == 422


def test_bad_resume_file_gets_a_readable_422(client: TestClient, db: Session) -> None:
    sign_in(client, make_user(db))
    files = {"file": ("cv.pdf", b"not a pdf", "application/pdf")}
    response = client.post("/me/resume", files=files)
    assert response.status_code == 422
    assert "PDF or a DOCX" in response.json()["detail"]


def test_saved_list_and_job_cards(client: TestClient, db: Session, world: dict[str, Any]) -> None:
    user = sign_in(client, make_user(db))
    first, second = world["jobs"]["best"], world["jobs"]["acme2"]
    for job, kind in [(first, "save"), (second, "save"), (first, "dismiss")]:
        interact(db, user, job, kind)

    # Dismissing a saved job removes it from the list.
    saved = client.get("/me/saved").json()
    assert [card["id"] for card in saved] == [second.id]
    assert saved[0]["attribution"] == "Jobs via Source" and saved[0]["status"] == "active"

    # Cards by id: public, in the requested order, unknown ids skipped.
    client.headers.pop("Authorization")
    cards = client.get("/jobs", params={"ids": [second.id, 999999, first.id]}).json()
    assert [card["id"] for card in cards] == [second.id, first.id]
    assert client.get("/jobs", params={"ids": list(range(31))}).status_code == 422
