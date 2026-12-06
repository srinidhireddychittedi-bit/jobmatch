"""Career-assistant chat endpoints, and the user's long-term memories.

The user is the signed-in user (api/auth.py).

  POST   /me/agent/sessions                      start a conversation
  POST   /me/agent/sessions/{sid}/messages       send a message, get the reply + trace
  GET    /me/agent/sessions/{sid}/messages       the stored conversation and tool calls
  GET    /me/memories                            what the agent remembers
  PUT    /me/memories/{mid}                      edit a memory
  DELETE /me/memories/{mid}                      forget it
"""

import logging
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field
from sqlalchemy import select

from jobmatch.agent.loop import AgentReply, run_turn, stream_turn
from jobmatch.agent.memory import list_memories
from jobmatch.agent.tools import ToolContext
from jobmatch.api.auth import CurrentUserId
from jobmatch.api.deps import DbSession, LLMDep, SearchServicesDep
from jobmatch.db.models import AgentMemory, AgentMessage, AgentSession

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/me", tags=["agent"])


class SessionOut(BaseModel):
    id: int
    title: str | None


class MessageIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class StoredMessage(BaseModel):
    id: int
    role: str
    content: str | None
    tool_calls: Any
    created_at: datetime


class MemoryOut(BaseModel):
    id: int
    kind: str
    content: str


class MemoryIn(BaseModel):
    content: str = Field(min_length=3, max_length=300)
    kind: Literal["preference", "fact"]


def _session(db: DbSession, user_id: CurrentUserId, session_id: int) -> AgentSession:
    found = db.get(AgentSession, session_id)
    if found is None or found.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")
    return found


@router.post("/agent/sessions", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(user_id: CurrentUserId, db: DbSession) -> SessionOut:
    agent_session = AgentSession(user_id=user_id)
    db.add(agent_session)
    db.commit()
    return SessionOut(id=agent_session.id, title=agent_session.title)


@router.post("/agent/sessions/{session_id}/messages", response_model=AgentReply)
def send_message(
    user_id: CurrentUserId,
    session_id: int,
    body: MessageIn,
    db: DbSession,
    llm: LLMDep,
    services: SearchServicesDep,
) -> AgentReply:
    """One turn of the conversation. The reply lists the job ids it mentions
    (for job cards) and the full trace of tool calls made to produce it."""
    agent_session = _session(db, user_id, session_id)
    if llm is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The assistant needs an LLM; none is configured."
        )
    if agent_session.title is None:
        agent_session.title = body.message[:80]
    ctx = ToolContext(
        session=db, user_id=user_id, services=services, llm=llm, now=datetime.now(UTC)
    )
    return run_turn(db, agent_session, body.message, ctx)


@router.post("/agent/sessions/{session_id}/stream", response_class=EventSourceResponse)
def stream_message(
    user_id: CurrentUserId,
    session_id: int,
    body: MessageIn,
    db: DbSession,
    llm: LLMDep,
    services: SearchServicesDep,
) -> Iterable[ServerSentEvent]:
    """Same turn as /messages, as Server-Sent Events, so the UI can show progress:

      event: tool   data: one TraceStep, sent as each tool call finishes
      event: reply  data: the final AgentReply (message, job_ids, whole trace)
      event: error  data: {"detail": ...} if something fails mid-turn

    Errors found before streaming starts (404, 503) are normal HTTP errors.
    SSE docs: https://fastapi.tiangolo.com/tutorial/server-sent-events/
    """
    agent_session = _session(db, user_id, session_id)
    if llm is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The assistant needs an LLM; none is configured."
        )
    if agent_session.title is None:
        agent_session.title = body.message[:80]
    ctx = ToolContext(
        session=db, user_id=user_id, services=services, llm=llm, now=datetime.now(UTC)
    )

    def events() -> Iterator[ServerSentEvent]:
        try:
            for item in stream_turn(db, agent_session, body.message, ctx):
                kind = "reply" if isinstance(item, AgentReply) else "tool"
                yield ServerSentEvent(data=item, event=kind)
        except Exception:
            logger.exception("agent stream failed")
            db.rollback()
            yield ServerSentEvent(data={"detail": "The assistant failed."}, event="error")

    return events()


@router.get("/agent/sessions/{session_id}/messages", response_model=list[StoredMessage])
def get_messages(user_id: CurrentUserId, session_id: int, db: DbSession) -> list[StoredMessage]:
    _session(db, user_id, session_id)
    rows = db.scalars(
        select(AgentMessage).where(AgentMessage.session_id == session_id).order_by(AgentMessage.id)
    )
    return [
        StoredMessage(
            id=m.id, role=m.role, content=m.content, tool_calls=m.tool_calls,
            created_at=m.created_at,
        )
        for m in rows
    ]  # fmt: skip


@router.get("/memories", response_model=list[MemoryOut])
def get_memories(user_id: CurrentUserId, db: DbSession) -> list[MemoryOut]:
    return [MemoryOut(id=m.id, kind=m.kind, content=m.content) for m in list_memories(db, user_id)]


def _memory(db: DbSession, user_id: CurrentUserId, memory_id: int) -> AgentMemory:
    found = db.get(AgentMemory, memory_id)
    if found is None or found.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found.")
    return found


@router.put("/memories/{memory_id}", response_model=MemoryOut)
def edit_memory(
    user_id: CurrentUserId,
    memory_id: int,
    body: MemoryIn,
    db: DbSession,
    services: SearchServicesDep,
) -> MemoryOut:
    found = _memory(db, user_id, memory_id)
    found.content = body.content
    found.kind = body.kind
    # Re-embed, so retrieval follows the new wording.
    found.embedding = services.embedder.embed_documents([body.content])[0]
    db.commit()
    return MemoryOut(id=found.id, kind=found.kind, content=found.content)


@router.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(user_id: CurrentUserId, memory_id: int, db: DbSession) -> None:
    db.delete(_memory(db, user_id, memory_id))
    db.commit()
