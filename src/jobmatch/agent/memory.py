"""Long-term memory: short facts and preferences the agent keeps about a user.

  kind='preference'  "Only remote roles", "No fintech"
  kind='fact'        "Moving to Lisbon in March", "Has a work visa for the EU"

Each memory is stored with an embedding. Every turn, the memories most
relevant to the user's message are put into the prompt, so the agent
remembers without the prompt growing with every memory ever saved.

Preferences that should CHANGE results (remote only, salary floor, "no
fintech") are also applied as real filters through the update_preferences
tool (tools.py). A memory alone would only be text the model might ignore.

Users can list, edit and delete their memories (api/agent.py).
"""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.db.models import AgentMemory
from jobmatch.llm.embeddings import Embedder

MAX_MEMORIES_IN_PROMPT = 5
# Above this cosine similarity a new memory replaces an old one ("prefers
# remote" saved twice). Not measured yet: a conservative starting value.
DUPLICATE_SIMILARITY = 0.92


def remember(
    session: Session, user_id: int, kind: str, content: str, embedder: Embedder, now: datetime
) -> AgentMemory:
    """Save a memory, or refresh a near-duplicate one instead of adding a copy."""
    vector = embedder.embed_documents([content])[0]
    distance = AgentMemory.embedding.cosine_distance(vector)
    closest = session.execute(
        select(AgentMemory, distance.label("distance"))
        .where(AgentMemory.user_id == user_id, AgentMemory.kind == kind)
        .order_by(distance)
        .limit(1)
    ).first()
    if closest is not None and 1 - closest.distance >= DUPLICATE_SIMILARITY:
        memory: AgentMemory = closest[0]
        memory.content = content  # newer wording wins ("remote" -> "remote, EU timezones")
        memory.embedding = vector
        memory.last_used_at = now
    else:
        memory = AgentMemory(user_id=user_id, kind=kind, content=content, embedding=vector)
        session.add(memory)
    session.flush()
    return memory


def relevant_memories(
    session: Session,
    user_id: int,
    query_vector: list[float],
    now: datetime,
    limit: int = MAX_MEMORIES_IN_PROMPT,
) -> list[AgentMemory]:
    """The user's memories closest to the current message.

    Exact scan over one user's rows (indexed by user_id): a user has at
    most a few hundred memories, so this is fast and, unlike an approximate
    index across all users, never misses one (see docs/schema.md).
    Preferences always rank first: they apply to every request.
    """
    distance = AgentMemory.embedding.cosine_distance(query_vector)
    rows = list(
        session.scalars(
            select(AgentMemory)
            .where(AgentMemory.user_id == user_id)
            .order_by((AgentMemory.kind != "preference"), distance)
            .limit(limit)
        )
    )
    for memory in rows:
        memory.last_used_at = now
    return rows


def list_memories(session: Session, user_id: int) -> list[AgentMemory]:
    return list(
        session.scalars(
            select(AgentMemory)
            .where(AgentMemory.user_id == user_id)
            .order_by(AgentMemory.kind, AgentMemory.id)
        )
    )
