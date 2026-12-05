"""Skill vocabulary: map raw skill mentions to canonical skills.

"Postgres", "PostgreSQL" and "psql" must count as ONE skill, or skill
reports, skill-gap analysis and matching all go wrong. So:
  - skills_vocabulary.json lists canonical names with their aliases,
  - `sync_vocabulary` loads it into the `skills` table (safe to re-run),
  - `SkillMatcher` maps any raw mention to a skill id via name or alias.

Unknown mentions are dropped, not added as new skills. The LLM and source
tags produce lots of noise ("team player", "Remote", "fast-paced"), and
letting it into the vocabulary would ruin the reports. Unknown mentions
are counted, so the vocabulary can be grown deliberately.
"""

import json
import re
from importlib.resources import files

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jobmatch.db.models import Skill


def skill_key(raw: str) -> str:
    """Lookup key: lower-case, single spaces, no surrounding punctuation.
    Inner punctuation is kept because it matters: c++, c#, node.js, ci/cd."""
    return " ".join(raw.lower().split()).strip(" .,;:!?()[]'\"")


def load_vocabulary() -> list[dict[str, list[str] | str]]:
    text = files("jobmatch.ingest").joinpath("skills_vocabulary.json").read_text("utf-8")
    vocabulary: list[dict[str, list[str] | str]] = json.loads(text)
    return vocabulary


def sync_vocabulary(session: Session) -> int:
    """Insert new skills and update aliases of existing ones. Returns the row count."""
    vocabulary = load_vocabulary()
    for entry in vocabulary:
        statement = insert(Skill).values(name=entry["name"], aliases=entry["aliases"])
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[Skill.name], set_={"aliases": statement.excluded.aliases}
            )
        )
    return len(vocabulary)


class SkillMatcher:
    """In-memory lookup from skill_key -> skill id, loaded once per sync."""

    def __init__(self, session: Session) -> None:
        self._ids: dict[str, int] = {}
        for skill in session.scalars(select(Skill)):
            self._ids[skill_key(skill.name)] = skill.id
            for alias in skill.aliases:
                self._ids[skill_key(alias)] = skill.id
        self.unknown: dict[str, int] = {}  # mention -> times seen (for growing the vocabulary)

    def match(self, raw: str) -> int | None:
        key = skill_key(raw)
        skill_id = self._ids.get(key)
        if skill_id is None:
            # "Python 3.12" -> try "python"; "AWS (EC2, S3)" -> try "aws".
            simpler = skill_key(re.split(r"[\d(]", key, maxsplit=1)[0])
            skill_id = self._ids.get(simpler)
        if skill_id is None and key:
            self.unknown[key] = self.unknown.get(key, 0) + 1
        return skill_id
