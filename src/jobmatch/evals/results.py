"""Shared by every eval: stamp a result with the commit and time, and save it.

Files go to evals/results/<suite>_<YYYYMMDD_HHMMSS>_<commit>.{json,md}.
A result run on uncommitted code is marked "-dirty" in the commit field,
because its number can't be reproduced from that commit alone.
"""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("evals/results")


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip()


def git_commit() -> str:
    commit = _git("rev-parse", "--short", "HEAD") or "unknown"
    # Ignore evals/ itself: saving results must not mark the run as dirty.
    dirty = _git("status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock")
    return f"{commit}-dirty" if dirty else commit


def stamp(suite: str, **fields: Any) -> dict[str, Any]:
    return {
        "suite": suite,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_commit(),
        **fields,
    }


def save(report: dict[str, Any], markdown: str) -> Path:
    """Write the JSON and Markdown versions; return the path stem."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = datetime.fromisoformat(report["generated_at"])
    stem = RESULTS_DIR / f"{report['suite']}_{generated:%Y%m%d_%H%M%S}_{report['commit']}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    stem.with_suffix(".md").write_text(markdown)
    return stem


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"
