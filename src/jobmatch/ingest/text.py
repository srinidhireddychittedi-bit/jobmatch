"""Text cleaning and normalisation for job postings.

Everything here is a pure function (input -> output, no database, no
network), so each one is tested directly with small examples.
"""

import hashlib
import json
import re
from html import unescape
from html.parser import HTMLParser

# --- HTML -> plain text -------------------------------------------------------

_BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr"}


class _TextExtractor(HTMLParser):
    """Collects text, turning block elements into line breaks and <li> into bullets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)  # &amp; -> & etc.
        self.parts: list[str] = []
        self._skip = 0  # depth inside <script>/<style>, whose text we drop

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK_TAGS and tag != "li":  # the next <li> or </ul> adds the break
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    # Some sources double-escape their HTML ("&lt;p&gt;"), so unescape first
    # when the input has no real tags.
    if "<" not in html and "&lt;" in html:
        html = unescape(html)
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)  # collapse runs of spaces
    text = re.sub(r" *\n *", "\n", text)  # trim spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()


# --- Normalisation for matching and dedup ---------------------------------------

# Legal-entity suffixes that don't distinguish companies ("Acme Inc" == "Acme").
_COMPANY_SUFFIXES = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co",
    "gmbh", "ag", "kg", "sa", "sas", "sarl", "bv", "nv", "plc", "pty", "oy", "ab", "srl", "spa",
}  # fmt: skip


def normalize_company_name(name: str) -> str:
    """'ACME, Inc.' -> 'acme'; 'Foo Bar GmbH & Co. KG' -> 'foo bar'.

    Suffixes are removed only from the end, and never the last remaining
    word ("Co" alone stays "co"), so real names aren't eaten.
    """
    words = re.sub(r"[^\w\s]", " ", name.lower()).split()
    while len(words) > 1 and words[-1] in _COMPANY_SUFFIXES:
        words.pop()
    return " ".join(words)


_TITLE_ABBREVIATIONS = {
    "sr": "senior", "jr": "junior", "eng": "engineer", "engr": "engineer",
    "dev": "developer", "mgr": "manager", "swe": "software engineer",
}  # fmt: skip

# Gender markers common in German postings: "(m/w/d)", "(f/m/x)", "(all genders)".
_GENDER_MARKER = re.compile(r"\((?:[mwfdx]\s*/\s*)+[mwfdx]\)|\(all genders?\)", re.IGNORECASE)


def normalize_title(title: str) -> str:
    """'Sr. Backend Eng (m/w/d)' -> 'senior backend engineer'."""
    title = _GENDER_MARKER.sub(" ", title.lower())
    words = re.sub(r"[^\w\s+#]", " ", title).split()  # keep c++ / c#
    return " ".join(_TITLE_ABBREVIATIONS.get(w, w) for w in words)


def normalize_location(location: str | None) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (location or "").lower()).split())


# --- Cheap rule-based fallbacks (used when the LLM is off or unsure) -------------

_SENIORITY_PATTERNS = [
    ("intern", re.compile(r"\b(intern|internship|praktikum|werkstudent|working student)\b")),
    ("principal", re.compile(r"\b(principal|distinguished)\b")),
    ("lead", re.compile(r"\b(lead|staff|head of|director|manager)\b")),
    ("senior", re.compile(r"\b(senior|sr)\b")),
    ("junior", re.compile(r"\b(junior|jr|entry level|entry-level|graduate)\b")),
]


def seniority_from_title(title: str) -> str | None:
    lowered = title.lower()
    for level, pattern in _SENIORITY_PATTERNS:
        if pattern.search(lowered):
            return level
    return None


# --- Change detection -----------------------------------------------------------


def content_hash(fields: dict[str, object]) -> str:
    """SHA-256 of the fields that feed embedding and extraction.

    Canonical JSON (sorted keys, fixed separators) so the same content always
    gives the same hash, whatever order the fields were collected in.
    """
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
