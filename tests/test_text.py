"""Tests for text cleaning and normalisation (pure functions)."""

import pytest

from jobmatch.ingest.text import (
    content_hash,
    html_to_text,
    normalize_company_name,
    normalize_location,
    normalize_title,
    seniority_from_title,
)


def test_html_to_text_keeps_structure() -> None:
    html = "<p>We build <strong>tools</strong>.</p><ul><li>Python</li><li>SQL &amp; AWS</li></ul>"

    assert html_to_text(html) == "We build tools.\n\n- Python\n- SQL & AWS"


def test_html_to_text_handles_double_escaped_html() -> None:
    assert html_to_text("&lt;p&gt;Hello &lt;b&gt;world&lt;/b&gt;&lt;/p&gt;") == "Hello world"


def test_html_to_text_drops_scripts() -> None:
    assert html_to_text("<p>Hi</p><script>alert(1)</script>") == "Hi"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ACME, Inc.", "acme"),
        ("Acme", "acme"),
        ("Foo Bar GmbH & Co. KG", "foo bar"),
        ("Co", "co"),  # never strip the whole name
    ],
)
def test_normalize_company_name(raw: str, expected: str) -> None:
    assert normalize_company_name(raw) == expected


def test_normalize_title() -> None:
    assert normalize_title("Sr. Backend Eng (m/w/d)") == "senior backend engineer"
    assert normalize_title("C++ Developer (all genders)") == "c++ developer"


def test_normalize_location() -> None:
    assert normalize_location("  Berlin, Germany ") == "berlin germany"
    assert normalize_location(None) == ""


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Senior Python Engineer", "senior"),
        ("Sr. Data Analyst", "senior"),
        ("Staff Engineer", "lead"),
        ("Junior Developer", "junior"),
        ("Werkstudent Marketing", "intern"),
        ("Backend Engineer", None),
    ],
)
def test_seniority_from_title(title: str, expected: str | None) -> None:
    assert seniority_from_title(title) == expected


def test_content_hash_ignores_key_order_but_not_values() -> None:
    assert content_hash({"a": 1, "b": "x"}) == content_hash({"b": "x", "a": 1})
    assert content_hash({"a": 1}) != content_hash({"a": 2})
