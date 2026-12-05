"""Turn a location the user asked for into the words job postings actually use.

Job boards write locations inconsistently: "Munich", "Berlin, Germany",
"Utrecht, Utrecht, Nederland", "EMEA", "Remote". A user asking for
"Germany" or "Europe" should match all of those. A full geocoder would be
the thorough fix; for a few sources a small hand-written gazetteer covers
the common cases (checked against the most frequent locations in the real
index) and is easy to read and extend.

Rules:
  - a country (by any of its names) -> its names + its big cities
  - a region ("Europe", "EMEA")     -> the region's names + every member country
  - a city or anything else         -> just itself ("Berlin" is not all of Germany)
  - postings for "worldwide" / "anywhere" match every location filter

Matching is done on whole words in SQL (see filters.py), so "us" matches
"Remote US" but not "Austin".
"""

import re

# Country -> (other names for it, its big cities). Lower-case.
COUNTRIES: dict[str, tuple[list[str], list[str]]] = {
    "germany": (["deutschland"], ["berlin", "munich", "münchen", "hamburg", "cologne", "köln", "frankfurt", "stuttgart", "düsseldorf", "leipzig"]),
    "united kingdom": (["uk", "england", "scotland", "wales", "great britain"], ["london", "manchester", "edinburgh", "bristol", "cambridge", "oxford"]),
    "netherlands": (["nederland", "holland", "the netherlands"], ["amsterdam", "utrecht", "rotterdam", "eindhoven", "the hague", "den haag"]),
    "switzerland": (["schweiz", "suisse"], ["zurich", "zürich", "bern", "geneva", "basel", "lausanne"]),
    "france": ([], ["paris", "lyon", "nantes", "toulouse", "lille", "bordeaux", "marseille"]),
    "spain": (["españa"], ["madrid", "barcelona", "valencia"]),
    "portugal": ([], ["lisbon", "lisboa", "porto"]),
    "ireland": ([], ["dublin", "cork"]),
    "italy": (["italia"], ["milan", "milano", "rome", "roma", "turin"]),
    "austria": (["österreich"], ["vienna", "wien", "graz"]),
    "belgium": ([], ["brussels", "antwerp", "ghent"]),
    "poland": (["polska"], ["warsaw", "kraków", "krakow", "wrocław", "wroclaw"]),
    "czechia": (["czech republic"], ["prague", "brno"]),
    "sweden": ([], ["stockholm", "gothenburg"]),
    "denmark": ([], ["copenhagen", "aarhus"]),
    "norway": ([], ["oslo"]),
    "finland": ([], ["helsinki"]),
    "united states": (["usa", "us", "united states of america"], ["new york", "san francisco", "seattle", "austin", "boston", "chicago", "los angeles", "denver"]),
    "canada": ([], ["toronto", "vancouver", "montreal", "ottawa"]),
    "mexico": (["méxico"], ["mexico city"]),
    "brazil": (["brasil"], ["são paulo", "sao paulo"]),
    "india": ([], ["bangalore", "bengaluru", "hyderabad", "pune", "mumbai", "delhi", "chennai"]),
    "australia": ([], ["sydney", "melbourne"]),
    "singapore": ([], []),
}  # fmt: skip

# Region -> (names for it, member countries).
REGIONS: dict[str, tuple[list[str], list[str]]] = {
    "europe": (
        ["eu", "emea", "european union"],
        ["germany", "united kingdom", "netherlands", "switzerland", "france", "spain",
         "portugal", "ireland", "italy", "austria", "belgium", "poland", "czechia",
         "sweden", "denmark", "norway", "finland"],
    ),
    "north america": (["americas"], ["united states", "canada", "mexico"]),
    "latin america": (["latam", "americas"], ["mexico", "brazil"]),
    "asia pacific": (["apac", "asia"], ["india", "australia", "singapore"]),
}  # fmt: skip

ANYWHERE_WORDS = ["worldwide", "anywhere", "global"]


def _country_words(country: str) -> list[str]:
    names, cities = COUNTRIES[country]
    return [country, *names, *cities]


def expand_location(term: str) -> list[str]:
    """All the lower-case words that should match `term`.

    >>> expand_location("Holland")[:3]
    ['netherlands', 'nederland', 'holland']
    >>> expand_location("Berlin")
    ['berlin']
    """
    key = " ".join(term.lower().split())
    for region, (names, countries) in REGIONS.items():
        if key == region or key in names:
            words = [region, *names]
            for country in countries:
                words += _country_words(country)
            return words
    for country, (names, _cities) in COUNTRIES.items():
        if key == country or key in names:
            return _country_words(country)
    return [key]


def _alternatives(terms: list[str]) -> str:
    """Every expanded word as one regex alternation, longest first ("new york" before "york")."""
    words: list[str] = []
    for term in terms:
        words += expand_location(term)
    words += ANYWHERE_WORDS
    unique = sorted(set(words), key=len, reverse=True)
    # re.escape escapes punctuation with backslashes, which Postgres regexes read the same way.
    return "(" + "|".join(re.escape(word) for word in unique) + ")"


def location_regex(terms: list[str]) -> str:
    """A Postgres regex matching any expanded term as a whole word (used with `~*`).

    `\\m` and `\\M` are Postgres' start-of-word and end-of-word anchors:
    https://www.postgresql.org/docs/current/functions-matching.html#POSIX-CONSTRAINT-ESCAPES-TABLE
    """
    return r"\m" + _alternatives(terms) + r"\M"


def location_matches(location: str | None, terms: list[str]) -> bool:
    """The same test in Python, for scoring jobs already loaded (ranking/features.py).

    `(?<!\\w)` / `(?!\\w)` play the role of Postgres' `\\m` / `\\M`.
    """
    if not location or not terms:
        return False
    pattern = r"(?<!\w)" + _alternatives(terms) + r"(?!\w)"
    return re.search(pattern, location, re.IGNORECASE) is not None
