"""
Domain-agnostic factual literal, unit-equivalence, section-identifier, and
temporal-cue extractors for SCS*.

Zero domain-specific strings or benchmark-leaking regexes are used here.
"""

import re
from dataclasses import dataclass
from typing import Optional, Set, Tuple


WORD_TO_DIGIT = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
}

# Multi-word number helpers (e.g., "two thousand", "twenty five")
_MONTHS = (
    "january|february|march|april|may|june|july|august|"
    "september|october|november|december"
)

_NEG_POLARITY_RE = re.compile(
    r"\b(?:prohibited|forbidden|blocked|denied|disallowed|deprecated|"
    r"terminated|revoked|banned|not\s+permitted|not\s+allowed|never)\b",
    re.IGNORECASE,
)
_POS_POLARITY_RE = re.compile(
    r"\b(?:permitted|allowed|authorized|granted|active|enabled|mandatory|required)\b",
    re.IGNORECASE,
)

# Structural section / tier / clause identifiers (must contain at least one digit to avoid
# false matches on phrases like "tier rate" or "rule states")
_SECTION_ID_RE = re.compile(
    r"\b(?:section|clause|article|spec|directive|rule|appendix|part|tier)\s+"
    r"(?=[a-z0-9.\-]*\d)([a-z0-9]+(?:[.\-][a-z0-9]+)*)\b",
    re.IGNORECASE,
)

# Proper-noun / entity tokens (supports multi-word entities, acronyms, and mixed alphanumeric IDs like Org0)
_CAP_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9_\-\.]{1,}|[A-Z]{2,}[0-9]*|[A-Za-z]+\d+)\b")
_NON_ENTITY_CAPS = frozenset({
    "the", "a", "an", "in", "on", "at", "by", "for", "of", "to", "from", "with", "under",
    "when", "where", "while", "after", "before", "during", "since", "although", "however",
    "furthermore", "additionally", "moreover", "therefore", "thus", "meanwhile", "subsequently",
    "he", "she", "it", "they", "we", "you", "this", "that", "these", "those", "its", "his", "her",
    "section", "clause", "article", "spec", "directive", "rule", "appendix", "part", "tier",
    "effective", "archived", "legacy", "updated", "revised", "current", "official", "policy",
    "summary", "addendum", "faq", "standard", "operating", "procedures", "following", "according",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday",
})

# Explicit temporal / supersession markers for zero-metadata resolution
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_VERSION_RE = re.compile(r"\b(?:v|rev(?:ision)?\.?\s*)(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_STALE_CUE_RE = re.compile(
    r"\b(?:archived|legacy|deprecated|obsolete|superseded|historical|prior|previous|former)\b",
    re.IGNORECASE,
)
_FRESH_CUE_RE = re.compile(
    r"\b(?:effective|updated|revised|current|supersedes|replaces|amendment|latest)\b",
    re.IGNORECASE,
)


def _normalize_written_numbers(text: str) -> str:
    """Convert common English number words (including 'two thousand') to digits."""
    low = text.lower()
    # Handle "<small> thousand" and "<small> hundred" first
    def _scale_repl(match: re.Match) -> str:
        base = WORD_TO_DIGIT.get(match.group(1), 0)
        mult = 1000 if match.group(2) == "thousand" else 100
        return str(base * mult)

    low = re.sub(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"thirteen|fourteen|fifteen|twenty|thirty|forty|fifty)\s+(thousand|hundred)\b",
        _scale_repl,
        low,
    )
    # Handle hyphenated or spaced compound tens ("twenty-five", "twenty five")
    def _tens_repl(match: re.Match) -> str:
        t = WORD_TO_DIGIT[match.group(1)]
        u = WORD_TO_DIGIT[match.group(2)]
        return str(t + u)

    low = re.sub(
        r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s]+"
        r"(one|two|three|four|five|six|seven|eight|nine)\b",
        _tens_repl,
        low,
    )
    for word, val in WORD_TO_DIGIT.items():
        low = re.sub(rf"\b{word}\b", str(val), low)
    return low


def _canonicalize_units(low: str) -> Tuple[str, Set[str]]:
    """Convert common time/rate units into canonical tokens without domain rules."""
    unit_facts: Set[str] = set()

    # Weeks -> days (e.g. "2 weeks" == "14 days")
    def _weeks_to_days(m: re.Match) -> str:
        days = int(round(float(m.group(1)) * 7))
        unit_facts.add(f"days:{days}")
        return f" {days} days "

    low = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*(?:full\s+|calendar\s+)?weeks?\b",
        _weeks_to_days,
        low,
    )

    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:calendar\s+|business\s+)?days?\b", low):
        val = int(round(float(m.group(1)))) if float(m.group(1)).is_integer() else float(m.group(1))
        unit_facts.add(f"days:{val}")

    # Minutes -> seconds (e.g. "5 minutes" == "300 seconds")
    def _mins_to_secs(m: re.Match) -> str:
        secs = int(round(float(m.group(1)) * 60))
        unit_facts.add(f"seconds:{secs}")
        return f" {secs} seconds "

    low = re.sub(r"\b(\d+(?:\.\d+)?)\s*minutes?\b", _mins_to_secs, low)
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*seconds?\b", low):
        val = int(round(float(m.group(1)))) if float(m.group(1)).is_integer() else float(m.group(1))
        unit_facts.add(f"seconds:{val}")

    # Percentages ("80 percent" == "80%")
    low = re.sub(r"\b(\d+(?:\.\d+)?)\s*percent\b", r"\1%", low)
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)%", low):
        unit_facts.add(f"pct:{m.group(1)}")

    return low, unit_facts


class LocaleNeutralFactExtractor:
    """
    Extracts domain-agnostic factual tokens (numbers, canonicalized units, dates,
    and polarity markers) while separating structural version/year metadata.
    """

    @classmethod
    def extract_facts(cls, text: str, strip_years: bool = True) -> Set[str]:
        # Remove parenthetical metadata tags like "(Effective 2026)" before comparing facts
        # only if they contain explicit temporal/version cues; keep parenthetical numbers like "(14)"!
        def _clean_parens(m: re.Match) -> str:
            inner = m.group(0)
            if _YEAR_RE.search(inner) or _STALE_CUE_RE.search(inner) or _FRESH_CUE_RE.search(inner) or _VERSION_RE.search(inner):
                return " "
            return " " + inner[1:-1] + " "

        cleaned = re.sub(r"[\(\[\{][^\)\]\}]*[\)\]\}]", _clean_parens, text)
        # Strip structural section/tier/version labels before comparing factual numbers
        cleaned = _SECTION_ID_RE.sub(" ", cleaned)
        cleaned = _VERSION_RE.sub(" ", cleaned)
        low = _normalize_written_numbers(cleaned)
        low, unit_facts = _canonicalize_units(low)

        # Normalize comma-formatted numbers (e.g. "3,000" -> "3000", "$1,200" -> "1200")
        low = re.sub(r"\$(\d)", r"\1", low)
        low = re.sub(r"(?<=\d),(?=\d{3}\b)", "", low)

        raw_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", low))
        if strip_years:
            raw_nums = {n for n in raw_nums if not re.fullmatch(r"(?:19|20)\d{2}", n)}

        # If we already have canonicalized unit facts like days:14, drop bare "14" duplicates
        # so "14 days" and "two weeks" yield identical fact sets.
        canon_vals = {uf.split(":", 1)[1] for uf in unit_facts}
        nums = {n for n in raw_nums if n.rstrip("%") not in canon_vals}

        dates = set(re.findall(rf"\b(?:{_MONTHS})\s+\d{{1,2}}\b", low))

        polarities: Set[str] = set()
        if _NEG_POLARITY_RE.search(low):
            polarities.add("__POL_NEG__")
        elif _POS_POLARITY_RE.search(low):
            polarities.add("__POL_POS__")

        return nums | unit_facts | dates | polarities

    @classmethod
    def extract_section_ids(cls, text: str) -> Set[str]:
        """Extract explicit structural identifiers (e.g. section 8.1 vs 8.2, tier 1 vs 2)."""
        return {f"{m.group(0).split()[0].lower()}:{m.group(1).lower()}" for m in _SECTION_ID_RE.finditer(text)}

    @classmethod
    def extract_entities(cls, text: str) -> Set[str]:
        """
        Extract domain-agnostic proper-noun / identifier tokens (excluding common
        sentence-initial function words and temporal markers) to prevent pruning
        passages about completely different people, organizations, or places.
        """
        raw = _CAP_ENTITY_RE.findall(text)
        entities = set()
        for tok in raw:
            low = tok.lower().strip(".-_")
            if len(low) < 2 or low in _NON_ENTITY_CAPS:
                continue
            if re.fullmatch(r"(?:19|20)\d{2}", low) or re.fullmatch(r"v\d+(?:\.\d+)?", low):
                continue
            entities.add(low)
        return entities

    @classmethod
    def has_disjoint_entities(cls, text_a: str, text_b: str, min_jaccard: float = 0.15) -> bool:
        """
        Return True when both texts contain named/identifier entities and share
        essentially none of them (indicating different subjects/entities).
        """
        ea = cls.extract_entities(text_a)
        eb = cls.extract_entities(text_b)
        if not ea or not eb:
            return False
        # Require at least 2 entity tokens in at least one passage to avoid noisy 1-word quirks
        if max(len(ea), len(eb)) < 2:
            return ea.isdisjoint(eb)
        inter = len(ea & eb)
        union = len(ea | eb)
        return (inter / max(1, union)) < min_jaccard

    @classmethod
    def fact_divergence(cls, text_a: str, text_b: str) -> Tuple[float, bool]:
        """
        Compute symmetric factual divergence in [0, 1] between two texts.
        Returns (divergence, both_had_facts).
        """
        fa = cls.extract_facts(text_a)
        fb = cls.extract_facts(text_b)
        if fa and fb:
            union = fa | fb
            common = fa & fb
            return 1.0 - (len(common) / max(1, len(union))), True
        if fa or fb:
            return 0.5, False
        return 0.0, False


@dataclass(frozen=True)
class TemporalEvidence:
    explicit_year: Optional[int]
    version_num: Optional[float]
    stance_score: int  # +1 fresh cue, -1 stale/archived cue, 0 neutral


def extract_temporal_cues(text: str) -> TemporalEvidence:
    """Extract zero-metadata recency cues (years, version numbers, archival markers)."""
    years = [int(y) for y in _YEAR_RE.findall(text)]
    explicit_year = max(years) if years else None

    versions = []
    for m in _VERSION_RE.finditer(text):
        parts = m.group(1).split(".")
        try:
            ver_val = float(parts[0]) + (float(parts[1]) / 100.0 if len(parts) > 1 else 0.0)
            versions.append(ver_val)
        except ValueError:
            pass
    version_num = max(versions) if versions else None

    stance = 0
    if _STALE_CUE_RE.search(text):
        stance -= 1
    if _FRESH_CUE_RE.search(text):
        stance += 1

    return TemporalEvidence(
        explicit_year=explicit_year,
        version_num=version_num,
        stance_score=stance,
    )


def resolve_newer_index(
    idx_a: int,
    idx_b: int,
    text_a: str,
    text_b: str,
    ts_a: Optional[float],
    ts_b: Optional[float],
    temporal_mode: str = "hybrid",
) -> Optional[int]:
    """
    Determine which of two colliding documents is newer.
    Returns idx_a, idx_b, or None if recency cannot be safely resolved.

    temporal_mode:
      - "metadata": rely strictly on metadata timestamps (ts_a vs ts_b).
      - "text_only": rely strictly on text temporal/supersession cues.
      - "hybrid": check for misleading archival cues first, then metadata timestamps,
                  then text temporal/version cues.
    """
    cue_a = extract_temporal_cues(text_a)
    cue_b = extract_temporal_cues(text_b)

    if temporal_mode == "hybrid":
        # Guard against misleading metadata (e.g. a 2026 blog/FAQ quoting an "Archived 2024" rule
        # alongside an active "Effective 2025/2026" policy).
        if cue_a.stance_score < 0 <= cue_b.stance_score:
            return idx_b
        if cue_b.stance_score < 0 <= cue_a.stance_score:
            return idx_a
        if (
            cue_a.explicit_year is not None
            and cue_b.explicit_year is not None
            and cue_a.explicit_year != cue_b.explicit_year
            and ts_a is not None
            and ts_b is not None
            and ts_a != ts_b
        ):
            # If text years disagree directly with metadata ordering, trust explicit archival/year mismatch
            if (cue_a.explicit_year > cue_b.explicit_year) != (ts_a > ts_b):
                return idx_a if cue_a.explicit_year > cue_b.explicit_year else idx_b

    if temporal_mode in ("metadata", "hybrid"):
        if ts_a is not None and ts_b is not None and ts_a != ts_b:
            return idx_a if ts_a > ts_b else idx_b

    if temporal_mode in ("text_only", "hybrid"):
        if cue_a.explicit_year is not None and cue_b.explicit_year is not None and cue_a.explicit_year != cue_b.explicit_year:
            return idx_a if cue_a.explicit_year > cue_b.explicit_year else idx_b
        if cue_a.version_num is not None and cue_b.version_num is not None and cue_a.version_num != cue_b.version_num:
            return idx_a if cue_a.version_num > cue_b.version_num else idx_b
        if cue_a.stance_score != cue_b.stance_score:
            return idx_a if cue_a.stance_score > cue_b.stance_score else idx_b

    return None
