"""Regex-based entity extraction for PersonaChat-style text.

Two passes:
  1. `extract_persona_facts(text)` scans a persona block (each line is one
     fact like "I love pizza." or "My brother is a firefighter.") and pulls
     out the salient noun-phrase objects. Returns [(name, start_char,
     end_char)].
  2. `extract_mentions(text, known_names)` scans a dialogue block for any
     casefold match of `known_names` (plus proper nouns as a fallback).

Deliberately simple — no dependencies. Improvements (real NER, coreference)
are follow-ups.
"""
import re

STOPWORDS = {
    "a", "an", "the", "i", "my", "me", "you", "your", "we", "they", "he",
    "she", "it", "his", "her", "their", "our", "this", "that", "these",
    "those", "and", "or", "but", "if", "for", "to", "of", "in", "on", "at",
    "by", "with", "from", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "can", "could", "should", "may", "might", "must", "so", "as", "too",
    "very", "just", "not", "no", "yes", "one", "two", "three", "four",
    "five", "old", "new", "good", "great", "nice", "bad",
}

# "I <verb> <object>." — capture the object after common linking verbs.
_I_VERB_OBJ_RE = re.compile(
    r"\bi\s+(?:love|like|enjoy|hate|dislike|prefer|own|have|had|hope|want|work|study|play|watch|read|drive|drink|eat|make|collect|need|know)\s+([a-z][a-z '-]*[a-z])",
    re.IGNORECASE,
)
# "My <thing> is <attribute>." — capture both the thing and the attribute.
_MY_THING_RE = re.compile(
    r"\bmy\s+([a-z][a-z '-]*[a-z])\s+(?:is|are|was|were)\s+([a-z][a-z '-]*[a-z])",
    re.IGNORECASE,
)
# Any proper noun (capitalised word not at line start after punctuation)
_PROPER_RE = re.compile(r"\b([A-Z][a-z]+)\b")


def _keep(candidate: str) -> str | None:
    c = candidate.strip().lower()
    # Drop stopwords and trailing single letters.
    words = [w for w in c.split() if w not in STOPWORDS]
    if not words:
        return None
    kept = " ".join(words)
    if len(kept) < 2:
        return None
    return kept


def extract_persona_facts(text: str) -> list[tuple[str, int, int]]:
    """Extract entity/attribute names from persona lines.
    Returns [(name, start_char, end_char)] where name is the normalised object
    string and (start_char, end_char) span the original text.
    """
    out: list[tuple[str, int, int]] = []
    for m in _I_VERB_OBJ_RE.finditer(text):
        cand = _keep(m.group(1))
        if cand:
            out.append((cand, m.start(1), m.end(1)))
    for m in _MY_THING_RE.finditer(text):
        for grp in (1, 2):
            cand = _keep(m.group(grp))
            if cand:
                out.append((cand, m.start(grp), m.end(grp)))
    # Proper nouns too — they often name people/places.
    for m in _PROPER_RE.finditer(text):
        cand = _keep(m.group(1))
        if cand:
            out.append((cand, m.start(1), m.end(1)))
    return _dedupe(out)


def extract_mentions(text: str, known_names: list[str]) -> list[tuple[str, int, int]]:
    """Find every casefold occurrence of any known name in `text`."""
    if not known_names:
        return []
    # Sort longer first so "iced tea" wins over "tea".
    names_sorted = sorted(set(n.lower() for n in known_names), key=len, reverse=True)
    escaped = [re.escape(n) for n in names_sorted]
    pattern = re.compile(r"\b(" + "|".join(escaped) + r")\b", re.IGNORECASE)
    out: list[tuple[str, int, int]] = []
    for m in pattern.finditer(text):
        out.append((m.group(1).lower(), m.start(1), m.end(1)))
    return out


def _dedupe(spans: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    seen: set[tuple[str, int, int]] = set()
    out: list[tuple[str, int, int]] = []
    for s in spans:
        if s not in seen:
            seen.add(s)
            out.append(s)
    # sort by start position so downstream annotation is easier
    return sorted(out, key=lambda t: t[1])
