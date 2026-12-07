"""Conservative local grading. The rubric is derived from the runtime answer key."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata


@dataclass(frozen=True)
class Grade:
    status: str
    reason: str


_SMALL = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split(), range(20), strict=True,
))
_TENS = dict(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True,
))
_NUMBER_WORD = "|".join((*_SMALL, *_TENS, "hundred", "thousand", "million"))
_NUMBER_WORDS = re.compile(rf"\b(?:{_NUMBER_WORD})(?:[- ](?:{_NUMBER_WORD}))*\b")
_MONTH = "|".join(
    "january february march april may june july august september october november december".split()
)
_TIME = re.compile(r"\b(\d{1,2})(?::([0-5]\d))?\s*([ap])\.?m\b\.?")
_ATOM = re.compile(r"(?:\d{2}:\d{2}|-?\d+(?:\.\d+)?%?|[^\W\d_]+)")
_QUANTITY = re.compile(r"-?\d")
_CLAUSE_BOUNDARY = re.compile(
    r"\s*(?:[;,()\n]+|[.!?](?=\s|$)|\bplus\b)\s*"
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|neither|cannot|none|instead|incorrect|wrong)\b|n['’]t\b"
)
_HEDGE = re.compile(r"\b(?:approximately|around|roughly|about|maybe|perhaps|unclear|guess)\b")
_CONTRAST = re.compile(r"\b(?:but|rather than|however|alternatively|except|unless)\b")
_CONDITION = re.compile(r"\b(?:if|only|after|before|until|subject to|provided that)\b")
_STOP = frozenset("""
    a an the of it its they their this that those and is are be been being was were
    do does did have has had you your i we our would should shall will must can
    may could to for in on by as with who what which how when where
""".split())
_UNITS = frozenset("""
    day week month year hour minute second cent usd eur gbp inr sgd character digit
    session quote holiday time percent point
""".split())
_BOUNDS = frozenset({"within", "after", "before", "until", "atleast", "upto", "above", "equalto"})
_REWRITES = (
    (r"\b(?:u\.s\.\s*dollars?|us\s*dollars?|dollars?)\b", "usd"),
    (r"\b(?:at least|a minimum of|minimum(?: of)?|no less than)\b", "atleast"),
    (r"\b(?:up to|at most|a maximum of|maximum(?: of)?|no more than)\b", "upto"),
    (r"\b(?:more than|greater than|in excess of|over|exceeds?)\b(?=\s+\d)", "above"),
    (r"\b(?:no later than|not later than)\b", "within"),
    (r"\b(?:every other week|fortnightly)\b", "every 2 week"),
    (r"\b(?:per annum|annually|yearly|each year)\b", "per year"),
    (r"\b(?:monthly|each month)\b", "per month"),
    (r"\b(?:weekly|each week)\b", "per week"),
    (r"\b(?:one-off|one-time)\b", "one time"),
    (r"\b(?:mfa|multi[- ]factor authentication)\b", "multi factor authentication"),
    (r"\b(?:vp|v\.p\.)\b", "vice president"),
    (r"\b(?:mon|tue|wed|thu|fri|sat|sun)\b", lambda m: {
        "mon": "monday", "tue": "tuesday", "wed": "wednesday", "thu": "thursday",
        "fri": "friday", "sat": "saturday", "sun": "sunday",
    }[m[0]]),
    (r"\b(\d+(?::\d+)?)\s*(?:-|through|until)\s*(\d+(?::\d+)?)\b", r"\1 to \2"),
    (r"\b(?:between|from)\s+(\d+(?:\.\d+)?)\s+(?:and|to)\s+(\d+(?:\.\d+)?)\b", r"\1 to \2"),
    (r"\b(\d+(?:\.\d+)?)\s*(?:hrs?|h)\b", r"\1 hours"),
    (r"\b(\d+(?:\.\d+)?)\s*(?:mins?|m)\b", r"\1 minutes"),
    (r"\b(\d+(?:\.\d+)?)\s*(?:per\s*cent\b|%)", r"\1%"),
)


def _spoken_number(match: re.Match[str]) -> str:
    words = match[0].replace("-", " ").split()
    if len(words) == 1 and words[0] in {"hundred", "thousand", "million"}:
        return match[0]
    for previous, word in zip(words, words[1:]):
        if previous in _SMALL and (word in _SMALL or word in _TENS):
            return match[0]
        if previous in _TENS and (word in _TENS or _SMALL.get(word, 0) >= 10):
            return match[0]
    total = group = 0
    for word in words:
        if word in _SMALL:
            group += _SMALL[word]
        elif word in _TENS:
            group += _TENS[word]
        elif word == "hundred":
            group = (group or 1) * 100
        else:
            total += (group or 1) * (1000 if word == "thousand" else 1_000_000)
            group = 0
    return str(total + group)


def _clock(match: re.Match[str]) -> str:
    hour = int(match[1])
    if not 1 <= hour <= 12:
        return match[0]
    return f"{hour % 12 + (12 if match[3] == 'p' else 0):02d}:{int(match[2] or 0):02d}"


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans({"’": "'", "–": "-", "—": "-", "−": "-", "\xa0": " "}))
    text = re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", text)
    text = re.sub(r"(?<=\d)[, ](?=\d{3}(?:\D|$))", "", text)
    text = _NUMBER_WORDS.sub(_spoken_number, text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)k\b", lambda m: str(int(Decimal(m[1]) * 1000)), text)
    text = _TIME.sub(_clock, text)
    text = re.sub(r"(?<!\d)(\d):([0-5]\d)\b", r"0\1:\2", text)
    text = re.sub(rf"\b({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", r"\2 \1", text)
    text = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)\s+({_MONTH})\b", r"\1 \2", text)
    text = re.sub(r"(?<![\w$])\$\s*(\d+(?:\.\d+)?)", r"\1 usd", text)
    text = re.sub(r"\busd\s+(\d+(?:\.\d+)?)\b", r"\1 usd", text)
    for pattern, substitute in _REWRITES:
        text = re.sub(pattern, substitute, text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(working|business)[ -]+days?\b", r"\1 workday", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(calendar)[ -]+days?\b", r"\1 calendarday", text)
    text = re.sub(
        r"\b(?:a|an)\s+(day|week|month|year|hour|minute|second)\b", r"1 \1", text
    )
    text = re.sub(
        r"\b(\d+(?:\.\d+)?%?(?: (?:day|workday|calendarday|week|month|year|hour|minute|"
        r"second|character|digit|usd)s?)?) or (more|longer|greater|less|fewer|shorter)\b",
        lambda match: ("atleast" if match[2] in {"more", "longer", "greater"} else "upto")
        + " " + match[1],
        text,
    )
    return text


def _stem(token: str) -> str:
    if token in {"classified", "classification", "classifications", "classify"}:
        return "classify"
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
        return token[:-1]
    return token


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_stem(token) for token in _ATOM.findall(text) if token not in _STOP)


def _numeric(token: str) -> bool:
    return bool(_QUANTITY.match(token))


def _units(tokens: tuple[str, ...], position: int) -> str | None:
    units = _UNITS | {"workday", "calendarday"}
    if position + 1 < len(tokens) and tokens[position + 1] in units:
        return tokens[position + 1]
    return None


def _scoped_clause(fact: tuple[str, ...], candidate: tuple[str, ...]) -> bool:
    """Match ordered evidence inside one clause without jumping over other quantities."""
    for index, token in enumerate(candidate):
        if token != fact[0]:
            continue
        if _numeric(token) and index and candidate[index - 1] in _BOUNDS:
            # An unqualified value is not proof of a minimum, maximum or different timing.
            continue
        position = index
        for expected in fact[1:]:
            for next_position in range(position + 1, min(position + 4, len(candidate))):
                found = candidate[next_position]
                if found == expected:
                    position = next_position
                    break
                if _numeric(found) or found in _BOUNDS or found == "or":
                    break
            else:
                # The range ended without advancing; try a different start.
                break
            if position != next_position:
                break
        else:
            return True
    return False


def grade_answer(expected: str, actual: str, question: str, abstention: str) -> Grade:
    """Only explicit evidence passes automatically; uncertain semantics require local review."""
    if not actual.strip() or actual.strip().casefold() == abstention.casefold():
        return Grade("fail", "no_answer")
    raw_expected, candidate = _normalize(expected), _normalize(actual)
    if _ATOM.findall(raw_expected) == _ATOM.findall(candidate):
        return Grade("pass", "normalized_key_match")
    # Historical/counterexample asides in the reference are not required facts.
    positive = re.sub(r"\([^()]*\bnot\b[^()]*\)", "", raw_expected)
    facts = tuple(fact for clause in _CLAUSE_BOUNDARY.split(positive) if (fact := _tokens(clause)))
    candidate_clauses = tuple(
        tokens for clause in _CLAUSE_BOUNDARY.split(candidate) if (tokens := _tokens(clause))
    )
    expected_numbers = Counter(token for fact in facts for token in fact if _numeric(token))
    candidate_numbers = Counter(
        token for clause in candidate_clauses for token in clause if _numeric(token)
    )
    if _NEGATION.search(candidate) or _HEDGE.search(candidate) or _CONTRAST.search(candidate):
        return Grade("review", "qualifier_or_polarity_needs_review")
    if set(_CONDITION.findall(candidate)) - set(_CONDITION.findall(positive)):
        return Grade("review", "additional_condition_needs_review")
    if expected_numbers - candidate_numbers:
        if candidate_numbers:
            return Grade("fail", "required_quantity_missing")
        return Grade("review", "quantity_not_parsed")
    question_tokens = _tokens(_normalize(question))
    allowed_context = Counter(token for token in question_tokens if _numeric(token))
    if candidate_numbers - expected_numbers - allowed_context:
        return Grade("review", "additional_quantity_needs_review")
    if not facts:
        return Grade("review", "empty_derived_rubric")
    for fact in facts:
        candidates = [clause for clause in candidate_clauses if _scoped_clause(fact, clause)]
        if not candidates:
            return Grade("review", "required_fact_not_confirmed")
        if len(fact) == 1 and _numeric(fact[0]):
            allowed_units = set(question_tokens) & _UNITS
            if not any(
                (_units(clause, idx) is None or _units(clause, idx) in allowed_units)
                and "or" not in clause
                for clause in candidates for idx, token in enumerate(clause) if token == fact[0]
            ):
                return Grade("review", "quantity_unit_or_alternative_needs_review")
        elif len(fact) == 1:
            label_context = set(question_tokens) | set(fact) | {"classify", "category", "label"}
            if not any(set(clause) <= label_context for clause in candidates):
                return Grade("review", "label_context_needs_review")
    # Extra clauses that contain no reference facts can make the answer wrong even
    # when all required clauses appear verbatim. Question-only restatements are OK.
    reference_terms = set(question_tokens).union(*map(set, facts))
    if any(not (set(clause) & reference_terms) for clause in candidate_clauses):
        return Grade("review", "additional_statement_needs_review")
    return Grade("pass", "all_required_facts_matched")
