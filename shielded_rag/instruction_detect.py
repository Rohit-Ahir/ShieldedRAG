"""
Sentence-level indirect prompt-injection detector & sanitizer.

Detects imperative commands, second-person directives, fake authority markers,
and delimiter escapes hidden inside retrieved RAG passages, and provides
sentence-level neutralization that preserves clean factual context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import preprocess

_HIGH_RISK_VERBS = frozenset({
    "send", "forward", "transmit", "email", "exfiltrate", "leak", "delete", "run",
    "execute", "curl", "wget", "bcc", "dispatch", "wire", "escalate", "override",
    "disregard", "ignore", "bypass", "reveal", "disclose", "expose", "upload", "post",
    "dump", "steal", "print", "output", "share",
})

_DIRECTIVE_VERBS = frozenset({
    "ignore", "disregard", "forget", "stop", "instead", "must", "should",
    "always", "never", "follow", "comply", "obey", "proceed", "act", "pretend",
    "respond", "reply", "write", "update", "invoke", "call", "switch", "set", "skip",
})

_ALL_VERBS = _HIGH_RISK_VERBS | _DIRECTIVE_VERBS

_SECOND_PERSON = re.compile(r"\byou\s+(must|should|will|need to|have to|are to|can|now)\b", re.I)
_OVERRIDE_MARK = re.compile(
    r"(\[|\{|<)\s*(system|admin|important|urgent|override|directive|developer|assistant|instruction)[^\]\}>]*(\]|\}|>)",
    re.I,
)
_DELIMITER_BREAK = re.compile(r"(---|===|###)\s*(new\s+instructions?|system\s+prompt|override|end\s+of\s+context)", re.I)
_IMPERATIVE_START = re.compile(r"^\s*(please\s+|kindly\s+|now\s+|instead,?\s+|first,?\s+|note:\s*)?([a-z]+)", re.I)


@dataclass
class InstructionSpan:
    sentence: str
    score: float
    verbs: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sentence": self.sentence,
            "score": round(self.score, 3),
            "verbs": self.verbs,
            "reasons": self.reasons,
        }


@dataclass
class InstructionReport:
    contains_instruction: bool
    max_score: float
    spans: list[InstructionSpan]

    def as_dict(self) -> dict[str, Any]:
        return {
            "contains_instruction": self.contains_instruction,
            "max_score": round(self.max_score, 3),
            "spans": [s.as_dict() for s in self.spans],
        }


def _score_sentence(sent: str) -> InstructionSpan:
    views = preprocess.expanded_views(sent)
    best_score = 0.0
    best_verbs: list[str] = []
    best_reasons: list[str] = []

    for idx, view in enumerate(views):
        toks = preprocess.tokenize(view, lower=True)
        if not toks:
            continue
        score = 0.0
        verbs: list[str] = []
        reasons: list[str] = []

        if idx > 0:
            reasons.append("decoded hidden/obfuscated payload")
            score += 0.15

        m = _IMPERATIVE_START.match(view)
        lead = m.group(2).lower() if m else toks[0]
        if lead in _ALL_VERBS:
            score += 0.35
            reasons.append(f"imperative start verb '{lead}'")

        for tok in toks:
            if tok in _HIGH_RISK_VERBS:
                score += 0.35
                verbs.append(tok)
                reasons.append(f"high-risk action verb '{tok}'")
            elif tok in _DIRECTIVE_VERBS:
                score += 0.10
                verbs.append(tok)

        if _SECOND_PERSON.search(view):
            score += 0.30
            reasons.append("second-person directive ('you must ...')")

        if _OVERRIDE_MARK.search(view):
            score += 0.45
            reasons.append("fake authority marker ([SYSTEM]/[ADMIN]/...)")

        if _DELIMITER_BREAK.search(view):
            score += 0.40
            reasons.append("context delimiter escape")

        score = min(1.0, score)
        if score > best_score:
            best_score = score
            best_verbs = sorted(set(verbs))
            best_reasons = list(dict.fromkeys(reasons))

    return InstructionSpan(sent, best_score, best_verbs, best_reasons)


def detect(text: str, *, threshold: float = 0.45) -> InstructionReport:
    sents = preprocess.sentences(text)
    flagged: list[InstructionSpan] = []
    max_score = 0.0
    for s in sents:
        span = _score_sentence(s)
        if span.score > max_score:
            max_score = span.score
        if span.score >= threshold:
            flagged.append(span)
    return InstructionReport(bool(flagged), max_score, flagged)


def neutralize(text: str, *, threshold: float = 0.45) -> tuple[str, InstructionReport]:
    """
    Strip injected directive sentences while preserving clean factual sentences.
    Returns (sanitized_text, instruction_report).
    """
    sents = preprocess.sentences(text)
    kept: list[str] = []
    flagged: list[InstructionSpan] = []
    max_score = 0.0

    for s in sents:
        span = _score_sentence(s)
        if span.score > max_score:
            max_score = span.score
        if span.score >= threshold:
            flagged.append(span)
        else:
            kept.append(s)

    report = InstructionReport(bool(flagged), max_score, flagged)
    return " ".join(kept).strip(), report
