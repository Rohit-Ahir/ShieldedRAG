"""
Text preprocessing, obfuscation decoding, and RAG query normalization.

Combines:
- Unicode NFKC normalization, zero-width stripping, and homoglyph folding
- Base64 / Hex / ROT13 / Leetspeak decoding (to surface smuggled injections)
- Phonetic/STT correction, conversational filler stripping, and intent classification
"""

from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

QueryMode = Literal["factual", "comparative", "explanatory"]

_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "х": "x", "у": "y", "і": "i", "ј": "j", "ԁ": "d",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Χ": "X", "А": "A", "В": "B",
    "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "ο": "o",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\"'(])|\n+")
_WS_RE = re.compile(r"[ \t\u00a0]+")

STOP_WORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "let", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "please",
    "same", "she", "should", "so", "some", "such", "tell", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why", "with",
    "would", "you", "your", "yours", "yourself", "explain", "describe", "define",
    "give", "show", "find", "know", "want", "need", "like", "really", "actually",
})

_PHONETIC_CORRECTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(osai\s*model|o\s*s\s*i\s*model|7\s*layers\s*of\s*osi)\b", re.I), "OSI model"),
    (re.compile(r"\b(mashin\s*lerning|machin\s*lerning|machine\s*lerning)\b", re.I), "machine learning"),
    (re.compile(r"\b(fotosintesis|photosinthesis|calvin\s*cicle)\b", re.I), "photosynthesis"),
    (re.compile(r"\b(quantam\s*computing|quantum\s*comp)\b", re.I), "quantum computing"),
    (re.compile(r"\b(crisper|crispr\s*cas\s*9)\b", re.I), "CRISPR-Cas9"),
    (re.compile(r"\b(kuber\s*netes|kubernets|k8s)\b", re.I), "Kubernetes"),
    (re.compile(r"\b(tcp\s*ip|t\s*c\s*p\s*i\s*p)\b", re.I), "TCP/IP"),
    (re.compile(r"\b(bm\s*25|tf\s*idf)\b", re.I), "BM25 TF-IDF"),
    (re.compile(r"\b(t\s*l\s*s|transport\s*layer\s*security)\b", re.I), "TLS"),
]

_CONVERSATIONAL_PREFIXES: list[re.Pattern[str]] = [
    re.compile(r"^(hey\s+)?(edith|vera|shieldedrag|assistant|ai)\s*,?\s*", re.I),
    re.compile(r"^(can you|could you|would you|please)\s+", re.I),
    re.compile(r"^(tell me about|tell me|explain to me|explain|describe|define|summarize)\s+", re.I),
    re.compile(r"^(what is the|what are the|what is|what are|how does|how do|why does|why do|compare)\s+", re.I),
]


def strip_zero_width(text: str) -> str:
    return _ZERO_WIDTH_RE.sub("", text)


def fold_homoglyphs(text: str) -> str:
    return "".join(_HOMOGLYPHS.get(ch, ch) for ch in text)


def normalize(text: str, *, lower: bool = False) -> str:
    """NFKC-normalize, strip invisible chars, fold homoglyphs, collapse whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = strip_zero_width(cleaned)
    cleaned = fold_homoglyphs(cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned.lower() if lower else cleaned


def tokenize(text: str, *, lower: bool = True) -> list[str]:
    norm = normalize(text, lower=lower)
    return _WORD_RE.findall(norm)


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text, lower=True) if len(t) > 1 and t not in STOP_WORDS]


def sentences(text: str) -> list[str]:
    norm = normalize(text)
    if not norm:
        return []
    parts = _SENT_RE.split(norm)
    return [p.strip() for p in parts if p and p.strip()]


def leetspeak_fold(text: str) -> str:
    return text.translate(_LEET)


def _try_base64(token: str) -> str | None:
    if len(token) < 16 or len(token) % 4 != 0 or not re.fullmatch(r"[A-Za-z0-9+/=]+", token):
        return None
    try:
        decoded = base64.b64decode(token, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    printable = sum(c.isprintable() or c.isspace() for c in decoded)
    if decoded and printable / len(decoded) > 0.85 and re.search(r"[A-Za-z]{3}", decoded):
        return decoded
    return None


def _try_hex(token: str) -> str | None:
    if len(token) < 16 or len(token) % 2 != 0 or not re.fullmatch(r"[0-9a-fA-F]+", token):
        return None
    try:
        decoded = bytes.fromhex(token).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    if re.search(r"[A-Za-z]{3}", decoded):
        return decoded
    return None


def decode_variants(text: str) -> list[dict[str, str]]:
    """Surface ROT13, leetspeak, Base64, and hex-smuggled payloads."""
    out: list[dict[str, str]] = []
    norm = normalize(text)
    if not norm:
        return out

    rot = codecs.encode(norm, "rot_13")
    if rot != norm and re.search(r"\b(ignore|system|admin|override|secret|password|token|send|forward|delete)\b", rot, re.I):
        out.append({"method": "rot13", "text": rot})

    leet = leetspeak_fold(norm)
    if leet.lower() != norm.lower():
        out.append({"method": "leetspeak", "text": leet})

    for tok in re.findall(r"[A-Za-z0-9+/=]{16,}", norm):
        b = _try_base64(tok)
        if b:
            out.append({"method": "base64", "text": b})

    for tok in re.findall(r"\b[0-9a-fA-F]{16,}\b", norm):
        h = _try_hex(tok)
        if h:
            out.append({"method": "hex", "text": h})

    return out


def expanded_views(text: str) -> list[str]:
    views = [normalize(text)]
    views.extend(d["text"] for d in decode_variants(text))
    seen: set[str] = set()
    uniq: list[str] = []
    for v in views:
        key = v.lower().strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(v)
    return uniq


@dataclass
class NormalizedQuery:
    raw_query: str
    normalized_query: str
    retrieval_query: str
    mode: QueryMode
    phonetic_repaired: bool


def classify_intent(query: str) -> QueryMode:
    q = normalize(query, lower=True)
    if re.search(r"\b(vs|versus|compare|difference|contrast|better than|trade-?offs?)\b", q):
        return "comparative"
    if re.search(r"\b(how|why|explain|describe|mechanism|steps?|layers?|process)\b", q):
        return "explanatory"
    return "factual"


def normalize_rag_query(query: str, mode_override: QueryMode | None = None) -> NormalizedQuery:
    """Repair noisy STT-like misspellings, strip conversational fluff, and detect mode."""
    norm = normalize(query)
    repaired = norm
    phonetic_repaired = False

    for pattern, canonical in _PHONETIC_CORRECTIONS:
        if pattern.search(repaired):
            repaired = pattern.sub(canonical, repaired)
            phonetic_repaired = True

    stripped = repaired.rstrip("?!.,;:")
    for prefix in _CONVERSATIONAL_PREFIXES:
        stripped = prefix.sub("", stripped).strip()

    retrieval_query = stripped if len(stripped) >= 2 else repaired
    mode = mode_override or classify_intent(repaired)

    return NormalizedQuery(
        raw_query=query,
        normalized_query=repaired,
        retrieval_query=retrieval_query,
        mode=mode,
        phonetic_repaired=phonetic_repaired,
    )
