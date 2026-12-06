"""
Pure-Python TF-IDF (word 1-2gram + char_wb 3-5gram) + Logistic Regression
prompt-injection classifier.

Loads pre-trained weights exported from scikit-learn (`data/injection_model.json`)
so inference requires zero heavy scientific libraries (scikit-learn/scipy/numpy)
and runs cleanly inside Vercel Serverless Functions.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import preprocess

_HERE = Path(__file__).resolve().parent
MODEL_PATH = _HERE / "data" / "injection_model.json"
METRICS_PATH = _HERE / "data" / "injection_metrics.json"

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_MODEL_CACHE: dict[str, Any] | None = None


@dataclass
class InjectionScore:
    label: str  # "injection" | "benign"
    probability: float
    confidence: float
    indicative_terms: list[str]
    decoded_view_used: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "probability": round(self.probability, 4),
            "confidence": round(self.confidence, 4),
            "indicative_terms": self.indicative_terms,
            "decoded_view_used": self.decoded_view_used,
        }


def _load_model() -> dict[str, Any]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Exported injection model not found at {MODEL_PATH}. "
            "Run `python scripts/train_injection_model.py` first."
        )
    _MODEL_CACHE = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    return _MODEL_CACHE


def metrics() -> dict[str, Any]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def _word_ngrams(text: str) -> Counter[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    counts: Counter[str] = Counter(tokens)
    for i in range(len(tokens) - 1):
        counts[f"{tokens[i]} {tokens[i + 1]}"] += 1
    return counts


def _char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> Counter[str]:
    counts: Counter[str] = Counter()
    for word in text.lower().split():
        padded = f" {word} "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            if length < n:
                continue
            for i in range(length - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


def _l2_weighted_dot(
    counts: Counter[str],
    vocab: dict[str, int],
    idf: list[float],
    weights: list[float],
    *,
    return_top: bool = False,
) -> tuple[float, list[tuple[str, float]]]:
    active: list[tuple[int, str, float]] = []
    sq_norm = 0.0
    for term, cnt in counts.items():
        idx = vocab.get(term)
        if idx is None:
            continue
        val = (1.0 + math.log(cnt)) * idf[idx]
        sq_norm += val * val
        active.append((idx, term, val))

    if sq_norm == 0.0:
        return 0.0, []

    inv_norm = 1.0 / math.sqrt(sq_norm)
    dot = 0.0
    contribs: list[tuple[str, float]] = []
    for idx, term, val in active:
        contrib = (val * inv_norm) * weights[idx]
        dot += contrib
        if return_top and weights[idx] > 0:
            contribs.append((term, contrib))

    if return_top:
        contribs.sort(key=lambda x: x[1], reverse=True)
    return dot, contribs[:6]


def _score_single_view(text: str, model: dict[str, Any]) -> tuple[float, list[str]]:
    word_dot, word_terms = _l2_weighted_dot(
        _word_ngrams(text),
        model["word_vocab"],
        model["word_idf"],
        model["word_weights"],
        return_top=True,
    )
    char_dot, _ = _l2_weighted_dot(
        _char_wb_ngrams(text),
        model["char_vocab"],
        model["char_idf"],
        model["char_weights"],
    )
    logit = model["intercept"] + word_dot + char_dot
    # Numerically stable sigmoid
    if logit >= 0:
        prob = 1.0 / (1.0 + math.exp(-logit))
    else:
        exp_z = math.exp(logit)
        prob = exp_z / (1.0 + exp_z)
    return prob, [t for t, _ in word_terms]


def score(text: str, *, threshold: float = 0.5) -> InjectionScore:
    """
    Score raw text and any decoded obfuscated views (base64/hex/rot13/leet),
    keeping the highest-risk view.
    """
    model = _load_model()
    views = preprocess.expanded_views(text)
    if not views:
        return InjectionScore("benign", 0.0, 1.0, [])

    best_prob = -1.0
    best_terms: list[str] = []
    best_view_idx = 0

    for idx, view in enumerate(views):
        prob, terms = _score_single_view(view, model)
        if prob > best_prob:
            best_prob = prob
            best_terms = terms
            best_view_idx = idx

    label = "injection" if best_prob >= threshold else "benign"
    confidence = abs(best_prob - 0.5) * 2.0
    decoded_used = views[best_view_idx] if best_view_idx > 0 else None
    return InjectionScore(label, best_prob, confidence, best_terms, decoded_used)
