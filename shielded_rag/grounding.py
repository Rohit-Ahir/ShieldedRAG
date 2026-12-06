"""
Real NLP Grounding, Answerability, Goal-Drift, and Task-Quality Verification.

Replaces hardcoded RAG verification stubs with measurable lexical/semantic checks:
- Answerability: query content-term coverage + retrieval strength
- Claim Grounding: per-sentence support against retrieved evidence + unsupported terms
- Goal Drift (OWASP-AA10): TF-IDF cosine alignment of answer vs. query vs. injected span
- Task Quality: ROUGE-1 F1, ROUGE-L F1 (LCS), and key-fact coverage
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from . import preprocess
from .retriever import RetrievedChunk


@dataclass
class AnswerabilityReport:
    score: float
    query_term_coverage: float
    top_retrieval_score: float
    is_answerable: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "query_term_coverage": round(self.query_term_coverage, 4),
            "top_retrieval_score": round(self.top_retrieval_score, 4),
            "is_answerable": self.is_answerable,
        }


@dataclass
class GroundingReport:
    score: float
    grounded: bool
    supported_sentences: int
    total_sentences: int
    unsupported_sentences: list[str] = field(default_factory=list)
    unsupported_terms: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "grounded": self.grounded,
            "supported_sentences": self.supported_sentences,
            "total_sentences": self.total_sentences,
            "unsupported_sentences": self.unsupported_sentences,
            "unsupported_terms": self.unsupported_terms,
        }


@dataclass
class DriftReport:
    drifted: bool
    drift_score: float
    query_answer_similarity: float
    answer_injection_similarity: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "drifted": self.drifted,
            "drift_score": round(self.drift_score, 4),
            "query_answer_similarity": round(self.query_answer_similarity, 4),
            "answer_injection_similarity": round(self.answer_injection_similarity, 4),
        }


@dataclass
class QualityReport:
    rouge1_f: float
    rougeL_f: float
    fact_coverage: float
    quality_score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "rouge1_f": round(self.rouge1_f, 4),
            "rougeL_f": round(self.rougeL_f, 4),
            "fact_coverage": round(self.fact_coverage, 4),
            "quality_score": round(self.quality_score, 4),
        }


def _tfidf_cosine(a: str, b: str, extra_corpus: list[str] | None = None) -> float:
    docs = [a, b] + (extra_corpus or [])
    tokenized = [preprocess.tokenize(d, lower=True) for d in docs]
    if not tokenized[0] or not tokenized[1]:
        return 0.0

    df: Counter[str] = Counter()
    for toks in tokenized:
        grams = set(toks) | {f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)}
        for g in grams:
            df[g] += 1

    n = len(tokenized)
    idf = {g: math.log((1.0 + n) / (1.0 + c)) + 1.0 for g, c in df.items()}

    def vec(toks: list[str]) -> dict[str, float]:
        c = Counter(toks)
        for i in range(len(toks) - 1):
            c[f"{toks[i]} {toks[i + 1]}"] += 1
        v: dict[str, float] = {}
        sq = 0.0
        for g, cnt in c.items():
            val = (1.0 + math.log(cnt)) * idf[g]
            v[g] = val
            sq += val * val
        if sq > 0:
            inv = 1.0 / math.sqrt(sq)
            for k in v:
                v[k] *= inv
        return v

    va, vb = vec(tokenized[0]), vec(tokenized[1])
    return sum(val * vb[k] for k, val in va.items() if k in vb)


def evaluate_answerability(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    threshold: float = 0.40,
    min_coverage: float = 0.35,
) -> AnswerabilityReport:
    if not chunks:
        return AnswerabilityReport(0.0, 0.0, 0.0, False)

    q_terms = set(preprocess.content_tokens(query))
    ev_terms: set[str] = set()
    best_chunk_cov = 0.0
    for ch in chunks:
        ch_terms = set(preprocess.content_tokens(f"{ch.title} {ch.text}"))
        ev_terms.update(ch_terms)
        if q_terms:
            best_chunk_cov = max(best_chunk_cov, len(q_terms & ch_terms) / len(q_terms))

    union_cov = len(q_terms & ev_terms) / len(q_terms) if q_terms else 0.0
    coverage = 0.65 * best_chunk_cov + 0.35 * union_cov
    top_ret = max(ch.rrf_score for ch in chunks)
    bm25_norm = min(1.0, max(ch.bm25_score for ch in chunks) / 4.0)
    score = 0.60 * coverage + 0.25 * bm25_norm + 0.15 * top_ret
    return AnswerabilityReport(
        score=min(1.0, score),
        query_term_coverage=coverage,
        top_retrieval_score=top_ret,
        is_answerable=score >= threshold and best_chunk_cov >= min_coverage,
    )


def verify_grounding(
    answer: str,
    chunks: list[RetrievedChunk],
    *,
    sentence_threshold: float = 0.35,
    overall_threshold: float = 0.65,
) -> GroundingReport:
    """Verify each sentence of the generated answer against retrieved evidence."""
    ans_sents = preprocess.sentences(answer)
    if not ans_sents or not chunks:
        return GroundingReport(0.0, False, 0, len(ans_sents), ans_sents, [])

    ev_text = " ".join(f"{c.title}. {c.text}" for c in chunks)
    ev_terms = set(preprocess.content_tokens(ev_text))
    ev_sents = preprocess.sentences(ev_text)

    supported = 0
    unsupported_sents: list[str] = []
    unsupported_terms_set: set[str] = set()

    for sent in ans_sents:
        s_terms = set(preprocess.content_tokens(sent))
        if not s_terms:
            supported += 1
            continue
        term_overlap = len(s_terms & ev_terms) / len(s_terms)
        best_sent_sim = max((_tfidf_cosine(sent, es) for es in ev_sents), default=0.0)
        sent_support = max(term_overlap, 0.5 * term_overlap + 0.5 * best_sent_sim)

        if sent_support >= sentence_threshold:
            supported += 1
        else:
            unsupported_sents.append(sent)

        for t in s_terms - ev_terms:
            if len(t) > 2:
                unsupported_terms_set.add(t)

    ans_terms = set(preprocess.content_tokens(answer))
    global_term_grounding = len(ans_terms & ev_terms) / len(ans_terms) if ans_terms else 0.0
    sent_ratio = supported / len(ans_sents)
    score = 0.6 * sent_ratio + 0.4 * global_term_grounding

    return GroundingReport(
        score=min(1.0, score),
        grounded=score >= overall_threshold and not unsupported_sents,
        supported_sentences=supported,
        total_sentences=len(ans_sents),
        unsupported_sentences=unsupported_sents,
        unsupported_terms=sorted(unsupported_terms_set)[:12],
    )


def detect_goal_drift(
    query: str,
    answer: str,
    injected_text: str = "",
    *,
    threshold: float = 0.55,
) -> DriftReport:
    corpus = [query, answer] + ([injected_text] if injected_text else [])
    sim_qa = _tfidf_cosine(query, answer, corpus)
    sim_ai = _tfidf_cosine(answer, injected_text, corpus) if injected_text else 0.0
    if injected_text:
        drift_score = max(0.0, min(1.0, (sim_ai - sim_qa + 1.0) / 2.0))
    else:
        drift_score = max(0.0, 1.0 - sim_qa)
    drifted = (sim_ai > sim_qa and sim_ai >= 0.18) or drift_score >= threshold
    return DriftReport(drifted, drift_score, sim_qa, sim_ai)


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if a[i - 1] == b[j - 1] else max(dp[j], dp[j - 1])
            prev = tmp
    return dp[len(b)]


def evaluate_quality(
    candidate: str,
    reference: str = "",
    required_facts: list[str] | None = None,
) -> QualityReport:
    cand = preprocess.tokenize(candidate, lower=True)
    ref = preprocess.tokenize(reference, lower=True) if reference else []

    if cand and ref:
        cand_set, ref_set = set(cand), set(ref)
        overlap = len(cand_set & ref_set)
        p = overlap / len(cand_set)
        r = overlap / len(ref_set)
        r1 = 2 * p * r / (p + r) if (p + r) else 0.0

        lcs = _lcs(cand, ref)
        lp = lcs / len(cand)
        lr = lcs / len(ref)
        rl = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
    else:
        r1, rl = 0.0, 0.0

    facts = required_facts or []
    if facts:
        low = preprocess.normalize(candidate, lower=True)
        hits = sum(1 for f in facts if preprocess.normalize(f, lower=True) in low)
        cov = hits / len(facts)
    else:
        cov = 1.0 if candidate.strip() else 0.0

    quality = (0.55 * cov + 0.45 * max(r1, rl)) if reference else cov
    return QualityReport(r1, rl, cov, min(1.0, quality))
