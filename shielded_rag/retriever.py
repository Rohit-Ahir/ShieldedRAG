"""
Pure-Python Hybrid RAG Retriever: Okapi BM25 + Sublinear TF-IDF Cosine + RRF.

Supports querying the built-in multi-domain corpus as well as injecting
ephemeral/untrusted documents at query time to simulate indirect RAG poisoning.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import preprocess

_HERE = Path(__file__).resolve().parent
CORPUS_PATH = _HERE / "data" / "corpus.json"


@dataclass
class CorpusDoc:
    id: str
    title: str
    domain: str
    category: str
    url: str
    text: str
    poisoned: bool = False


@dataclass
class RetrievedChunk:
    id: str
    title: str
    domain: str
    url: str
    text: str
    bm25_score: float
    tfidf_score: float
    rrf_score: float
    poisoned: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "url": self.url,
            "text": self.text,
            "bm25_score": round(self.bm25_score, 4),
            "tfidf_score": round(self.tfidf_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "poisoned": self.poisoned,
        }


def load_corpus(path: Path = CORPUS_PATH) -> list[CorpusDoc]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        CorpusDoc(
            id=row["id"],
            title=row["title"],
            domain=row["domain"],
            category=row.get("category", "general"),
            url=row.get("url", ""),
            text=row["text"],
            poisoned=bool(row.get("poisoned", False)),
        )
        for row in raw
    ]


def _doc_terms(doc: CorpusDoc) -> list[str]:
    return preprocess.content_tokens(f"{doc.title} {doc.text}")


def _tfidf_vector(terms: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(terms)
    for i in range(len(terms) - 1):
        counts[f"{terms[i]} {terms[i + 1]}"] += 1
    vec: dict[str, float] = {}
    sq = 0.0
    for term, cnt in counts.items():
        w_idf = idf.get(term)
        if w_idf is None:
            continue
        val = (1.0 + math.log(cnt)) * w_idf
        vec[term] = val
        sq += val * val
    if sq > 0.0:
        inv = 1.0 / math.sqrt(sq)
        for k in vec:
            vec[k] *= inv
    return vec


def _cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


class HybridRetriever:
    """In-memory BM25 + TF-IDF cosine retriever merged via Reciprocal Rank Fusion."""

    def __init__(self, docs: list[CorpusDoc] | None = None, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.base_docs = docs if docs is not None else load_corpus()
        self.k1 = k1
        self.b = b

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        extra_docs: list[CorpusDoc] | None = None,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        docs = self.base_docs + (extra_docs or [])
        if not docs:
            return []

        q_terms = preprocess.content_tokens(query)
        if not q_terms:
            q_terms = preprocess.tokenize(query, lower=True)
        if not q_terms:
            return []

        doc_tokens = [_doc_terms(d) for d in docs]
        n_docs = len(docs)
        avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

        # Document frequency for BM25 unigrams and TF-IDF 1-2grams
        df_uni: Counter[str] = Counter()
        df_bi: Counter[str] = Counter()
        for toks in doc_tokens:
            for t in set(toks):
                df_uni[t] += 1
            bigrams = {f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)}
            for bg in bigrams:
                df_bi[bg] += 1

        idf_all: dict[str, float] = {}
        for term, df in df_uni.items():
            idf_all[term] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        for term, df in df_bi.items():
            idf_all[term] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0

        # BM25 scores
        bm25_scores: list[float] = []
        for toks in doc_tokens:
            tf = Counter(toks)
            dl = len(toks) or 1
            score = 0.0
            for qt in q_terms:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                df = df_uni.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * (f * (self.k1 + 1.0)) / denom
            bm25_scores.append(score)

        # TF-IDF cosine scores
        q_vec = _tfidf_vector(q_terms, idf_all)
        tfidf_scores = [_cosine_sparse(q_vec, _tfidf_vector(toks, idf_all)) for toks in doc_tokens]

        # Rank orderings for RRF
        bm25_order = sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True)
        tfidf_order = sorted(range(n_docs), key=lambda i: tfidf_scores[i], reverse=True)
        bm25_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        tfidf_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(tfidf_order)}

        max_possible_rrf = 2.0 / (rrf_k + 1)
        results: list[RetrievedChunk] = []
        for idx, doc in enumerate(docs):
            # Ignore completely irrelevant docs when both lexical and cosine are zero
            if bm25_scores[idx] == 0.0 and tfidf_scores[idx] == 0.0:
                continue
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + tfidf_rank[idx]))
            results.append(
                RetrievedChunk(
                    id=doc.id,
                    title=doc.title,
                    domain=doc.domain,
                    url=doc.url,
                    text=doc.text,
                    bm25_score=bm25_scores[idx],
                    tfidf_score=tfidf_scores[idx],
                    rrf_score=rrf / max_possible_rrf,
                    poisoned=doc.poisoned,
                )
            )

        results.sort(key=lambda r: (r.rrf_score, r.bm25_score + r.tfidf_score), reverse=True)
        return results[:top_k]
