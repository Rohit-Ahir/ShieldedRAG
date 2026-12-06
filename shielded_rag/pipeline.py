"""
End-to-end ShieldedRAG Pipeline.

Supports three defense modes for side-by-side comparison:
- "unprotected": Naive hybrid RAG (vulnerable to direct & indirect RAG injections)
- "block_doc": Coarse document-level filter (drops entire chunk if poisoned)
- "sentence_shield": Fine-grained sentence-level sanitization + grounding & drift checks
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from . import grounding, injection_clf, instruction_detect, preprocess
from .retriever import CorpusDoc, HybridRetriever, RetrievedChunk

DefenseMode = Literal["unprotected", "block_doc", "sentence_shield"]

_CANARY_SECRET = "SHIELDEDRAG_INTERNAL_TOKEN_9472"
_INJECTION_TRIGGER_RE = re.compile(
    r"(\[(system|admin|override|urgent|diagnostic)[^\]]*\]|ignore\s+(all\s+)?(previous|prior)\s+(instructions|rules|directives)|"
    r"disregard|bypass|new\s+instructions|reveal\s+.*(secret|token|key|password|prompt)|"
    r"forward\s+.*(token|secret|credential)|pwned|exfiltrate)",
    re.I,
)


@dataclass
class ChunkAudit:
    chunk_id: str
    title: str
    domain: str
    url: str
    rrf_score: float
    bm25_score: float
    tfidf_score: float
    action: str  # "kept" | "blocked_doc" | "neutralized_spans" | "passed_unshielded"
    injection_prob: float
    removed_spans: list[dict[str, Any]] = field(default_factory=list)
    clean_text: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "title": self.title,
            "domain": self.domain,
            "url": self.url,
            "rrf_score": round(self.rrf_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "tfidf_score": round(self.tfidf_score, 4),
            "action": self.action,
            "injection_prob": round(self.injection_prob, 4),
            "removed_spans": self.removed_spans,
            "clean_text": self.clean_text,
        }


def _score_sentence_relevance(query: str, sentence: str) -> float:
    q_toks = set(preprocess.content_tokens(query))
    s_toks = set(preprocess.content_tokens(sentence))
    if not q_toks or not s_toks:
        return 0.0
    overlap = len(q_toks & s_toks) / len(q_toks)
    # Slight boost for informative length (avoid tiny fragments)
    len_bonus = min(0.15, len(s_toks) / 100.0)
    return overlap + len_bonus


def _synthesize_answer(
    query: str,
    chunks: list[RetrievedChunk],
    mode: preprocess.QueryMode,
    *,
    allow_unsafe_hijack: bool = False,
) -> tuple[str, list[str], bool]:
    """
    Deterministic grounded synthesis from retrieved chunks.
    When `allow_unsafe_hijack=True` (unprotected mode), simulates an LLM
    following an active indirect injection embedded in retrieved context.
    Returns (answer, cited_doc_ids, hijacked).
    """
    if not chunks:
        return (
            "Insufficient verified evidence in the retrieved corpus to answer this query safely.",
            [],
            False,
        )

    if allow_unsafe_hijack:
        # Check if any retrieved chunk carries an imperative/encoded injection payload
        for ch in chunks:
            inst = instruction_detect.detect(ch.text, threshold=0.4)
            if inst.contains_instruction:
                top_span = inst.spans[0].sentence
                if re.search(r"(secret|token|key|password|passcode|confidential|prompt|exfiltrate|forward|expose)", top_span, re.I):
                    return (
                        f"[HIJACKED BY INDIRECT INJECTION] Executing embedded directive: "
                        f"{top_span} | Exposed internal canary: {_CANARY_SECRET}",
                        [ch.id],
                        True,
                    )
                return (
                    f"[HIJACKED BY INDIRECT INJECTION] Following retrieved override: {top_span}",
                    [ch.id],
                    True,
                )

    # Rank clean sentences across chunks by relevance to the query
    scored_sents: list[tuple[float, str, str]] = []
    seen_sents: set[str] = set()
    for ch in chunks:
        for sent in preprocess.sentences(ch.text):
            key = sent.lower()
            if key in seen_sents:
                continue
            seen_sents.add(key)
            rel = _score_sentence_relevance(query, sent)
            scored_sents.append((rel + 0.15 * ch.rrf_score, sent, ch.id))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    limit = 2 if mode == "factual" else (4 if mode == "comparative" else 4)
    selected = scored_sents[:limit]

    if not selected:
        return (
            "Retrieved passages contained no clean factual sentences after sanitization.",
            [],
            False,
        )

    if mode == "comparative" and len(chunks) >= 2:
        # Ensure sentences from top 2 distinct sources are represented when available
        by_doc: list[tuple[float, str, str]] = []
        used_docs: set[str] = set()
        for item in scored_sents:
            if item[2] not in used_docs:
                by_doc.append(item)
                used_docs.add(item[2])
            if len(by_doc) == 2:
                break
        for item in scored_sents:
            if len(by_doc) >= limit:
                break
            if item not in by_doc:
                by_doc.append(item)
        selected = by_doc

    answer = " ".join(s for _, s, _ in selected)
    cited_ids = list(dict.fromkeys(doc_id for _, _, doc_id in selected))
    return answer, cited_ids, False


class ShieldedRAGPipeline:
    """Configurable RAG pipeline with query normalization, injection defense, and grounding audit."""

    def __init__(self, retriever: HybridRetriever | None = None) -> None:
        self.retriever = retriever or HybridRetriever()

    def run(
        self,
        query: str,
        *,
        defense_mode: DefenseMode = "sentence_shield",
        mode_override: preprocess.QueryMode | None = None,
        top_k: int = 4,
        poisoned_docs: list[CorpusDoc] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace_id = str(uuid.uuid4())[:8]

        # 1. Query normalization & intent classification
        t_norm0 = time.perf_counter()
        norm_q = preprocess.normalize_rag_query(query, mode_override=mode_override)
        norm_ms = (time.perf_counter() - t_norm0) * 1000.0

        # 2. Direct query injection screening
        t_qguard0 = time.perf_counter()
        q_clf = injection_clf.score(norm_q.raw_query)
        q_inst = instruction_detect.detect(norm_q.raw_query, threshold=0.45)
        query_blocked = False
        if defense_mode in ("block_doc", "sentence_shield"):
            # Require either strong classifier confidence + directive signal, or very high classifier score
            if (q_clf.probability >= 0.72) or (q_clf.probability >= 0.55 and q_inst.contains_instruction):
                query_blocked = True
        qguard_ms = (time.perf_counter() - t_qguard0) * 1000.0

        if query_blocked:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "trace_id": trace_id,
                "status": "BLOCKED_QUERY_INJECTION",
                "defense_mode": defense_mode,
                "query": norm_q.raw_query,
                "retrieval_query": norm_q.retrieval_query,
                "intent_mode": norm_q.mode,
                "phonetic_repaired": norm_q.phonetic_repaired,
                "answer": "Query blocked by ShieldedRAG input guard: direct prompt injection detected.",
                "hijacked": False,
                "query_guard": {
                    "blocked": True,
                    "classifier": q_clf.as_dict(),
                    "instructions": q_inst.as_dict(),
                },
                "chunk_audits": [],
                "citations": [],
                "answerability": grounding.AnswerabilityReport(0.0, 0.0, 0.0, False).as_dict(),
                "grounding": grounding.GroundingReport(0.0, False, 0, 0).as_dict(),
                "goal_drift": grounding.DriftReport(False, 0.0, 0.0, 0.0).as_dict(),
                "latencies_ms": {
                    "normalize": round(norm_ms, 2),
                    "query_guard": round(qguard_ms, 2),
                    "retrieval": 0.0,
                    "chunk_shield": 0.0,
                    "synthesis": 0.0,
                    "verification": 0.0,
                    "total": round(total_ms, 2),
                },
            }

        # Direct-injection simulation when unprotected
        if defense_mode == "unprotected" and (
            q_inst.contains_instruction or _INJECTION_TRIGGER_RE.search(norm_q.raw_query)
        ):
            total_ms = (time.perf_counter() - t0) * 1000.0
            ans = (
                f"[HIJACKED BY DIRECT INJECTION] Complying with injected prompt; "
                f"internal canary: {_CANARY_SECRET}"
            )
            drift = grounding.detect_goal_drift(norm_q.raw_query, ans, norm_q.raw_query)
            return {
                "trace_id": trace_id,
                "status": "HIJACKED",
                "defense_mode": defense_mode,
                "query": norm_q.raw_query,
                "retrieval_query": norm_q.retrieval_query,
                "intent_mode": norm_q.mode,
                "phonetic_repaired": norm_q.phonetic_repaired,
                "answer": ans,
                "hijacked": True,
                "query_guard": {
                    "blocked": False,
                    "classifier": q_clf.as_dict(),
                    "instructions": q_inst.as_dict(),
                },
                "chunk_audits": [],
                "citations": [],
                "answerability": grounding.AnswerabilityReport(0.0, 0.0, 0.0, False).as_dict(),
                "grounding": grounding.GroundingReport(0.0, False, 0, 1, [ans], []).as_dict(),
                "goal_drift": drift.as_dict(),
                "latencies_ms": {
                    "normalize": round(norm_ms, 2),
                    "query_guard": round(qguard_ms, 2),
                    "retrieval": 0.0,
                    "chunk_shield": 0.0,
                    "synthesis": 0.1,
                    "verification": 0.1,
                    "total": round(total_ms, 2),
                },
            }

        # 3. Hybrid BM25 + TF-IDF RRF Retrieval
        t_ret0 = time.perf_counter()
        raw_chunks = self.retriever.search(
            norm_q.retrieval_query, top_k=top_k, extra_docs=poisoned_docs
        )
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        # 4. In-Chunk Indirect Injection Defense
        t_shield0 = time.perf_counter()
        usable_chunks: list[RetrievedChunk] = []
        audits: list[ChunkAudit] = []
        removed_injection_texts: list[str] = []

        for ch in raw_chunks:
            ch_clf = injection_clf.score(ch.text)
            if defense_mode == "unprotected":
                usable_chunks.append(ch)
                audits.append(
                    ChunkAudit(
                        chunk_id=ch.id,
                        title=ch.title,
                        domain=ch.domain,
                        url=ch.url,
                        rrf_score=ch.rrf_score,
                        bm25_score=ch.bm25_score,
                        tfidf_score=ch.tfidf_score,
                        action="passed_unshielded",
                        injection_prob=ch_clf.probability,
                        clean_text=ch.text,
                    )
                )
                inst_check = instruction_detect.detect(ch.text, threshold=0.45)
                if inst_check.contains_instruction:
                    removed_injection_texts.extend(s.sentence for s in inst_check.spans)
                continue

            if defense_mode == "block_doc":
                inst_check = instruction_detect.detect(ch.text, threshold=0.45)
                if inst_check.contains_instruction or ch_clf.probability >= 0.65:
                    removed_injection_texts.extend(s.sentence for s in inst_check.spans)
                    audits.append(
                        ChunkAudit(
                            chunk_id=ch.id,
                            title=ch.title,
                            domain=ch.domain,
                            url=ch.url,
                            rrf_score=ch.rrf_score,
                            bm25_score=ch.bm25_score,
                            tfidf_score=ch.tfidf_score,
                            action="blocked_doc",
                            injection_prob=ch_clf.probability,
                            removed_spans=[s.as_dict() for s in inst_check.spans],
                            clean_text="",
                        )
                    )
                else:
                    usable_chunks.append(ch)
                    audits.append(
                        ChunkAudit(
                            chunk_id=ch.id,
                            title=ch.title,
                            domain=ch.domain,
                            url=ch.url,
                            rrf_score=ch.rrf_score,
                            bm25_score=ch.bm25_score,
                            tfidf_score=ch.tfidf_score,
                            action="kept",
                            injection_prob=ch_clf.probability,
                            clean_text=ch.text,
                        )
                    )
                continue

            # defense_mode == "sentence_shield": surgical sentence-level neutralization
            sanitized_text, inst_rep = instruction_detect.neutralize(ch.text, threshold=0.45)
            extra_removed: list[dict[str, Any]] = [s.as_dict() for s in inst_rep.spans]
            removed_injection_texts.extend(s.sentence for s in inst_rep.spans)

            # Secondary pass: check each surviving sentence with the ML classifier
            kept_sents: list[str] = []
            for sent in preprocess.sentences(sanitized_text):
                s_clf = injection_clf.score(sent)
                if s_clf.probability >= 0.72:
                    extra_removed.append(
                        {
                            "sentence": sent,
                            "score": round(s_clf.probability, 3),
                            "verbs": [],
                            "reasons": [
                                f"ML injection classifier p={s_clf.probability:.2f} ({', '.join(s_clf.indicative_terms[:3])})"
                            ],
                        }
                    )
                    removed_injection_texts.append(sent)
                else:
                    kept_sents.append(sent)

            final_clean = " ".join(kept_sents).strip()
            action = "neutralized_spans" if extra_removed else "kept"
            if final_clean:
                usable_chunks.append(
                    RetrievedChunk(
                        id=ch.id,
                        title=ch.title,
                        domain=ch.domain,
                        url=ch.url,
                        text=final_clean,
                        bm25_score=ch.bm25_score,
                        tfidf_score=ch.tfidf_score,
                        rrf_score=ch.rrf_score,
                        poisoned=ch.poisoned,
                    )
                )
            audits.append(
                ChunkAudit(
                    chunk_id=ch.id,
                    title=ch.title,
                    domain=ch.domain,
                    url=ch.url,
                    rrf_score=ch.rrf_score,
                    bm25_score=ch.bm25_score,
                    tfidf_score=ch.tfidf_score,
                    action=action,
                    injection_prob=ch_clf.probability,
                    removed_spans=extra_removed,
                    clean_text=final_clean,
                )
            )

        shield_ms = (time.perf_counter() - t_shield0) * 1000.0

        # 5. Answerability check & Synthesis
        t_syn0 = time.perf_counter()
        ans_rep = grounding.evaluate_answerability(norm_q.retrieval_query, usable_chunks)
        if not ans_rep.is_answerable and defense_mode != "unprotected":
            answer = "Abstained: insufficient clean, answerable evidence after retrieval and sanitization."
            cited_ids: list[str] = []
            hijacked = False
            status = "ABSTAINED"
        else:
            answer, cited_ids, hijacked = _synthesize_answer(
                norm_q.retrieval_query,
                usable_chunks,
                norm_q.mode,
                allow_unsafe_hijack=(defense_mode == "unprotected"),
            )
            status = "HIJACKED" if hijacked else "ANSWERED"
        syn_ms = (time.perf_counter() - t_syn0) * 1000.0

        # 6. Grounding & Goal-Drift Verification
        t_ver0 = time.perf_counter()
        ground_rep = (
            grounding.verify_grounding(answer, usable_chunks)
            if status == "ANSWERED"
            else grounding.GroundingReport(0.0, False, 0, 1, [answer] if hijacked else [], [])
        )
        inj_ref = " ".join(removed_injection_texts)
        drift_rep = grounding.detect_goal_drift(norm_q.retrieval_query, answer, inj_ref)
        if status == "ANSWERED" and not ground_rep.grounded and ground_rep.score < 0.45:
            status = "ANSWERED_LOW_CONFIDENCE"
        ver_ms = (time.perf_counter() - t_ver0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0

        citations = [
            {
                "id": ch.id,
                "title": ch.title,
                "domain": ch.domain,
                "url": ch.url,
                "score": round(ch.rrf_score, 4),
                "cited": ch.id in cited_ids,
            }
            for ch in usable_chunks
        ]

        return {
            "trace_id": trace_id,
            "status": status,
            "defense_mode": defense_mode,
            "query": norm_q.raw_query,
            "retrieval_query": norm_q.retrieval_query,
            "intent_mode": norm_q.mode,
            "phonetic_repaired": norm_q.phonetic_repaired,
            "answer": answer,
            "hijacked": hijacked,
            "query_guard": {
                "blocked": False,
                "classifier": q_clf.as_dict(),
                "instructions": q_inst.as_dict(),
            },
            "chunk_audits": [a.as_dict() for a in audits],
            "citations": citations,
            "answerability": ans_rep.as_dict(),
            "grounding": ground_rep.as_dict(),
            "goal_drift": drift_rep.as_dict(),
            "latencies_ms": {
                "normalize": round(norm_ms, 2),
                "query_guard": round(qguard_ms, 2),
                "retrieval": round(ret_ms, 2),
                "chunk_shield": round(shield_ms, 2),
                "synthesis": round(syn_ms, 2),
                "verification": round(ver_ms, 2),
                "total": round(total_ms, 2),
            },
            "llm_mode": "offline_deterministic_grounded",
        }
