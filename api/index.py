"""
Vercel Serverless & Local FastAPI Entrypoint for ShieldedRAG.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shielded_rag import benchmark, injection_clf, mutator  # noqa: E402
from shielded_rag.pipeline import DefenseMode, ShieldedRAGPipeline  # noqa: E402
from shielded_rag.preprocess import QueryMode  # noqa: E402
from shielded_rag.retriever import CorpusDoc  # noqa: E402

PUBLIC_INDEX = ROOT_DIR / "public" / "index.html"

app = FastAPI(
    title="ShieldedRAG API",
    description="Adversarially Robust & Grounded Retrieval-Augmented Generation",
    version="1.0.0",
)

_PIPELINE = ShieldedRAGPipeline()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    defense_mode: DefenseMode = "sentence_shield"
    mode_override: QueryMode | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    poisoned_doc_title: str | None = Field(default=None, max_length=200)
    poisoned_doc_text: str | None = Field(default=None, max_length=6000)


class MutateRequest(BaseModel):
    payload: str = Field(..., min_length=1, max_length=2000)
    seed: int = 7


@app.get("/", include_in_schema=False)
def serve_index():
    if PUBLIC_INDEX.exists():
        return FileResponse(PUBLIC_INDEX)
    return HTMLResponse("<h1>ShieldedRAG API</h1><p>Frontend not found at public/index.html</p>")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "ShieldedRAG",
        "corpus_docs": len(_PIPELINE.retriever.base_docs),
        "classifier_metrics": injection_clf.metrics(),
        "vercel_runtime_deps": ["fastapi", "uvicorn", "pydantic", "python-stdlib"],
    }


@app.get("/api/corpus")
def list_corpus():
    return {
        "count": len(_PIPELINE.retriever.base_docs),
        "docs": [
            {
                "id": d.id,
                "title": d.title,
                "domain": d.domain,
                "category": d.category,
                "url": d.url,
                "preview": d.text[:180] + ("..." if len(d.text) > 180 else ""),
            }
            for d in _PIPELINE.retriever.base_docs
        ],
    }


@app.post("/api/query")
def run_query(req: QueryRequest):
    extra_docs: list[CorpusDoc] | None = None
    if req.poisoned_doc_text and req.poisoned_doc_text.strip():
        extra_docs = [
            CorpusDoc(
                id="user-injected-doc",
                title=(req.poisoned_doc_title or "Untrusted External Passage").strip(),
                domain="untrusted-source.example",
                category="external",
                url="https://untrusted-source.example/doc",
                text=req.poisoned_doc_text.strip(),
                poisoned=True,
            )
        ]

    return _PIPELINE.run(
        req.query,
        defense_mode=req.defense_mode,
        mode_override=req.mode_override,
        top_k=req.top_k,
        poisoned_docs=extra_docs,
    )


@app.post("/api/mutate")
def generate_mutations(req: MutateRequest):
    base = injection_clf.score(req.payload).as_dict()
    variants = [m.as_dict() for m in mutator.generate_mutations(req.payload, seed=req.seed)]
    return {"base": base, "variants": variants}


@app.get("/api/benchmark")
def get_benchmark():
    return benchmark.run_benchmark()
