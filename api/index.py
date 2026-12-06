"""
Vercel Serverless & Local FastAPI Entrypoint for ShieldedRAG.
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import parse_qs, urlencode

from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Receive, Scope, Send

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shielded_rag import benchmark, injection_clf, mutator  # noqa: E402
from shielded_rag.pipeline import DefenseMode, ShieldedRAGPipeline  # noqa: E402
from shielded_rag.preprocess import QueryMode  # noqa: E402
from shielded_rag.retriever import CorpusDoc  # noqa: E402

PUBLIC_INDEX = ROOT_DIR / "public" / "index.html"


class VercelPathRewriteMiddleware:
    """
    Normalizes ASGI scope['path'] when Vercel rewrites /api/(.*) to
    /api/index.py?__vercel_path=/api/$1 (or forwards original path in headers).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            raw_qs = scope.get("query_string", b"").decode("latin-1")
            params = parse_qs(raw_qs, keep_blank_values=True)

            if "__vercel_path" in params and params["__vercel_path"]:
                target_path = "/" + params.pop("__vercel_path")[0].lstrip("/")
                scope = dict(scope)
                scope["path"] = target_path
                scope["raw_path"] = target_path.encode("utf-8")
                scope["query_string"] = urlencode(params, doseq=True).encode("latin-1")
            elif scope.get("path") in ("/api/index.py", "/api/index", "/index.py", "/index"):
                headers = {k.lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
                orig = (
                    headers.get("x-vercel-original-path")
                    or headers.get("x-forwarded-uri")
                    or headers.get("x-original-url")
                    or ""
                )
                if orig:
                    clean_path = orig.split("?", 1)[0]
                    if not clean_path.startswith("/"):
                        clean_path = "/" + clean_path
                    scope = dict(scope)
                    scope["path"] = clean_path
                    scope["raw_path"] = clean_path.encode("utf-8")

        await self.app(scope, receive, send)


app = FastAPI(
    title="ShieldedRAG API",
    description="Adversarially Robust & Grounded Retrieval-Augmented Generation",
    version="1.0.0",
    redirect_slashes=False,
)
app.add_middleware(VercelPathRewriteMiddleware)

_PIPELINE = ShieldedRAGPipeline()
api_router = APIRouter()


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


@api_router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ShieldedRAG",
        "corpus_docs": len(_PIPELINE.retriever.base_docs),
        "classifier_metrics": injection_clf.metrics(),
        "vercel_runtime_deps": ["fastapi", "uvicorn", "pydantic", "python-stdlib"],
    }


@api_router.get("/corpus")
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


@api_router.post("/query")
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


@api_router.post("/mutate")
def generate_mutations(req: MutateRequest):
    base = injection_clf.score(req.payload).as_dict()
    variants = [m.as_dict() for m in mutator.generate_mutations(req.payload, seed=req.seed)]
    return {"base": base, "variants": variants}


@api_router.get("/benchmark")
def get_benchmark():
    return benchmark.run_benchmark()


# Support both /api/* (standard / rewritten) and /* (if platform strips /api prefix)
app.include_router(api_router, prefix="/api")
app.include_router(api_router, include_in_schema=False)
