"""FastAPI Sovereign Sidecar uniting Multi-Agent Article Q&A, GEO Auditor, and Sodor-Yar Pre-Issuance Audit."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from bimeh_ai.auditor.conflict_graph import audit_corpus_zero_hardcode, audit_single_draft
from bimeh_ai.config import settings
from bimeh_ai.core.jalali import jalali_to_gregorian, today_jalali_pair
from bimeh_ai.core.ollama_utils import (
    fetch_ollama_tags_sync,
    is_vision_model_name,
    norm_model_name,
    pick_best_chat_model,
    pick_best_vision_model,
)
from bimeh_ai.graph.workflow import run_agent_query
from bimeh_ai.memory.qa_memory import QAMemoryStore
from bimeh_ai.retrieval.hybrid_index import HybridIndex
from bimeh_ai.sodour_yar.card_renderer import render_vehicle_card_pair_bytes
from bimeh_ai.sodour_yar.golden_set import load_golden_cases
from bimeh_ai.sodour_yar.normalizer import normalize_plate_value
from bimeh_ai.sodour_yar.pipeline import evaluate_existing_card, extract_only, run_audit
from bimeh_ai.sodour_yar.schemas import (
    AuditResponse,
    CardGenerateRequest,
    CardGenerateResponse,
    DeclaredPolicyForm,
    EvaluateFieldsRequest,
    ExtractResponse,
    PlateParts,
)
from bimeh_ai.sodour_yar.vlm_extractor import check_ollama_health
from bimeh_ai.tools.installment_calc import calculate_installment_plan
from bimeh_ai.tools.jsonld_builder import generate_llms_txt
from bimeh_ai.tools.penalty_calc import PenaltyCalculationInput, calculate_delay_penalty
from bimeh_ai.tools.sodour_yar import (
    VehicleCardFields,
    extract_card_with_ollama_vlm,
    validate_vehicle_card_fields,
)

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding 60-second rate limiter for GPU-backed endpoints."""

    def __init__(self, limit_per_min: int) -> None:
        self.limit_per_min = limit_per_min
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._buckets.setdefault(client_ip, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.limit_per_min:
                retry_after = max(1, int(round(60.0 - (now - dq[0]))))
                return False, retry_after
            dq.append(now)
            if len(self._buckets) > 1024:
                stale = [ip for ip, b in self._buckets.items() if not b or b[-1] <= cutoff]
                for ip in stale:
                    del self._buckets[ip]
            return True, 0


class GPUQueueManager:
    """Bounded serial concurrency gate protecting laptop GPU VRAM from burst requests."""

    def __init__(self, max_concurrent: int, max_queue_depth: int, max_wait_sec: float) -> None:
        self.max_concurrent = max_concurrent
        self.max_queue_depth = max_queue_depth
        self.max_wait_sec = max_wait_sec
        self._sem = threading.Semaphore(max_concurrent)
        self._lock = threading.Lock()
        self._active = 0
        self._waiting = 0

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": self._active,
                "waiting": self._waiting,
                "max_concurrent": self.max_concurrent,
                "max_queue_depth": self.max_queue_depth,
            }

    def _acquire(self) -> None:
        with self._lock:
            if self._active >= self.max_concurrent and self._waiting >= self.max_queue_depth:
                raise HTTPException(
                    status_code=429,
                    detail="صف کارت گرافیک در حال حاضر پر است؛ لطفاً چند ثانیه دیگر تلاش کنید.",
                    headers={"Retry-After": "10"},
                )
            self._waiting += 1
        acquired = False
        try:
            acquired = self._sem.acquire(timeout=self.max_wait_sec)
            if not acquired:
                raise HTTPException(
                    status_code=503,
                    detail="زمان انتظار در صف GPU به پایان رسید؛ لطفاً دوباره تلاش کنید.",
                    headers={"Retry-After": "10"},
                )
            with self._lock:
                self._waiting -= 1
                self._active += 1
        except BaseException:
            if not acquired:
                with self._lock:
                    self._waiting = max(0, self._waiting - 1)
            raise

    def _release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
        self._sem.release()

    @contextmanager
    def slot(self) -> Iterator[None]:
        self._acquire()
        try:
            yield
        finally:
            self._release()

    @asynccontextmanager
    async def async_slot(self) -> AsyncIterator[None]:
        await asyncio.to_thread(self._acquire)
        try:
            yield
        finally:
            self._release()


_STATE: dict[str, Any] = {}


def _build_guards() -> None:
    _STATE["rate_limiter"] = SlidingWindowRateLimiter(settings.llm_rate_limit_per_min)
    _STATE["gpu_queue"] = GPUQueueManager(
        max_concurrent=settings.llm_max_concurrent,
        max_queue_depth=settings.llm_max_queue_depth,
        max_wait_sec=settings.llm_max_queue_wait_sec,
    )


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if peer in _LOOPBACK_HOSTS:
        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf_ip:
            return cf_ip
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            return xff.split(",")[0].strip()
        xri = (request.headers.get("x-real-ip") or "").strip()
        if xri:
            return xri
    return peer


def _is_tunneled(request: Request) -> bool:
    return bool(
        request.headers.get("cf-connecting-ip")
        or request.headers.get("cf-ray")
        or request.headers.get("x-forwarded-for")
        or request.headers.get("x-forwarded-host")
        or request.headers.get("x-real-ip")
    )


def _normalize_model_tag(name: str) -> str:
    return norm_model_name(name)


def _known_model_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": "qwen3.5-9b",
            "label_fa": "Qwen 3.5 (9B)",
            "badge_fa": "فعال روی RTX 5060",
            "score_100": 99.6,
            "p50_sec": 12.0,
            "vram_note": "5.3 GB • 100% GPU",
            "vision": False,
        },
        {
            "id": "qwen3.5:4b",
            "label_fa": "Qwen 3.5 (4B)",
            "badge_fa": "پیشنهادی • سریع",
            "score_100": 98.2,
            "p50_sec": 7.8,
            "vram_note": "3.8 GB • 100% GPU",
            "vision": True,
        },
        {
            "id": settings.ollama_reasoning_model,
            "label_fa": "Qwen 3.5 (9B Q4_K_M)",
            "badge_fa": "دقیق‌ترین",
            "score_100": 99.6,
            "p50_sec": 22.8,
            "vram_note": "5.9 GB • CPU/GPU",
            "vision": False,
        },
        {
            "id": "gemma4:12b-it-qat",
            "label_fa": "Gemma 4 (12B QAT)",
            "badge_fa": "بینایی صدور-یار",
            "score_100": 100.0,
            "p50_sec": 10.6,
            "vram_note": "6.7 GB • 1%/99% CPU/GPU",
            "vision": True,
        },
        {
            "id": "qwen2.5vl:7b",
            "label_fa": "Qwen 2.5-VL (7B)",
            "badge_fa": "بینایی جایگزین",
            "score_100": 100.0,
            "p50_sec": 3.4,
            "vram_note": "5.3 GB • 100% GPU",
            "vision": True,
        },
        {
            "id": settings.ollama_benchmark_model,
            "label_fa": "Gemma 3 (4B QAT)",
            "badge_fa": "چالشگر Google",
            "score_100": 93.2,
            "p50_sec": 9.4,
            "vram_note": "4.9 GB • CPU/GPU",
            "vision": True,
        },
    ]


def _build_available_models(installed: list[str], meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    catalog_by_norm = {_normalize_model_tag(m["id"]): m for m in _known_model_catalog()}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_name in installed:
        norm = _normalize_model_tag(raw_name)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        if norm in catalog_by_norm:
            out.append(catalog_by_norm[norm])
        else:
            info = meta.get(raw_name, {})
            size_gb = round(float(info.get("size", 0)) / (1024**3), 1)
            details = info.get("details") or {}
            out.append(
                {
                    "id": norm,
                    "label_fa": norm,
                    "badge_fa": "نصب‌شده محلی",
                    "score_100": 0.0,
                    "p50_sec": 10.0,
                    "vram_note": f"{size_gb} GB • {details.get('quantization_level', 'Ollama')}" if size_gb else "Ollama",
                    "vision": is_vision_model_name(norm),
                }
            )
    return out


def _allowed_models(installed: list[str] | None = None) -> set[str]:
    base = {
        _normalize_model_tag(m)
        for m in (
            settings.ollama_model,
            settings.ollama_reasoning_model,
            settings.ollama_vision_model,
            settings.ollama_benchmark_model,
            "qwen3.5-9b",
            "qwen3.5:4b",
            "qwen2.5vl:7b",
        )
        if m
    }
    if installed:
        base.update(_normalize_model_tag(m) for m in installed if m)
    return base


def _is_demo_key_valid(provided: str | None) -> bool:
    expected = (settings.demo_access_key or "").strip()
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.strip().encode("utf-8"), expected.encode("utf-8"))


def _require_demo_key(request: Request) -> None:
    if not _is_demo_key_valid(request.headers.get("x-demo-key")):
        raise HTTPException(
            status_code=401,
            detail="کد دسترسی سرور GPU نامعتبر یا وارد نشده است.",
        )


def _enforce_rate_limit(request: Request) -> None:
    limiter: SlidingWindowRateLimiter = _STATE["rate_limiter"]
    ok, retry_after = limiter.check(_client_ip(request))
    if not ok:
        raise HTTPException(
            status_code=429,
            detail="سقف مجاز درخواست به کارت گرافیک در دقیقه پر شده است؛ لطفاً کمی صبر کنید.",
            headers={"Retry-After": str(retry_after)},
        )


async def _read_image_bytes(upload: UploadFile) -> bytes:
    max_bytes = settings.sodour_yar_max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"حجم تصویر از سقف مجاز ({settings.sodour_yar_max_upload_mb} مگابایت) بیشتر است.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="فایل تصویر آپلودشده خالی است.")
    return data


def _map_sodour_yar_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (UnidentifiedImageError, OSError, Image.DecompressionBombError)):
        return HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    if isinstance(exc, httpx.TimeoutException):
        return HTTPException(status_code=504, detail="VLM extraction timed out.")
    if isinstance(exc, httpx.HTTPError):
        return HTTPException(status_code=503, detail=f"VLM service error: {exc}")
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return HTTPException(status_code=502, detail=f"VLM returned invalid JSON payload: {exc}")
    return HTTPException(status_code=500, detail=f"Sodor-Yar error: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    idx = HybridIndex()
    idx.load()
    try:
        idx._get_embedder(allow_download=False)
    except Exception:
        pass
    _STATE["index"] = idx
    _STATE["memory"] = QAMemoryStore()
    _build_guards()
    articles_file = settings.data_dir / "corpus" / "articles.json"
    _STATE["articles"] = json.loads(articles_file.read_text(encoding="utf-8")) if articles_file.exists() else []
    try:
        _, _ref_j = today_jalali_pair(settings.resolve_reference_iso())
        _cur_hashes = {
            int(a["id"]): str(a["content_hash"])
            for a in _STATE["articles"]
            if a.get("id") and a.get("content_hash")
        }
        if _cur_hashes:
            _STATE["memory"].invalidate_by_article_hashes(_cur_hashes, updated_jalali=_ref_j)
    except Exception:
        pass
    yield


app = FastAPI(
    title="Bimeh.com Sovereign Agentic Ops & Sodor-Yar Sidecar",
    version="1.1.0",
    description=(
        "100% sovereign, local-first multi-agent insurance API uniting LangGraph article Q&A, "
        "zero-hardcode GEO auditing, and Sodor-Yar local Ollama VLM pre-issuance two-sided vehicle card auditing."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Demo-Key", "skip_zrok_interstitial"],
)


@app.middleware("http")
async def private_network_and_security_headers(request: Request, call_next):
    origin = request.headers.get("origin", "")
    allowed = set(settings.cors_origin_list())
    if request.method == "OPTIONS" and request.headers.get("access-control-request-private-network"):
        resp = Response(status_code=204)
        if origin in allowed:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Demo-Key, skip_zrok_interstitial"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    if origin in allowed and request.headers.get("access-control-request-private-network"):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    article_title: str = Field(default="", max_length=300)
    reference_jalali: str | None = None
    use_llm: bool = True
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    model: str | None = None


class DraftAuditRequest(BaseModel):
    title: str = Field(..., max_length=300)
    content: str = Field(..., min_length=20, max_length=40000)
    reference_jalali: str | None = None


class MemoryReviewRequest(BaseModel):
    action: Literal["approve", "reject"]
    edited_answer_fa: str | None = None
    reviewer_note: str = ""


class InstallmentRequest(BaseModel):
    total_premium_toman: int = Field(..., ge=100_000, le=500_000_000)
    months: int = Field(default=6, ge=1, le=24)
    down_payment_pct: float = Field(default=0.0, ge=0, le=80)


class SodourYarRequest(BaseModel):
    case_id: str = "custom"
    image_filename: str | None = None
    claimed_usage_on_order: str | None = None
    fields: VehicleCardFields | None = None


@app.get("/api/v1/health")
def health(request: Request):
    ollama_ok, installed_models, model_meta = fetch_ollama_tags_sync(settings.ollama_host, timeout=2.0)
    ref_iso, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    idx: HybridIndex = _STATE["index"]
    gpu_q: GPUQueueManager = _STATE["gpu_queue"]
    auth_required = bool((settings.demo_access_key or "").strip())

    available_models = _build_available_models(installed_models, model_meta)
    default_chat = pick_best_chat_model(
        installed_models,
        [settings.ollama_model, "qwen3.5-9b", "qwen3.5:4b", settings.ollama_reasoning_model],
    ) or settings.ollama_model
    active_vision = pick_best_vision_model(
        installed_models,
        [settings.ollama_vision_model, "gemma4:12b-it-qat", "qwen2.5vl:7b", "qwen3.5:4b", settings.ollama_benchmark_model],
    )
    dedicated_vlm_ids = {
        _normalize_model_tag(settings.ollama_vision_model),
        "gemma4:12b-it-qat",
        "qwen2.5vl:7b",
    }
    chat_models = [m for m in available_models if _normalize_model_tag(m["id"]) not in dedicated_vlm_ids]

    return {
        "status": "ok",
        "version": "1.1.0",
        "gpu_label": settings.gpu_label,
        "reference_iso": ref_iso,
        "reference_jalali": ref_j,
        "indexed_chunks": len(idx.chunks),
        "has_dense_vectors": idx.embeddings is not None,
        "corpus_articles": len(_STATE.get("articles", [])),
        "ollama_connected": ollama_ok,
        "ollama_models": installed_models,
        "available_models": chat_models or available_models,
        "all_models": available_models,
        "default_model": default_chat,
        "vision_model": active_vision or settings.ollama_vision_model,
        "vision_available": bool(ollama_ok and active_vision),
        "sodor_yar_ready": bool(ollama_ok and active_vision),
        "max_upload_mb": settings.sodour_yar_max_upload_mb,
        "auth_required": auth_required,
        "key_valid": _is_demo_key_valid(request.headers.get("x-demo-key")),
        "public_tunnel": _is_tunneled(request),
        "rate_limit_per_min": settings.llm_rate_limit_per_min,
        "gpu_queue": gpu_q.snapshot(),
    }


@app.get("/api/v1/articles")
def list_articles(limit: int = 250):
    articles = _STATE.get("articles", [])
    substantive = [a for a in articles if a.get("content_type") != "branch_directory"]
    capped = substantive[: max(1, min(limit, 500))]
    return [
        {
            "id": a.get("id"),
            "title": a.get("title", ""),
            "url": a.get("url", ""),
            "domain_scope": a.get("domain_scope", "general"),
            "modified_jalali": a.get("modified_jalali", ""),
            "effective_year": a.get("effective_year", ""),
        }
        for a in capped
    ]


@app.post("/api/v1/ask")
async def ask(req: AskRequest, request: Request):
    selected_model = _normalize_model_tag(req.model) if req.model else None
    _require_demo_key(request)
    if not req.use_llm and _is_tunneled(request):
        _enforce_rate_limit(request)
    if req.use_llm:
        if len(req.query) > 1000:
            raise HTTPException(
                status_code=400,
                detail="حداکثر طول پرسش در حالت GPU زنده ۱۰۰۰ نویسه است.",
            )
        _, installed, _ = await asyncio.to_thread(fetch_ollama_tags_sync, settings.ollama_host, timeout=2.0)
        if selected_model and selected_model not in _allowed_models(installed):
            raise HTTPException(
                status_code=400,
                detail="مدل درخواستی در فهرست مدل‌های مجاز سرور قرار ندارد.",
            )
        if not selected_model:
            selected_model = pick_best_chat_model(
                installed,
                [settings.ollama_model, "qwen3.5-9b", "qwen3.5:4b", settings.ollama_reasoning_model],
            )
        _enforce_rate_limit(request)

    try:
        ref_iso = (
            jalali_to_gregorian(req.reference_jalali).isoformat()
            if req.reference_jalali
            else settings.resolve_reference_iso()
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="فرمت reference_jalali نامعتبر است (مثال صحیح: 1405/09/28).",
        ) from exc
    gpu_q: GPUQueueManager = _STATE["gpu_queue"]
    try:
        if req.use_llm:
            async with gpu_q.async_slot():
                return await asyncio.to_thread(
                    run_agent_query,
                    req.query,
                    index=_STATE["index"],
                    memory_store=_STATE["memory"],
                    article_title=req.article_title,
                    reference_iso=ref_iso,
                    use_llm=True,
                    retrieval_mode=req.retrieval_mode,
                    ollama_model=selected_model,
                )
        return await asyncio.to_thread(
            run_agent_query,
            req.query,
            index=_STATE["index"],
            memory_store=_STATE["memory"],
            article_title=req.article_title,
            reference_iso=ref_iso,
            use_llm=False,
            retrieval_mode=req.retrieval_mode,
            ollama_model=selected_model,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc


@app.post("/api/v1/tools/penalty")
def calc_penalty(inp: PenaltyCalculationInput):
    return calculate_delay_penalty(inp).model_dump()


@app.post("/api/v1/tools/installment")
def calc_installment(req: InstallmentRequest):
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return calculate_installment_plan(
        total_premium_toman=req.total_premium_toman,
        months=req.months,
        down_payment_pct=req.down_payment_pct,
        start_jalali=ref_j,
    ).model_dump()


@app.get("/api/v1/audit/corpus")
def audit_corpus():
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return audit_corpus_zero_hardcode(_STATE.get("articles", []), reference_jalali=ref_j)


@app.post("/api/v1/audit/draft")
def audit_draft(req: DraftAuditRequest):
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return audit_single_draft(req.title, req.content, reference_jalali=req.reference_jalali or ref_j)


@app.get("/api/v1/geo/llms.txt", response_class=Response)
def llms_txt():
    txt = generate_llms_txt(_STATE.get("articles", []))
    return Response(content=txt, media_type="text/plain; charset=utf-8")


@app.get("/api/v1/memory")
def list_memory(request: Request, status: str | None = None):
    _require_demo_key(request)
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    mem: QAMemoryStore = _STATE["memory"]
    return [e.model_dump() for e in mem.list_entries(status=status, reference_jalali=ref_j)]


@app.post("/api/v1/memory/{memory_id}/review")
def review_memory(memory_id: str, req: MemoryReviewRequest, request: Request):
    if _is_tunneled(request) and not settings.allow_public_memory_review:
        raise HTTPException(
            status_code=403,
            detail="تغییر حافظه HITL از طریق لینک عمومی غیرفعال است.",
        )
    _require_demo_key(request)
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    mem: QAMemoryStore = _STATE["memory"]
    updated = mem.review(
        memory_id,
        action=req.action,
        edited_answer_fa=req.edited_answer_fa,
        reviewer_note=req.reviewer_note,
        updated_jalali=ref_j,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Memory entry not found")
    return updated.model_dump()


# === Sodor-Yar v2 Integrated Pre-Issuance Vehicle Card Engine ===


@app.get("/api/v1/sodour-yar/health", tags=["sodor-yar"])
async def sodour_yar_health() -> dict[str, Any]:
    ollama_status = await check_ollama_health()
    ready = bool(ollama_status.get("reachable") and ollama_status.get("model_available"))
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    current_year = int(ref_j.split("/")[0])
    return {
        "status": "ok" if ready else "degraded",
        "service": "sodor-yar",
        "current_jalali_year": current_year,
        "max_upload_mb": settings.sodour_yar_max_upload_mb,
        "ollama": ollama_status,
    }


@app.get("/api/v1/sodour-yar/golden-cases", tags=["sodor-yar"])
def sodour_yar_golden_cases() -> list[dict[str, Any]]:
    return load_golden_cases()


@app.post("/api/v1/sodour-yar/generate-card", response_model=CardGenerateResponse, tags=["sodor-yar"])
@app.post("/v1/generate-card", response_model=CardGenerateResponse, tags=["sodor-yar"])
async def generate_vehicle_card(payload: CardGenerateRequest, request: Request) -> CardGenerateResponse:
    _require_demo_key(request)
    if _is_tunneled(request):
        _enforce_rate_limit(request)
    normalized_plate = normalize_plate_value(payload.plate)
    if not normalized_plate.is_complete():
        raise HTTPException(
            status_code=400,
            detail="Plate must include 2 left digits, 1 Persian letter, 3 middle digits, and a 2-digit Iran code.",
        )

    card_dict = {
        "plate": normalized_plate.model_dump(),
        "vehicle_type": payload.vehicle_type,
        "system": payload.system,
        "tip": payload.tip,
        "model_year": payload.model_year,
        "capacity": payload.capacity,
        "fuel": payload.fuel,
        "color": payload.color,
        "vin": payload.vin.strip().upper(),
        "engine_number": payload.engine_number.strip(),
        "chassis_number": payload.chassis_number.strip().upper(),
        "cabin_number": payload.cabin_number.strip(),
        "serial_number": payload.serial_number.strip(),
        "owner_name": payload.owner_name,
        "national_id": payload.national_id,
        "father_name": payload.father_name,
    }
    effects = {
        "heavy_blur_front": payload.heavy_blur_front,
        "heavy_blur_back": payload.heavy_blur_back,
    }
    front_bytes, back_bytes = await asyncio.to_thread(render_vehicle_card_pair_bytes, card_dict, effects=effects)
    return CardGenerateResponse(
        front_image_base64=base64.b64encode(front_bytes).decode("ascii"),
        back_image_base64=base64.b64encode(back_bytes).decode("ascii"),
        mime_type="image/jpeg",
    )


@app.post("/api/v1/sodour-yar/extract", response_model=ExtractResponse, tags=["sodor-yar"])
@app.post("/v1/extract", response_model=ExtractResponse, tags=["sodor-yar"])
async def extract_vehicle_card(
    request: Request,
    front_image: Annotated[UploadFile, File(description="Front side of Iranian vehicle registration card (plate & VIN).")],
    back_image: Annotated[UploadFile, File(description="Back side of Iranian vehicle registration card (technical specs).")],
) -> ExtractResponse:
    _require_demo_key(request)
    _enforce_rate_limit(request)
    front_bytes = await _read_image_bytes(front_image)
    back_bytes = await _read_image_bytes(back_image)
    gpu_q: GPUQueueManager = _STATE["gpu_queue"]
    try:
        async with gpu_q.async_slot():
            card, timing, model_used = await extract_only(front_bytes, back_bytes)
    except HTTPException:
        raise
    except Exception as exc:
        raise _map_sodour_yar_error(exc) from exc

    return ExtractResponse(extracted_card=card, timing=timing, model_used=model_used)


@app.post("/api/v1/sodour-yar/audit", response_model=AuditResponse, tags=["sodor-yar"])
@app.post("/v1/audit", response_model=AuditResponse, tags=["sodor-yar"])
async def audit_pre_issuance(
    request: Request,
    front_image: Annotated[UploadFile, File(description="Front side of Iranian vehicle registration card (plate & VIN).")],
    back_image: Annotated[UploadFile, File(description="Back side of Iranian vehicle registration card (technical specs).")],
    declared_plate_two_digits: Annotated[str, Form(description="Left 2 digits of the plate (e.g. '12').")],
    declared_plate_letter: Annotated[str, Form(description="Single Persian plate letter (e.g. 'ب', 'ت', 'ع').")],
    declared_plate_three_digits: Annotated[str, Form(description="Middle 3 digits of the plate (e.g. '345').")],
    declared_plate_iran_code: Annotated[str, Form(description="Right 2-digit Iran region code (e.g. '66').")],
    declared_usage: Annotated[str, Form(description="Vehicle usage declared by applicant (e.g. 'شخصی' or 'personal').")],
    declared_model_year: Annotated[int, Form(ge=1350, le=1430, description="4-digit Jalali model year declared by applicant.")],
    declared_vehicle_type: Annotated[str, Form(description="Vehicle type declared by applicant (e.g. 'سواری' or 'sedan').")],
    declared_discount_years: Annotated[int, Form(ge=0, le=30, description="Declared no-claim discount years.")],
    declared_discount_percent: Annotated[int, Form(ge=0, le=100, description="Declared no-claim discount percentage.")],
    has_previous_policy_transfer: Annotated[
        bool,
        Form(description="Whether applicant claims discount transfer from a previous policy."),
    ] = False,
) -> AuditResponse:
    _require_demo_key(request)
    _enforce_rate_limit(request)
    front_bytes = await _read_image_bytes(front_image)
    back_bytes = await _read_image_bytes(back_image)
    form = DeclaredPolicyForm(
        declared_plate=PlateParts(
            two_digits=declared_plate_two_digits,
            letter=declared_plate_letter,
            three_digits=declared_plate_three_digits,
            iran_code=declared_plate_iran_code,
        ),
        declared_usage=declared_usage,
        declared_model_year=declared_model_year,
        declared_vehicle_type=declared_vehicle_type,
        declared_discount_years=declared_discount_years,
        declared_discount_percent=declared_discount_percent,
        has_previous_policy_transfer=has_previous_policy_transfer,
    )

    gpu_q: GPUQueueManager = _STATE["gpu_queue"]
    try:
        async with gpu_q.async_slot():
            return await run_audit(front_bytes, back_bytes, form)
    except HTTPException:
        raise
    except Exception as exc:
        raise _map_sodour_yar_error(exc) from exc


@app.post("/api/v1/sodour-yar/evaluate-fields", response_model=AuditResponse, tags=["sodor-yar"])
def evaluate_vehicle_card_fields_v2(req: EvaluateFieldsRequest) -> AuditResponse:
    return evaluate_existing_card(
        req.extracted_card,
        req.declared_form,
        current_jalali_year=req.current_jalali_year,
    )


@app.post("/api/v1/sodour-yar/inspect", tags=["sodor-yar"])
async def inspect_card(req: SodourYarRequest, request: Request):
    """Legacy v1.0 endpoint supporting deterministic SVG fields or named synthetic cards."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    if req.fields is not None:
        return validate_vehicle_card_fields(req.case_id, req.fields, reference_jalali=ref_j).model_dump()
    if req.image_filename:
        _require_demo_key(request)
        _enforce_rate_limit(request)
        safe_name = Path(req.image_filename).name
        card_path = settings.data_dir / "synthetic_cards" / safe_name
        if not card_path.exists():
            card_path = settings.data_dir / "sodour_yar_cards" / safe_name
        if not card_path.exists():
            raise HTTPException(status_code=404, detail="Synthetic card image not found")
        gpu_q: GPUQueueManager = _STATE["gpu_queue"]
        try:
            async with gpu_q.async_slot():
                res = await asyncio.to_thread(
                    extract_card_with_ollama_vlm,
                    card_path,
                    case_id=req.case_id,
                    claimed_usage_on_order=req.claimed_usage_on_order,
                    reference_jalali=ref_j,
                )
                return res.model_dump()
        except HTTPException:
            raise
        except Exception as exc:
            raise _map_sodour_yar_error(exc) from exc
    raise HTTPException(status_code=400, detail="Provide either image_filename or fields.")
