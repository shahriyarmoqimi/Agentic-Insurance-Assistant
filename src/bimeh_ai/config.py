"""Centralized Pydantic settings for Bimeh.com Sovereign Agentic Ops & GEO Studio."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent.parent.parent, Path.cwd()):
        if (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sovereign Local Inference (Ollama)
    ollama_host: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen3.5-9b")
    ollama_reasoning_model: str = Field(default="qwen3.5-9b-q4_k_m")
    ollama_vision_model: str = Field(default="gemma4:12b-it-qat")
    ollama_vlm_think: bool | None = Field(default=False)
    ollama_benchmark_model: str = Field(default="gemma3:4b-it-qat")
    ollama_num_ctx: int = Field(default=8192, ge=1024, le=32768)
    ollama_keep_alive: str = Field(default="30m")
    ollama_timeout_sec: int = Field(default=180, ge=10, le=600)

    # Sodor-Yar Pre-Issuance Vehicle Card Engine
    sodour_yar_max_image_width: int = Field(default=840, ge=320, le=2048)
    sodour_yar_jpeg_quality: int = Field(default=85, ge=50, le=98)
    sodour_yar_max_upload_mb: int = Field(default=10, ge=1, le=25)
    sodour_yar_current_jalali_year: int = Field(default=1405, ge=1390, le=1450)
    sodour_yar_max_discount_percent: int = Field(default=70, ge=0, le=100)
    sodour_yar_discount_step_percent: int = Field(default=5, ge=1, le=20)

    # Retrieval (CPU-pinned by default so 100% of RTX 4050 6GB VRAM serves the LLM)
    embed_model: str = Field(default="intfloat/multilingual-e5-small")
    embed_device: str = Field(default="cpu")
    reranker_model: str = Field(default="")
    qdrant_url: str = Field(default="")
    qdrant_path: Path = Field(default=REPO_ROOT / "qdrant_db")
    # Calibrated on Golden Set v2 (recalibrate periodically on live traffic)
    retrieval_dense_threshold_low: float = Field(default=0.885, ge=0.0, le=1.0)
    retrieval_bm25_threshold_low: float = Field(default=32.0, ge=0.0, le=500.0)
    retrieval_ood_dense_threshold: float = Field(default=0.875, ge=0.0, le=1.0)
    retrieval_ood_bm25_threshold: float = Field(default=25.0, ge=0.0, le=500.0)

    # Dynamic clock (empty => live system date)
    reference_date_iso: str = Field(default="")

    # API / Sidecar & Public Cloudflare Tunnel Guards
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    allowed_origins: str = Field(
        default=(
            "http://localhost:5173,http://127.0.0.1:5173,"
            "https://shahriyarmoqimi.github.io,https://kia8506.github.io,"
            "https://agentic-insurance-assistant.onrender.com"
        )
    )
    gpu_label: str = Field(default="NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)")
    demo_access_key: str = Field(default="")
    llm_rate_limit_per_min: int = Field(default=6, ge=1, le=120)
    llm_max_concurrent: int = Field(default=1, ge=1, le=4)
    llm_max_queue_depth: int = Field(default=4, ge=1, le=20)
    llm_max_queue_wait_sec: float = Field(default=45.0, ge=1.0, le=180.0)
    allow_public_memory_review: bool = Field(default=False)

    # Crawler
    crawler_max_articles: int = Field(default=320)
    crawler_max_comments: int = Field(default=220)
    crawler_delay_sec: float = Field(default=0.25)
    crawler_user_agent: str = Field(
        default="NHB-AppliedAILab-ResearchBot/1.0 (public-data-audit; academic-poc)"
    )

    # Paths
    data_dir: Path = Field(default=REPO_ROOT / "data")
    taxonomy_path: Path = Field(default=REPO_ROOT / "data" / "taxonomy.yaml")
    temporal_rules_path: Path = Field(default=REPO_ROOT / "data" / "temporal_rules.yaml")
    memory_sqlite_path: Path = Field(default=REPO_ROOT / "data" / "memory_store.sqlite")

    def resolve_reference_iso(self) -> str:
        raw = (self.reference_date_iso or "").strip()
        if raw:
            return raw[:10]
        return date.today().isoformat()

    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip().rstrip("/")]


settings = Settings()
