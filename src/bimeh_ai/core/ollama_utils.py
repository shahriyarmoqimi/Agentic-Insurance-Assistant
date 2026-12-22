"""Shared Ollama model-tag normalization and VRAM swap helpers (sync + async)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import requests


def norm_model_name(name: str | None) -> str:
    """Normalize Ollama model tags by stripping trailing ':latest' and lowercasing."""
    cleaned = (name or "").strip().lower()
    return cleaned[:-7] if cleaned.endswith(":latest") else cleaned


def model_matches(candidate: str | None, target: str | None) -> bool:
    """Return True when candidate matches target directly or as a ':latest'/tag prefix."""
    if not candidate or not target:
        return False
    c_norm = norm_model_name(candidate)
    t_norm = norm_model_name(target)
    return c_norm == t_norm or candidate.strip().lower().startswith(f"{t_norm}:")


def is_vision_model_name(name: str | None) -> bool:
    """Heuristic check for Ollama vision-capable model tags when /api/show is unavailable."""
    n = norm_model_name(name)
    return any(tok in n for tok in ("vl", "vision", "llava", "gemma3", "gemma4", "qwen3.5:4b", "pixtral", "moondream"))


def pick_best_chat_model(installed: list[str], preferred: list[str]) -> str | None:
    """Select the best installed text/chat model, preferring non-vision dedicated chat models when present."""
    if not installed:
        return None
    for pref in preferred:
        for inst in installed:
            if model_matches(inst, pref):
                return norm_model_name(inst)
    # Fall back to first installed model that is not exclusively a VL model, else first installed
    for inst in installed:
        if "vl" not in norm_model_name(inst):
            return norm_model_name(inst)
    return norm_model_name(installed[0])


def pick_best_vision_model(installed: list[str], preferred: list[str]) -> str | None:
    """Select the best installed vision-capable model."""
    if not installed:
        return None
    for pref in preferred:
        for inst in installed:
            if model_matches(inst, pref):
                return norm_model_name(inst)
    for inst in installed:
        if is_vision_model_name(inst):
            return norm_model_name(inst)
    return None


def ensure_model_ready(host: str, target_model: str, *, max_wait_polls: int = 12) -> None:
    """Synchronously unload any different model from Ollama VRAM before loading target_model.

    Prevents VRAM collision / CPU spill / CUDA crashes on 6-8 GB laptop GPUs when alternating
    between article Q&A (e.g. qwen3.5-9b) and Sodor-Yar vision OCR (e.g. gemma4:12b-it-qat).
    """
    base = host.rstrip("/")
    tgt_norm = norm_model_name(target_model)
    try:
        r_ps = requests.get(f"{base}/api/ps", timeout=3)
        if r_ps.status_code != 200:
            return
        loaded = r_ps.json().get("models", [])
        to_unload = [m.get("name", "") for m in loaded if norm_model_name(m.get("name", "")) != tgt_norm]
        if not to_unload:
            return
        for old_name in to_unload:
            if not old_name:
                continue
            requests.post(
                f"{base}/api/chat",
                json={"model": old_name, "keep_alive": 0, "messages": []},
                timeout=20,
            )
        for _ in range(max_wait_polls):
            time.sleep(0.4)
            chk = requests.get(f"{base}/api/ps", timeout=3)
            if chk.status_code == 200 and not any(
                norm_model_name(m.get("name", "")) != tgt_norm for m in chk.json().get("models", [])
            ):
                break
    except Exception:
        pass


async def ensure_model_ready_async(host: str, target_model: str, *, max_wait_polls: int = 12) -> None:
    """Asynchronously unload any different model from Ollama VRAM before loading target_model."""
    base = host.rstrip("/")
    tgt_norm = norm_model_name(target_model)
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            r_ps = await client.get(f"{base}/api/ps", timeout=3.0)
            if r_ps.status_code != 200:
                return
            loaded = r_ps.json().get("models", [])
            to_unload = [m.get("name", "") for m in loaded if norm_model_name(m.get("name", "")) != tgt_norm]
            if not to_unload:
                return
            for old_name in to_unload:
                if not old_name:
                    continue
                await client.post(
                    f"{base}/api/chat",
                    json={"model": old_name, "keep_alive": 0, "messages": []},
                )
            for _ in range(max_wait_polls):
                await asyncio.sleep(0.4)
                chk = await client.get(f"{base}/api/ps", timeout=3.0)
                if chk.status_code == 200 and not any(
                    norm_model_name(m.get("name", "")) != tgt_norm for m in chk.json().get("models", [])
                ):
                    break
    except Exception:
        pass


def fetch_ollama_tags_sync(host: str, *, timeout: float = 2.5) -> tuple[bool, list[str], dict[str, dict[str, Any]]]:
    """Fetch installed Ollama model names and metadata synchronously."""
    try:
        r = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        if r.status_code == 200:
            raw_models = r.json().get("models", [])
            names = [m["name"] for m in raw_models if m.get("name")]
            meta = {m["name"]: m for m in raw_models if m.get("name")}
            return True, names, meta
    except Exception:
        pass
    return False, [], {}
