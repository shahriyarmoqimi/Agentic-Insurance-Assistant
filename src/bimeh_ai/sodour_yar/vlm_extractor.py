"""Model-agnostic local Ollama VLM client for two-sided Iranian smart vehicle card OCR."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from bimeh_ai.config import settings
from bimeh_ai.core.ollama_utils import (
    ensure_model_ready_async,
    model_matches,
    pick_best_vision_model,
)

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

FRONT_CARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "detected_side": {"type": "string", "enum": ["front", "back", "unknown"]},
        "is_readable": {"type": "boolean"},
        "plate_raw_ltr": {"type": ["string", "null"]},
        "plate": {
            "type": "object",
            "properties": {
                "two_digits": {"type": ["string", "null"]},
                "letter": {"type": ["string", "null"]},
                "three_digits": {"type": ["string", "null"]},
                "iran_code": {"type": ["string", "null"]},
            },
            "required": ["two_digits", "letter", "three_digits", "iran_code"],
        },
        "vin": {"type": ["string", "null"]},
    },
    "required": ["detected_side", "is_readable", "plate_raw_ltr", "plate", "vin"],
}

FRONT_EXTRACTION_PROMPT = (
    "Inspect this Iranian smart vehicle registration card (کارت شناسایی وسیله نقلیه) image "
    "and extract fields strictly according to the JSON schema.\n"
    "Side detection:\n"
    "- Set detected_side='front' if the image shows the NAJA header, owner lines, «شماره پلاک:» and license plate.\n"
    "- Set detected_side='back' if the image shows the EMV smart chip, vertical barcode, and 10-row specs table (نوع/سیستم/تیپ/مدل...).\n"
    "- Otherwise set detected_side='unknown'.\n"
    "Fields to extract from the FRONT card:\n"
    "- plate_raw_ltr: transcribe ALL 4 groups from the license plate box under «شماره پلاک:» strictly LEFT TO RIGHT "
    "(2 digits directly right of the blue I.R. IRAN strip, single Persian letter, 3 middle digits, 2 digits directly under «ایران»). "
    "Plate digits are printed in Persian numerals (۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹); transcribe every digit to ASCII 0-9 "
    "(pay close attention to ۲ vs ۳, ۴ vs ۶, ۷ vs ۸, and never skip ۱).\n"
    "- plate: split plate_raw_ltr into two_digits, letter (in Persian), three_digits, iran_code (ASCII digits 0-9). NEVER copy digits from VIN.\n"
    "- vin: exact 17-character alphanumeric code after «VIN:» on the middle-left.\n"
    "Rules:\n"
    "1) IGNORE owner personal info (owner name, national ID, father name) completely.\n"
    "2) Output ASCII digits (0-9) for all numbers (including Persian numerals ۰۱۲۳۴۵۶۷۸۹ on the plate); keep plate letter in Persian.\n"
    "3) Set is_readable=false and return null for unreadable fields if the image is too blurry/glared to read; NEVER guess characters.\n"
    "4) Return valid JSON only."
)

BACK_CARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "detected_side": {"type": "string", "enum": ["front", "back", "unknown"]},
        "is_readable": {"type": "boolean"},
        "vehicle_type": {"type": ["string", "null"]},
        "system": {"type": ["string", "null"]},
        "tip": {"type": ["string", "null"]},
        "model_year": {"type": ["integer", "null"]},
        "capacity": {"type": ["string", "null"]},
        "fuel": {"type": ["string", "null"]},
        "color": {"type": ["string", "null"]},
        "engine_number": {"type": ["string", "null"]},
        "chassis_number": {"type": ["string", "null"]},
        "cabin_number": {"type": ["string", "null"]},
        "serial_number": {"type": ["string", "null"]},
    },
    "required": [
        "detected_side",
        "is_readable",
        "vehicle_type",
        "system",
        "tip",
        "model_year",
        "capacity",
        "fuel",
        "color",
        "engine_number",
        "chassis_number",
        "cabin_number",
        "serial_number",
    ],
}

BACK_EXTRACTION_PROMPT = (
    "Inspect this Iranian smart vehicle registration card image and extract technical specs "
    "strictly according to the JSON schema.\n"
    "Side detection:\n"
    "- Set detected_side='back' if the image shows the EMV smart chip, vertical barcode, and 10-row RTL specs table.\n"
    "- Set detected_side='front' if the image shows the NAJA header, owner lines, and 4-box license plate.\n"
    "- Otherwise set detected_side='unknown'.\n"
    "Exact top-to-bottom table rows on the BACK card (each Persian label has its value directly to its left):\n"
    "1) «نوع:» -> vehicle_type (e.g. سواری-هاچ بک, سواری, وانت, کامیون, اتوبوس)\n"
    "2) «سیستم:» -> system (manufacturer/brand, e.g. پژو, سایپا, ایران خودرو)\n"
    "3) «تیپ:» -> tip (model/trim code, e.g. 206TU3, 111SE, 207)\n"
    "4) «مدل:» -> model_year (4-digit Jalali year as integer, e.g. 1396, 1401)\n"
    "5) «ظرفیت:» -> capacity (e.g. جمعا 5 نفر)\n"
    "6) «سوخت:» -> fuel (e.g. بنزین, دوگانه سوز, گازوئیل)\n"
    "7) «رنگ:» -> color (e.g. سفید روغنی, زرد)\n"
    "8) «موتور:» -> engine_number (alphanumeric code)\n"
    "9) «شاسی:» -> chassis_number (17-character alphanumeric VIN)\n"
    "10) «اتاق:» -> cabin_number (often '-' for passenger cars)\n"
    "Also extract:\n"
    "- serial_number: 11-digit number printed vertically next to «شماره مسلسل:» on the left edge.\n"
    "Rules:\n"
    "1) Use ASCII digits (0-9) for all numbers; keep Persian text values in Persian.\n"
    "2) Set is_readable=false and return null for unreadable fields if the image is too blurry/glared to read; NEVER guess.\n"
    "3) Return valid JSON only."
)


def _parse_json_content(content: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            parsed = json.loads(text[s : e + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("VLM response JSON must be an object.")
    return parsed


def _preferred_vision_models() -> list[str]:
    return [
        settings.ollama_vision_model,
        "gemma4:12b-it-qat",
        "qwen2.5vl:7b",
        "qwen3.5:4b",
        settings.ollama_benchmark_model,
    ]


async def resolve_active_vision_model(requested: str | None = None) -> str:
    """Resolve the active vision model, falling back to installed vision models on this host."""
    if requested and requested.strip():
        return requested.strip()
    url = f"{settings.ollama_host.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                installed = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                best = pick_best_vision_model(installed, _preferred_vision_models())
                if best:
                    return best
    except Exception:
        pass
    return settings.ollama_vision_model


async def _call_vlm(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    image_b64: str,
    prompt: str,
    schema: dict[str, Any],
    *,
    num_predict: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "keep_alive": settings.ollama_keep_alive,
        "format": schema,
        "options": {
            "temperature": 0,
            "num_ctx": 2048,
            "num_predict": num_predict,
        },
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
    }
    if settings.ollama_vlm_think is not None:
        payload["think"] = settings.ollama_vlm_think
    response = await client.post(url, json=payload)
    if response.status_code == 400 and "think" in payload and "think" in response.text.lower():
        payload.pop("think")
        response = await client.post(url, json=payload)
    response.raise_for_status()
    body = response.json()
    content = body.get("message", {}).get("content", "{}")
    return _parse_json_content(content)


_CANONICAL_LTR_PLATE_RE = re.compile(r"^\s*(\d{2})\s*[-\s/]*([^\d\s\-/_]+)[-\s/]*(\d{3})\s*[-\s/]*(\d{2})\s*$")
_BIDI_REVERSED_PLATE_RE = re.compile(r"^\s*(\d{3})\s*[-\s/]*([^\d\s\-/_]+)[-\s/]*(\d{2})\s*[-\s/]*(\d{2})\s*$")
_FULL_RTL_PLATE_RE = re.compile(r"^\s*(\d{2})\s+[-\s/]*(\d{3})\s*[-\s/]*([^\d\s\-/_]+)[-\s/]*(\d{2})\s*$")
_IRAN_LEFT_PLATE_RE = re.compile(r"^\s*(\d{2})\s+[-\s/]*(\d{2})\s*[-\s/]*([^\d\s\-/_]+)[-\s/]*(\d{3})\s*$")


def _resolve_front_plate(front_raw: dict[str, Any]) -> Any:
    """Resolve front license plate from landmark-anchored fields or legacy/BiDi plate_raw_ltr."""
    if any(k in front_raw for k in ("plate_left_of_letter", "plate_letter", "plate_right_of_letter", "plate_iran_box_right")):
        left = re.sub(r"\D", "", str(front_raw.get("plate_left_of_letter") or "").translate(_DIGIT_TRANS)) or None
        letter = front_raw.get("plate_letter")
        right = re.sub(r"\D", "", str(front_raw.get("plate_right_of_letter") or "").translate(_DIGIT_TRANS)) or None
        iran = re.sub(r"\D", "", str(front_raw.get("plate_iran_box_right") or "").translate(_DIGIT_TRANS)) or None
        if left and right and len(left) == 3 and len(right) == 2:
            left, right = right, left
        return {"two_digits": left, "letter": letter, "three_digits": right, "iran_code": iran}

    raw_ltr = str(front_raw.get("plate_raw_ltr") or "").strip()
    if raw_ltr:
        cleaned_ltr = raw_ltr.translate(_DIGIT_TRANS).replace("\u200c", " ")
        cleaned_ltr = re.sub(r"(ایران|iran|ir)", " ", cleaned_ltr, flags=re.IGNORECASE).strip()
        match = _CANONICAL_LTR_PLATE_RE.match(cleaned_ltr)
        if match:
            two_d, letter, three_d, iran_c = match.groups()
            return {"two_digits": two_d, "letter": letter, "three_digits": three_d, "iran_code": iran_c}
        rev = _BIDI_REVERSED_PLATE_RE.match(cleaned_ltr)
        if rev:
            three_d, letter, two_d, iran_c = rev.groups()
            return {"two_digits": two_d, "letter": letter, "three_digits": three_d, "iran_code": iran_c}
        full_rtl = _FULL_RTL_PLATE_RE.match(cleaned_ltr)
        if full_rtl:
            iran_c, three_d, letter, two_d = full_rtl.groups()
            return {"two_digits": two_d, "letter": letter, "three_digits": three_d, "iran_code": iran_c}
        iran_left = _IRAN_LEFT_PLATE_RE.match(cleaned_ltr)
        if iran_left:
            iran_c, two_d, letter, three_d = iran_left.groups()
            return {"two_digits": two_d, "letter": letter, "three_digits": three_d, "iran_code": iran_c}
    plate_val = front_raw.get("plate")
    if isinstance(plate_val, dict):
        has_all = all(plate_val.get(k) for k in ("two_digits", "letter", "three_digits", "iran_code"))
        if not has_all and raw_ltr:
            return raw_ltr
    return plate_val


async def extract_card_pair_raw(
    front_b64: str,
    back_b64: str,
    *,
    model: str | None = None,
) -> tuple[dict[str, Any], float, str]:
    """Call local Ollama VLM for front & back images (with swap guard & VRAM swap) and merge fields."""
    target_model = await resolve_active_vision_model(model)
    host = settings.ollama_host.rstrip("/")

    # Unload any competing chat model (e.g. qwen3.5-9b) so VRAM serves the VLM cleanly.
    await ensure_model_ready_async(host, target_model)

    url = f"{host}/api/chat"
    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=settings.ollama_timeout_sec) as client:
        front_raw = await _call_vlm(client, url, target_model, front_b64, FRONT_EXTRACTION_PROMPT, FRONT_CARD_SCHEMA, num_predict=220)
        back_raw = await _call_vlm(client, url, target_model, back_b64, BACK_EXTRACTION_PROMPT, BACK_CARD_SCHEMA, num_predict=360)

        # Swap Guard: if user uploaded front/back reversed, transparently re-run with matching prompts
        if front_raw.get("detected_side") == "back" and back_raw.get("detected_side") == "front":
            front_b64, back_b64 = back_b64, front_b64
            front_raw = await _call_vlm(
                client, url, target_model, front_b64, FRONT_EXTRACTION_PROMPT, FRONT_CARD_SCHEMA, num_predict=220
            )
            back_raw = await _call_vlm(
                client, url, target_model, back_b64, BACK_EXTRACTION_PROMPT, BACK_CARD_SCHEMA, num_predict=360
            )

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    front_readable = bool(front_raw.get("is_readable", True))
    back_readable = bool(back_raw.get("is_readable", True))
    merged: dict[str, Any] = {
        "front_readable": front_readable,
        "back_readable": back_readable,
        "is_readable": front_readable and back_readable,
        "plate": _resolve_front_plate(front_raw),
        "vin": front_raw.get("vin"),
        "vehicle_type": back_raw.get("vehicle_type"),
        "system": back_raw.get("system"),
        "tip": back_raw.get("tip"),
        "model_year": back_raw.get("model_year"),
        "capacity": back_raw.get("capacity"),
        "fuel": back_raw.get("fuel"),
        "color": back_raw.get("color"),
        "engine_number": back_raw.get("engine_number"),
        "chassis_number": back_raw.get("chassis_number"),
        "cabin_number": back_raw.get("cabin_number"),
        "serial_number": back_raw.get("serial_number"),
    }
    return merged, elapsed_ms, target_model


async def check_ollama_health() -> dict[str, Any]:
    """Verify Ollama reachability and whether the configured VLM model (default gemma4:12b-it-qat) is installed."""
    url = f"{settings.ollama_host.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            models = [m.get("name", "") for m in response.json().get("models", []) if m.get("name")]
            resolved = pick_best_vision_model(models, _preferred_vision_models())
            return {
                "reachable": True,
                "configured_model": settings.ollama_vision_model,
                "active_model": resolved or settings.ollama_vision_model,
                "model_available": bool(
                    any(model_matches(m, settings.ollama_vision_model) for m in models) or resolved
                ),
                "installed_models": models,
            }
    except Exception as exc:
        return {
            "reachable": False,
            "configured_model": settings.ollama_vision_model,
            "active_model": settings.ollama_vision_model,
            "model_available": False,
            "error": str(exc),
        }
