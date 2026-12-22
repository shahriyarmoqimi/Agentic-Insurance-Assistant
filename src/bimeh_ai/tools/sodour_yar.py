"""Sodour-Yar Mini-Lab: synthetic vehicle card VLM extraction + deterministic cross-field critic."""

from __future__ import annotations

import base64
import re
import time
from pathlib import Path
from typing import Any, Literal

import requests
from pydantic import BaseModel, Field

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import jalali_days_between
from bimeh_ai.core.ollama_utils import (
    ensure_model_ready,
    fetch_ollama_tags_sync,
    pick_best_vision_model,
)
from bimeh_ai.core.persian import normalize_digits, normalize_persian


class VehicleCardFields(BaseModel):
    owner_label: str = Field(default="نمونه آزمایشی")
    plate: str = Field(default="")
    vin: str = Field(default="")
    brand_model: str = Field(default="")
    production_year_jalali: str = Field(default="")
    cylinders: int | None = Field(default=None)
    usage: str = Field(default="")  # شخصی / تاکسی / عمومی / بارکش
    fuel_type: str = Field(default="")
    color: str = Field(default="")
    prior_policy_expiry_jalali: str | None = Field(default=None)
    prior_no_claim_discount_pct: int | None = Field(default=None)
    claimed_usage_on_order: str | None = Field(default=None)


class SodourYarIssue(BaseModel):
    code: str
    severity: Literal["critical", "warning"]
    field: str
    title_fa: str
    detail_fa: str


class SodourYarVerdict(BaseModel):
    case_id: str
    status: Literal["ready_for_issuance", "hold_for_review", "blocked_contradiction"]
    extracted_fields: VehicleCardFields
    issues: list[SodourYarIssue] = Field(default_factory=list)
    latency_ms: float = 0.0
    model_used: str = ""
    mode: Literal["live_vlm", "deterministic_fields"] = "live_vlm"
    fanavaran_ready_payload: dict[str, Any] = Field(default_factory=dict)


# Reference catalog for deterministic cross-field sanity validation (common Iranian vehicles)
_EXPECTED_CYLINDERS: dict[str, set[int]] = {
    "پراید": {4},
    "تیبا": {4},
    "ساینا": {4},
    "کوییک": {4},
    "شاهین": {4},
    "پژو 206": {4},
    "پژو ۲۰۶": {4},
    "پژو 207": {4},
    "پژو پارس": {4},
    "سمند": {4},
    "دنا": {4},
    "تارا": {4},
    "رانا": {4},
    "ماکسیما": {6},
    "تویوتا لندکروزر": {6, 8},
    "هوندا کلیک": {1},
    "پالس": {1},
    "آپاچی": {1},
}

_VIN_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
_CAR_PLATE_RE = re.compile(
    r"^(?:\d{2}\s*[آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]\s*\d{3}\s*(?:ایران)?\s*\d{2}|\d{2}\s*(?:ایران)?\s*\d{3}\s*[آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]\s*\d{2})$"
)
_MOTO_PLATE_RE = re.compile(
    r"^(?:\d{3}\s*[-–\s]\s*\d{3}\s*(?:ایران)?\s*\d{2}|\d{2}\s*(?:ایران)?\s*\d{3}\s*[-–\s]\s*\d{3})$"
)


def validate_vehicle_card_fields(
    case_id: str,
    fields: VehicleCardFields,
    *,
    reference_jalali: str = "1405/09/29",
    latency_ms: float = 0.0,
    model_used: str = "deterministic-critic",
    mode: Literal["live_vlm", "deterministic_fields"] = "deterministic_fields",
) -> SodourYarVerdict:
    """Runs strict pre-issuance logical contradiction checks before hitting Fanavaran issuance desk."""
    issues: list[SodourYarIssue] = []

    # 1. VIN validation (ISO 3779 forbids I, O, Q and requires 17 alphanumeric chars)
    vin_clean = normalize_digits(fields.vin).upper().replace(" ", "").replace("-", "")
    if not vin_clean or not _VIN_RE.match(vin_clean):
        invalid_chars = sorted(set(ch for ch in vin_clean if ch in "IOQ"))
        extra = f" (نویسه‌های غیرمجاز: {', '.join(invalid_chars)})" if invalid_chars else ""
        issues.append(
            SodourYarIssue(
                code="invalid_vin_format",
                severity="critical",
                field="vin",
                title_fa="ساختار VIN نامعتبر است",
                detail_fa=f"شناسه VIN استخراج‌شده «{fields.vin or 'خالی'}» با استاندارد ۱۷ نویسه بدون I/O/Q مطابقت ندارد{extra}.",
            )
        )

    # 2. Plate syntax check (car plate or motorcycle 3+3 plate, visual LTR or RTL token order)
    plate_clean = normalize_persian(normalize_digits(fields.plate)).strip()
    if plate_clean and not (_CAR_PLATE_RE.match(plate_clean) or _MOTO_PLATE_RE.match(plate_clean)):
        issues.append(
            SodourYarIssue(
                code="invalid_plate_format",
                severity="warning",
                field="plate",
                title_fa="الگوی پلاک غیرمتعارف",
                detail_fa=f"پلاک «{fields.plate}» با الگوی استاندارد دو رقم + حرف + سه رقم + ایران XX مطابقت کامل ندارد.",
            )
        )

    # 3. Cylinder vs Vehicle Model cross-check
    model_n = normalize_persian(fields.brand_model)
    for model_key, allowed_cyls in _EXPECTED_CYLINDERS.items():
        if normalize_persian(model_key) in model_n:
            if fields.cylinders is not None and fields.cylinders not in allowed_cyls:
                allowed_txt = " یا ".join(map(str, sorted(allowed_cyls)))
                issues.append(
                    SodourYarIssue(
                        code="cylinder_model_mismatch",
                        severity="critical",
                        field="cylinders",
                        title_fa="تناقض تعداد سیلندر با تیپ خودرو",
                        detail_fa=f"برای «{fields.brand_model}» تعداد سیلندر استاندارد {allowed_txt} است اما روی کارت «{fields.cylinders}» ثبت/خوانده شده است.",
                    )
                )
            break

    # 4. Usage mismatch (card says taxi/commercial, order claims personal!)
    if fields.claimed_usage_on_order and fields.usage:
        card_u = normalize_persian(fields.usage)
        ord_u = normalize_persian(fields.claimed_usage_on_order)
        if card_u != ord_u:
            issues.append(
                SodourYarIssue(
                    code="usage_mismatch",
                    severity="critical",
                    field="usage",
                    title_fa="مغایرت کاربری کارت ماشین با سفارش صدور",
                    detail_fa=f"کاربری درج‌شده روی سند «{fields.usage}» است اما در سفارش صدور «{fields.claimed_usage_on_order}» انتخاب شده که مستقیماً نرخ حق‌بیمه را تغییر می‌دهد.",
                )
            )

    # 5. Production year sanity check
    yr_str = normalize_digits(fields.production_year_jalali).strip()
    if yr_str.isdigit():
        yr_num = int(yr_str)
        cur_yr = int(reference_jalali.split("/")[0])
        if yr_num > cur_yr + 1 or yr_num < 1350:
            issues.append(
                SodourYarIssue(
                    code="impossible_production_year",
                    severity="critical",
                    field="production_year_jalali",
                    title_fa="سال ساخت خارج از بازه منطقی",
                    detail_fa=f"سال ساخت «{yr_num}» با تاریخ جاری {reference_jalali} ناسازگار است.",
                )
            )

    # 6. Prior policy lapse & no-claim discount sanity
    if fields.prior_policy_expiry_jalali:
        exp_clean = normalize_digits(fields.prior_policy_expiry_jalali).strip()
        if not re.match(r"^1[34]\d{2}/\d{2}/\d{2}$", exp_clean):
            issues.append(
                SodourYarIssue(
                    code="invalid_expiry_date_format",
                    severity="warning",
                    field="prior_policy_expiry_jalali",
                    title_fa="قالب تاریخ انقضا نیازمند بازبینی",
                    detail_fa=f"تاریخ استخراج‌شده «{fields.prior_policy_expiry_jalali}» قالب شمسی استاندارد (YYYY/MM/DD) ندارد.",
                )
            )
        else:
            try:
                gap_days = jalali_days_between(exp_clean, reference_jalali)
                if gap_days > 0:
                    issues.append(
                        SodourYarIssue(
                            code="prior_policy_lapsed",
                            severity="warning",
                            field="prior_policy_expiry_jalali",
                            title_fa=f"وقفه بیمه‌ای ({gap_days} روز دیرکرد)",
                            detail_fa="بیمه‌نامه قبلی منقضی شده است؛ پیش از ارسال به میز صدور فناوران، محاسبه جریمه دیرکرد و بررسی وضعیت طرح بخشودگی الزامی است.",
                        )
                    )
            except Exception:
                issues.append(
                    SodourYarIssue(
                        code="invalid_expiry_date_format",
                        severity="warning",
                        field="prior_policy_expiry_jalali",
                        title_fa="تاریخ انقضای نامعتبر",
                        detail_fa=f"تاریخ استخراج‌شده «{fields.prior_policy_expiry_jalali}» در تقویم شمسی قابل تفسیر نبود.",
                    )
                )

    if fields.prior_no_claim_discount_pct is not None:
        d = fields.prior_no_claim_discount_pct
        if d < 0 or d > 70 or d % 5 != 0:
            issues.append(
                SodourYarIssue(
                    code="invalid_discount_tier",
                    severity="critical",
                    field="prior_no_claim_discount_pct",
                    title_fa="پله تخفیف عدم خسارت نامعتبر",
                    detail_fa=f"درصد تخفیف «{d}٪» با پله‌های مجاز بیمه مرکزی (ضرایب ۵٪ تا سقف ۷۰٪) سازگار نیست.",
                )
            )

    has_crit = any(i.severity == "critical" for i in issues)
    status: Literal["ready_for_issuance", "hold_for_review", "blocked_contradiction"] = (
        "blocked_contradiction" if has_crit else ("hold_for_review" if issues else "ready_for_issuance")
    )

    payload = {
        "schemaVersion": "1.0",
        "source": "sodour-yar-sidecar",
        "targetSystem": "fanavaran_pre_issuance_gate",
        "canAutoProceed": status == "ready_for_issuance",
        "vehicle": {
            "vin": vin_clean,
            "plate": plate_clean,
            "model": fields.brand_model,
            "productionYearJalali": yr_str,
            "cylinders": fields.cylinders,
            "usage": fields.usage,
            "fuelType": fields.fuel_type,
            "color": fields.color,
        },
        "riskFlags": [i.code for i in issues],
        "referenceDateJalali": reference_jalali,
    }

    return SodourYarVerdict(
        case_id=case_id,
        status=status,
        extracted_fields=fields,
        issues=issues,
        latency_ms=round(latency_ms, 2),
        model_used=model_used,
        mode=mode,
        fanavaran_ready_payload=payload,
    )


def _extract_json_block(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    return cleaned[s : e + 1] if (s != -1 and e != -1 and e > s) else cleaned


def extract_card_with_ollama_vlm(
    image_path: Path,
    *,
    case_id: str,
    claimed_usage_on_order: str | None = None,
    reference_jalali: str = "1405/09/29",
    ollama_host: str | None = None,
    model: str | None = None,
) -> SodourYarVerdict:
    """Runs real local vision OCR via Ollama (defaulting to settings.ollama_vision_model) and validates deterministically."""
    host = (ollama_host or settings.ollama_host).rstrip("/")
    mdl = (model or "").strip()
    if not mdl:
        ok_tags, installed, _ = fetch_ollama_tags_sync(host, timeout=2.5)
        mdl = (
            pick_best_vision_model(
                installed,
                [settings.ollama_vision_model, "gemma4:12b-it-qat", "qwen2.5vl:7b", "qwen3.5:4b", settings.ollama_benchmark_model],
            )
            if ok_tags
            else None
        ) or settings.ollama_vision_model
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

    prompt = (
        "Read EVERY printed field on this SYNTHETIC Iranian vehicle card image and return ONLY a single valid JSON object "
        "with these exact keys (do NOT copy placeholder text, do NOT fix contradictions, read numbers carefully as ASCII integers/digits, keep Persian values in Persian):\n"
        "plate (string: plate inside white box), "
        "vin (string: 17-char uppercase Latin+digit code printed under ISO 3779 label, keep exact O/0/Q characters), "
        "brand_model (string: under تیپ و مدل وسیله نقلیه), "
        "production_year_jalali (string: 4-digit year under سال ساخت), "
        "cylinders (integer: exact digit printed under تعداد سیلندر), "
        "usage (string: under کاربری روی سند), "
        "fuel_type (string: under نوع سوخت), "
        "color (string: under رنگ بدنه), "
        "prior_policy_expiry_jalali (string: YYYY/MM/DD under انقضای بیمه‌نامه قبلی), "
        "prior_no_claim_discount_pct (integer: exact percent number under تخفیف عدم خسارت, without %)."
    )
    payload: dict[str, Any] = {
        "model": mdl,
        "stream": False,
        "format": "json",
        "keep_alive": settings.ollama_keep_alive,
        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 512, "repeat_penalty": 1.1},
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
    }
    if settings.ollama_vlm_think is not None:
        payload["think"] = settings.ollama_vlm_think
    ensure_model_ready(host, mdl)
    t0 = time.perf_counter()
    resp = requests.post(f"{host}/api/chat", json=payload, timeout=settings.ollama_timeout_sec)
    if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
        payload.pop("think")
        resp = requests.post(f"{host}/api/chat", json=payload, timeout=settings.ollama_timeout_sec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama VLM HTTP {resp.status_code}: {resp.text[:250]}")

    raw_content = resp.json().get("message", {}).get("content", "")
    extracted = VehicleCardFields.model_validate_json(_extract_json_block(raw_content))
    if claimed_usage_on_order:
        extracted.claimed_usage_on_order = claimed_usage_on_order

    return validate_vehicle_card_fields(
        case_id=case_id,
        fields=extracted,
        reference_jalali=reference_jalali,
        latency_ms=elapsed_ms,
        model_used=mdl,
        mode="live_vlm",
    )
