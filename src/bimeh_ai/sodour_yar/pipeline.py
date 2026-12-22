"""End-to-end Sodor-Yar two-sided extraction and 9-rule pre-issuance audit orchestration."""

from __future__ import annotations

import time
from typing import Any

from bimeh_ai.sodour_yar.normalizer import normalize_extracted_card
from bimeh_ai.sodour_yar.preprocessor import preprocess_card_pair
from bimeh_ai.sodour_yar.rule_engine import _default_jalali_year, evaluate_pre_issuance
from bimeh_ai.sodour_yar.schemas import (
    AuditResponse,
    DeclaredPolicyForm,
    ExtractedVehicleCard,
    TimingBreakdown,
)
from bimeh_ai.sodour_yar.vlm_extractor import extract_card_pair_raw


def _build_fanavaran_payload(
    verdict: str,
    card: ExtractedVehicleCard,
    discrepancy_codes: list[str],
    year_now: int,
) -> dict[str, Any]:
    return {
        "schemaVersion": "2.1",
        "source": "sodor-yar-sidecar",
        "targetSystem": "fanavaran_pre_issuance_gate",
        "canAutoProceed": verdict == "PASS",
        "verdict": verdict,
        "vehicle": {
            "isReadable": card.is_readable,
            "frontReadable": card.front_readable,
            "backReadable": card.back_readable,
            "plate": card.plate.format_display() or card.plate.format_raw(),
            "plateParts": card.plate.model_dump(),
            "vin": card.vin,
            "vehicleType": card.vehicle_type,
            "system": card.system,
            "tip": card.tip,
            "modelYearJalali": card.model_year,
            "capacity": card.capacity,
            "fuel": card.fuel,
            "color": card.color,
            "engineNumber": card.engine_number,
            "chassisNumber": card.chassis_number,
            "cabinNumber": card.cabin_number,
            "serialNumber": card.serial_number,
        },
        "riskFlags": discrepancy_codes,
        "referenceJalaliYear": year_now,
    }


async def extract_only(
    front_image_bytes: bytes,
    back_image_bytes: bytes,
    *,
    model: str | None = None,
) -> tuple[ExtractedVehicleCard, TimingBreakdown, str]:
    """Preprocess front/back pair, extract fields via VLM, and normalize into canonical schema."""
    t0 = time.perf_counter()
    front_b64, back_b64, preprocess_ms = preprocess_card_pair(front_image_bytes, back_image_bytes)
    raw_res = await extract_card_pair_raw(front_b64, back_b64, model=model)
    if len(raw_res) == 3:
        raw_card, vlm_ms, model_used = raw_res
    else:  # pragma: no cover - test shim
        raw_card, vlm_ms = raw_res  # type: ignore[misc]
        model_used = model or ""
    card = normalize_extracted_card(raw_card)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    timing = TimingBreakdown(
        preprocess_ms=preprocess_ms,
        vlm_ms=vlm_ms,
        rules_ms=0.0,
        total_ms=total_ms,
    )
    return card, timing, model_used


def evaluate_existing_card(
    card: ExtractedVehicleCard,
    form: DeclaredPolicyForm,
    *,
    current_jalali_year: int | None = None,
) -> AuditResponse:
    """Re-run the 9 deterministic rules on already-extracted/edited card fields (zero GPU cost)."""
    t0 = time.perf_counter()
    year_now = current_jalali_year or _default_jalali_year()
    verdict, discrepancies = evaluate_pre_issuance(card, form, current_jalali_year=year_now)
    rules_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AuditResponse(
        verdict=verdict,
        extracted_card=card,
        discrepancies=discrepancies,
        timing=TimingBreakdown(preprocess_ms=0.0, vlm_ms=0.0, rules_ms=rules_ms, total_ms=rules_ms),
        model_used="deterministic-9-rules",
        mode="deterministic_fields",
        reference_jalali_year=year_now,
        fanavaran_ready_payload=_build_fanavaran_payload(
            verdict, card, [d.code for d in discrepancies], year_now
        ),
    )


async def run_audit(
    front_image_bytes: bytes,
    back_image_bytes: bytes,
    form: DeclaredPolicyForm,
    *,
    model: str | None = None,
    current_jalali_year: int | None = None,
) -> AuditResponse:
    """Run full two-sided pre-issuance audit: preprocess -> VLM extract -> normalize -> 9 rules."""
    t0 = time.perf_counter()
    year_now = current_jalali_year or _default_jalali_year()
    front_b64, back_b64, preprocess_ms = preprocess_card_pair(front_image_bytes, back_image_bytes)
    raw_res = await extract_card_pair_raw(front_b64, back_b64, model=model)
    if len(raw_res) == 3:
        raw_card, vlm_ms, model_used = raw_res
    else:  # pragma: no cover - test shim
        raw_card, vlm_ms = raw_res  # type: ignore[misc]
        model_used = model or ""

    t_rules = time.perf_counter()
    card = normalize_extracted_card(raw_card)
    verdict, discrepancies = evaluate_pre_issuance(card, form, current_jalali_year=year_now)
    rules_ms = round((time.perf_counter() - t_rules) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AuditResponse(
        verdict=verdict,
        extracted_card=card,
        discrepancies=discrepancies,
        timing=TimingBreakdown(
            preprocess_ms=preprocess_ms,
            vlm_ms=vlm_ms,
            rules_ms=rules_ms,
            total_ms=total_ms,
        ),
        model_used=model_used,
        mode="live_vlm",
        reference_jalali_year=year_now,
        fanavaran_ready_payload=_build_fanavaran_payload(
            verdict, card, [d.code for d in discrepancies], year_now
        ),
    )
