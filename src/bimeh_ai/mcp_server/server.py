"""Real FastMCP Server exposing 11 typed bimeh.* tools for agent orchestration, Sodor-Yar OCR/audit & .NET integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer  # mcp >= 2.0
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as _MCPServer  # mcp < 2.0

from bimeh_ai.auditor.conflict_graph import audit_single_draft
from bimeh_ai.config import settings
from bimeh_ai.core.jalali import today_jalali_pair
from bimeh_ai.core.pii import redact_iranian_pii
from bimeh_ai.retrieval.hybrid_index import HybridIndex
from bimeh_ai.retrieval.temporal_registry import load_temporal_registry
from bimeh_ai.sodour_yar.pipeline import extract_only, run_audit
from bimeh_ai.sodour_yar.schemas import DeclaredPolicyForm, ExtractResponse, PlateParts
from bimeh_ai.sodour_yar.vlm_extractor import check_ollama_health
from bimeh_ai.tools.installment_calc import calculate_installment_plan
from bimeh_ai.tools.jsonld_builder import validate_jsonld
from bimeh_ai.tools.penalty_calc import PenaltyCalculationInput, calculate_delay_penalty
from bimeh_ai.tools.sodour_yar import VehicleCardFields, validate_vehicle_card_fields

mcp = _MCPServer("bimeh-sovereign-ai-tools")

_INDEX: HybridIndex | None = None


def _get_index() -> HybridIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = HybridIndex()
        _INDEX.load()
    return _INDEX


@mcp.tool(name="bimeh.calc_delay_penalty")
def tool_calc_delay_penalty(
    domain: str,
    vehicle_class: str = "other_4_cyl",
    days_uninsured: int = 365,
    reference_jalali: str = "",
    policy_term: str = "annual",
    was_in_parking: bool = False,
) -> dict[str, Any]:
    """Calculates exact Iranian third-party or motorcycle delay penalty and active amnesty discount (365-day cap)."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    res = calculate_delay_penalty(
        PenaltyCalculationInput(
            domain="motorcycle" if domain == "motorcycle" else "car_thirdparty",
            vehicle_class=vehicle_class,
            days_uninsured=days_uninsured,
            reference_jalali=reference_jalali or ref_j,
            policy_term="short_term" if policy_term == "short_term" else "annual",
            was_in_parking=was_in_parking,
        )
    )
    return res.model_dump()


@mcp.tool(name="bimeh.verify_amnesty_window")
def tool_verify_amnesty(domain: str = "car_thirdparty", reference_jalali: str = "") -> dict[str, Any]:
    """Checks live Jalali status (upcoming / active / expired) for third-party amnesty campaigns."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    status = load_temporal_registry().evaluate_amnesty(domain, reference_jalali or ref_j)
    return status.to_dict() if status else {"state": "none"}


@mcp.tool(name="bimeh.calc_installment_plan")
def tool_calc_installment(
    total_premium_toman: int,
    months: int = 6,
    down_payment_pct: float = 0.0,
    start_jalali: str = "",
) -> dict[str, Any]:
    """Computes an installment schedule for insurance policies."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return calculate_installment_plan(
        total_premium_toman=total_premium_toman,
        months=months,
        down_payment_pct=down_payment_pct,
        start_jalali=start_jalali or ref_j,
    ).model_dump()


@mcp.tool(name="bimeh.search_mag_hybrid")
def tool_search_mag(query: str, domain_scope: str = "general", top_k: int = 4) -> list[dict[str, Any]]:
    """Searches public bimeh.com/mag corpus using Hybrid BM25 + Dense E5 + RRF fusion."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    hits = _get_index().search(
        query,
        domain_scope=domain_scope,
        reference_jalali=ref_j,
        mode="hybrid",
        top_k=min(max(top_k, 1), 8),
        use_dense_encoder=False,
    )
    return [h.to_dict() for h in hits]


@mcp.tool(name="bimeh.audit_article_draft")
def tool_audit_draft(title: str, content: str, reference_jalali: str = "") -> dict[str, Any]:
    """Audits ANY unseen Persian insurance article draft for contradictions, stale rates, unit outliers, and GEO readiness."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return audit_single_draft(title, content, reference_jalali=reference_jalali or ref_j)


@mcp.tool(name="bimeh.redact_iranian_pii")
def tool_redact_pii(text: str) -> dict[str, Any]:
    """Detects and masks Iranian National IDs (Mod-11), mobile numbers, plates, Sheba IBANs, cards, and emails."""
    r = redact_iranian_pii(text)
    return {"had_pii": r.had_pii, "redacted_text": r.redacted_text, "findings": r.findings}


@mcp.tool(name="bimeh.validate_jsonld")
def tool_validate_jsonld(jsonld_str: str) -> dict[str, Any]:
    """Validates Schema.org FAQPage/Article JSON-LD and checks for prompt leaks or non-HTTPS URLs."""
    try:
        doc = json.loads(jsonld_str)
    except Exception as exc:
        return {"valid": False, "errors": [f"invalid_json:{exc}"]}
    ok, errs = validate_jsonld(doc)
    return {"valid": ok, "errors": errs}


@mcp.tool(name="bimeh.sodour_yar_validate_card")
def tool_sodour_yar_validate(fields_json: str, reference_jalali: str = "") -> dict[str, Any]:
    """Validates extracted vehicle-card JSON fields before Fanavaran issuance (VIN, plate, cylinders, usage, discount)."""
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    fields = VehicleCardFields.model_validate_json(fields_json)
    return validate_vehicle_card_fields(
        case_id="mcp_call",
        fields=fields,
        reference_jalali=reference_jalali or ref_j,
    ).model_dump()


def _load_image_file(image_path: str) -> bytes:
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    max_bytes = settings.sodour_yar_max_upload_mb * 1024 * 1024
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"Image file is empty: {image_path}")
    if size > max_bytes:
        raise ValueError(f"Image file exceeds {settings.sodour_yar_max_upload_mb} MB limit: {image_path}")
    return path.read_bytes()


@mcp.tool(name="bimeh.sodour_yar_health")
async def tool_sodour_yar_health() -> dict[str, Any]:
    """Check Sodor-Yar readiness, configured Jalali year, and local Ollama VLM availability."""
    ollama_status = await check_ollama_health()
    ready = bool(ollama_status.get("reachable") and ollama_status.get("model_available"))
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return {
        "status": "ok" if ready else "degraded",
        "service": "sodor-yar",
        "current_jalali_year": int(ref_j.split("/")[0]),
        "ollama": ollama_status,
    }


@mcp.tool(name="bimeh.sodour_yar_extract_card")
async def tool_sodour_yar_extract(front_image_path: str, back_image_path: str) -> dict[str, Any]:
    """Extract and normalize structured plate & specs from front and back Iranian smart vehicle card images."""
    front_bytes = _load_image_file(front_image_path)
    back_bytes = _load_image_file(back_image_path)
    card, timing, model_used = await extract_only(front_bytes, back_bytes)
    return ExtractResponse(extracted_card=card, timing=timing, model_used=model_used).model_dump()


@mcp.tool(name="bimeh.sodour_yar_audit_pre_issuance")
async def tool_sodour_yar_audit(
    front_image_path: str,
    back_image_path: str,
    declared_plate_two_digits: str,
    declared_plate_letter: str,
    declared_plate_three_digits: str,
    declared_plate_iran_code: str,
    declared_usage: str,
    declared_model_year: int,
    declared_vehicle_type: str,
    declared_discount_years: int,
    declared_discount_percent: int,
    has_previous_policy_transfer: bool = False,
) -> dict[str, Any]:
    """Run a full 9-rule motor insurance pre-issuance audit comparing front/back card images against applicant form."""
    front_bytes = _load_image_file(front_image_path)
    back_bytes = _load_image_file(back_image_path)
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
    response = await run_audit(front_bytes, back_bytes, form)
    return response.model_dump()


if __name__ == "__main__":
    mcp.run()
