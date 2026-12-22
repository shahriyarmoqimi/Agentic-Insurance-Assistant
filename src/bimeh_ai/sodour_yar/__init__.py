"""Sodor-Yar: Offline-first Iranian motor insurance pre-issuance audit engine.

Separates perception (model-agnostic local Ollama VLM defaulting to gemma4:12b-it-qat with
JSON-schema constrained decoding) from decision-making (a deterministic 9-rule Python engine)
so every PASS, FLAG_FOR_REVIEW, or REJECT verdict is auditable, reproducible, and sovereign.
"""

from bimeh_ai.sodour_yar.card_renderer import (
    render_back_card_bytes,
    render_front_card_bytes,
    render_vehicle_card_pair,
    render_vehicle_card_pair_bytes,
)
from bimeh_ai.sodour_yar.pipeline import extract_only, run_audit
from bimeh_ai.sodour_yar.rule_engine import evaluate_pre_issuance
from bimeh_ai.sodour_yar.schemas import (
    AuditResponse,
    CardGenerateRequest,
    CardGenerateResponse,
    DeclaredPolicyForm,
    DiscrepancyItem,
    ExtractedVehicleCard,
    ExtractResponse,
    PlateParts,
    TimingBreakdown,
)

__all__ = [
    "AuditResponse",
    "CardGenerateRequest",
    "CardGenerateResponse",
    "DeclaredPolicyForm",
    "DiscrepancyItem",
    "ExtractedVehicleCard",
    "ExtractResponse",
    "PlateParts",
    "TimingBreakdown",
    "evaluate_pre_issuance",
    "extract_only",
    "render_back_card_bytes",
    "render_front_card_bytes",
    "render_vehicle_card_pair",
    "render_vehicle_card_pair_bytes",
    "run_audit",
]
