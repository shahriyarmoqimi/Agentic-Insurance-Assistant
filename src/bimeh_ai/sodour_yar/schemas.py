"""Pydantic schemas for Sodor-Yar 4-part Iranian plate pre-issuance auditing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
Verdict = Literal["PASS", "FLAG_FOR_REVIEW", "REJECT"]


class PlateParts(BaseModel):
    two_digits: str | None = None
    letter: str | None = None
    three_digits: str | None = None
    iran_code: str | None = None

    def is_complete(self) -> bool:
        return all([self.two_digits, self.letter, self.three_digits, self.iran_code])

    def as_tuple(self) -> tuple[str | None, str | None, str | None, str | None]:
        return (self.two_digits, self.letter, self.three_digits, self.iran_code)

    def format_display(self) -> str | None:
        if not self.is_complete():
            return None
        return f"{self.two_digits}-{self.letter}-{self.three_digits}-IR{self.iran_code}"

    def format_raw(self) -> str:
        return f"{self.two_digits or ''}-{self.letter or ''}-{self.three_digits or ''}-IR{self.iran_code or ''}"


class ExtractedVehicleCard(BaseModel):
    is_readable: bool = True
    front_readable: bool = True
    back_readable: bool = True
    plate: PlateParts = Field(default_factory=PlateParts)
    vin: str | None = None
    vehicle_type: str | None = None
    system: str | None = None
    tip: str | None = None
    model_year: int | None = None
    capacity: str | None = None
    fuel: str | None = None
    color: str | None = None
    engine_number: str | None = None
    chassis_number: str | None = None
    cabin_number: str | None = None
    serial_number: str | None = None


class DeclaredPolicyForm(BaseModel):
    declared_plate: PlateParts
    declared_usage: str
    declared_model_year: int = Field(ge=1350, le=1430)
    declared_vehicle_type: str
    declared_discount_years: int = Field(ge=0, le=30)
    declared_discount_percent: int = Field(ge=0, le=100)
    has_previous_policy_transfer: bool = False


class DiscrepancyItem(BaseModel):
    code: str
    severity: Severity
    field: str
    card_value: str | None = None
    declared_value: str | None = None
    message: str
    message_fa: str = ""


class TimingBreakdown(BaseModel):
    preprocess_ms: float = 0.0
    vlm_ms: float = 0.0
    rules_ms: float = 0.0
    total_ms: float = 0.0


class AuditResponse(BaseModel):
    verdict: Verdict
    extracted_card: ExtractedVehicleCard
    discrepancies: list[DiscrepancyItem] = Field(default_factory=list)
    timing: TimingBreakdown = Field(default_factory=TimingBreakdown)
    model_used: str = ""
    mode: Literal["live_vlm", "deterministic_fields"] = "live_vlm"
    reference_jalali_year: int = 1405
    fanavaran_ready_payload: dict = Field(default_factory=dict)


class ExtractResponse(BaseModel):
    extracted_card: ExtractedVehicleCard
    timing: TimingBreakdown = Field(default_factory=TimingBreakdown)
    model_used: str = ""


class CardGenerateRequest(BaseModel):
    plate: PlateParts
    vehicle_type: str = "سواری-هاچ بک"
    system: str = "پژو"
    tip: str = "206TU3"
    model_year: int = Field(1401, ge=1350, le=1420)
    capacity: str = "جمعا ۵ نفر"
    fuel: str = "بنزین"
    color: str = "سفید روغنی"
    vin: str = "NAAP03EE4HJ505980"
    engine_number: str = "165A0135456"
    chassis_number: str = "NAAP03EE4HJ505980"
    cabin_number: str = "-"
    serial_number: str = "61069180246"
    owner_name: str = "علیرضا صادقی اصفهانی"
    national_id: str = "0012345678"
    father_name: str = "محمد"
    heavy_blur_front: bool = False
    heavy_blur_back: bool = False


class CardGenerateResponse(BaseModel):
    front_image_base64: str
    back_image_base64: str
    mime_type: str = "image/jpeg"


class EvaluateFieldsRequest(BaseModel):
    extracted_card: ExtractedVehicleCard
    declared_form: DeclaredPolicyForm
    current_jalali_year: int | None = Field(default=None, ge=1390, le=1450)
