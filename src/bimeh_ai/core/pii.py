"""Deterministic Iranian PII scrubber with Mod-11 National ID checksum validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bimeh_ai.core.persian import normalize_digits


def is_valid_iranian_national_id(code: str) -> bool:
    c = normalize_digits(code).strip()
    if len(c) != 10 or not c.isdigit():
        return False
    if len(set(c)) == 1:
        return False
    checksum = sum(int(c[i]) * (10 - i) for i in range(9)) % 11
    check_digit = int(c[9])
    return check_digit == checksum if checksum < 2 else check_digit == (11 - checksum)


def is_valid_iranian_iban(sheba: str) -> bool:
    s = normalize_digits(sheba).upper().replace(" ", "").replace("-", "")
    if not s.startswith("IR") or len(s) != 26 or not s[2:].isdigit():
        return False
    rearranged = s[4:] + "1827" + s[2:4]  # I=18, R=27
    return int(rearranged) % 97 == 1


@dataclass
class PIIScrubResult:
    original_text: str
    redacted_text: str
    findings: list[dict[str, str]] = field(default_factory=list)

    @property
    def had_pii(self) -> bool:
        return bool(self.findings)


_LABELED_SHEBA_RE = re.compile(
    r"((?:شماره\s*)?شبا(?:م|ی\s*من|ی)?|iban)([^\n]{0,12}?)(IR[\s\-]?(\d[\s\-]?){24})\b",
    re.IGNORECASE,
)
_SHEBA_RE = re.compile(r"\bIR[\s\-]?(\d[\s\-]?){24}\b", re.IGNORECASE)
_CARD_RE = re.compile(r"(?<!\d)(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})(?!\d)")
_MOBILE_RE = re.compile(r"(?<!\d)(?:\+98|0098|0)[\s\-]?9\d{2}[\s\-]?\d{3}[\s\-]?\d{4}(?!\d)")
_LABELED_NAT_ID_RE = re.compile(r"((?:کد\s*ملی|کدملی)[^\d\n]{0,16})(\d{10})(?!\d)")
_NAT_ID_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PLATE_IRAN_FIRST_RE = re.compile(
    r"ایران\s*(\d{2})\s*[-–—]?\s*(\d{3})\s*([آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی])\s*(\d{2})(?!\d)"
)
_PLATE_RE = re.compile(
    r"(?<!\d)(\d{2})\s*([آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی])\s*(\d{3})\s*[-–—]?\s*(?:ایران)?\s*(\d{2})(?!\d)"
)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_iranian_pii(text: str) -> PIIScrubResult:
    """Redacts Iranian National IDs, mobile numbers, bank cards, Sheba IBANs, license plates, and emails."""
    if not text:
        return PIIScrubResult(original_text="", redacted_text="")

    # Work on digit-normalized copy for accurate matching; keep original Persian text readable
    working = normalize_digits(text)
    findings: list[dict[str, str]] = []

    def _replace(pattern: re.Pattern[str], label: str, placeholder: str, validator=None):
        nonlocal working

        def _sub(match: re.Match[str]) -> str:
            val = match.group(0)
            if validator and not validator(val):
                return val
            masked = val[:2] + "***" + val[-2:] if len(val) > 6 else "***"
            findings.append({"type": label, "masked_preview": masked})
            return placeholder

        working = pattern.sub(_sub, working)

    # Context-labeled Sheba IBANs (redact even test/mistyped IBANs right after 'شبا'/'شبام'/'iban'!)
    def _sub_labeled_sheba(match: re.Match[str]) -> str:
        val = match.group(3)
        masked = val[:4] + "***" + val[-2:]
        findings.append({"type": "iran_sheba_iban", "masked_preview": masked})
        return f"{match.group(1)}{match.group(2)}[شبا-محافظت‌شده]"

    working = _LABELED_SHEBA_RE.sub(_sub_labeled_sheba, working)
    _replace(_SHEBA_RE, "iran_sheba_iban", "[شبا-محافظت‌شده]", is_valid_iranian_iban)
    _replace(
        _CARD_RE,
        "bank_card",
        "[کارت-بانکی-محافظت‌شده]",
        lambda v: _luhn_ok(re.sub(r"\D", "", v)),
    )
    _replace(_EMAIL_RE, "email", "[ایمیل-محافظت‌شده]")
    _replace(_MOBILE_RE, "mobile_phone", "[موبایل-محافظت‌شده]")
    # Context-labeled National IDs (redact even test/mistyped IDs immediately following 'کد ملی')
    def _sub_labeled_nat(match: re.Match[str]) -> str:
        val = match.group(2)
        masked = val[:2] + "***" + val[-2:]
        findings.append({"type": "national_id", "masked_preview": masked})
        return f"{match.group(1)}[کدملی-محافظت‌شده]"

    working = _LABELED_NAT_ID_RE.sub(_sub_labeled_nat, working)
    _replace(_NAT_ID_RE, "national_id", "[کدملی-محافظت‌شده]", is_valid_iranian_national_id)
    _replace(_PLATE_IRAN_FIRST_RE, "vehicle_plate", "[پلاک-محافظت‌شده]")
    _replace(_PLATE_RE, "vehicle_plate", "[پلاک-محافظت‌شده]")

    # Keep original text unmodified if nothing sensitive was detected (preserves Persian digits!)
    redacted = working if findings else text
    return PIIScrubResult(original_text=text, redacted_text=redacted, findings=findings)
