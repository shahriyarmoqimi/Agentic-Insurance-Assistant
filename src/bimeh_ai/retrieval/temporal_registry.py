"""Data-driven Jalali temporal registry for tariffs, stale prior-year numbers, and active campaigns."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import format_jalali_fa, jalali_days_between
from bimeh_ai.core.persian import to_persian_digits


@dataclass
class CampaignStatus:
    campaign_id: str
    title_fa: str
    state: str  # "upcoming" | "active" | "expired"
    valid_from_jalali: str
    valid_to_jalali: str | None
    days_remaining: int | None
    discount_percent: int
    requires_annual_policy: bool
    short_term_eligible: bool
    note_fa: str

    def to_dict(self) -> dict[str, Any]:
        is_final_day = self.state == "active" and self.days_remaining == 0
        from_txt = f"{format_jalali_fa(self.valid_from_jalali)} ({to_persian_digits(self.valid_from_jalali)})" if self.valid_from_jalali else ""
        to_txt = f"{format_jalali_fa(self.valid_to_jalali)} ({to_persian_digits(self.valid_to_jalali)})" if self.valid_to_jalali else ""
        if self.state == "active" and is_final_day:
            status_note_fa = (
                f"امروز ({to_txt}) آخرین روز مهلت فعال بودن طرح است؛ "
                "طرح تا پایان امشب همچنان فعال است و هنوز منقضی نشده است."
            )
        elif self.state == "active" and self.days_remaining is not None:
            status_note_fa = (
                f"طرح در حال حاضر فعال است ({to_persian_digits(self.days_remaining)} روز تا پایان مهلت {to_txt} باقی مانده)."
            )
        elif self.state == "expired":
            status_note_fa = f"مهلت این طرح (بازه {from_txt} تا {to_txt}) در تاریخ {to_txt} به پایان رسیده و اکنون منقضی شده است."
        else:
            status_note_fa = f"این طرح از تاریخ {from_txt} آغاز می‌شود."
        return {
            "campaign_id": self.campaign_id,
            "title_fa": self.title_fa,
            "state": self.state,
            "valid_from_jalali": self.valid_from_jalali,
            "valid_from_jalali_text": format_jalali_fa(self.valid_from_jalali) if self.valid_from_jalali else "",
            "valid_to_jalali": self.valid_to_jalali,
            "valid_to_jalali_text": format_jalali_fa(self.valid_to_jalali) if self.valid_to_jalali else "",
            "days_remaining": self.days_remaining,
            "is_final_day": is_final_day,
            "status_note_fa": status_note_fa,
            "discount_percent": self.discount_percent,
            "requires_annual_policy": self.requires_annual_policy,
            "short_term_eligible": self.short_term_eligible,
            "note_fa": self.note_fa,
        }


class TemporalRegistry:
    def __init__(self, data: dict[str, Any]) -> None:
        self.raw = data

    def active_tariff_year(self, ref_jalali: str) -> str:
        year = ref_jalali.split("/")[0]
        if year in self.raw.get("active_tariffs", {}):
            return year
        return max(self.raw.get("active_tariffs", {"1405": {}}).keys())

    def get_tariff(self, year: str = "1405") -> dict[str, Any]:
        tariffs = self.raw.get("active_tariffs", {})
        return tariffs.get(year) or tariffs.get("1405") or {}

    def stale_number_map(self, prior_year: str = "1404") -> list[dict[str, Any]]:
        return list(self.raw.get("stale_year_numbers", {}).get(prior_year, []))

    def evaluate_amnesty(self, domain: str, ref_jalali: str) -> CampaignStatus | None:
        for c in self.raw.get("campaigns", []):
            if "discount_percent" not in c:
                continue
            if domain not in c.get("domains", []) and "all" not in c.get("domains", []):
                continue
            start_j = c["valid_from_jalali"]
            end_j = c.get("valid_to_jalali")
            days_from_start = jalali_days_between(start_j, ref_jalali)
            if days_from_start < 0:
                return CampaignStatus(
                    campaign_id=c["id"],
                    title_fa=c["title_fa"],
                    state="upcoming",
                    valid_from_jalali=start_j,
                    valid_to_jalali=end_j,
                    days_remaining=None,
                    discount_percent=int(c["discount_percent"]),
                    requires_annual_policy=bool(c.get("requires_annual_policy", True)),
                    short_term_eligible=bool(c.get("short_term_eligible", False)),
                    note_fa=c.get("note_fa", ""),
                )
            if end_j is not None:
                rem = jalali_days_between(ref_jalali, end_j)
                if rem >= 0:
                    return CampaignStatus(
                        campaign_id=c["id"],
                        title_fa=c["title_fa"],
                        state="active",
                        valid_from_jalali=start_j,
                        valid_to_jalali=end_j,
                        days_remaining=rem,
                        discount_percent=int(c["discount_percent"]),
                        requires_annual_policy=bool(c.get("requires_annual_policy", True)),
                        short_term_eligible=bool(c.get("short_term_eligible", False)),
                        note_fa=c.get("note_fa", ""),
                    )
                return CampaignStatus(
                    campaign_id=c["id"],
                    title_fa=c["title_fa"],
                    state="expired",
                    valid_from_jalali=start_j,
                    valid_to_jalali=end_j,
                    days_remaining=rem,
                    discount_percent=int(c["discount_percent"]),
                    requires_annual_policy=bool(c.get("requires_annual_policy", True)),
                    short_term_eligible=bool(c.get("short_term_eligible", False)),
                    note_fa=c.get("post_expiry_note_fa", c.get("note_fa", "")),
                )
        return None

    def active_circulars(self, domain: str, ref_jalali: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c in self.raw.get("campaigns", []):
            if "regulation_ref" not in c:
                continue
            if domain not in c.get("domains", []) and "general" not in c.get("domains", []):
                continue
            if jalali_days_between(c["valid_from_jalali"], ref_jalali) >= 0:
                end_j = c.get("valid_to_jalali")
                if not end_j or jalali_days_between(ref_jalali, end_j) >= 0:
                    out.append(c)
        return out

    def upcoming_milestones(self, ref_jalali: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in self.raw.get("regulatory_milestones", []):
            delta = jalali_days_between(ref_jalali, m["effective_jalali"])
            out.append({**m, "days_until": delta, "is_effective": delta <= 0})
        return out


@lru_cache(maxsize=4)
def load_temporal_registry(path: str | None = None) -> TemporalRegistry:
    p = Path(path) if path else settings.temporal_rules_path
    return TemporalRegistry(yaml.safe_load(p.read_text(encoding="utf-8")))
