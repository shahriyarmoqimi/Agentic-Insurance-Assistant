"""Deterministic third-party & motorcycle delay penalty + amnesty savings calculator (zero LLM math)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from bimeh_ai.core.jalali import format_jalali_fa, jalali_days_between
from bimeh_ai.core.persian import format_toman_fa, to_persian_digits
from bimeh_ai.retrieval.temporal_registry import load_temporal_registry


class PenaltyCalculationInput(BaseModel):
    domain: Literal["car_thirdparty", "motorcycle"]
    vehicle_class: str = Field(
        default="other_4_cyl",
        description="car: less_than_4_cyl|pride_4_cyl|other_4_cyl|more_than_4_cyl | moto: moped|single_cyl|multi_cyl|three_wheel_sidecar",
    )
    days_uninsured: int | None = Field(default=None, ge=0, le=10000)
    exempt_days: int = Field(default=0, ge=0, le=10000)
    last_expiry_jalali: str | None = None
    reference_jalali: str
    policy_term: Literal["annual", "short_term"] = "annual"
    policy_term_months: int = Field(default=12, ge=1, le=12)
    was_in_parking: bool = False
    parking_type: Literal["none", "home_parking", "police_impound", "stolen"] = "none"
    vehicle_class_assumed: bool = False


class PenaltyCalculationResult(BaseModel):
    domain: str
    vehicle_class: str
    vehicle_label_fa: str
    tariff_year: str
    daily_rate_toman: int
    raw_days_uninsured: int
    exempt_days: int = 0
    net_days_after_exemption: int = 0
    billable_days: int
    cap_applied: bool
    base_penalty_toman: int
    amnesty_state: str  # "active" | "expired" | "upcoming" | "none"
    amnesty_eligible: bool
    amnesty_discount_toman: int
    payable_penalty_toman: int
    amnesty_days_remaining: int | None = None
    parking_type: str = "none"
    vehicle_class_assumed: bool = False
    parking_exemption_note_fa: str
    compliant_alternative_fa: str = ""
    summary_fa: str
    all_class_estimates: list[dict[str, Any]] = Field(default_factory=list)
    formula_fa: str


def calculate_delay_penalty(inp: PenaltyCalculationInput) -> PenaltyCalculationResult:
    registry = load_temporal_registry()
    year = registry.active_tariff_year(inp.reference_jalali)
    tariff = registry.get_tariff(year)
    max_days = int(tariff.get("max_penalty_days", 365))

    rates_dict = (
        tariff.get("motorcycle_daily_penalty_toman", {})
        if inp.domain == "motorcycle"
        else tariff.get("car_daily_penalty_toman", {})
    )
    default_cls = "single_cyl" if inp.domain == "motorcycle" else "other_4_cyl"
    cls_key = inp.vehicle_class if inp.vehicle_class in rates_dict else default_cls
    cls_meta = rates_dict[cls_key]

    if inp.last_expiry_jalali:
        raw_days = max(0, jalali_days_between(inp.last_expiry_jalali, inp.reference_jalali))
    else:
        raw_days = int(inp.days_uninsured or 0)

    exempt_days = min(max(0, int(inp.exempt_days or 0)), raw_days)
    net_days = max(0, raw_days - exempt_days)
    billable_days = min(net_days, max_days)
    cap_applied = net_days > max_days
    daily_rate = int(cls_meta["daily_toman"])
    base_penalty = daily_rate * billable_days

    effective_short_term = (inp.policy_term == "short_term") or (inp.policy_term_months < 12)
    amnesty = registry.evaluate_amnesty(inp.domain, inp.reference_jalali)
    if amnesty is None:
        amnesty_state = "none"
        amnesty_eligible = False
        days_rem = None
        discount = 0
    else:
        amnesty_state = amnesty.state
        days_rem = amnesty.days_remaining
        term_ok = (not effective_short_term) or (not amnesty.requires_annual_policy)
        amnesty_eligible = (amnesty.state == "active") and term_ok and base_penalty > 0
        discount = int(round(base_penalty * amnesty.discount_percent / 100.0)) if amnesty_eligible else 0

    payable = max(0, base_penalty - discount)

    all_estimates = [
        {
            "vehicle_class": k,
            "label_fa": v["label_fa"],
            "daily_toman": int(v["daily_toman"]),
            "billable_penalty_toman": int(v["daily_toman"]) * billable_days,
            "payable_with_amnesty_toman": 0 if amnesty_eligible else int(v["daily_toman"]) * billable_days,
            "alt_reported_toman": v.get("alt_reported_toman"),
        }
        for k, v in rates_dict.items()
    ]

    if inp.parking_type == "police_impound":
        parking_note = "مدت توقیف وسیله نقلیه در پارکینگ پلیس (با ارائه نامه رسمی پارکینگ/رفع توقیف) طبق قانون از جریمه دیرکرد بیمه شخص ثالث معاف است."
    elif inp.parking_type == "stolen":
        parking_note = "مدت سرقت وسیله نقلیه (با ارائه گواهی رسمی کلانتری/پلیس) طبق مقاله به‌روز ۳۹۵۵ از جریمه دیرکرد معاف است."
    elif inp.was_in_parking or inp.parking_type == "home_parking":
        parking_note = "توقف در پارکینگ منزل یا خرابی وسیله نقلیه طبق قانون بیمه شخص ثالث موجب معافیت از جریمه دیرکرد نمی‌شود."
    else:
        parking_note = "جریمه دیرکرد از نخستین روز پس از پایان اعتبار بیمه‌نامه قبلی محاسبه می‌شود."
    ncd_note = "تأخیر در تمدید بیمه شخص ثالث هرگز باعث سوختن یا از بین رفتن تخفیف عدم خسارت قبلی نمی‌شود."
    assumed_note = ""
    if inp.vehicle_class_assumed:
        assumed_note = (
            f" (توجه: به‌دلیل ذکر نشدن مدل خودرو، نرخ «{cls_meta['label_fa']}» به‌عنوان مبنای نمونه لحاظ شده است؛ "
            "اگر خودرو پراید باشد نرخ روزانه ۲۴٬۵۹۵ تومان و برای سایر ۴ سیلندر ۲۸٬۷۹۴ تومان است.)"
        )

    cap_txt = (
        f" (سقف قانونی {to_persian_digits(max_days)} روز اعمال شد؛ روزهای مازاد بخشیده/محاسبه نمی‌شوند)"
        if cap_applied
        else ""
    )
    compliant_alt = ""
    if amnesty_state == "active" and amnesty_eligible:
        end_j = amnesty.valid_to_jalali if amnesty and amnesty.valid_to_jalali else "1405/09/30"
        end_txt = f"{format_jalali_fa(end_j)} ({to_persian_digits(end_j)})"
        if days_rem == 0:
            window_note = f"امروز آخرین روز مهلت است و طرح تا پایان روز {end_txt} همچنان فعال است و منقضی نشده"
        else:
            window_note = f"{to_persian_digits(days_rem)} روز مانده تا پایان مهلت {end_txt}"
        amnesty_line = (
            f"با فعال بودن طرح بخشودگی آذر ۱۴۰۵ ({window_note})، "
            f"در صورت خرید بیمه‌نامه یک‌ساله مبلغ {format_toman_fa(discount)} جریمه به‌صورت کامل (۱۰۰٪) بخشیده شده و مبلغ قابل پرداخت جریمه صفر تومان است."
        )
    elif amnesty_state == "active" and not amnesty_eligible and effective_short_term:
        end_j = amnesty.valid_to_jalali if amnesty and amnesty.valid_to_jalali else "1405/09/30"
        end_txt = f"{format_jalali_fa(end_j)} ({to_persian_digits(end_j)})"
        final_txt = " (امروز آخرین روز مهلت تا پایان شب است)" if days_rem == 0 else ""
        compliant_alt = (
            f"راهکار به‌صرفه: اگر به‌جای بیمه‌نامه {to_persian_digits(inp.policy_term_months)} ماهه، یک بیمه‌نامه یک‌ساله (نقدی یا اقساطی) تا پایان مهلت بخشودگی ({end_txt}) خریداری کنید، "
            f"تمام {format_toman_fa(base_penalty)} جریمه دیرکرد بخشیده شده و مبلغ قابل پرداخت جریمه صفر تومان می‌شود."
        )
        amnesty_line = (
            f"طرح بخشودگی در تاریخ {format_jalali_fa(inp.reference_jalali)} فعال است{final_txt}، اما صرفاً مشمول خرید بیمه‌نامه یک‌ساله (نقد یا اقساط) می‌شود؛ "
            f"برای بیمه‌نامه کوتاه‌مدت ({to_persian_digits(inp.policy_term_months)} ماهه) بخشودگی اعمال نمی‌شود و جریمه قابل پرداخت "
            f"{format_toman_fa(payable)} است. {compliant_alt}"
        )
    elif amnesty_state == "expired":
        end_j = amnesty.valid_to_jalali if amnesty and amnesty.valid_to_jalali else "1405/09/30"
        end_txt = f"{format_jalali_fa(end_j)} ({to_persian_digits(end_j)})"
        amnesty_line = (
            f"مهلت طرح بخشودگی آذر ۱۴۰۵ در تاریخ {end_txt} به پایان رسیده است؛ بنابراین جریمه دیرکرد قابل پرداخت "
            f"{format_toman_fa(payable)} خواهد بود (مگر اعلام طرح تمدید جدید)."
        )
    elif amnesty_state == "upcoming":
        start_j = amnesty.valid_from_jalali
        start_txt = f"{format_jalali_fa(start_j)} ({to_persian_digits(start_j)})"
        amnesty_line = (
            f"طرح بخشودگی آتی از {start_txt} آغاز می‌شود؛ در تاریخ مبنا جریمه پایه {format_toman_fa(payable)} است."
        )
    else:
        amnesty_line = f"جریمه دیرکرد قابل پرداخت برابر با {format_toman_fa(payable)} است."

    cap_ex_caveat = ""
    if exempt_days > 0 and raw_days > max_days:
        alt_days = max(0, min(raw_days, max_days) - exempt_days)
        cap_ex_caveat = (
            f" (نکته دقیق تاریخی: بسته به اینکه بازه سرقت/توقیف داخل سقف {to_persian_digits(max_days)} روز قرار گیرد یا خارج از آن، "
            f"تعداد روز قابل کسر در سامانه بیمه‌گر می‌تواند {to_persian_digits(billable_days)} روز یا {to_persian_digits(alt_days)} روز محاسبه شود)."
        )
    exempt_txt = (
        f" پس از کسر {to_persian_digits(exempt_days)} روز معافیت قانونی (سرقت/توقیف با گواهی رسمی) = {to_persian_digits(net_days)} روز خالص{cap_ex_caveat}"
        if exempt_days > 0
        else ""
    )
    summary_fa = (
        f"برای {cls_meta['label_fa']} با {to_persian_digits(raw_days)} روز دیرکرد{exempt_txt}{cap_txt}، "
        f"نرخ روزانه سال {to_persian_digits(year)} برابر با {format_toman_fa(daily_rate)} "
        f"و جریمه پایه برابر با {format_toman_fa(base_penalty)} است.{assumed_note} {amnesty_line} {ncd_note} {parking_note}"
    )

    return PenaltyCalculationResult(
        domain=inp.domain,
        vehicle_class=cls_key,
        vehicle_label_fa=cls_meta["label_fa"],
        tariff_year=year,
        daily_rate_toman=daily_rate,
        raw_days_uninsured=raw_days,
        exempt_days=exempt_days,
        net_days_after_exemption=net_days,
        billable_days=billable_days,
        cap_applied=cap_applied,
        base_penalty_toman=base_penalty,
        amnesty_state=amnesty_state,
        amnesty_eligible=amnesty_eligible,
        amnesty_discount_toman=discount,
        payable_penalty_toman=payable,
        amnesty_days_remaining=days_rem,
        parking_type=inp.parking_type,
        vehicle_class_assumed=inp.vehicle_class_assumed,
        parking_exemption_note_fa=parking_note,
        compliant_alternative_fa=compliant_alt,
        summary_fa=summary_fa,
        all_class_estimates=all_estimates,
        formula_fa=(
            f"min(max(0, {to_persian_digits(raw_days)} - {to_persian_digits(exempt_days)}), {to_persian_digits(max_days)}) × {format_toman_fa(daily_rate)} = {format_toman_fa(base_penalty)}"
            if exempt_days > 0
            else f"min({to_persian_digits(raw_days)}, {to_persian_digits(max_days)}) × {format_toman_fa(daily_rate)} = {format_toman_fa(base_penalty)}"
        ),
    )
