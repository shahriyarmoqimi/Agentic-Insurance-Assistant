"""Loader & generator for Sodor-Yar's 8 two-sided synthetic golden benchmark cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bimeh_ai.config import settings
from bimeh_ai.sodour_yar.card_renderer import render_vehicle_card_pair

GOLDEN_CARDS_DIR = settings.data_dir / "sodour_yar_cards"
GOLDEN_SET_PATH = GOLDEN_CARDS_DIR / "golden_set.json"

CASE_TITLES_FA: dict[str, str] = {
    "CASE_01_CLEAN": "کارت تمیز و منطبق (تأیید)",
    "CASE_02_TAXI_USAGE": "پلاک تاکسی «ت» با اظهار شخصی (رد)",
    "CASE_03_HIDDEN_PUBLIC": "پلاک عمومی «ع» با اظهار شخصی (رد)",
    "CASE_04_IMPOSSIBLE_DISCOUNT": "تخفیف ۶ ساله برای مدل ۱۴۰۴ بدون انتقال (رد)",
    "CASE_05_TRANSFER_HITL": "انتقال تخفیف از بیمه‌نامه قبلی (بازبینی انسانی)",
    "CASE_06_PLATE_AND_CLASS": "مغایرت پلاک و کلاس خودرو وانت/سواری (رد)",
    "CASE_07_BLURRY_CARD": "تصویر تار و پرنور (گیت خوانایی / بازبینی)",
    "CASE_08_VIN_CHASSIS_MISMATCH": "عدم تطابق VIN روی کارت و شاسی پشت کارت (رد)",
}


def load_golden_cases() -> list[dict[str, Any]]:
    """Return golden set cases enriched with Persian titles and paired web-friendly image URLs."""
    if not GOLDEN_SET_PATH.exists():
        return []
    raw = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in raw:
        cid = item["case_id"]
        out.append(
            {
                **item,
                "title_fa": CASE_TITLES_FA.get(cid, cid),
                "front_image_url": f"./sodour_yar_cards/{cid}_front.jpg",
                "back_image_url": f"./sodour_yar_cards/{cid}_back.jpg",
                "front_filename": f"{cid}_front.jpg",
                "back_filename": f"{cid}_back.jpg",
            }
        )
    return out


def regenerate_golden_cards(target_dir: Path | None = None) -> list[dict[str, Any]]:
    """Re-render all two-sided golden set JPEG pairs into data/sodour_yar_cards (and optional target dir)."""
    out_dir = target_dir or GOLDEN_CARDS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    for case in cases:
        cid = case["case_id"]
        effects: dict[str, Any] = {}
        if cid == "CASE_07_BLURRY_CARD":
            effects["heavy_blur_front"] = True
            effects["heavy_blur_back"] = True
        render_vehicle_card_pair(
            case["ground_truth_card"],
            out_dir / f"{cid}_front.jpg",
            out_dir / f"{cid}_back.jpg",
            effects=effects,
        )
    return cases
