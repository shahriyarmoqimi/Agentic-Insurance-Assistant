"""Bilingual discrepancy code catalog (ASCII English contract + localized Persian)."""

from __future__ import annotations

DISCREPANCY_MESSAGES: dict[str, str] = {
    "UNREADABLE_IMAGE": "Front or back vehicle card image is unreadable or core fields could not be extracted; route to human review.",
    "UNREADABLE_PLATE": "License plate could not be fully extracted from the vehicle card; route to human review.",
    "ERR_DECLARED_PLATE_FORMAT": "Declared license plate does not match standard Iranian plate format.",
    "ERR_PLATE_MISMATCH": "License plate on the vehicle card does not match the declared plate.",
    "ERR_VIN_CHASSIS_MISMATCH": "VIN on the front of the card does not match the chassis number on the back; possible mismatched or tampered card images.",
    "ERR_PLATE_USAGE_CONFLICT": "Restricted license plate category conflicts with the declared policy usage.",
    "ERR_VEHICLE_CLASS_CONFLICT": "Vehicle type on the card does not match the declared vehicle type.",
    "ERR_YEAR_MISMATCH": "Model year on the vehicle card does not match the declared model year.",
    "ERR_DISCOUNT_EXCEEDS_AGE": "Declared no-claim discount years exceed plausible vehicle age without a policy transfer.",
    "ERR_DISCOUNT_TRANSFER_VERIFY": "Declared discount years exceed vehicle age with transfer flagged; verify transfer documents.",
    "ERR_DISCOUNT_PERCENT_TABLE": "Declared discount percentage is inconsistent with the standard 5%-per-year schedule (capped at 70%).",
    "ERR_VIN_FORMAT": "Extracted VIN fails the 17-character standard format check (excluding I, O, Q).",
}

DISCREPANCY_MESSAGES_FA: dict[str, str] = {
    "UNREADABLE_IMAGE": "تصویر روی کارت یا پشت کارت خودرو ناخوانا است یا فیلدهای اصلی قابل استخراج نبودند؛ پرونده باید توسط کارشناس بررسی شود.",
    "UNREADABLE_PLATE": "پلاک خودرو از روی تصویر کارت به‌صورت کامل استخراج نشد؛ نیاز به بازبینی انسانی است.",
    "ERR_DECLARED_PLATE_FORMAT": "پلاک اعلام‌شده در فرم با قالب استاندارد ۴بخشی پلاک ایران مطابقت ندارد.",
    "ERR_PLATE_MISMATCH": "پلاک ثبت‌شده روی کارت خودرو با پلاک اعلام‌شده توسط متقاضی مغایرت دارد.",
    "ERR_VIN_CHASSIS_MISMATCH": "شناسه VIN در روی کارت با شماره شاسی در پشت کارت مطابقت ندارد؛ احتمال عدم تطابق یا دستکاری تصاویر کارت وجود دارد.",
    "ERR_PLATE_USAGE_CONFLICT": "رده پلاک محدودشده (تاکسی/عمومی/کشاورزی/دولتی) با کاربری اعلام‌شده مغایر است (حتی در صورت مخدوش‌بودن فیلد کاربری).",
    "ERR_VEHICLE_CLASS_CONFLICT": "نوع/کلاس خودرو روی کارت با نوع خودروی اعلام‌شده مطابقت ندارد.",
    "ERR_YEAR_MISMATCH": "مدل (سال ساخت) روی کارت خودرو با سال ساخت اعلام‌شده متفاوت است.",
    "ERR_DISCOUNT_EXCEEDS_AGE": "سنوات تخفیف عدم خسارت اعلام‌شده از سن منطقی خودرو بیشتر است و انتقال تخفیف هم ثبت نشده است.",
    "ERR_DISCOUNT_TRANSFER_VERIFY": "سنوات تخفیف از سن خودرو بیشتر است اما انتقال تخفیف اعلام شده؛ نیاز به بررسی مدارک انتقال (HITL).",
    "ERR_DISCOUNT_PERCENT_TABLE": "درصد تخفیف عدم خسارت با جدول استاندارد ۵٪ به‌ازای هر سال (سقف ۷۰٪) هم‌خوانی ندارد.",
    "ERR_VIN_FORMAT": "شناسه VIN استخراج‌شده با استاندارد ۱۷ نویسه‌ای بدون حروف ممنوعه I، O و Q مطابقت ندارد.",
}


def get_discrepancy_message(code: str) -> str:
    return DISCREPANCY_MESSAGES.get(code, f"Pre-issuance discrepancy detected: {code}.")


def get_discrepancy_message_fa(code: str) -> str:
    return DISCREPANCY_MESSAGES_FA.get(code, f"مغایرت پیش از صدور شناسایی شد: {code}.")
