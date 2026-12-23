"""Persian text normalization, digit/ZWNJ canonicalization, tokenization, and numeric extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

ARABIC_TO_PERSIAN_TRANS = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يكةؤإأآ‌",
    "01234567890123456789یکهوااا ",
)

ASCII_TO_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

PERSIAN_STOPWORDS = frozenset(
    {
        "سلام",
        "وقت",
        "بخیر",
        "وقتتون",
        "عرض",
        "ادب",
        "خسته",
        "نباشین",
        "نباشید",
        "ممنون",
        "مرسی",
        "سپاس",
        "لطفا",
        "لطف",
        "میکنید",
        "میخواستم",
        "میخاستم",
        "میشه",
        "میشود",
        "بگید",
        "بگین",
        "بفرمایید",
        "است",
        "هست",
        "بود",
        "شود",
        "شد",
        "که",
        "را",
        "رو",
        "از",
        "به",
        "در",
        "با",
        "برای",
        "این",
        "آن",
        "اون",
        "هم",
        "یا",
        "تا",
        "اگر",
        "اگه",
        "چطور",
        "چگونه",
        "آیا",
        "ایا",
        "من",
        "بنده",
        "شما",
        "خود",
    }
)

COLLOQUIAL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("موتورم", "موتورسیکلت"),
    ("متورم", "موتورسیکلت"),
    ("متور", "موتورسیکلت"),
    ("ماشینم", "خودرو"),
    ("ماشین", "خودرو"),
    ("خونمون", "منزل"),
    ("میخاستم", "میخواستم"),
    ("اپلود", "آپلود"),
    ("چرثقیل", "جرثقیل"),
    ("بیزحمت", "لطفا"),
    ("کلان", "کلا"),
    ("بیمش", "بیمه اش"),
    ("جریمه‌ش", "جریمه اش"),
    ("جریمش", "جریمه اش"),
    ("کدی واسم نیومده", "کد رهگیری کروکی ارسال نشده"),
    ("افسره هم پیدا نمیشه", "افسر پلیس کروکی ثبت نکرده"),
    ("افسره پیدا نمیشه", "افسر پلیس کروکی ثبت نکرده"),
    ("دو نیم سال", "2.5 سال"),
    ("دونیم سال", "2.5 سال"),
    ("یکساله", "یک ساله"),
    ("یک‌ساله", "یک ساله"),
    ("بی بیمه", "بدون بیمه"),
    ("بیمه نشده", "فاقد بیمه"),
    ("خویش فرما", "خویش‌فرما"),
    ("اتش سوزی", "آتش سوزی"),
)


def normalize_digits(text: str) -> str:
    return (text or "").translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))


def to_persian_digits(value: str | int | float) -> str:
    return str(value).translate(ASCII_TO_PERSIAN_DIGITS)


def format_toman_fa(amount: int) -> str:
    formatted = f"{int(round(amount)):,}".replace(",", "٬")
    return f"{to_persian_digits(formatted)} تومان"


def normalize_persian(text: str, *, expand_colloquial: bool = False) -> str:
    if not text:
        return ""
    s = text.replace("\u200f", "").replace("\u200e", "").replace("\ufeff", "")
    s = s.replace("٬", ",").replace("٫", ".")
    s = s.translate(ARABIC_TO_PERSIAN_TRANS)
    s = re.sub(r"\s+", " ", s).strip()
    if expand_colloquial:
        for src, dst in COLLOQUIAL_REPLACEMENTS:
            if src == "ماشین":
                s = re.sub(
                    r"(?<!\w)ماشین(?!\s*(?:لباسشویی|لباس\s*شویی|ظرفشویی|ظرف\s*شویی|حساب|اصلاح|خیاطی|چمن|نان|تحریر))(?=$|[\s،,.؛:؟!])",
                    dst,
                    s,
                )
            elif src == "موتور":
                s = re.sub(
                    r"(?<!\w)موتور(?!\s*(?:آسانسور|اسانسور|یخچال|برق|آب|اب|کولر|پمپ|لباسشویی|ظرفشویی|جستجو|خانه|ژنراتور))(?=$|[\s،,.؛:؟!])",
                    dst,
                    s,
                )
            else:
                s = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, s)
    return s


def has_persian_term(text: str, term: str) -> bool:
    """Whole-word Persian boundary check (prevents 'فوت' in 'فوتبال', 'دیه' in 'هدیه', 'خون' in 'خونه', 'بینی' in 'می‌بینی')."""
    if not text or not term:
        return False
    t_norm = normalize_persian(text).lower()
    w_norm = normalize_persian(term).lower()
    if not w_norm:
        return False
    pat = rf"(?<![\u0600-\u06FF\u200c\w]){re.escape(w_norm)}(?![\u0600-\u06FF\u200c\w])"
    return bool(re.search(pat, t_norm))


def has_any_persian_term(text: str, terms: tuple[str, ...] | list[str]) -> bool:
    return any(has_persian_term(text, t) for t in terms)


def strip_greetings(text: str) -> str:
    s = text.strip()
    s = re.sub(
        r"^(?:با\s*)?(?:سلام|درود)(?:\s+(?:و\s+)?(?:احترام|عرض\s+ادب|وقتتون\s+بخیر|وقت\s+بخیر|خسته\s+نباش[یي]ن?))*[\s،,!.:-]*",
        "",
        s,
    ).strip()
    return s


def tokenize_persian(text: str) -> list[str]:
    norm = normalize_persian(text, expand_colloquial=True).lower()
    raw_tokens = [
        t.strip("،؛؟!.,:;()[]{}«»\"'-–—")
        for t in re.findall(r"[\w\u0600-\u06FF]+", norm)
    ]
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if tok in PERSIAN_STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class ExtractedAmount:
    raw: str
    value: float
    unit: str  # "toman" | "rial" | "percent" | "days" | "years" | "unknown"
    start: int
    end: int
    malformed: bool = False


_MALFORMED_NUMBER_RE = re.compile(r"\b\d{1,3}(?:,\d{1,2})+(?:,\d{3})+\b|\b\d{1,3}(?:,\d{3})+,\d{1,2}(?:,\d{3})+\b")
_AMOUNT_RE = re.compile(
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<scale>میلیارد|میلیون|هزار)?\s*(?P<unit>تومان|ریال|درصد|%|روز|سال)?",
)


def extract_amounts(text: str) -> list[ExtractedAmount]:
    """Extracts normalized monetary, percentage, and duration quantities plus malformed comma-grouped typos."""
    norm = normalize_digits(text or "").replace("٬", ",")
    out: list[ExtractedAmount] = []

    for m in _MALFORMED_NUMBER_RE.finditer(norm):
        raw = m.group(0)
        # Distinguish legitimate small comma lists vs corrupted thousands grouping
        parts = raw.split(",")
        if any(len(p) != 3 for p in parts[1:]):
            out.append(
                ExtractedAmount(
                    raw=raw,
                    value=0.0,
                    unit="malformed_number",
                    start=m.start(),
                    end=m.end(),
                    malformed=True,
                )
            )

    for m in _AMOUNT_RE.finditer(norm):
        num_str = m.group("num").replace(",", "")
        scale = m.group("scale") or ""
        unit_raw = m.group("unit") or ""
        if not scale and not unit_raw:
            continue
        try:
            val = float(num_str)
        except ValueError:
            continue
        if scale == "میلیارد":
            val *= 1_000_000_000
        elif scale == "میلیون":
            val *= 1_000_000
        elif scale == "هزار":
            val *= 1_000

        if unit_raw == "تومان" or (scale in ("میلیارد", "میلیون", "هزار") and not unit_raw):
            unit = "toman"
        elif unit_raw == "ریال":
            unit = "rial"
        elif unit_raw in ("درصد", "%"):
            unit = "percent"
        elif unit_raw == "روز":
            unit = "days"
        elif unit_raw == "سال":
            unit = "years"
        else:
            unit = "unknown"

        out.append(
            ExtractedAmount(
                raw=m.group(0).strip(),
                value=val,
                unit=unit,
                start=m.start(),
                end=m.end(),
                malformed=False,
            )
        )
    return out
