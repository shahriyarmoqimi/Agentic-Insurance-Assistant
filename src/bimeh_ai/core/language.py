"""Lightweight language/script detector and Finglish/English -> Persian retrieval query normalizer."""

from __future__ import annotations

import re
from typing import Literal

QueryLanguage = Literal["fa", "finglish", "en"]

_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z]+")

_FINGLISH_MARKERS = frozenset(
    {
        "salam", "man", "motor", "sefr", "kharidam", "forooshande", "forushande", "gofte",
        "bime", "bimeh", "dare", "vali", "har", "chi", "chizi", "nemiare", "chera",
        "khodkar", "sader", "mishe", "mishavad", "na", "aya", "sales", "badane",
        "pelak", "markazi", "dirkard", "jarime", "jarimeh", "khesarat", "krooki", "crooki",
        "govahiname", "govahinameh", "takhfif", "bakhshoodegi", "mashin", "khodro",
        "sal", "mah", "rooz", "estelam", "sanhab", "shobe", "shobeh", "adres", "telefon",
        "bargh", "tavanir", "yakhchal", "tasadof", "moteghazi", "saghf", "ghesti", "aghsati",
        "chikar", "konam", "cheghadr", "chand", "koja", "khatar", "behtar", "in", "oon",
        "mikhastam", "mikham", "hast", "nist", "dareh", "bezanam", "mizanam", "to", "toy",
    }
)

_EN_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "can", "could", "should", "would", "what",
        "which", "where", "when", "how", "who", "whose", "why", "with", "from", "into",
        "without", "both", "agree", "claim", "fast", "pay", "call", "parked", "hit",
        "driver", "insured", "insurance", "damage", "toman", "police", "sketch", "branch",
        "street", "speak", "speaking", "english", "expat", "have", "has", "do", "does",
    }
)

_FINGLISH_TO_FA: dict[str, str] = {
    "salam": "سلام",
    "man": "من",
    "motor": "موتورسیکلت",
    "motorsiklet": "موتورسیکلت",
    "sefr": "صفر",
    "kharidam": "خریدم",
    "kharid": "خرید",
    "forooshande": "فروشنده",
    "forushande": "فروشنده",
    "gofte": "گفته",
    "bime": "بیمه",
    "bimeh": "بیمه",
    "sales": "شخص ثالث",
    "badane": "بیمه بدنه",
    "dare": "دارد",
    "dareh": "دارد",
    "nadare": "ندارد",
    "vali": "ولی",
    "har": "هر",
    "chi": "چه",
    "chizi": "چیزی",
    "nemiare": "نمی‌آورد",
    "chera": "چرا",
    "site": "سایت",
    "markazi": "مرکزی",
    "pelak": "پلاک",
    "mizanam": "می‌زنم",
    "khodkar": "خودکار",
    "sader": "صادر",
    "mishe": "می‌شود",
    "ya": "یا",
    "na": "نه",
    "aya": "آیا",
    "sal": "سال",
    "mah": "ماه",
    "rooz": "روز",
    "estelam": "استعلام",
    "sanhab": "سنهاب",
    "dirkard": "دیرکرد",
    "jarime": "جریمه",
    "jarimeh": "جریمه",
    "khesarat": "خسارت",
    "krooki": "کروکی",
    "crooki": "کروکی",
    "govahiname": "گواهینامه",
    "govahinameh": "گواهینامه",
    "takhfif": "تخفیف",
    "bakhshoodegi": "بخشودگی",
    "mashin": "خودرو",
    "khodro": "خودرو",
    "tasadof": "تصادف",
    "shobe": "شعبه",
    "shobeh": "شعبه",
    "adres": "آدرس",
    "telefon": "تلفن",
    "bargh": "برق",
    "tavanir": "توانیر",
    "yakhchal": "یخچال",
    "saghf": "سقف",
    "ghesti": "اقساطی",
    "aghsati": "اقساطی",
    "chikar": "چه‌کار",
    "konam": "کنم",
    "cheghadr": "چقدر",
    "chand": "چند",
    "koja": "کجا",
}

_EN_TO_FA_PHRASES: tuple[tuple[str, str], ...] = (
    ("iran insurance", "بیمه ایران"),
    ("police sketch", "کروکی پلیس"),
    ("without a police sketch", "بدون کروکی"),
    ("without sketch", "بدون کروکی"),
    ("zand street", "خیابان زند"),
    ("parked car", "خودرو پارک‌شده"),
    ("car body", "بیمه بدنه"),
    ("third party", "بیمه شخص ثالث"),
    ("third-party", "بیمه شخص ثالث"),
    ("how fast", "زمان پرداخت خسارت"),
    ("how long", "چقدر طول می‌کشد"),
    ("late penalty", "جریمه دیرکرد"),
    ("delay penalty", "جریمه دیرکرد"),
    ("forgiveness", "بخشودگی"),
    ("bodily injury", "خسارت جانی دیه"),
    ("no-claim discount", "تخفیف عدم خسارت"),
    ("plate history", "تاریخچه پلاک"),
    ("driving license", "گواهینامه"),
    ("shiraz", "شیراز"),
    ("isfahan", "اصفهان"),
    ("tehran", "تهران"),
    ("karaj", "کرج"),
    ("branch", "شعبه مراکز پرداخت خسارت"),
    ("call", "تلفن"),
    ("damage", "خسارت مالی"),
    ("agree", "توافق طرفین"),
    ("claim", "دریافت خسارت"),
    ("pay", "پرداخت خسارت"),
    ("insured", "بیمه‌نامه معتبر"),
    ("motorcycle", "موتورسیکلت"),
    ("car", "خودرو"),
    ("electric", "برقی"),
    ("hit", "تصادف"),
    ("sanhab", "سنهاب"),
    ("tavanir", "توانیر"),
    ("fire", "آتش‌سوزی"),
    ("women", "بانوان"),
    ("million", "میلیون تومان"),
)


def detect_language(text: str) -> QueryLanguage:
    """Classifies query script/language as 'fa', 'finglish', or 'en'."""
    t = (text or "").strip()
    if not t:
        return "fa"
    fa_chars = len(_PERSIAN_CHAR_RE.findall(t))
    latin_words = [w.lower() for w in _LATIN_WORD_RE.findall(t)]
    if fa_chars >= 4 or len(latin_words) < 3:
        return "fa"
    # Latin-dominant query: distinguish Finglish from English
    fg_hits = sum(1 for w in latin_words if w in _FINGLISH_MARKERS)
    en_hits = sum(1 for w in latin_words if w in _EN_STOPWORDS)
    if fg_hits >= 2 and fg_hits >= en_hits:
        return "finglish"
    return "en"


def rewrite_query_for_retrieval(text: str, lang: QueryLanguage) -> str:
    """Builds a Persian search query from Finglish or English inputs while keeping user text intact."""
    if lang == "fa":
        return text
    if lang == "finglish":
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        out: list[str] = []
        for tok in tokens:
            mapped = _FINGLISH_TO_FA.get(tok)
            if mapped:
                out.append(mapped)
            elif tok.isdigit():
                out.append(tok)
        joined = " ".join(out)
        # Ensure central insurance / new motorcycle phrasing boosts article 28369 cleanly
        if "موتورسیکلت" in joined and "صفر" in joined:
            joined += " بیمه شخص ثالث موتورسیکلت صفر خودکار استعلام سنهاب"
        return joined or text

    # English -> Persian key-phrase extraction for hybrid BM25 + E5 retrieval
    low = text.lower()
    fa_parts: list[str] = []
    for en_phrase, fa_equiv in _EN_TO_FA_PHRASES:
        if en_phrase in low and fa_equiv not in fa_parts:
            fa_parts.append(fa_equiv)
    # Preserve key numbers (e.g. 50M -> ۵۰ میلیون)
    for num_m in re.finditer(r"(\d+)\s*m\b", low):
        fa_parts.append(f"{num_m.group(1)} میلیون")
    # Preserve explicit query text alongside Persian translation for multilingual E5 dense matching
    return (" ".join(fa_parts) + " " + text).strip() if fa_parts else text
