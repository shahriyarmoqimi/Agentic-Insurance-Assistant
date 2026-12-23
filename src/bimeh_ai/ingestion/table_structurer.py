"""Generic reconstructor for flattened single-line tables in scraped Persian corpus articles.

Converts space-delimited HTML-stripped tables back into explicit pipe-delimited Markdown tables
so small/quantized LLMs preserve row-to-column binding (e.g., branch code -> address -> phone -> manager).
"""

from __future__ import annotations

import re

from bimeh_ai.core.persian import normalize_digits

_HDR_BRANCH_CITY = "شهر نشانی تلفن مسئول شعبه کد شعبه"
_HDR_BRANCH_CITY_PHONE = "شهر نشانی تلفن (۰۶۱) مسئول شعبه کد شعبه"
_HDR_BRANCH_CITY_041 = "شهر نشانی تلفن (۰۴۱) مسئول شعبه کد شعبه"
_HDR_BRANCH_NOCITY_PAT = re.compile(
    r"^(نشانی\s+(?:شماره\s+)?تلفن(?:\s+واحد\s+خسارت[^م]{0,40})?(?:\s*\([۰-۹0-9]+\))?\s+مسئول\s+شعبه\s+کد\s+شعبه)\s+(.+)$"
)
_HDR_BRANCH_CITY_PAT = re.compile(
    r"^(شهر\s+نشانی\s+(?:شماره\s+)?تلفن(?:\s*\([۰-۹0-9]+\))?\s+مسئول\s+شعبه\s+کد\s+شعبه)\s+(.+)$"
)
_HDR_PENALTY_PAT = re.compile(
    r"^(نوع\s+وسیله\s+نقلیه\s+مبلغ\s+جریمه\s+دیرکرد\s+روزانه\s*\(تومان\))\s+(.+)$"
)
_HDR_MOTO_70CC_PAT = re.compile(
    r"^(مدل\s+موتورسیکلت\s+حجم\s+تقریبی\s+موتور\s+وضعیت\s+با\s+وجود\s+محدودیت\s+[۷7][۰0]\s*سی[\u200c\s]*سی)\s+(.+)$"
)
_HDR_SCHOOLS_PAT = re.compile(
    r"^(نام\s+آموزشگاه\s+مجاز\s+گواهینامه\s+موتور\s+آدرس\s+آموزشگاه\s+شماره\s+تماس\s+آموزشگاه)\s+(.+)$"
)
_HDR_FIRE_MATRIX_PAT = re.compile(
    r"^(نوع\s+بیمه\s+نوع\s+خسارت\s+تحت\s+پوشش\s+محدوده\s+پوشش)\s+(.+)$"
)
_HDR_CENTERS_PAT = re.compile(
    r"^(نام\s+مرکز\s+آدرس\s+شماره\s+تلفن)\s+(.+)$"
)

# Row-level tokenizers for flattened tables
_PHONE_TOK_RE = re.compile(
    r"(?:۰[۰-۹]{2,3}[-\s]?[۰-۹]{7,9}|0[0-9]{2,3}[-\s]?[0-9]{7,9}|"
    r"[۰-۹]{7,8}(?:\s*[-–]\s*[۰-۹]{1,8})?|[0-9]{7,8}(?:\s*[-–]\s*[0-9]{1,8})?)"
)
_CODE_END_RE = re.compile(r"\s+([۰-۹0-9]{3,4})(?=\s|$)")
_PENALTY_ROW_RE = re.compile(r"(.+?)\s+([۰-۹0-9]{4,6})(?=\s|$)")
_MOTO_ROW_RE = re.compile(
    r"(.+?)\s+([۰-۹0-9]{2,3}\s*سی[\u200c\s]*سی)\s+(غیرمجاز|مجاز)(?=\s|$)"
)
_SCHOOL_ROW_RE = re.compile(
    r"(آموزشگاه\s+.+?)\s+(۰۲۱[۰-۹]{8}|021[0-9]{8})(?=\s|$)"
)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return ""
    sep = ["---"] * len(headers)
    lines = [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(sep)} |",
    ]
    for r in rows:
        padded = (r + [""] * (len(headers) - len(r)))[: len(headers)]
        lines.append(f"| {' | '.join(_clean(c).replace('|', '/') for c in padded)} |")
    return "\n".join(lines)


def _parse_branch_rows(body: str, *, has_city: bool) -> list[list[str]]:
    """Splits flattened branch directory rows delimited by trailing 3-4 digit branch code."""
    rows: list[list[str]] = []
    # Split cleanly right after each trailing phone+manager+code record
    pos = 0
    for m_code in _CODE_END_RE.finditer(body):
        seg = body[pos : m_code.start()].strip()
        code = m_code.group(1)
        # Ensure segment contains a phone number (avoids splitting on street numbers like "پلاک ۱۶۰")
        phone_matches = list(_PHONE_TOK_RE.finditer(seg))
        if not phone_matches:
            continue
        m_ph = phone_matches[-1]
        left = seg[: m_ph.start()].strip()
        phone = _clean(m_ph.group(0))
        manager = _clean(seg[m_ph.end() :])
        # Guard against matching address numbers after phone (manager must have Persian letters, >= 3 chars)
        if len(manager) < 3 or not re.search(r"[\u0600-\u06FF]{2,}", manager):
            continue
        # Ensure left side looks like an address (not empty)
        if len(left) < 5:
            continue
        if has_city:
            parts = left.split(" ", 1)
            if len(parts) == 2 and parts[0] in ("نطنز",) and parts[1].startswith("("):
                sp = parts[1].split(")", 1)
                city = f"{parts[0]} {sp[0]})".strip()
                addr = sp[1].strip() if len(sp) > 1 else ""
            elif left.startswith(("بندر امام خمینی",)):
                city = "بندر امام خمینی"
                addr = left[len(city) :].strip()
            else:
                city = parts[0]
                addr = parts[1] if len(parts) > 1 else left
            rows.append([city, addr, phone, manager, code])
        else:
            rows.append([left, phone, manager, code])
        pos = m_code.end()
    return rows


def _parse_penalty_rows(body: str) -> list[list[str]]:
    rows: list[list[str]] = []
    pos = 0
    for m in _PENALTY_ROW_RE.finditer(body):
        num_ascii = normalize_digits(m.group(2))
        if not num_ascii.isdigit() or not (1000 <= int(num_ascii) <= 200000):
            continue
        # Avoid grabbing "1405" or "20" inside labels
        if int(num_ascii) in (1402, 1403, 1404, 1405, 1406):
            continue
        label = _clean(body[pos : m.start(2)])
        if len(label) < 4:
            continue
        rows.append([label, f"{m.group(2)} تومان"])
        pos = m.end()
    return rows


def _parse_moto_70cc_rows(body: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for m in _MOTO_ROW_RE.finditer(body):
        rows.append([_clean(m.group(1)), _clean(m.group(2)), _clean(m.group(3))])
    return rows


def _parse_school_rows(body: str) -> list[list[str]]:
    """Splits driving school table into (name, address, phone) rows."""
    # Common Tehran street markers separating school name from street address
    addr_start_re = re.compile(
        r"\s+(?=(?:خیابان|انتهای|میدان|بلوار|جاده|فدائیان|یافت[\u200c\s]*آباد|شهید|ستارخان|پاسداران|نبرد|کارگر|آزادی|ولیعصر|بزرگراه|چهارراه|سه[\u200c\s]*راه|تهرانپارس))"
    )
    rows: list[list[str]] = []
    for m in _SCHOOL_ROW_RE.finditer(body):
        left = _clean(m.group(1))
        phone = _clean(m.group(2))
        am = addr_start_re.search(left)
        if am:
            name = _clean(left[: am.start()])
            addr = _clean(left[am.start() :])
        else:
            name = left
            addr = ""
        rows.append([name, addr, phone])
    return rows


def _parse_fire_matrix_rows(body: str) -> list[list[str]]:
    # Known explicit row starts inside power-surge comparison table
    markers = (
        "بیمه همگانی در قبض برق",
        "بیمه آتش‌سوزی",
        "بیمه آتش سوزی",
        "بیمه مدیر ساختمان",
        "بیمه آسانسور",
        "بیمه موبایل",
        "بیمه لوازم خانگی",
        "بیمه مسئولیت",
    )
    pat = re.compile("(" + "|".join(re.escape(mk) for mk in markers) + ")")
    matches = list(pat.finditer(body))
    if len(matches) < 2:
        return []
    rows: list[list[str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        name = _clean(m.group(1))
        rest = _clean(body[m.end() : end])
        rows.append([name, rest])
    return rows


def _parse_centers_rows(body: str) -> list[list[str]]:
    """Splits (name, address, phone) center tables such as Tehran Iran Insurance claim centers."""
    # Split after each phone sequence (09668 or 8-digit landline numbers possibly joined with dash)
    end_phone_re = re.compile(
        r"((?:۰۹۶۶۸|09668|[۰-۹]{8}(?:\s*[–-]\s*[۰-۹]{4,8})*|[0-9]{8}(?:\s*[–-]\s*[0-9]{4,8})*))"
        r"(?=\s+(?:مرکز|مجتمع|شعبه|اداره|واحد|ساختمان)|$)"
    )
    name_split_re = re.compile(
        r"\s+(?=(?:خیابان|بلوار|میدان|کیلومتر|بعد\s+از|تقاطع|بزرگراه|اتوبان|جاده|ابتدای|چهارراه|نبش|پلاک|ساختمان))"
    )
    rows: list[list[str]] = []
    pos = 0
    for m in end_phone_re.finditer(body):
        seg = _clean(body[pos : m.start()])
        phone = _clean(m.group(1))
        if len(seg) < 6:
            continue
        sm = name_split_re.search(seg)
        if sm:
            rows.append([_clean(seg[: sm.start()]), _clean(seg[sm.start() :]), phone])
        else:
            rows.append([seg, "", phone])
        pos = m.end()
    return rows


def _structure_line(line: str) -> str:
    s = line.strip()
    if len(s) < 60 or (s.startswith("|") and s.endswith("|")):
        return line

    m = _HDR_BRANCH_CITY_PAT.match(s)
    if m:
        rows = _parse_branch_rows(m.group(2), has_city=True)
        if len(rows) >= 2:
            return _md_table(["شهر", "نشانی", "تلفن", "مسئول شعبه", "کد شعبه"], rows)

    m = _HDR_BRANCH_NOCITY_PAT.match(s)
    if m:
        rows = _parse_branch_rows(m.group(2), has_city=False)
        if len(rows) >= 2:
            return _md_table(["نشانی", "تلفن", "مسئول شعبه", "کد شعبه"], rows)

    m = _HDR_PENALTY_PAT.match(s)
    if m:
        rows = _parse_penalty_rows(m.group(2))
        if len(rows) >= 3:
            return _md_table(["نوع وسیله نقلیه", "مبلغ جریمه دیرکرد روزانه"], rows)

    m = _HDR_MOTO_70CC_PAT.match(s)
    if m:
        rows = _parse_moto_70cc_rows(m.group(2))
        if len(rows) >= 2:
            return _md_table(["مدل موتورسیکلت", "حجم تقریبی موتور", "وضعیت با محدودیت ۷۰ سی‌سی"], rows)

    m = _HDR_SCHOOLS_PAT.match(s)
    if m:
        rows = _parse_school_rows(m.group(2))
        if len(rows) >= 2:
            return _md_table(["نام آموزشگاه", "آدرس آموزشگاه", "شماره تماس"], rows)

    m = _HDR_FIRE_MATRIX_PAT.match(s)
    if m:
        rows = _parse_fire_matrix_rows(m.group(2))
        if len(rows) >= 2:
            return _md_table(["نوع بیمه", "نوع خسارت و محدوده پوشش"], rows)

    m = _HDR_CENTERS_PAT.match(s)
    if m:
        rows = _parse_centers_rows(m.group(2))
        if len(rows) >= 2:
            return _md_table(["نام مرکز", "آدرس", "شماره تلفن"], rows)

    return line


def structure_flattened_tables(markdown: str) -> str:
    """Reconstructs flattened corpus tables into pipe-delimited Markdown tables line by line."""
    if not markdown:
        return ""
    lines = markdown.splitlines()
    out = [_structure_line(ln) for ln in lines]
    return "\n".join(out)
