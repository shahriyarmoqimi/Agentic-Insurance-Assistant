from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Any

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from bimeh_ai.config import REPO_ROOT
from bimeh_ai.sodour_yar.normalizer import normalize_plate_value

ROOT_DIR = REPO_ROOT
FONTS_DIR = ROOT_DIR / "data" / "fonts"
HAS_RAQM = features.check("raqm")

_LATIN_TO_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_CARD_W, _CARD_H = 1000, 630


def resolve_font_path(bold: bool = False) -> Path | None:
    candidates = (
        [
            FONTS_DIR / "Vazirmatn-Bold.ttf",
            FONTS_DIR / "Vazirmatn-Regular.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        if bold
        else [
            FONTS_DIR / "Vazirmatn-Regular.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        ]
    )
    for path in candidates:
        if path.exists() and path.stat().st_size > 10_000:
            return path
    return None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = resolve_font_path(bold=bold)
    if font_path is not None:
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default(size=size)


def _draw_fa_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    fill: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    anchor: str,
) -> None:
    """Render Persian text without double-reversing when Pillow has native libraqm support."""
    if HAS_RAQM and isinstance(font, ImageFont.FreeTypeFont):
        draw.text(xy, text, fill=fill, font=font, anchor=anchor, direction="rtl", language="fa")
    else:
        shaped = get_display(arabic_reshaper.reshape(text))
        draw.text(xy, shaped, fill=fill, font=font, anchor=anchor)


def _to_fa_digits(value: Any) -> str:
    return str(value if value is not None else "").translate(_LATIN_TO_PERSIAN_DIGITS)


def _apply_blur_glare(img: Image.Image) -> Image.Image:
    blurred = img.filter(ImageFilter.GaussianBlur(radius=11))
    overlay = Image.new("RGB", blurred.size, (255, 255, 255))
    return Image.blend(blurred, overlay, alpha=0.42)


def _draw_guilloche_base() -> Image.Image:
    """Build a rounded CR80 smart-card canvas with subtle pale-green security waves."""
    img = Image.new("RGB", (_CARD_W, _CARD_H), color=(240, 246, 241))
    draw = ImageDraw.Draw(img)

    # Subtle diagonal pale-green security wave lines
    for row in range(-40, _CARD_H + 40, 16):
        pts: list[tuple[float, float]] = []
        for x in range(0, _CARD_W + 20, 20):
            y = row + 12.0 * math.sin((x + row * 0.6) / 68.0) + 5.0 * math.cos(x / 31.0)
            pts.append((x, y))
        draw.line(pts, fill=(219, 234, 222), width=1)

    # Secondary gentle counter-wave on lower half for smart-card feel
    for row in range(280, _CARD_H + 40, 24):
        pts = [(x, row + 16.0 * math.cos((x - row * 0.4) / 80.0)) for x in range(0, _CARD_W + 20, 20)]
        draw.line(pts, fill=(208, 227, 212), width=1)

    # Subtle outer rounded border
    draw.rounded_rectangle([6, 6, _CARD_W - 7, _CARD_H - 7], radius=28, outline=(186, 209, 191), width=2)
    return img


def _draw_flag_ribbon(img: Image.Image) -> None:
    """Draw the top-left diagonal Iranian flag ribbon (green, white, red)."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    bands = [
        # (offset, color)
        (0, (29, 134, 62, 235)),     # green
        (38, (250, 250, 250, 240)),  # white
        (82, (206, 36, 46, 235)),    # red
    ]
    for off, col in bands:
        width = 44 if off == 38 else 38
        pts = [(0, 145 + off), (145 + off, 0), (145 + off + width, 0), (0, 145 + off + width)]
        od.polygon(pts, fill=col)

    # Subtle red emblem mark centered in the white diagonal band (x + y ≈ 205)
    cx, cy = 102, 102
    od.ellipse([cx - 10, cy - 11, cx + 10, cy + 11], outline=(190, 32, 42, 225), width=2)
    od.line([(cx, cy - 12), (cx, cy + 11)], fill=(190, 32, 42, 225), width=2)
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def _draw_police_shield(
    img: Image.Image,
    cx: int,
    cy: int,
    scale: float = 1.0,
    *,
    watermark: bool = False,
) -> None:
    """Draw a clean vector traffic police shield emblem (or faint central watermark)."""
    w = int(96 * scale)
    h = int(116 * scale)
    overlay = Image.new("RGBA", (w + 16, h + 16), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    ox, oy = 8, 8

    outer = [
        (ox + w * 0.5, oy),
        (ox + w, oy + h * 0.16),
        (ox + w * 0.92, oy + h * 0.62),
        (ox + w * 0.5, oy + h),
        (ox + w * 0.08, oy + h * 0.62),
        (ox, oy + h * 0.16),
    ]
    if watermark:
        fill_outer = (158, 190, 166, 70)
        border = (130, 168, 140, 88)
        accent = (242, 248, 243, 120)
    else:
        fill_outer = (22, 62, 128, 245)
        border = (182, 152, 68, 255)
        accent = (240, 244, 250, 245)

    od.polygon(outer, fill=fill_outer, outline=border, width=max(2, int(3 * scale)))
    inner_r = int(w * 0.28)
    icx, icy = ox + w * 0.5, oy + h * 0.46
    od.ellipse([icx - inner_r, icy - inner_r, icx + inner_r, icy + inner_r], outline=accent, width=max(2, int(2.5 * scale)))
    # Minimal central laurel/star spokes
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        od.line(
            [
                (icx + math.cos(rad) * inner_r * 0.25, icy + math.sin(rad) * inner_r * 0.25),
                (icx + math.cos(rad) * inner_r * 0.78, icy + math.sin(rad) * inner_r * 0.78),
            ],
            fill=accent,
            width=max(1, int(2 * scale)),
        )
    od.ellipse([icx - inner_r * 0.24, icy - inner_r * 0.24, icx + inner_r * 0.24, icy + inner_r * 0.24], fill=accent)

    base = img.convert("RGBA")
    base.alpha_composite(overlay, dest=(cx - (w + 16) // 2, cy - (h + 16) // 2))
    img.paste(base.convert("RGB"))


def _draw_rosette(draw: ImageDraw.ImageDraw, cx: int, cy: int, radius: int = 58) -> None:
    """Draw the decorative green geometric rosette beside the front license plate."""
    for step in range(0, 180, 15):
        rad = math.radians(step)
        dx = math.cos(rad) * radius * 0.34
        dy = math.sin(rad) * radius * 0.34
        draw.ellipse(
            [cx - radius + dx, cy - radius + dy, cx + radius - dx, cy + radius - dy],
            outline=(118, 174, 138),
            width=1,
        )
    draw.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], outline=(82, 146, 108), width=2)
    draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], outline=(62, 128, 90), width=1)


def _draw_signature(draw: ImageDraw.ImageDraw, x0: int, y0: int) -> None:
    """Draw a smooth synthetic calligraphic signature above the authority title."""
    pts: list[tuple[float, float]] = []
    for i in range(65):
        t = i / 64.0
        x = x0 + t * 185.0 + 9.0 * math.sin(t * math.pi * 6.0) * (1.0 - t)
        y = y0 + 16.0 - 18.0 * math.sin(t * math.pi * 3.2) * math.exp(-t * 1.4) + 6.0 * math.sin(t * math.pi * 11.0) * (1.0 - t)
        pts.append((x, y))
    draw.line(pts, fill=(32, 42, 54), width=2, joint="curve")
    flourish = [(x0 + 14 + i * 5.2, y0 + 30 - i * 0.48 + 3.0 * math.sin(i * 0.25)) for i in range(32)]
    draw.line(flourish, fill=(32, 42, 54), width=2, joint="curve")


def _draw_emv_chip(draw: ImageDraw.ImageDraw, x: int, y: int, w: int = 126, h: int = 98) -> None:
    """Draw a realistic golden EMV smart chip on the back card."""
    draw.rounded_rectangle([x, y, x + w, y + h], radius=16, fill=(212, 175, 104), outline=(120, 92, 42), width=2)
    draw.rounded_rectangle([x + 6, y + 6, x + w - 6, y + h - 6], radius=12, outline=(168, 134, 68), width=1)
    # Contact pads
    pad_col = (94, 72, 34)
    draw.line([(x + w * 0.34, y + 6), (x + w * 0.34, y + h - 6)], fill=pad_col, width=2)
    draw.line([(x + w * 0.66, y + 6), (x + w * 0.66, y + h - 6)], fill=pad_col, width=2)
    draw.line([(x + 6, y + h * 0.33), (x + w * 0.34, y + h * 0.33)], fill=pad_col, width=2)
    draw.line([(x + 6, y + h * 0.67), (x + w * 0.34, y + h * 0.67)], fill=pad_col, width=2)
    draw.line([(x + w * 0.66, y + h * 0.33), (x + w - 6, y + h * 0.33)], fill=pad_col, width=2)
    draw.line([(x + w * 0.66, y + h * 0.67), (x + w - 6, y + h * 0.67)], fill=pad_col, width=2)
    draw.rounded_rectangle([x + w * 0.34, y + h * 0.28, x + w * 0.66, y + h * 0.72], radius=8, outline=pad_col, width=2)


def _draw_vertical_barcode(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, seed_text: str) -> str:
    """Draw a deterministic full-height vertical 1D barcode and return a 7-digit code."""
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    bits = "".join(f"{b:08b}" for b in digest)
    # Guard bars at top and bottom + deterministic data stripes
    cur_y = y
    idx = 0
    while cur_y < y + h:
        bit = bits[idx % len(bits)]
        thickness = 2 if bit == "1" else 4
        if cur_y + thickness > y + h:
            thickness = y + h - cur_y
        if idx % 2 == 0 or bit == "1":
            draw.rectangle([x, cur_y, x + w, cur_y + max(1, thickness - 1)], fill=(20, 24, 28))
        cur_y += thickness + (1 if bit == "0" else 2)
        idx += 1
    code_num = int.from_bytes(digest[:4], "big") % 10_000_000
    return f"{code_num:07d}"


def _paste_rotated_text(
    img: Image.Image,
    center_xy: tuple[int, int],
    text: str,
    *,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    is_fa: bool = True,
) -> None:
    """Render text horizontally so libraqm shapes properly, then rotate 90° CCW."""
    temp_w, temp_h = 460, 64
    tmp = Image.new("RGBA", (temp_w, temp_h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    if is_fa:
        _draw_fa_text(td, (temp_w // 2, temp_h // 2), text, fill=fill, font=font, anchor="mm")
    else:
        td.text((temp_w // 2, temp_h // 2), text, fill=fill, font=font, anchor="mm")
    rot = tmp.rotate(90, expand=True)
    base = img.convert("RGBA")
    base.alpha_composite(rot, dest=(center_xy[0] - rot.width // 2, center_xy[1] - rot.height // 2))
    img.paste(base.convert("RGB"))


def _draw_plate(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, plate_raw: dict[str, Any]) -> None:
    plate = normalize_plate_value(plate_raw)
    letter = plate.letter or "ب"
    two_digits = _to_fa_digits(plate.two_digits or "00")
    three_digits = _to_fa_digits(plate.three_digits or "000")
    iran_code = _to_fa_digits(plate.iran_code or "00")

    # Official Iranian plate colors: yellow for ت/ع/ک, red for الف, white for personal
    if letter in {"ت", "ع", "ک"}:
        bg_color, fg_color = (245, 200, 35), (15, 15, 15)
    elif letter == "الف":
        bg_color, fg_color = (190, 30, 45), (255, 255, 255)
    else:
        bg_color, fg_color = (255, 255, 255), (15, 15, 15)

    draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=bg_color, outline=(25, 25, 25), width=3)

    # Blue I.R. IRAN strip on the left
    strip_w = int(w * 0.13)
    draw.rectangle([x + 2, y + 2, x + strip_w, y + h - 2], fill=(20, 65, 165))
    strip_font = _load_font(10, bold=True)
    draw.text((x + strip_w // 2, y + h - 24), "I.R.", fill=(255, 255, 255), font=strip_font, anchor="mm")
    draw.text((x + strip_w // 2, y + h - 12), "IRAN", fill=(255, 255, 255), font=strip_font, anchor="mm")
    # Tiny Iranian flag bars at top of blue strip
    fw = max(16, strip_w - 14)
    fx = x + (strip_w - fw) // 2 + 1
    draw.rectangle([fx, y + 10, fx + fw, y + 15], fill=(35, 158, 70))
    draw.rectangle([fx, y + 15, fx + fw, y + 20], fill=(255, 255, 255))
    draw.rectangle([fx, y + 20, fx + fw, y + 25], fill=(218, 41, 28))

    # Right section for Iran region code
    iran_x = x + int(w * 0.77)
    draw.line([(iran_x, y + 2), (iran_x, y + h - 2)], fill=(25, 25, 25), width=2)

    num_font = _load_font(40, bold=True)
    letter_font = _load_font(38, bold=True)
    small_font = _load_font(16, bold=True)

    main_left = x + strip_w
    main_w = iran_x - main_left
    cy = y + h // 2

    draw.text((main_left + main_w * 0.18, cy), two_digits, fill=fg_color, font=num_font, anchor="mm")
    _draw_fa_text(draw, (main_left + main_w * 0.44, cy - 2), letter, fill=fg_color, font=letter_font, anchor="mm")
    draw.text((main_left + main_w * 0.76, cy), three_digits, fill=fg_color, font=num_font, anchor="mm")

    iran_cx = iran_x + (x + w - iran_x) // 2
    _draw_fa_text(draw, (iran_cx, y + 19), "ایران", fill=fg_color, font=small_font, anchor="mm")
    draw.text((iran_cx, y + h - 28), iran_code, fill=fg_color, font=num_font, anchor="mm")


def render_front_card_bytes(card: dict[str, Any], effects: dict[str, Any] | None = None) -> bytes:
    """Render the FRONT side of a synthetic Iranian smart vehicle card (plate, VIN, owner placeholders)."""
    effects = effects or {}
    img = _draw_guilloche_base()
    _draw_flag_ribbon(img)
    _draw_police_shield(img, cx=875, cy=115, scale=1.08)

    draw = ImageDraw.Draw(img)

    # Top-center NAJA header
    org_font = _load_font(26, bold=False)
    title_font = _load_font(36, bold=True)
    label_font = _load_font(23, bold=True)
    val_font = _load_font(25, bold=True)
    vin_font = _load_font(25, bold=True)
    sig_font = _load_font(19, bold=False)

    _draw_fa_text(draw, (515, 76), "نیروی انتظامی جمهوری اسلامی ایران", fill=(28, 42, 34), font=org_font, anchor="mm")
    _draw_fa_text(draw, (515, 132), "کارت شناسایی وسیله نقلیه", fill=(18, 28, 24), font=title_font, anchor="mm")

    # Upper-right synthetic owner lines (visual realism only; ignored by extractor)
    owner_name = str(card.get("owner_name") or "علیرضا صادقی اصفهانی")
    national_id = _to_fa_digits(card.get("national_id") or "0012345678")
    father_name = str(card.get("father_name") or "محمد")

    owner_rows = [
        ("مشخصات مالک: (حقیقی / حقوقی)", owner_name, 224),
        ("شماره ملی / کد شناسایی:", national_id, 276),
        ("نام پدر / نماینده سازمان:", father_name, 328),
    ]
    for lbl, val, ry in owner_rows:
        _draw_fa_text(draw, (935, ry), f"{lbl}   {val}", fill=(20, 26, 22), font=label_font, anchor="rm")

    # Middle-left LTR VIN
    vin_str = str(card.get("vin") or "").strip().upper()
    draw.text((48, 390), f"VIN:  {vin_str}", fill=(16, 22, 20), font=vin_font, anchor="lm")

    # Bottom-left authority title & signature
    _draw_fa_text(draw, (175, 456), "رئیس راهنمایی و رانندگی ناجا", fill=(32, 38, 34), font=sig_font, anchor="mm")
    _draw_signature(draw, 88, 492)

    # Bottom-right plate label, 4-box plate, and decorative green rosette
    _draw_fa_text(draw, (615, 444), "شماره پلاک:", fill=(24, 30, 26), font=val_font, anchor="mm")
    _draw_plate(draw, x=395, y=474, w=415, h=96, plate_raw=card["plate"])
    _draw_rosette(draw, cx=896, cy=508, radius=62)

    if effects.get("heavy_blur_front"):
        img = _apply_blur_glare(img)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def render_back_card_bytes(card: dict[str, Any], effects: dict[str, Any] | None = None) -> bytes:
    """Render the BACK side of a synthetic Iranian smart vehicle card (10-row specs, chip, serial, barcode)."""
    effects = effects or {}
    img = _draw_guilloche_base()
    _draw_police_shield(img, cx=425, cy=325, scale=2.25, watermark=True)

    draw = ImageDraw.Draw(img)

    # Left vertical serial number (rotated 90° CCW bottom-to-top)
    serial_raw = str(card.get("serial_number") or "61069180246").strip()
    serial_fa = _to_fa_digits(serial_raw)
    _paste_rotated_text(
        img,
        (56, _CARD_H // 2),
        f"شماره مسلسل: {serial_fa}",
        font=_load_font(26, bold=True),
        fill=(22, 28, 24),
        is_fa=True,
    )

    # Re-create draw after paste
    draw = ImageDraw.Draw(img)

    # Middle-left label + golden EMV smart chip
    _draw_fa_text(draw, (206, 174), "عادی", fill=(22, 28, 24), font=_load_font(30, bold=True), anchor="mm")
    _draw_emv_chip(draw, x=142, y=236, w=128, h=104)

    # Center-right 10-row RTL technical table (exact top-to-bottom order)
    label_font = _load_font(22, bold=True)
    fa_val_font = _load_font(24, bold=True)
    lat_val_font = _load_font(22, bold=True)

    rows: list[tuple[str, str, bool]] = [
        ("نوع:", str(card.get("vehicle_type") or ""), False),
        ("سیستم:", str(card.get("system") or ""), False),
        ("تیپ:", str(card.get("tip") or ""), True),
        ("مدل:", _to_fa_digits(card.get("model_year") or ""), False),
        ("ظرفیت:", str(card.get("capacity") or ""), False),
        ("سوخت:", str(card.get("fuel") or ""), False),
        ("رنگ:", str(card.get("color") or ""), False),
        ("موتور:", str(card.get("engine_number") or ""), True),
        ("شاسی:", str(card.get("chassis_number") or "").upper(), True),
        ("اتاق:", str(card.get("cabin_number") or "-"), True),
    ]

    label_x = 835
    value_x = 735
    row_y = 66
    row_step = 52
    for lbl, val, is_latin in rows:
        _draw_fa_text(draw, (label_x, row_y), lbl, fill=(38, 48, 42), font=label_font, anchor="rm")
        if is_latin:
            draw.text((value_x, row_y), val, fill=(14, 18, 16), font=lat_val_font, anchor="rm")
        else:
            _draw_fa_text(draw, (value_x, row_y), val, fill=(14, 18, 16), font=fa_val_font, anchor="rm")
        row_y += row_step

    # Right full-height vertical 1D barcode + numeric code
    bc_seed = f"{serial_raw}|{card.get('chassis_number') or card.get('vin') or ''}"
    bc_code = _draw_vertical_barcode(draw, x=872, y=38, w=70, h=554, seed_text=bc_seed)
    _paste_rotated_text(
        img,
        (962, _CARD_H // 2),
        bc_code,
        font=_load_font(16, bold=True),
        fill=(34, 40, 38),
        is_fa=False,
    )

    if effects.get("heavy_blur_back"):
        img = _apply_blur_glare(img)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def render_vehicle_card_pair_bytes(
    card: dict[str, Any],
    effects: dict[str, Any] | None = None,
) -> tuple[bytes, bytes]:
    """Render both FRONT and BACK JPEG bytes for a two-sided synthetic smart vehicle card."""
    return (
        render_front_card_bytes(card, effects=effects),
        render_back_card_bytes(card, effects=effects),
    )


def render_vehicle_card_pair(
    card: dict[str, Any],
    front_path: Path,
    back_path: Path,
    effects: dict[str, Any] | None = None,
) -> None:
    """Render both FRONT and BACK synthetic smart vehicle card images and save them to disk."""
    front_bytes, back_bytes = render_vehicle_card_pair_bytes(card, effects=effects)
    front_path.parent.mkdir(parents=True, exist_ok=True)
    back_path.parent.mkdir(parents=True, exist_ok=True)
    front_path.write_bytes(front_bytes)
    back_path.write_bytes(back_bytes)
