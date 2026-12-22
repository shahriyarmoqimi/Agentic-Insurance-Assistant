"""Image EXIF transpose, RGB normalization, safe resize, and base64 JPEG encoding."""

from __future__ import annotations

import base64
import io
import time

from PIL import Image, ImageOps

from bimeh_ai.config import settings

# Prevent decompression bomb DoS attacks on public uploads
Image.MAX_IMAGE_PIXELS = 25_000_000


def preprocess_image(image_bytes: bytes, *, max_width: int | None = None, jpeg_quality: int | None = None) -> tuple[str, float]:
    """Normalize orientation, resize to max width, JPEG-encode, and return (base64, ms)."""
    start = time.perf_counter()
    target_w = max_width or settings.sodour_yar_max_image_width
    target_q = jpeg_quality or settings.sodour_yar_jpeg_quality

    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")

        if img.width > target_w:
            ratio = target_w / float(img.width)
            new_h = max(1, int(img.height * ratio))
            img = img.resize((target_w, new_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=target_q, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return b64, elapsed_ms


def preprocess_card_pair(
    front_bytes: bytes,
    back_bytes: bytes,
    *,
    max_width: int | None = None,
    jpeg_quality: int | None = None,
) -> tuple[str, str, float]:
    """Preprocess both front and back vehicle card images and return (front_b64, back_b64, total_ms)."""
    front_b64, ms_front = preprocess_image(front_bytes, max_width=max_width, jpeg_quality=jpeg_quality)
    back_b64, ms_back = preprocess_image(back_bytes, max_width=max_width, jpeg_quality=jpeg_quality)
    return front_b64, back_b64, round(ms_front + ms_back, 2)
