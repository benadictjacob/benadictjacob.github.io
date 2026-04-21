"""CKYC image compression pipeline.

This module exposes ``process_image`` for compressing user-uploaded photos
into a JPEG payload that targets <= 50 KB.
"""

from __future__ import annotations

import base64
import binascii
import io
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

TARGET_KB = 50
MAX_SIZE_MB = 5
NORMAL_LIMIT_MB = 1
MAX_WIDTH = 300
AGGRESSIVE_WIDTH = 500
MIN_QUALITY = 25
MAX_QUALITY = 85


Result = dict[str, Any]


def _size_kb(data: bytes) -> float:
    return len(data) / 1024.0


def _decode_if_base64(data: bytes | str) -> bytes:
    if isinstance(data, bytes):
        return data
    if not isinstance(data, str):
        raise TypeError("Input must be bytes or base64 string")

    payload = data.strip()
    # Support data URI payloads: data:image/jpeg;base64,...
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image input") from exc


def _resize_to_width(img: Image.Image, width: int) -> Image.Image:
    if img.width <= width:
        return img

    height = max(1, int(img.height * (width / img.width)))
    return img.resize((width, height), Image.Resampling.BILINEAR)


def _encode_jpeg(img: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    # Not passing EXIF/ICC strips metadata.
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def _binary_search_jpeg(img: Image.Image, target_kb: int) -> bytes | None:
    low = MIN_QUALITY
    high = MAX_QUALITY
    best: bytes | None = None

    while low <= high:
        quality = (low + high) // 2
        candidate = _encode_jpeg(img, quality)
        if _size_kb(candidate) <= target_kb:
            best = candidate
            low = quality + 1  # maximize quality while staying <= target
        else:
            high = quality - 1

    return best


def process_image(data: bytes | str) -> Result:
    """Process uploaded image bytes/base64 for CKYC verification.

    Returns a dictionary containing:
      - status: pass | compressed | reject | fail
      - image: final image bytes (for pass/compressed)
      - size_kb: final image size in KB (when available)
      - reason: rejection/failure reason (when applicable)
    """

    try:
        raw = _decode_if_base64(data)
    except (TypeError, ValueError) as exc:
        return {"status": "fail", "reason": str(exc)}

    initial_kb = _size_kb(raw)
    initial_mb = initial_kb / 1024.0

    if initial_mb > MAX_SIZE_MB:
        return {
            "status": "reject",
            "reason": "File too large (> 5 MB)",
            "size_kb": round(initial_kb, 2),
        }

    if initial_kb <= TARGET_KB:
        return {"status": "pass", "image": raw, "size_kb": round(initial_kb, 2)}

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            img = ImageOps.exif_transpose(opened)
            if img.mode != "RGB":
                img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        return {"status": "fail", "reason": f"Unsupported image data: {exc}"}

    cleaned = _encode_jpeg(img, MAX_QUALITY)
    cleaned_kb = _size_kb(cleaned)
    if cleaned_kb <= TARGET_KB:
        return {
            "status": "compressed",
            "image": cleaned,
            "size_kb": round(cleaned_kb, 2),
        }

    if initial_mb <= NORMAL_LIMIT_MB:
        img = _resize_to_width(img, MAX_WIDTH)
    else:
        img = _resize_to_width(img, AGGRESSIVE_WIDTH)
        img = _resize_to_width(img, MAX_WIDTH)

    compressed = _binary_search_jpeg(img, TARGET_KB)
    if compressed is None:
        return {
            "status": "fail",
            "reason": "Cannot compress under 50 KB within quality bounds",
        }

    return {
        "status": "compressed",
        "image": compressed,
        "size_kb": round(_size_kb(compressed), 2),
    }
