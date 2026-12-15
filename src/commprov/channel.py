"""Deterministic application-layer image codec and strict iso-budget channel."""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


ROI_REQUEST_META_BYTES = 96  # Compact JSON/protobuf ROI box + episode ID + headers


@dataclass
class ChannelDelivery:
    """Result of transmitting a single image payload under a byte cap."""
    delivered: bool
    image: Optional[Image.Image]
    payload_bytes: bytes
    sent_bytes: int
    metadata_bytes: int
    total_billed_bytes: int
    budget_bytes: Optional[int]
    fmt: str
    quality: Optional[int]
    source_size: Tuple[int, int]
    encoded_size: Tuple[int, int]
    psnr_db: Optional[float]
    payload_sha256: str
    codec_ms: float
    attempts: int
    crop_box_px: Optional[Tuple[int, int, int, int]] = None

    def summary(self) -> dict:
        return {
            "delivered": self.delivered,
            "sent_bytes": self.sent_bytes,
            "metadata_bytes": self.metadata_bytes,
            "total_billed_bytes": self.total_billed_bytes,
            "budget_bytes": self.budget_bytes,
            "fmt": self.fmt,
            "quality": self.quality,
            "source_size": list(self.source_size),
            "encoded_size": list(self.encoded_size),
            "psnr_db": round(self.psnr_db, 3) if self.psnr_db is not None else None,
            "payload_sha256": self.payload_sha256,
            "codec_ms": round(self.codec_ms, 3),
            "attempts": self.attempts,
            "crop_box_px": list(self.crop_box_px) if self.crop_box_px is not None else None,
        }


def _encode_pil(img: Image.Image, fmt: str, quality: int) -> bytes:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=2)
    else:
        img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _resize_long_side(img: Image.Image, max_long_side: Optional[int]) -> Image.Image:
    w, h = img.size
    if max_long_side is None or max(w, h) <= max_long_side:
        return img
    scale = max_long_side / float(max(w, h))
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def _compute_psnr(src: Image.Image, dec: Image.Image) -> Optional[float]:
    ref = np.asarray(src.resize(dec.size, Image.Resampling.LANCZOS), dtype=np.float64)
    rec = np.asarray(dec, dtype=np.float64)
    mse = float(np.mean((ref - rec) ** 2))
    if mse <= 0.0:
        return None
    return 10.0 * math.log10((255.0 ** 2) / mse)


def transmit_image(
    source_image: Image.Image,
    budget_bytes: Optional[int],
    fmt: str = "JPEG",
    initial_quality: int = 85,
    metadata_bytes: int = 0,
    long_sides: Sequence[Optional[int]] = (None, 1024, 800, 640, 520, 440, 360, 300, 240),
    qualities: Sequence[int] = (85, 70, 55, 40, 28, 18, 12),
    crop_box_px: Optional[Tuple[int, int, int, int]] = None,
) -> ChannelDelivery:
    """Deterministically encode source_image to fit strictly within budget_bytes.

    Always decodes from the actual transmitted byte payload so downstream
    receivers/models NEVER see pre-channel pixels.
    """
    t0 = perf_counter()
    img = source_image.convert("RGB")
    src_size = img.size
    fmt_u = fmt.upper()
    effective_cap = None if budget_bytes is None else budget_bytes - metadata_bytes

    if effective_cap is not None and effective_cap < 512:
        return ChannelDelivery(
            delivered=False,
            image=None,
            payload_bytes=b"",
            sent_bytes=0,
            metadata_bytes=metadata_bytes,
            total_billed_bytes=metadata_bytes,
            budget_bytes=budget_bytes,
            fmt=fmt_u,
            quality=None,
            source_size=src_size,
            encoded_size=(0, 0),
            psnr_db=None,
            payload_sha256="",
            codec_ms=(perf_counter() - t0) * 1000.0,
            attempts=0,
            crop_box_px=crop_box_px,
        )

    if effective_cap is None:
        raw = _encode_pil(img, fmt_u, initial_quality)
        dec = Image.open(io.BytesIO(raw)).convert("RGB")
        return ChannelDelivery(
            delivered=True,
            image=dec,
            payload_bytes=raw,
            sent_bytes=len(raw),
            metadata_bytes=metadata_bytes,
            total_billed_bytes=len(raw) + metadata_bytes,
            budget_bytes=None,
            fmt=fmt_u,
            quality=initial_quality if fmt_u == "JPEG" else None,
            source_size=src_size,
            encoded_size=dec.size,
            psnr_db=_compute_psnr(img, dec),
            payload_sha256=hashlib.sha256(raw).hexdigest(),
            codec_ms=(perf_counter() - t0) * 1000.0,
            attempts=1,
            crop_box_px=crop_box_px,
        )

    # Budgeted search: iterate resolution tiers and quality tiers prioritizing
    # legibility (preserve decent quality >= 40 at moderate resolution before
    # crushing quality to 12 at full resolution, which destroys small text).
    q_list = [q for q in qualities if q <= initial_quality] if fmt_u == "JPEG" else [initial_quality]
    if initial_quality not in q_list and fmt_u == "JPEG":
        q_list = [initial_quality] + q_list

    # Ordered (long_side, quality) schedule maximizing text legibility per byte.
    # Skip obviously infeasible mega-resolutions when cap is very small (pure speedup,
    # identical chosen candidate because full-res > 1024px at Q>=42 cannot fit < 22KB).
    eff_sides = list(long_sides)
    if fmt_u == "JPEG" and effective_cap <= 12500:
        eff_sides = [ls for ls in eff_sides if ls is not None and ls <= 640]
    elif fmt_u == "JPEG" and effective_cap <= 22000:
        eff_sides = [ls for ls in eff_sides if ls is not None and ls <= 800]

    schedule: list[tuple[Optional[int], int]] = []
    if fmt_u == "JPEG":
        for ls in eff_sides:
            for q in (85, 70, 55, 42):
                if q <= initial_quality:
                    schedule.append((ls, q))
        for ls in (640, 520, 440, 360, 300, 240):
            for q in (30, 22, 15, 10):
                if q <= initial_quality:
                    schedule.append((ls, q))
    else:
        for ls in long_sides:
            schedule.append((ls, initial_quality))

    seen_sizes: dict[Tuple[int, int], Image.Image] = {}
    attempts = 0
    chosen = None
    smallest = None

    for ls, q in schedule:
        resized = _resize_long_side(img, ls)
        sz = resized.size
        if sz not in seen_sizes:
            seen_sizes[sz] = resized
        else:
            resized = seen_sizes[sz]
        raw = _encode_pil(resized, fmt_u, q)
        attempts += 1
        if smallest is None or len(raw) < len(smallest[0]):
            smallest = (raw, sz, q)
        if len(raw) <= effective_cap:
            chosen = (raw, sz, q)
            break

    if chosen is None:
        raw, sz, q = smallest
        return ChannelDelivery(
            delivered=False,
            image=None,
            payload_bytes=b"",
            sent_bytes=0,
            metadata_bytes=metadata_bytes,
            total_billed_bytes=metadata_bytes,
            budget_bytes=budget_bytes,
            fmt=fmt_u,
            quality=q if fmt_u == "JPEG" else None,
            source_size=src_size,
            encoded_size=sz,
            psnr_db=None,
            payload_sha256="",
            codec_ms=(perf_counter() - t0) * 1000.0,
            attempts=attempts,
            crop_box_px=crop_box_px,
        )

    raw, sz, q = chosen
    dec = Image.open(io.BytesIO(raw)).convert("RGB")
    return ChannelDelivery(
        delivered=True,
        image=dec,
        payload_bytes=raw,
        sent_bytes=len(raw),
        metadata_bytes=metadata_bytes,
        total_billed_bytes=len(raw) + metadata_bytes,
        budget_bytes=budget_bytes,
        fmt=fmt_u,
        quality=q if fmt_u == "JPEG" else None,
        source_size=src_size,
        encoded_size=dec.size,
        psnr_db=_compute_psnr(img, dec),
        payload_sha256=hashlib.sha256(raw).hexdigest(),
        codec_ms=(perf_counter() - t0) * 1000.0,
        attempts=attempts,
        crop_box_px=crop_box_px,
    )


def transmit_roi_crop(
    source_image: Image.Image,
    norm_box: Tuple[float, float, float, float],
    remaining_budget_bytes: Optional[int],
    metadata_bytes: int = ROI_REQUEST_META_BYTES,
    initial_quality: int = 85,
) -> ChannelDelivery:
    """Sender-side ROI crop strictly bounded by remaining_budget_bytes.

    norm_box = (x1, y1, x2, y2) in [0, 1]^4 requested by the receiver from
    its Stage-1 preview (zero access to ground-truth annotations).
    """
    img = source_image.convert("RGB")
    w, h = img.size
    x1 = max(0, min(w - 32, int(round(norm_box[0] * w))))
    y1 = max(0, min(h - 32, int(round(norm_box[1] * h))))
    x2 = max(x1 + 32, min(w, int(round(norm_box[2] * w))))
    y2 = max(y1 + 32, min(h, int(round(norm_box[3] * h))))
    crop = img.crop((x1, y1, x2, y2))
    return transmit_image(
        crop,
        budget_bytes=remaining_budget_bytes,
        fmt="JPEG",
        initial_quality=initial_quality,
        metadata_bytes=metadata_bytes,
        crop_box_px=(x1, y1, x2, y2),
    )


def transmit_progressive_jpeg_pair(
    source_image: Image.Image,
    total_budget_bytes: Optional[int],
    alpha: float = 0.60,
    metadata_bytes: int = ROI_REQUEST_META_BYTES,
    initial_quality: int = 85,
) -> Tuple[ChannelDelivery, ChannelDelivery]:
    """Real Progressive JPEG two-stage refinement strictly within total_budget_bytes.

    Stage 1 sends the initial prefix bytes (<= alpha * total_budget_bytes) of a
    progressive JPEG stream whose full size fits within total_budget_bytes - metadata_bytes.
    Stage 2 sends ONLY the remaining residual bytes so Stage1 + Stage2 + metadata
    reconstructs the full progressive JPEG within exact iso-budget parity.
    """
    t0 = perf_counter()
    img = source_image.convert("RGB")
    src_size = img.size

    def _encode_prog(im: Image.Image, q: int) -> bytes:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q, optimize=True, progressive=True, subsampling=2)
        return buf.getvalue()

    if total_budget_bytes is None:
        raw = _encode_prog(img, initial_quality)
        dec = Image.open(io.BytesIO(raw)).convert("RGB")
        full = ChannelDelivery(
            delivered=True,
            image=dec,
            payload_bytes=raw,
            sent_bytes=len(raw),
            metadata_bytes=0,
            total_billed_bytes=len(raw),
            budget_bytes=None,
            fmt="JPEG-PROG",
            quality=initial_quality,
            source_size=src_size,
            encoded_size=dec.size,
            psnr_db=_compute_psnr(img, dec),
            payload_sha256=hashlib.sha256(raw).hexdigest(),
            codec_ms=(perf_counter() - t0) * 1000.0,
            attempts=1,
        )
        return full, full

    full_cap = total_budget_bytes - metadata_bytes
    stage1_cap = int(math.floor(total_budget_bytes * alpha))
    if full_cap < 1024 or stage1_cap < 512:
        fail = ChannelDelivery(
            delivered=False, image=None, payload_bytes=b"", sent_bytes=0,
            metadata_bytes=0, total_billed_bytes=0, budget_bytes=total_budget_bytes,
            fmt="JPEG-PROG", quality=None, source_size=src_size, encoded_size=(0, 0),
            psnr_db=None, payload_sha256="", codec_ms=(perf_counter() - t0) * 1000.0, attempts=0,
        )
        return fail, fail

    # Find highest-legibility progressive JPEG fitting inside full_cap
    long_sides = (None, 1024, 800, 640, 520, 440, 360, 300, 240)
    schedule: list[tuple[Optional[int], int]] = []
    for ls in long_sides:
        for q in (85, 70, 55, 42):
            if q <= initial_quality:
                schedule.append((ls, q))
    for ls in (640, 520, 440, 360, 300, 240):
        for q in (30, 22, 15, 10):
            if q <= initial_quality:
                schedule.append((ls, q))

    seen: dict[Tuple[int, int], Image.Image] = {}
    chosen = None
    attempts = 0
    for ls, q in schedule:
        r_im = _resize_long_side(img, ls)
        sz = r_im.size
        if sz not in seen:
            seen[sz] = r_im
        else:
            r_im = seen[sz]
        raw = _encode_prog(r_im, q)
        attempts += 1
        if len(raw) <= full_cap:
            chosen = (raw, sz, q)
            break

    if chosen is None:
        fail = ChannelDelivery(
            delivered=False, image=None, payload_bytes=b"", sent_bytes=0,
            metadata_bytes=0, total_billed_bytes=0, budget_bytes=total_budget_bytes,
            fmt="JPEG-PROG", quality=None, source_size=src_size, encoded_size=(0, 0),
            psnr_db=None, payload_sha256="", codec_ms=(perf_counter() - t0) * 1000.0, attempts=attempts,
        )
        return fail, fail

    full_raw, sz, q = chosen
    # Truncate stream at stage1_cap for coarse progressive scan preview
    s1_raw = full_raw[: min(len(full_raw), stage1_cap)]
    try:
        dec1 = Image.open(io.BytesIO(s1_raw)).convert("RGB")
        # Force pixel decode immediately to verify progressive prefix validity
        dec1.load()
    except Exception:
        # Ensure at least SOF + first SOS scan are decodable by falling back to clean baseline <= stage1_cap
        s1_fallback = transmit_image(img, budget_bytes=stage1_cap, initial_quality=initial_quality)
        dec1 = s1_fallback.image
        s1_raw = s1_fallback.payload_bytes

    dec2 = Image.open(io.BytesIO(full_raw)).convert("RGB")
    dec2.load()
    dt_ms = (perf_counter() - t0) * 1000.0

    rem_bytes = max(0, len(full_raw) - len(s1_raw))
    d1 = ChannelDelivery(
        delivered=dec1 is not None,
        image=dec1,
        payload_bytes=s1_raw,
        sent_bytes=len(s1_raw),
        metadata_bytes=0,
        total_billed_bytes=len(s1_raw),
        budget_bytes=stage1_cap,
        fmt="JPEG-PROG-S1",
        quality=q,
        source_size=src_size,
        encoded_size=dec1.size if dec1 is not None else (0, 0),
        psnr_db=_compute_psnr(img, dec1) if dec1 is not None else None,
        payload_sha256=hashlib.sha256(s1_raw).hexdigest(),
        codec_ms=dt_ms,
        attempts=attempts,
    )
    d2 = ChannelDelivery(
        delivered=True,
        image=dec2,
        payload_bytes=full_raw[len(s1_raw):] if rem_bytes > 0 else b"",
        sent_bytes=rem_bytes,
        metadata_bytes=metadata_bytes,
        total_billed_bytes=rem_bytes + metadata_bytes,
        budget_bytes=total_budget_bytes - len(s1_raw),
        fmt="JPEG-PROG-S2",
        quality=q,
        source_size=src_size,
        encoded_size=dec2.size,
        psnr_db=_compute_psnr(img, dec2),
        payload_sha256=hashlib.sha256(full_raw).hexdigest(),
        codec_ms=dt_ms,
        attempts=attempts,
    )
    return d1, d2


def transmission_delay_ms(total_bytes: int, bandwidth_mbps: float, propagation_ms: float = 20.0) -> float:
    """Idealized link serialization + propagation delay in milliseconds."""
    if bandwidth_mbps <= 0:
        raise ValueError("bandwidth_mbps must be positive")
    return (8.0 * total_bytes) / (bandwidth_mbps * 1e6) * 1000.0 + propagation_ms
