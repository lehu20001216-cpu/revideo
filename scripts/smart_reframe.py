"""smart_reframe.py - Smart Reframe / Cross-Aspect-Ratio Adaptation for revideo.

Converts images and videos across aspect ratios (e.g., 16:9 -> 9:16, 16:9 -> 1:1,
9:16 -> 16:9, 4:5, 4:3, or custom W:H) using saliency-aware subject detection,
temporally smoothed pan-and-scan camera planning with scene-cut snapping,
FFmpeg filtergraph generation, and deterministic Python/OpenCV rendering.

Usage:
    python scripts/smart_reframe.py <input> --aspect 9:16 --output <out>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

SCHEMA_VERSION = "1.0"

ASPECT_PRESETS: Dict[str, Tuple[int, int]] = {
    "9:16": (9, 16),
    "16:9": (16, 9),
    "1:1": (1, 1),
    "4:5": (4, 5),
    "4:3": (4, 3),
}

ASPECT_ALIASES: Dict[str, str] = {
    "portrait": "9:16",
    "vertical": "9:16",
    "shorts": "9:16",
    "reels": "9:16",
    "tiktok": "9:16",
    "landscape": "16:9",
    "widescreen": "16:9",
    "square": "1:1",
    "instagram": "4:5",
    "classic": "4:3",
}

DEFAULT_RESOLUTIONS: Dict[str, Tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "4:3": (1440, 1080),
}

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff",
}

_FACE_CASCADE_CACHE: Optional[Any] = None
_FACE_CASCADE_LOADED: bool = False


# ---------------------------------------------------------------------------
# Aspect Ratio & Crop Geometry
# ---------------------------------------------------------------------------

def parse_aspect_ratio(
    aspect: Union[str, Tuple[float, float], List[float]],
) -> Tuple[float, float]:
    """Parse an aspect ratio preset name, 'W:H' string, or (w, h) tuple.

    Returns positive finite ``(w, h)`` floats.
    Raises ``ValueError`` on invalid input.
    """
    if isinstance(aspect, (tuple, list)):
        if len(aspect) != 2:
            raise ValueError(f"Aspect ratio tuple must have 2 elements, got {aspect!r}")
        w, h = float(aspect[0]), float(aspect[1])
    elif isinstance(aspect, str):
        key = aspect.strip().lower()
        if not key:
            raise ValueError("Aspect ratio string cannot be empty")
        key = ASPECT_ALIASES.get(key, key)
        if key in ASPECT_PRESETS:
            pw, ph = ASPECT_PRESETS[key]
            return (float(pw), float(ph))
        sep = ":" if ":" in key else ("/" if "/" in key else None)
        if sep is None:
            raise ValueError(
                f"Invalid aspect ratio {aspect!r}. Expected preset ({', '.join(ASPECT_PRESETS)}) or 'W:H'."
            )
        parts = key.split(sep)
        if len(parts) != 2:
            raise ValueError(f"Invalid aspect ratio format: {aspect!r}")
        try:
            w, h = float(parts[0].strip()), float(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"Non-numeric aspect ratio: {aspect!r}") from exc
    else:
        raise ValueError(f"Unsupported aspect ratio type: {type(aspect).__name__}")

    if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
        raise ValueError(f"Aspect ratio values must be positive finite numbers, got ({w}, {h})")
    return (w, h)


def parse_resolution(
    resolution: Union[str, Tuple[int, int], List[int]],
) -> Tuple[int, int]:
    """Parse a target resolution such as '1080x1920' or (1080, 1920)."""
    if isinstance(resolution, (tuple, list)):
        if len(resolution) != 2:
            raise ValueError(f"Resolution must have 2 elements, got {resolution!r}")
        w, h = int(resolution[0]), int(resolution[1])
    elif isinstance(resolution, str):
        cleaned = resolution.strip().lower().replace(":", "x")
        parts = cleaned.split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid resolution format {resolution!r}; expected 'WxH'")
        try:
            w, h = int(parts[0].strip()), int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"Non-integer resolution: {resolution!r}") from exc
    else:
        raise ValueError(f"Unsupported resolution type: {type(resolution).__name__}")

    if w <= 0 or h <= 0:
        raise ValueError(f"Resolution dimensions must be positive, got ({w}, {h})")
    return (w, h)


def compute_crop_window(
    src_w: int,
    src_h: int,
    aspect: Union[str, Tuple[float, float], List[float]],
    ensure_even: bool = True,
) -> Tuple[int, int]:
    """Compute the maximal in-frame crop window ``(crop_w, crop_h)`` for target aspect ratio.

    Guarantees ``1 <= crop_w <= src_w`` and ``1 <= crop_h <= src_h``.
    When ``ensure_even=True`` and source dimensions are >= 2, dimensions are
    rounded to even integers for video codec compatibility.
    """
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Source dimensions must be positive, got ({src_w}, {src_h})")

    ar_w, ar_h = parse_aspect_ratio(aspect)
    target_ratio = ar_w / ar_h
    src_ratio = src_w / src_h

    if abs(src_ratio - target_ratio) < 1e-6:
        crop_w, crop_h = src_w, src_h
    elif src_ratio > target_ratio:
        # Source is wider than target (e.g., 16:9 -> 9:16): height-constrained
        crop_h = src_h
        crop_w = int(round(src_h * target_ratio))
    else:
        # Source is taller than target (e.g., 9:16 -> 16:9): width-constrained
        crop_w = src_w
        crop_h = int(round(src_w / target_ratio))

    crop_w = max(1, min(src_w, crop_w))
    crop_h = max(1, min(src_h, crop_h))

    if ensure_even:
        if src_w >= 2:
            if crop_w % 2 != 0:
                crop_w = crop_w + 1 if crop_w + 1 <= src_w else max(2, crop_w - 1)
        if src_h >= 2:
            if crop_h % 2 != 0:
                crop_h = crop_h + 1 if crop_h + 1 <= src_h else max(2, crop_h - 1)

    return (crop_w, crop_h)


def clamp_crop_origin(
    cx: float,
    cy: float,
    crop_w: int,
    crop_h: int,
    src_w: int,
    src_h: int,
) -> Tuple[float, float]:
    """Convert subject center ``(cx, cy)`` into clamped top-left crop origin ``(x, y)``."""
    max_x = float(max(0, src_w - crop_w))
    max_y = float(max(0, src_h - crop_h))
    x = min(max(float(cx) - crop_w / 2.0, 0.0), max_x)
    y = min(max(float(cy) - crop_h / 2.0, 0.0), max_y)
    return (x, y)


# ---------------------------------------------------------------------------
# Frame-Level Saliency & Subject-Center Estimation
# ---------------------------------------------------------------------------

def _to_bgr(frame: np.ndarray) -> np.ndarray:
    """Normalize 2D grayscale, 3-channel BGR, or 4-channel BGRA frame to uint8 BGR."""
    if frame is None or frame.size == 0:
        raise ValueError("Input frame is empty")
    arr = frame
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"Unsupported frame shape: {arr.shape}")


def _get_face_cascade() -> Optional[Any]:
    """Lazily load OpenCV's frontal-face Haar cascade when available."""
    global _FACE_CASCADE_CACHE, _FACE_CASCADE_LOADED
    if _FACE_CASCADE_LOADED:
        return _FACE_CASCADE_CACHE
    _FACE_CASCADE_LOADED = True
    try:
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if not haar_dir:
            return None
        xml_path = os.path.join(haar_dir, "haarcascade_frontalface_default.xml")
        if not os.path.isfile(xml_path):
            return None
        cascade = cv2.CascadeClassifier(xml_path)
        if cascade.empty():
            return None
        _FACE_CASCADE_CACHE = cascade
    except Exception:
        _FACE_CASCADE_CACHE = None
    return _FACE_CASCADE_CACHE


def _normalize_map(m: np.ndarray) -> np.ndarray:
    """Normalize a non-negative 2D float map to [0, 1] safely."""
    m = np.maximum(m.astype(np.float32), 0.0)
    hi = float(m.max())
    if hi <= 1e-6:
        return np.zeros_like(m, dtype=np.float32)
    return m / hi


def _spectral_residual_saliency(gray: np.ndarray) -> np.ndarray:
    """Compute spectral residual saliency (Hou & Zhang) on a grayscale image."""
    h, w = gray.shape
    # Work at compact resolution (64px on longest side) for classic spectral residual
    scale = 64.0 / max(h, w, 1)
    sw = max(8, int(round(w * scale)))
    sh = max(8, int(round(h * scale)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    fft = np.fft.fft2(small)
    log_amp = np.log(np.abs(fft) + 1e-6)
    phase = np.angle(fft)

    avg_log_amp = cv2.blur(log_amp.astype(np.float32), (3, 3))
    spectral_res = log_amp - avg_log_amp

    saliency = np.abs(np.fft.ifft2(np.exp(spectral_res + 1j * phase))) ** 2
    saliency = cv2.GaussianBlur(saliency.astype(np.float32), (5, 5), 0)
    saliency = cv2.resize(saliency, (w, h), interpolation=cv2.INTER_LINEAR)
    return _normalize_map(saliency)


def compute_saliency_map(
    frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    *,
    work_max_dim: int = 256,
    use_face_boost: bool = True,
    edge_weight: float = 0.35,
    color_weight: float = 0.35,
    spectral_weight: float = 0.20,
    motion_weight: float = 0.35,
    face_weight: float = 0.60,
    center_prior_strength: float = 0.12,
) -> np.ndarray:
    """Compute a normalized [0, 1] saliency map at working resolution.

    Combines:
      - Gradient/edge energy (Sobel magnitude)
      - Color contrast saliency (Lab distance from median background color)
      - Spectral residual saliency (FFT log-amplitude residual)
      - Optional motion saliency (frame difference against ``prev_frame``)
      - Optional Haar cascade face boost when available
      - Gentle Gaussian center prior to stabilize near-uniform scenes
    """
    bgr = _to_bgr(frame)
    orig_h, orig_w = bgr.shape[:2]

    scale = min(1.0, float(work_max_dim) / max(orig_h, orig_w, 1))
    ww = max(16, int(round(orig_w * scale)))
    wh = max(16, int(round(orig_h * scale)))
    small = cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Check if frame is nearly uniform (no visual information)
    if float(gray.std()) < 1.0 and float(small.std()) < 1.0:
        return np.zeros((wh, ww), dtype=np.float32)

    # 1. Gradient / edge energy
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_mag = cv2.GaussianBlur(grad_mag, (7, 7), 0)
    edge_map = _normalize_map(grad_mag)

    # 2. Color contrast saliency in CIE Lab space (relative to median color)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    blurred_lab = cv2.GaussianBlur(lab, (5, 5), 0)
    med_color = np.median(blurred_lab.reshape(-1, 3), axis=0)
    color_dist = np.linalg.norm(blurred_lab - med_color, axis=2)
    color_dist = cv2.GaussianBlur(color_dist.astype(np.float32), (7, 7), 0)
    color_map = _normalize_map(color_dist)

    # 3. Spectral residual saliency
    spectral_map = _spectral_residual_saliency(gray)

    combined = (
        edge_weight * edge_map
        + color_weight * color_map
        + spectral_weight * spectral_map
    )

    # 4. Optional motion saliency between consecutive frames
    if prev_frame is not None and motion_weight > 0.0:
        try:
            prev_bgr = _to_bgr(prev_frame)
            if prev_bgr.shape[:2] == bgr.shape[:2]:
                prev_small = (
                    cv2.resize(prev_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
                    if scale < 1.0
                    else prev_bgr
                )
                prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
                if float(diff.max()) > 4.0:
                    diff = cv2.GaussianBlur(diff, (9, 9), 0)
                    motion_map = _normalize_map(diff)
                    combined = combined + motion_weight * motion_map
        except Exception:
            pass

    # 5. Optional Haar cascade face boost
    if use_face_boost and face_weight > 0.0:
        cascade = _get_face_cascade()
        if cascade is not None:
            try:
                min_face = max(16, min(ww, wh) // 10)
                faces = cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(min_face, min_face),
                )
                if len(faces) > 0:
                    face_map = np.zeros((wh, ww), dtype=np.float32)
                    yy, xx = np.mgrid[0:wh, 0:ww].astype(np.float32)
                    for (fx, fy, fw, fh) in faces:
                        fcx = fx + fw * 0.5
                        fcy = fy + fh * 0.5
                        sx = max(fw * 0.6, 4.0)
                        sy = max(fh * 0.6, 4.0)
                        blob = np.exp(
                            -(((xx - fcx) ** 2) / (2.0 * sx * sx) + ((yy - fcy) ** 2) / (2.0 * sy * sy))
                        )
                        face_map = np.maximum(face_map, blob.astype(np.float32))
                    combined = combined + face_weight * face_map
            except Exception:
                pass

    # 6. Gentle center prior to avoid drift in ambiguous/uniform regions
    if center_prior_strength > 0.0:
        yy, xx = np.mgrid[0:wh, 0:ww].astype(np.float32)
        nx = (xx - (ww - 1) * 0.5) / max(ww * 0.5, 1.0)
        ny = (yy - (wh - 1) * 0.5) / max(wh * 0.5, 1.0)
        center_prior = np.exp(-0.5 * (nx * nx + ny * ny)).astype(np.float32)
        combined = combined * (1.0 - center_prior_strength + center_prior_strength * center_prior)

    return _normalize_map(combined)


def estimate_subject_center(
    frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    *,
    use_face_boost: bool = True,
    top_percentile: float = 0.65,
    energy_threshold: float = 0.02,
    return_saliency: bool = False,
) -> Dict[str, Any]:
    """Estimate the primary subject center ``(cx, cy)`` in pixel coordinates.

    Falls back safely to the exact frame center ``(w/2, h/2)`` when the frame
    has negligible visual saliency (e.g. blank/uniform frames).
    """
    bgr = _to_bgr(frame)
    orig_h, orig_w = bgr.shape[:2]

    sal = compute_saliency_map(
        bgr,
        prev_frame=prev_frame,
        use_face_boost=use_face_boost,
    )
    wh, ww = sal.shape
    sal_max = float(sal.max())
    sal_mean = float(sal.mean())

    if sal_max <= 1e-5 or (sal_max - sal_mean) < energy_threshold:
        result: Dict[str, Any] = {
            "cx": orig_w / 2.0,
            "cy": orig_h / 2.0,
            "nx": 0.5,
            "ny": 0.5,
            "confidence": 0.0,
            "fallback": True,
        }
        if return_saliency:
            result["saliency_map"] = sal
        return result

    # Focus centroid on salient peak regions so background noise doesn't dilute subject position
    thresh = sal_max * float(np.clip(top_percentile, 0.1, 0.95))
    weights = np.where(sal >= thresh, sal, 0.0).astype(np.float64)
    total_w = float(weights.sum())
    if total_w <= 1e-8:
        weights = sal.astype(np.float64)
        total_w = float(weights.sum())

    ys, xs = np.mgrid[0:wh, 0:ww]
    mean_x = float((xs * weights).sum() / total_w)
    mean_y = float((ys * weights).sum() / total_w)

    nx = float(np.clip((mean_x + 0.5) / ww, 0.0, 1.0))
    ny = float(np.clip((mean_y + 0.5) / wh, 0.0, 1.0))
    cx = nx * orig_w
    cy = ny * orig_h
    confidence = float(np.clip((sal_max - sal_mean) / max(sal_max, 1e-6), 0.0, 1.0))

    result = {
        "cx": cx,
        "cy": cy,
        "nx": nx,
        "ny": ny,
        "confidence": confidence,
        "fallback": False,
    }
    if return_saliency:
        result["saliency_map"] = sal
    return result


def detect_scene_cut(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    threshold: float = 0.45,
) -> Tuple[bool, float]:
    """Detect whether a hard scene cut occurred between two consecutive frames.

    Returns ``(is_cut, discontinuity_score)`` where score is in ``[0, 1]``.
    """
    a = _to_bgr(prev_frame)
    b = _to_bgr(curr_frame)
    if a.shape != b.shape:
        return (True, 1.0)

    a_small = cv2.resize(a, (96, 54), interpolation=cv2.INTER_AREA)
    b_small = cv2.resize(b, (96, 54), interpolation=cv2.INTER_AREA)

    # Normalized mean absolute pixel difference
    mad = float(np.mean(np.abs(a_small.astype(np.float32) - b_small.astype(np.float32))) / 255.0)

    # Color histogram Bhattacharyya distance in HSV space
    hsv_a = cv2.cvtColor(a_small, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(b_small, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, 0, 1, cv2.NORM_MINMAX)
    hist_dist = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))
    if not math.isfinite(hist_dist):
        hist_dist = 0.0

    score = float(np.clip(0.55 * hist_dist + 0.45 * min(1.0, mad * 2.5), 0.0, 1.0))
    return (score >= threshold, score)


# ---------------------------------------------------------------------------
# Temporally Smoothed Crop Trajectory Planner
# ---------------------------------------------------------------------------

def plan_reframe_trajectory(
    samples: Sequence[Dict[str, Any]],
    src_w: int,
    src_h: int,
    aspect: Union[str, Tuple[float, float], List[float]] = "9:16",
    *,
    fps: float = 30.0,
    deadband_ratio: float = 0.04,
    ema_alpha: float = 0.22,
    max_velocity_ratio: float = 0.65,
    ensure_even: bool = True,
    target_size: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Plan a temporally smoothed pan-and-scan crop trajectory.

    Parameters
    ----------
    samples:
        Sequence of dicts with keys ``frame`` (int), ``cx`` (float), ``cy`` (float),
        and optional ``is_cut`` (bool) / ``time`` (float).
    src_w, src_h:
        Source video/image dimensions in pixels.
    aspect:
        Target aspect ratio preset or ``W:H`` string / tuple.
    fps:
        Frame rate used to compute timestamps and velocity limits.
    deadband_ratio:
        Fraction of crop dimension ignored as micro-jitter deadband around
        current camera position.
    ema_alpha:
        Exponential moving average smoothing factor in ``(0, 1]``.
    max_velocity_ratio:
        Maximum pan speed expressed as fraction of source dimension per second.
    ensure_even:
        Round crop window dimensions to even numbers for video codec safety.
    target_size:
        Optional output ``(out_w, out_h)``; defaults to ``(crop_w, crop_h)``.

    Returns
    -------
    dict
        Structured reframe plan ready for rendering, FFmpeg filter building,
        or JSON serialization.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if not (0.0 < ema_alpha <= 1.0):
        raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
    if deadband_ratio < 0.0:
        raise ValueError(f"deadband_ratio must be >= 0, got {deadband_ratio}")
    if max_velocity_ratio <= 0.0:
        raise ValueError(f"max_velocity_ratio must be > 0, got {max_velocity_ratio}")

    ar_w, ar_h = parse_aspect_ratio(aspect)
    crop_w, crop_h = compute_crop_window(src_w, src_h, (ar_w, ar_h), ensure_even=ensure_even)
    out_w, out_h = target_size if target_size is not None else (crop_w, crop_h)

    max_x = float(max(0, src_w - crop_w))
    max_y = float(max(0, src_h - crop_h))

    deadband_x = deadband_ratio * crop_w
    deadband_y = deadband_ratio * crop_h
    max_vel_x = max_velocity_ratio * src_w  # px/sec
    max_vel_y = max_velocity_ratio * src_h  # px/sec

    if not samples:
        default_x, default_y = clamp_crop_origin(
            src_w / 2.0, src_h / 2.0, crop_w, crop_h, src_w, src_h
        )
        keyframes = [{
            "frame": 0,
            "time": 0.0,
            "x": round(default_x, 3),
            "y": round(default_y, 3),
            "cx": round(src_w / 2.0, 3),
            "cy": round(src_h / 2.0, 3),
            "is_cut": False,
        }]
        return {
            "schema_version": SCHEMA_VERSION,
            "source": {"width": int(src_w), "height": int(src_h), "fps": float(fps)},
            "target": {
                "aspect": aspect if isinstance(aspect, str) else f"{ar_w:g}:{ar_h:g}",
                "aspect_ratio": [ar_w, ar_h],
                "width": int(out_w),
                "height": int(out_h),
            },
            "crop": {"width": int(crop_w), "height": int(crop_h)},
            "config": {
                "deadband_ratio": float(deadband_ratio),
                "ema_alpha": float(ema_alpha),
                "max_velocity_ratio": float(max_velocity_ratio),
                "ensure_even": bool(ensure_even),
            },
            "scene_cuts": [],
            "keyframes": keyframes,
        }

    ordered = sorted(samples, key=lambda s: int(s.get("frame", 0)))
    keyframes: List[Dict[str, Any]] = []
    scene_cuts: List[int] = []

    curr_x: Optional[float] = None
    curr_y: Optional[float] = None
    prev_frame_idx: Optional[int] = None

    for idx, sample in enumerate(ordered):
        frame_idx = int(sample.get("frame", idx))
        t = float(sample.get("time", frame_idx / fps))
        cx = float(sample.get("cx", src_w / 2.0))
        cy = float(sample.get("cy", src_h / 2.0))
        is_cut = bool(sample.get("is_cut", False))

        tx, ty = clamp_crop_origin(cx, cy, crop_w, crop_h, src_w, src_h)

        if curr_x is None or curr_y is None or is_cut:
            curr_x, curr_y = tx, ty
            if is_cut and idx > 0:
                scene_cuts.append(frame_idx)
        else:
            dt = max(1.0 / fps, (frame_idx - (prev_frame_idx or 0)) / fps)
            max_step_x = max_vel_x * dt
            max_step_y = max_vel_y * dt

            dx = tx - curr_x
            if abs(dx) <= deadband_x:
                step_x = 0.0
            else:
                # Pull target just inside deadband edge for smooth entry/exit
                eff_dx = dx - math.copysign(deadband_x, dx)
                step_x = ema_alpha * eff_dx
                step_x = max(-max_step_x, min(max_step_x, step_x))

            dy = ty - curr_y
            if abs(dy) <= deadband_y:
                step_y = 0.0
            else:
                eff_dy = dy - math.copysign(deadband_y, dy)
                step_y = ema_alpha * eff_dy
                step_y = max(-max_step_y, min(max_step_y, step_y))

            curr_x = min(max(curr_x + step_x, 0.0), max_x)
            curr_y = min(max(curr_y + step_y, 0.0), max_y)

        prev_frame_idx = frame_idx
        keyframes.append({
            "frame": frame_idx,
            "time": round(t, 6),
            "x": round(curr_x, 3),
            "y": round(curr_y, 3),
            "cx": round(cx, 3),
            "cy": round(cy, 3),
            "is_cut": bool(is_cut and idx > 0),
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "source": {"width": int(src_w), "height": int(src_h), "fps": float(fps)},
        "target": {
            "aspect": aspect if isinstance(aspect, str) else f"{ar_w:g}:{ar_h:g}",
            "aspect_ratio": [ar_w, ar_h],
            "width": int(out_w),
            "height": int(out_h),
        },
        "crop": {"width": int(crop_w), "height": int(crop_h)},
        "config": {
            "deadband_ratio": float(deadband_ratio),
            "ema_alpha": float(ema_alpha),
            "max_velocity_ratio": float(max_velocity_ratio),
            "ensure_even": bool(ensure_even),
        },
        "scene_cuts": scene_cuts,
        "keyframes": keyframes,
    }


def interpolate_crop_at_frame(
    keyframes: Sequence[Dict[str, Any]],
    frame_idx: int,
) -> Tuple[float, float]:
    """Evaluate piecewise-linear ``(x, y)`` at ``frame_idx``, respecting scene cuts."""
    if not keyframes:
        return (0.0, 0.0)
    if frame_idx <= keyframes[0]["frame"]:
        return (float(keyframes[0]["x"]), float(keyframes[0]["y"]))
    if frame_idx >= keyframes[-1]["frame"]:
        return (float(keyframes[-1]["x"]), float(keyframes[-1]["y"]))

    # Binary search for rightmost keyframe with frame <= frame_idx
    lo, hi = 0, len(keyframes) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if keyframes[mid]["frame"] <= frame_idx:
            lo = mid + 1
        else:
            hi = mid - 1
    i = max(0, hi)
    kf0 = keyframes[i]
    if i + 1 >= len(keyframes) or kf0["frame"] == frame_idx:
        return (float(kf0["x"]), float(kf0["y"]))

    kf1 = keyframes[i + 1]
    # Never interpolate across a scene cut: hold kf0 until kf1's exact frame
    if kf1.get("is_cut", False):
        return (float(kf0["x"]), float(kf0["y"]))

    span = kf1["frame"] - kf0["frame"]
    if span <= 0:
        return (float(kf1["x"]), float(kf1["y"]))
    alpha = (frame_idx - kf0["frame"]) / float(span)
    x = float(kf0["x"]) + (float(kf1["x"]) - float(kf0["x"])) * alpha
    y = float(kf0["y"]) + (float(kf1["y"]) - float(kf0["y"])) * alpha
    return (x, y)


# ---------------------------------------------------------------------------
# FFmpeg Filtergraph Builder
# ---------------------------------------------------------------------------

def _rdp_simplify_segment(
    segment: Sequence[Dict[str, Any]],
    tolerance_px: float,
) -> List[Dict[str, Any]]:
    """Ramer-Douglas-Peucker simplification on a continuous (non-cut) keyframe segment."""
    if len(segment) <= 2:
        return list(segment)

    first = segment[0]
    last = segment[-1]
    f0, f1 = float(first["frame"]), float(last["frame"])
    span = f1 - f0

    max_err = -1.0
    split_idx = 0
    for idx in range(1, len(segment) - 1):
        pt = segment[idx]
        if span <= 0:
            err = math.hypot(pt["x"] - first["x"], pt["y"] - first["y"])
        else:
            alpha = (float(pt["frame"]) - f0) / span
            ix = first["x"] + (last["x"] - first["x"]) * alpha
            iy = first["y"] + (last["y"] - first["y"]) * alpha
            err = math.hypot(pt["x"] - ix, pt["y"] - iy)
        if err > max_err:
            max_err = err
            split_idx = idx

    if max_err > tolerance_px:
        left = _rdp_simplify_segment(segment[: split_idx + 1], tolerance_px)
        right = _rdp_simplify_segment(segment[split_idx:], tolerance_px)
        return left[:-1] + right
    return [first, last]


def simplify_keyframes(
    keyframes: Sequence[Dict[str, Any]],
    tolerance_px: float = 1.5,
    max_points: int = 80,
) -> List[Dict[str, Any]]:
    """Simplify keyframes via RDP per continuous segment while preserving scene cuts."""
    if len(keyframes) <= 2:
        return list(keyframes)

    # Split into continuous segments at scene cuts
    segments: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    for kf in keyframes:
        if kf.get("is_cut", False) and current:
            segments.append(current)
            current = [kf]
        else:
            current.append(kf)
    if current:
        segments.append(current)

    tol = max(0.0, float(tolerance_px))
    for _ in range(8):
        simplified: List[Dict[str, Any]] = []
        for seg in segments:
            simplified.extend(_rdp_simplify_segment(seg, tol))
        if len(simplified) <= max_points:
            return simplified
        tol = max(tol * 2.0, 2.0)

    # Final fallback: uniformly decimate interior points of long segments
    simplified = []
    budget = max(2, max_points // max(len(segments), 1))
    for seg in segments:
        if len(seg) <= budget:
            simplified.extend(seg)
        else:
            idxs = np.linspace(0, len(seg) - 1, budget).round().astype(int)
            seen = set()
            for i in idxs:
                if int(i) not in seen:
                    seen.add(int(i))
                    simplified.append(seg[int(i)])
    return simplified


def _build_axis_expr(
    keyframes: Sequence[Dict[str, Any]],
    axis: str,
) -> str:
    """Build a piecewise-linear FFmpeg expression over frame number ``n``."""
    if not keyframes:
        return "0"

    vals = [float(kf[axis]) for kf in keyframes]
    if max(vals) - min(vals) < 1e-3:
        return f"{vals[0]:.2f}"

    # Build segments from right to left as nested if(lt(n, next_frame), seg_expr, rest)
    expr = f"{float(keyframes[-1][axis]):.2f}"
    for i in range(len(keyframes) - 2, -1, -1):
        kf0 = keyframes[i]
        kf1 = keyframes[i + 1]
        n0 = int(kf0["frame"])
        n1 = int(kf1["frame"])
        v0 = float(kf0[axis])
        v1 = float(kf1[axis])

        if kf1.get("is_cut", False) or n1 <= n0 or abs(v1 - v0) < 1e-3:
            seg_expr = f"{v0:.2f}"
        else:
            slope = (v1 - v0) / float(n1 - n0)
            seg_expr = f"({v0:.2f}+({slope:.6f})*(n-{n0}))"

        expr = f"if(lt(n,{n1}),{seg_expr},{expr})"
    return expr


def build_ffmpeg_reframe_filter(
    plan: Dict[str, Any],
    *,
    out_w: Optional[int] = None,
    out_h: Optional[int] = None,
    tolerance_px: float = 1.5,
    max_points: int = 80,
) -> str:
    """Build an FFmpeg ``-vf`` filtergraph string from a reframe plan.

    Generates piecewise-linear ``crop`` expressions over frame index ``n``,
    followed by ``scale`` and ``setsar=1`` to the target resolution.
    """
    crop_w = int(plan["crop"]["width"])
    crop_h = int(plan["crop"]["height"])
    target_w = int(out_w if out_w is not None else plan["target"]["width"])
    target_h = int(out_h if out_h is not None else plan["target"]["height"])

    keyframes = plan.get("keyframes", [])
    simplified = simplify_keyframes(keyframes, tolerance_px=tolerance_px, max_points=max_points)

    x_expr = _build_axis_expr(simplified, "x")
    y_expr = _build_axis_expr(simplified, "y")

    crop_filter = f"crop=w={crop_w}:h={crop_h}:x='{x_expr}':y='{y_expr}'"
    if target_w != crop_w or target_h != crop_h:
        return f"{crop_filter},scale={target_w}:{target_h}:flags=lanczos,setsar=1"
    return f"{crop_filter},setsar=1"


# ---------------------------------------------------------------------------
# Rendering Backends (OpenCV + Optional FFmpeg)
# ---------------------------------------------------------------------------

def reframe_frame(
    frame: np.ndarray,
    x: float,
    y: float,
    crop_w: int,
    crop_h: int,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Deterministically crop and optionally resize a single frame."""
    h, w = frame.shape[:2]
    cw = max(1, min(w, int(crop_w)))
    ch = max(1, min(h, int(crop_h)))
    ix = int(round(min(max(float(x), 0.0), float(max(0, w - cw)))))
    iy = int(round(min(max(float(y), 0.0), float(max(0, h - ch)))))

    cropped = frame[iy : iy + ch, ix : ix + cw]
    if target_size is None or (cropped.shape[1] == target_size[0] and cropped.shape[0] == target_size[1]):
        return cropped.copy()

    tw, th = int(target_size[0]), int(target_size[1])
    interp = cv2.INTER_AREA if (tw < cw or th < ch) else cv2.INTER_LANCZOS4
    return cv2.resize(cropped, (tw, th), interpolation=interp)


def reframe_image(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    aspect: Union[str, Tuple[float, float]] = "9:16",
    *,
    target_size: Optional[Tuple[int, int]] = None,
    use_face_boost: bool = True,
    ensure_even: bool = True,
) -> Dict[str, Any]:
    """Reframe a single image file to the requested aspect ratio using saliency detection."""
    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input image not found: {in_path}")

    frame = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Failed to decode image: {in_path}")

    src_h, src_w = frame.shape[:2]
    est = estimate_subject_center(frame, use_face_boost=use_face_boost)
    plan = plan_reframe_trajectory(
        samples=[{"frame": 0, "cx": est["cx"], "cy": est["cy"], "is_cut": False}],
        src_w=src_w,
        src_h=src_h,
        aspect=aspect,
        fps=1.0,
        ensure_even=ensure_even,
        target_size=target_size,
    )
    plan["ffmpeg_filter"] = build_ffmpeg_reframe_filter(plan)
    plan["subject_estimate"] = est

    kf = plan["keyframes"][0]
    out_size = (plan["target"]["width"], plan["target"]["height"])
    reframed = reframe_frame(
        frame,
        kf["x"],
        kf["y"],
        plan["crop"]["width"],
        plan["crop"]["height"],
        target_size=out_size,
    )

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_p), reframed):
            raise IOError(f"Failed to write output image: {out_p}")
        plan["output_path"] = str(out_p)

    return plan


def analyze_video_reframe(
    input_path: Union[str, Path],
    aspect: Union[str, Tuple[float, float]] = "9:16",
    *,
    target_size: Optional[Tuple[int, int]] = None,
    sample_stride: int = 1,
    deadband_ratio: float = 0.04,
    ema_alpha: float = 0.22,
    max_velocity_ratio: float = 0.65,
    cut_threshold: float = 0.45,
    use_face_boost: bool = True,
    ensure_even: bool = True,
    start_sec: float = 0.0,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Analyze a video file (or time slice) and return a smoothed reframe trajectory plan."""
    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input video not found: {in_path}")
    if sample_stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {in_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if start_sec and float(start_sec) > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(start_sec) * 1000.0)

        samples: List[Dict[str, Any]] = []
        prev_sampled: Optional[np.ndarray] = None
        frame_idx = 0
        last_frame: Optional[np.ndarray] = None
        last_frame_idx = -1

        while True:
            if max_frames is not None and frame_idx >= int(max_frames):
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if src_w <= 0 or src_h <= 0:
                src_h, src_w = frame.shape[:2]

            if frame_idx % sample_stride == 0:
                is_cut = False
                if prev_sampled is not None:
                    is_cut, _ = detect_scene_cut(prev_sampled, frame, threshold=cut_threshold)
                est = estimate_subject_center(
                    frame,
                    prev_frame=None if is_cut else prev_sampled,
                    use_face_boost=use_face_boost,
                )
                samples.append({
                    "frame": frame_idx,
                    "time": frame_idx / fps,
                    "cx": est["cx"],
                    "cy": est["cy"],
                    "is_cut": is_cut,
                })
                prev_sampled = frame
            last_frame = frame
            last_frame_idx = frame_idx
            frame_idx += 1

        # Ensure final frame is represented when sample_stride > 1
        if last_frame is not None and (not samples or samples[-1]["frame"] != last_frame_idx):
            is_cut = False
            if prev_sampled is not None:
                is_cut, _ = detect_scene_cut(prev_sampled, last_frame, threshold=cut_threshold)
            est = estimate_subject_center(
                last_frame,
                prev_frame=None if is_cut else prev_sampled,
                use_face_boost=use_face_boost,
            )
            samples.append({
                "frame": last_frame_idx,
                "time": last_frame_idx / fps,
                "cx": est["cx"],
                "cy": est["cy"],
                "is_cut": is_cut,
            })

        total_frames = frame_idx
    finally:
        cap.release()

    if total_frames == 0 or src_w <= 0 or src_h <= 0:
        raise ValueError(f"Video contains no readable frames: {in_path}")

    plan = plan_reframe_trajectory(
        samples=samples,
        src_w=src_w,
        src_h=src_h,
        aspect=aspect,
        fps=fps,
        deadband_ratio=deadband_ratio,
        ema_alpha=ema_alpha,
        max_velocity_ratio=max_velocity_ratio,
        ensure_even=ensure_even,
        target_size=target_size,
    )
    plan["source"]["frames"] = total_frames
    plan["source"]["path"] = str(in_path)
    plan["ffmpeg_filter"] = build_ffmpeg_reframe_filter(plan)
    return plan


def _render_video_opencv(
    input_path: Path,
    output_path: Path,
    plan: Dict[str, Any],
) -> int:
    """Render reframed video deterministically using OpenCV (no FFmpeg required)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video for rendering: {input_path}")

    out_w = int(plan["target"]["width"])
    out_h = int(plan["target"]["height"])
    crop_w = int(plan["crop"]["width"])
    crop_h = int(plan["crop"]["height"])
    fps = float(plan["source"].get("fps", 30.0))
    keyframes = plan["keyframes"]

    ext = output_path.suffix.lower()
    fourcc_candidates = ["MJPG", "XVID"] if ext == ".avi" else ["mp4v", "avc1", "MJPG"]
    writer = None
    for code in fourcc_candidates:
        w = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*code), fps, (out_w, out_h))
        if w.isOpened():
            writer = w
            break
        w.release()

    if writer is None:
        cap.release()
        raise RuntimeError(f"Could not initialize OpenCV VideoWriter for {output_path}")

    written = 0
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            x, y = interpolate_crop_at_frame(keyframes, frame_idx)
            out_frame = reframe_frame(frame, x, y, crop_w, crop_h, target_size=(out_w, out_h))
            writer.write(out_frame)
            written += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    return written


def _has_audio_stream(media_path: Path) -> Optional[bool]:
    """Return True/False if ffprobe detects an audio stream, or None if ffprobe is unavailable."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return bool(proc.stdout.strip())


def _remux_audio_from_source(input_path: Path, video_path: Path) -> bool:
    """Remux audio from ``input_path`` into ``video_path`` using ffmpeg with atomic replacement.

    Returns ``True`` if an audio track was successfully remuxed into ``video_path``,
    or ``False`` if the input has no audio stream, ``ffmpeg`` is unavailable, or
    remuxing failed (leaving ``video_path`` intact as a graceful fallback).
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False

    has_audio = _has_audio_stream(input_path)
    if has_audio is False:
        return False

    suffix = video_path.suffix or ".mp4"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(video_path.parent),
        prefix=f".{video_path.stem}_remux_",
        suffix=suffix,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        base_cmd = [
            ffmpeg_bin,
            "-v", "error",
            "-y",
            "-i", str(video_path),
            "-i", str(input_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
        ]
        # First try lossless stream copy; fall back to AAC re-encode if container/codec incompatible.
        audio_arg_attempts = [
            ["-c:a", "copy", "-shortest", str(tmp_path)],
            ["-c:a", "aac", "-b:a", "192k", "-shortest", str(tmp_path)],
        ]
        for audio_args in audio_arg_attempts:
            try:
                proc = subprocess.run(
                    base_cmd + audio_args,
                    capture_output=True,
                    check=False,
                )
            except OSError:
                return False
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                os.replace(str(tmp_path), str(video_path))
                return True
            if has_audio is None:
                # Without ffprobe, a failed first attempt may simply mean the input has no audio.
                break
        return False
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _render_video_ffmpeg(
    input_path: Path,
    output_path: Path,
    plan: Dict[str, Any],
) -> None:
    """Render reframed video using FFmpeg with the generated filtergraph."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg backend requested, but 'ffmpeg' binary was not found on PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    vf = plan.get("ffmpeg_filter") or build_ffmpeg_reframe_filter(plan)
    base_cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-y",
        "-i", str(input_path),
        "-vf", vf,
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
    ]
    try:
        subprocess.run(base_cmd + ["-c:a", "copy", str(output_path)], check=True)
    except subprocess.CalledProcessError:
        if _has_audio_stream(input_path):
            subprocess.run(base_cmd + ["-c:a", "aac", "-b:a", "192k", str(output_path)], check=True)
        else:
            raise


def reframe_video(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    aspect: Union[str, Tuple[float, float]] = "9:16",
    *,
    target_size: Optional[Tuple[int, int]] = None,
    backend: str = "opencv",
    plan: Optional[Dict[str, Any]] = None,
    sample_stride: int = 1,
    deadband_ratio: float = 0.04,
    ema_alpha: float = 0.22,
    max_velocity_ratio: float = 0.65,
    cut_threshold: float = 0.45,
    use_face_boost: bool = True,
    ensure_even: bool = True,
) -> Dict[str, Any]:
    """End-to-end video reframing using either OpenCV (default) or FFmpeg backend."""
    backend_norm = backend.strip().lower()
    if backend_norm not in ("opencv", "ffmpeg"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'opencv' or 'ffmpeg'")

    in_p = Path(input_path)
    out_p = Path(output_path)

    if plan is None:
        plan = analyze_video_reframe(
            in_p,
            aspect=aspect,
            target_size=target_size,
            sample_stride=sample_stride,
            deadband_ratio=deadband_ratio,
            ema_alpha=ema_alpha,
            max_velocity_ratio=max_velocity_ratio,
            cut_threshold=cut_threshold,
            use_face_boost=use_face_boost,
            ensure_even=ensure_even,
        )
    elif target_size is not None:
        plan = dict(plan)
        plan["target"] = dict(plan["target"])
        plan["target"]["width"] = int(target_size[0])
        plan["target"]["height"] = int(target_size[1])
        plan["ffmpeg_filter"] = build_ffmpeg_reframe_filter(plan)

    if backend_norm == "opencv":
        written = _render_video_opencv(in_p, out_p, plan)
        plan["rendered_frames"] = written
        plan["audio_preserved"] = _remux_audio_from_source(in_p, out_p)
    else:
        _render_video_ffmpeg(in_p, out_p, plan)
        plan["audio_preserved"] = bool(_has_audio_stream(out_p))

    plan["backend"] = backend_norm
    plan["output_path"] = str(out_p)
    return plan


# ---------------------------------------------------------------------------
# JSON Plan Export / Import
# ---------------------------------------------------------------------------

def save_reframe_plan(plan: Dict[str, Any], path: Union[str, Path]) -> str:
    """Serialize a reframe plan to UTF-8 JSON."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=2, ensure_ascii=False)
    return str(out_p)


def load_reframe_plan(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate a reframe plan from JSON."""
    in_p = Path(path)
    if not in_p.is_file():
        raise FileNotFoundError(f"Reframe plan file not found: {in_p}")
    with open(in_p, "r", encoding="utf-8") as fh:
        plan = json.load(fh)
    required = ("schema_version", "source", "target", "crop", "keyframes")
    missing = [k for k in required if k not in plan]
    if missing:
        raise ValueError(f"Invalid reframe plan JSON; missing keys: {missing}")
    if not isinstance(plan["keyframes"], list) or not plan["keyframes"]:
        raise ValueError("Invalid reframe plan JSON; 'keyframes' must be a non-empty list")
    return plan


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smart_reframe",
        description="Smart Reframe / Cross-Aspect-Ratio Adaptation (saliency + smooth pan-and-scan).",
    )
    parser.add_argument("input", help="Input image or video file path")
    parser.add_argument(
        "--aspect",
        default="9:16",
        help="Target aspect ratio preset (9:16, 16:9, 1:1, 4:5, 4:3) or custom W:H (default: 9:16)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output reframed image or video file path",
    )
    parser.add_argument(
        "--resolution",
        default=None,
        help="Optional explicit output resolution WxH (e.g., 1080x1920)",
    )
    parser.add_argument(
        "--backend",
        choices=("opencv", "ffmpeg"),
        default="opencv",
        help="Video rendering backend (default: opencv)",
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="Analyze every Nth frame for video trajectories (default: 1)",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=0.04,
        help="Deadband ratio relative to crop size (default: 0.04)",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.22,
        help="EMA smoothing factor in (0, 1] (default: 0.22)",
    )
    parser.add_argument(
        "--max-velocity",
        type=float,
        default=0.65,
        help="Max camera pan velocity as fraction of source dimension/sec (default: 0.65)",
    )
    parser.add_argument(
        "--cut-threshold",
        type=float,
        default=0.45,
        help="Scene cut discontinuity threshold in [0, 1] (default: 0.45)",
    )
    parser.add_argument(
        "--no-face-boost",
        action="store_true",
        help="Disable Haar cascade face saliency boost",
    )
    parser.add_argument(
        "--export-plan",
        default=None,
        help="Write computed reframe plan to a JSON file",
    )
    parser.add_argument(
        "--load-plan",
        default=None,
        help="Load a pre-computed reframe plan JSON file instead of re-analyzing",
    )
    parser.add_argument(
        "--print-filter",
        action="store_true",
        help="Print the generated FFmpeg -vf filtergraph string to stdout",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: input file not found: {in_path}", file=sys.stderr)
        return 2

    target_size = parse_resolution(args.resolution) if args.resolution else None
    use_face_boost = not args.no_face_boost
    is_image = in_path.suffix.lower() in IMAGE_EXTENSIONS

    if is_image:
        plan = reframe_image(
            in_path,
            output_path=args.output,
            aspect=args.aspect,
            target_size=target_size,
            use_face_boost=use_face_boost,
        )
    else:
        loaded_plan = load_reframe_plan(args.load_plan) if args.load_plan else None
        if args.output:
            plan = reframe_video(
                in_path,
                args.output,
                aspect=args.aspect,
                target_size=target_size,
                backend=args.backend,
                plan=loaded_plan,
                sample_stride=args.sample_stride,
                deadband_ratio=args.deadband,
                ema_alpha=args.ema_alpha,
                max_velocity_ratio=args.max_velocity,
                cut_threshold=args.cut_threshold,
                use_face_boost=use_face_boost,
            )
        else:
            plan = loaded_plan or analyze_video_reframe(
                in_p := in_path,
                aspect=args.aspect,
                target_size=target_size,
                sample_stride=args.sample_stride,
                deadband_ratio=args.deadband,
                ema_alpha=args.ema_alpha,
                max_velocity_ratio=args.max_velocity,
                cut_threshold=args.cut_threshold,
                use_face_boost=use_face_boost,
            )

    if args.export_plan:
        save_reframe_plan(plan, args.export_plan)

    if args.print_filter:
        print(plan.get("ffmpeg_filter") or build_ffmpeg_reframe_filter(plan))

    return 0


if __name__ == "__main__":
    sys.exit(main())
