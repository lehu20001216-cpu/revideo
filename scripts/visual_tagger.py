"""visual_tagger.py - Multimodal Visual Tagging & Auto-Annotation for revideo.

Analyzes video clips and still images offline to extract structured visual
metadata (framing, motion, dominant color palette, color mood/temperature,
lighting/sharpness stats, geometry, and normalized visual tags), with an
optional pluggable VLM/captioner annotator hook, batch directory scanning,
non-destructive material-index enrichment, and a standalone CLI.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:  # pragma: no cover - optional runtime dependency
    cv2 = None  # type: ignore
    _HAS_CV2 = False

try:
    from PIL import Image  # type: ignore
    _HAS_PIL = True
except Exception:  # pragma: no cover - optional runtime dependency
    Image = None  # type: ignore
    _HAS_PIL = False


CURRENT_SCHEMA_VERSION = 1

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

FRAMING_CLASSES = ("extreme_closeup", "closeup", "medium", "wide", "establishing")
MOTION_LEVELS = ("static", "low", "medium", "high")
ORIENTATIONS = ("landscape", "portrait", "square")


class VisualAnnotator(Protocol):
    """Protocol for pluggable VLM / captioner annotators."""

    def annotate(
        self,
        keyframes: List[np.ndarray],
        metadata: Dict[str, Any],
    ) -> Union[List[str], Dict[str, Any]]:
        ...


AnnotatorHook = Union[
    VisualAnnotator,
    Callable[[List[np.ndarray], Dict[str, Any]], Union[List[str], Dict[str, Any]]],
]


def normalize_tag(tag: str) -> str:
    """Normalize a tag string into lowercase snake_case without stray punctuation."""
    text = str(tag).strip().lower()
    if not text:
        return ""
    text = re.sub(r"[\s\-/]+", "_", text)
    text = re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def deduplicate_tags(tags: Iterable[str]) -> List[str]:
    """Normalize and deduplicate tags while preserving deterministic order."""
    seen = set()
    result: List[str] = []
    for raw in tags:
        norm = normalize_tag(raw)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def _resize_rgb(frame: np.ndarray, max_dim: int = 160) -> np.ndarray:
    """Resize an RGB uint8 frame so its largest dimension is at most max_dim."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_dim or h <= 0 or w <= 0:
        return frame
    scale = max_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if _HAS_CV2 and cv2 is not None:
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if _HAS_PIL and Image is not None:
        return np.asarray(Image.fromarray(frame).resize((new_w, new_h)), dtype=np.uint8)
    # Pure numpy nearest-neighbor fallback
    row_idx = np.linspace(0, h - 1, new_h).astype(np.int32)
    col_idx = np.linspace(0, w - 1, new_w).astype(np.int32)
    return frame[np.ix_(row_idx, col_idx)]


def _resize_gray_exact(gray: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize a 2D grayscale array to exact (target_h, target_w)."""
    h, w = gray.shape[:2]
    if h == target_h and w == target_w:
        return gray
    if _HAS_CV2 and cv2 is not None:
        return cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if _HAS_PIL and Image is not None:
        return np.asarray(Image.fromarray(gray).resize((target_w, target_h)), dtype=np.uint8)
    row_idx = np.linspace(0, max(0, h - 1), target_h).astype(np.int32)
    col_idx = np.linspace(0, max(0, w - 1), target_w).astype(np.int32)
    return gray[np.ix_(row_idx, col_idx)]


def _rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to grayscale float64 in [0, 255]."""
    if frame.ndim == 2:
        return frame.astype(np.float64)
    return (
        0.299 * frame[:, :, 0].astype(np.float64)
        + 0.587 * frame[:, :, 1].astype(np.float64)
        + 0.114 * frame[:, :, 2].astype(np.float64)
    )


def _rgb_to_hsv_arrays(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB uint8 -> HSV (H in [0, 360), S in [0, 1], V in [0, 1])."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g)
    b_mask = mask & (cmax == b)

    h[r_mask] = (60.0 * ((g[r_mask] - b[r_mask]) / delta[r_mask])) % 360.0
    h[g_mask] = (60.0 * ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 120.0) % 360.0
    h[b_mask] = (60.0 * ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 240.0) % 360.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def _load_image_rgb_ffmpeg(path: str) -> np.ndarray:
    """Fallback still-image loader using ffprobe + ffmpeg raw RGB24 pipe."""
    probe_cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        path,
    ]
    probe_res = subprocess.run(
        probe_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    meta = json.loads(probe_res.stdout)
    streams = meta.get("streams", [])
    if not streams:
        raise RuntimeError(f"No image stream found in '{path}'")
    width = int(streams[0].get("width") or 0)
    height = int(streams[0].get("height") or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid image dimensions ({width}x{height}) for '{path}'")

    dec_cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", path,
        "-frames:v", "1",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    dec_res = subprocess.run(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    expected_bytes = width * height * 3
    if len(dec_res.stdout) < expected_bytes:
        raise RuntimeError(f"FFmpeg decoded insufficient image bytes for '{path}'")
    return np.frombuffer(dec_res.stdout[:expected_bytes], dtype=np.uint8).reshape((height, width, 3)).copy()


def _load_image_rgb(path: str) -> Tuple[np.ndarray, str]:
    """Load a still image as RGB uint8 numpy array with OpenCV, PIL, and FFmpeg fallback."""
    if _HAS_CV2 and cv2 is not None:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return rgb, "cv2"

    if _HAS_PIL and Image is not None:
        with Image.open(path) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
            return rgb, "pil"

    try:
        rgb = _load_image_rgb_ffmpeg(path)
        return rgb, "ffmpeg"
    except Exception:
        pass

    raise RuntimeError(
        f"Unable to load image '{path}': neither OpenCV, Pillow, nor FFmpeg could decode it"
    )


def _probe_video_ffprobe(path: str) -> Dict[str, Any]:
    """Probe video width, height, fps, and duration using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration,nb_frames:format=duration",
        "-of", "json",
        path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    meta = json.loads(res.stdout)
    streams = meta.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in '{path}'")
    s = streams[0]
    fmt = meta.get("format", {})
    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    fps_str = str(s.get("r_frame_rate") or "0/1")
    fps = 0.0
    if "/" in fps_str:
        num, den = fps_str.split("/", 1)
        try:
            den_f = float(den)
            fps = float(num) / den_f if den_f > 0 else 0.0
        except ValueError:
            fps = 0.0
    else:
        try:
            fps = float(fps_str)
        except ValueError:
            fps = 0.0
    dur_raw = s.get("duration") or fmt.get("duration")
    try:
        duration_s = float(dur_raw) if dur_raw is not None else 0.0
    except (TypeError, ValueError):
        duration_s = 0.0
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": max(0.0, duration_s),
    }


def _extract_video_frames_ffmpeg(path: str, max_frames: int = 8) -> Dict[str, Any]:
    """Fallback video keyframe extraction using ffprobe + ffmpeg raw RGB24 pipe."""
    info = _probe_video_ffprobe(path)
    width = info["width"]
    height = info["height"]
    duration_s = info["duration_s"]
    fps = info["fps"]

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for '{path}'")

    # Sample at a rate that yields approximately max_frames across the clip
    if duration_s > 0:
        sample_fps = max(0.5, min(fps if fps > 0 else 30.0, float(max_frames) / duration_s))
    else:
        sample_fps = 2.0

    # Cap decode resolution for memory efficiency while retaining original width/height metadata
    scale_w = min(width, 320)
    scale_h = max(2, int(round(height * (scale_w / float(width)))))
    scale_w = max(2, scale_w - (scale_w % 2))
    scale_h = max(2, scale_h - (scale_h % 2))

    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", path,
        "-vf", f"fps={sample_fps:.4f},scale={scale_w}:{scale_h}",
        "-frames:v", str(max(1, max_frames)),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    frame_bytes = scale_w * scale_h * 3
    raw = res.stdout
    count = len(raw) // frame_bytes if frame_bytes > 0 else 0
    frames: List[np.ndarray] = []
    for i in range(count):
        chunk = raw[i * frame_bytes : (i + 1) * frame_bytes]
        arr = np.frombuffer(chunk, dtype=np.uint8).reshape((scale_h, scale_w, 3)).copy()
        frames.append(arr)

    if not frames:
        raise RuntimeError(f"FFmpeg decoded 0 frames from '{path}'")

    return {
        "frames": frames,
        "width": width,
        "height": height,
        "duration_s": round(duration_s, 4),
        "fps": round(fps, 4),
        "media_type": "video",
        "backend": "ffmpeg",
    }


def _extract_video_frames_cv2(path: str, max_frames: int = 8) -> Dict[str, Any]:
    """Primary video keyframe extraction using OpenCV cv2.VideoCapture."""
    if not (_HAS_CV2 and cv2 is not None):
        raise RuntimeError("OpenCV (cv2) is not available")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2.VideoCapture failed to open '{path}'")

    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        duration_s = (total_frames / fps) if (fps > 0 and total_frames > 0) else 0.0

        frames: List[np.ndarray] = []
        max_frames = max(1, int(max_frames))

        if total_frames > 0:
            if total_frames <= max_frames:
                indices = list(range(total_frames))
            else:
                indices = np.linspace(0, total_frames - 1, max_frames).round().astype(int).tolist()
                # Deduplicate indices while preserving order
                indices = list(dict.fromkeys(indices))

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok and bgr is not None and bgr.size > 0:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        # Sequential fallback if seeking produced nothing or total_frames was unknown
        if not frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            seq: List[np.ndarray] = []
            read_limit = max(max_frames * 8, 64)
            while len(seq) < read_limit:
                ok, bgr = cap.read()
                if not ok or bgr is None or bgr.size == 0:
                    break
                seq.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if seq:
                if len(seq) <= max_frames:
                    frames = seq
                else:
                    pick = np.linspace(0, len(seq) - 1, max_frames).round().astype(int)
                    frames = [seq[int(i)] for i in dict.fromkeys(pick.tolist())]
                if duration_s <= 0 and fps > 0:
                    duration_s = len(seq) / fps

        if not frames:
            raise RuntimeError(f"cv2.VideoCapture decoded 0 frames from '{path}'")

        if width <= 0 or height <= 0:
            height, width = frames[0].shape[:2]

        return {
            "frames": frames,
            "width": width,
            "height": height,
            "duration_s": round(max(0.0, duration_s), 4),
            "fps": round(max(0.0, fps), 4),
            "media_type": "video",
            "backend": "cv2",
        }
    finally:
        cap.release()


def extract_keyframes(path: Union[str, Path], max_frames: int = 8) -> Dict[str, Any]:
    """Extract representative RGB keyframes from a video or load a still image.

    Uses OpenCV `cv2.VideoCapture` / `cv2.imread` primarily, with graceful
    fallback to `ffprobe`/`ffmpeg` for videos and `PIL` or `ffmpeg` for still images.
    """
    media_path = Path(path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")
    if not media_path.is_file():
        raise ValueError(f"Path is not a file: {media_path}")

    ext = media_path.suffix.lower()
    str_path = str(media_path)

    if ext in IMAGE_EXTENSIONS:
        rgb, backend = _load_image_rgb(str_path)
        height, width = rgb.shape[:2]
        return {
            "frames": [rgb],
            "width": int(width),
            "height": int(height),
            "duration_s": 0.0,
            "fps": 0.0,
            "media_type": "image",
            "backend": backend,
        }

    if ext in VIDEO_EXTENSIONS:
        cv2_err: Optional[Exception] = None
        if _HAS_CV2 and cv2 is not None:
            try:
                return _extract_video_frames_cv2(str_path, max_frames=max_frames)
            except Exception as exc:
                cv2_err = exc
        try:
            return _extract_video_frames_ffmpeg(str_path, max_frames=max_frames)
        except Exception as ff_exc:
            if cv2_err is not None:
                raise RuntimeError(
                    f"Failed to decode video '{str_path}' via cv2 ({cv2_err}) and ffmpeg ({ff_exc})"
                ) from ff_exc
            raise RuntimeError(f"Failed to decode video '{str_path}': {ff_exc}") from ff_exc

    # Unknown extension: try image first, then video
    try:
        rgb, backend = _load_image_rgb(str_path)
        height, width = rgb.shape[:2]
        return {
            "frames": [rgb],
            "width": int(width),
            "height": int(height),
            "duration_s": 0.0,
            "fps": 0.0,
            "media_type": "image",
            "backend": backend,
        }
    except Exception:
        if _HAS_CV2 and cv2 is not None:
            try:
                return _extract_video_frames_cv2(str_path, max_frames=max_frames)
            except Exception:
                pass
        return _extract_video_frames_ffmpeg(str_path, max_frames=max_frames)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute Laplacian variance (sharpness proxy) with pure-numpy fallback."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    if _HAS_CV2 and cv2 is not None:
        lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
        return float(lap.var())
    # Pure-numpy 3x3 discrete Laplacian kernel [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    g = gray.astype(np.float64)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def compute_image_stats(frames: Sequence[np.ndarray]) -> Dict[str, float]:
    """Compute brightness [0, 1], contrast [0, 1], and sharpness (Laplacian variance)."""
    if not frames:
        return {"brightness": 0.0, "contrast": 0.0, "sharpness": 0.0}

    brightness_vals: List[float] = []
    contrast_vals: List[float] = []
    sharpness_vals: List[float] = []

    for frame in frames:
        gray = _rgb_to_gray(frame)
        norm_gray = gray / 255.0
        brightness_vals.append(float(np.mean(norm_gray)))
        contrast_vals.append(float(np.std(norm_gray)))
        sharpness_vals.append(_laplacian_variance(gray))

    return {
        "brightness": round(float(np.mean(brightness_vals)), 4),
        "contrast": round(float(np.mean(contrast_vals)), 4),
        "sharpness": round(float(np.mean(sharpness_vals)), 2),
    }


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel-like gradient magnitude on a 2D float64 grayscale image."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return np.zeros_like(gray, dtype=np.float64)
    if _HAS_CV2 and cv2 is not None:
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return np.hypot(gx, gy)
    gx = np.zeros_like(gray, dtype=np.float64)
    gy = np.zeros_like(gray, dtype=np.float64)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return np.hypot(gx, gy)


def classify_framing(frames: Sequence[np.ndarray]) -> Tuple[str, Dict[str, float]]:
    """Classify shot framing / scale using edge density, center-vs-periphery focus,
    and foreground subject occupancy heuristics.

    Returns `(framing_label, metrics_dict)` where `framing_label` is one of:
    `extreme_closeup`, `closeup`, `medium`, `wide`, `establishing`.
    """
    if not frames:
        return "medium", {
            "edge_density": 0.0,
            "center_focus_ratio": 1.0,
            "subject_occupancy": 0.0,
        }

    edge_densities: List[float] = []
    focus_ratios: List[float] = []
    occupancies: List[float] = []

    for raw_frame in frames:
        frame = _resize_rgb(raw_frame, max_dim=160)
        h, w = frame.shape[:2]
        gray = _rgb_to_gray(frame)
        grad = _gradient_magnitude(gray)

        # Edge density: fraction of pixels with strong gradient
        edge_threshold = 45.0 if (_HAS_CV2 and cv2 is not None) else 18.0
        edge_density = float(np.mean(grad > edge_threshold))
        edge_densities.append(edge_density)

        # Center box (middle 40% x 40%) vs periphery (outer frame)
        y0, y1 = int(h * 0.30), max(int(h * 0.30) + 1, int(h * 0.70))
        x0, x1 = int(w * 0.30), max(int(w * 0.30) + 1, int(w * 0.70))

        center_mask = np.zeros((h, w), dtype=bool)
        center_mask[y0:y1, x0:x1] = True
        periph_mask = ~center_mask

        center_energy = float(np.mean(grad[center_mask])) if np.any(center_mask) else 0.0
        periph_energy = float(np.mean(grad[periph_mask])) if np.any(periph_mask) else 0.0

        if center_energy < 1e-4 and periph_energy < 1e-4:
            focus_ratio = 1.0
        else:
            focus_ratio = center_energy / (periph_energy + 1.0)
        focus_ratios.append(focus_ratio)

        # Subject occupancy: pixels significantly distinct from outer border median color
        border_h = max(1, int(h * 0.10))
        border_w = max(1, int(w * 0.10))
        border_pixels = np.concatenate(
            [
                frame[:border_h, :, :].reshape(-1, 3),
                frame[h - border_h :, :, :].reshape(-1, 3),
                frame[:, :border_w, :].reshape(-1, 3),
                frame[:, w - border_w :, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_color = np.median(border_pixels, axis=0).astype(np.float32)
        dist = np.linalg.norm(frame.astype(np.float32) - bg_color, axis=2)
        occupancy = float(np.mean(dist > 28.0))
        occupancies.append(occupancy)

    avg_edge = float(np.mean(edge_densities))
    avg_focus = float(np.mean(focus_ratios))
    avg_occ = float(np.mean(occupancies))

    if avg_focus >= 2.2 and avg_occ >= 0.32:
        framing = "extreme_closeup"
    elif avg_focus >= 1.45 or (avg_focus >= 1.2 and avg_occ >= 0.25):
        framing = "closeup"
    elif avg_edge >= 0.22 and avg_focus < 1.15:
        framing = "establishing"
    elif avg_focus < 1.10 and avg_occ < 0.18:
        framing = "wide"
    else:
        framing = "medium"

    return framing, {
        "edge_density": round(avg_edge, 4),
        "center_focus_ratio": round(avg_focus, 4),
        "subject_occupancy": round(avg_occ, 4),
    }


def compute_motion(frames: Sequence[np.ndarray]) -> Tuple[str, float]:
    """Compute motion_level (`static`, `low`, `medium`, `high`) and numeric
    `motion_score` in [0.0, 1.0] across sampled frames.

    Uses Farneback optical flow blended with normalized frame differences when
    OpenCV is available, or normalized inter-frame differences otherwise.
    """
    if len(frames) < 2:
        return "static", 0.0

    target_w, target_h = 160, 90
    grays = [
        _resize_gray_exact(_rgb_to_gray(f).astype(np.uint8), target_w, target_h)
        for f in frames
    ]

    pair_scores: List[float] = []
    for prev_g, curr_g in zip(grays[:-1], grays[1:]):
        diff_score = float(np.mean(np.abs(curr_g.astype(np.float32) - prev_g.astype(np.float32)))) / 255.0

        if _HAS_CV2 and cv2 is not None and diff_score > 1e-4:
            try:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_g,
                    curr_g,
                    None,
                    pyr_scale=0.5,
                    levels=2,
                    winsize=11,
                    iterations=2,
                    poly_n=5,
                    poly_sigma=1.1,
                    flags=0,
                )
                mag = np.hypot(flow[..., 0], flow[..., 1])
                # Normalize optical flow magnitude relative to ~12px displacement = 1.0
                flow_score = min(1.0, float(np.mean(mag)) / 12.0)
                score = 0.5 * flow_score + 0.5 * min(1.0, diff_score * 2.5)
            except Exception:
                score = min(1.0, diff_score * 2.5)
        else:
            score = min(1.0, diff_score * 2.5)

        pair_scores.append(score)

    motion_score = round(min(1.0, max(0.0, float(np.mean(pair_scores)))), 4)

    if motion_score < 0.02:
        motion_level = "static"
    elif motion_score < 0.08:
        motion_level = "low"
    elif motion_score < 0.20:
        motion_level = "medium"
    else:
        motion_level = "high"

    return motion_level, motion_score


def analyze_color_palette(
    frames: Sequence[np.ndarray],
    num_colors: int = 5,
) -> List[Dict[str, Any]]:
    """Extract top dominant colors as hex strings, RGB triplets, and proportions.

    Uses deterministic k-means clustering seeded from top quantized RGB bins so
    results are fast, reproducible, and independent of external RNG state.
    """
    if not frames or num_colors <= 0:
        return []

    sampled_pixels: List[np.ndarray] = []
    for f in frames:
        small = _resize_rgb(f, max_dim=48)
        sampled_pixels.append(small.reshape(-1, 3))
    pixels = np.concatenate(sampled_pixels, axis=0).astype(np.float32)

    if pixels.shape[0] == 0:
        return []

    # Quantize to 5-bit per channel to find deterministic initial centroids
    quant = (pixels.astype(np.int32) // 8)
    keys = (quant[:, 0] << 10) | (quant[:, 1] << 5) | quant[:, 2]
    uniq_keys, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    k = min(int(num_colors), len(uniq_keys))

    top_keys = uniq_keys[order[:k]]
    centroids = np.stack(
        [
            ((top_keys >> 10) & 31) * 8 + 4,
            ((top_keys >> 5) & 31) * 8 + 4,
            (top_keys & 31) * 8 + 4,
        ],
        axis=1,
    ).astype(np.float32)

    # Run deterministic k-means iterations
    labels = np.zeros(pixels.shape[0], dtype=np.int32)
    for _ in range(10):
        # Squared Euclidean distance to centroids: (N, K)
        dists = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for idx in range(k):
            cluster = pixels[labels == idx]
            if cluster.shape[0] > 0:
                centroids[idx] = np.mean(cluster, axis=0)

    total = float(pixels.shape[0])
    merged: Dict[Tuple[int, int, int], float] = {}
    for idx in range(k):
        cnt = int(np.sum(labels == idx))
        if cnt <= 0:
            continue
        rgb_int = tuple(int(np.clip(round(float(c)), 0, 255)) for c in centroids[idx])
        merged[rgb_int] = merged.get(rgb_int, 0.0) + (cnt / total)

    palette: List[Dict[str, Any]] = []
    for (r, g, b), prop in sorted(merged.items(), key=lambda item: (-item[1], item[0])):
        palette.append(
            {
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "rgb": [r, g, b],
                "proportion": round(prop, 4),
            }
        )
    return palette


def classify_color_mood(
    frames: Sequence[np.ndarray],
    brightness: float,
    contrast: float,
) -> List[str]:
    """Classify color temperature and mood tags:
    - temperature: `warm`, `cool`, or `neutral`
    - saturation: `vibrant` or `muted` (when distinctive)
    - tonal/contrast: `high_contrast`, `low_key`, `high_key`
    """
    if not frames:
        return ["neutral"]

    sampled = [
        _resize_rgb(f, max_dim=64).reshape(-1, 3)
        for f in frames
    ]
    pixels = np.concatenate(sampled, axis=0)
    h, s, _v = _rgb_to_hsv_arrays(pixels)

    mean_sat = float(np.mean(s))
    r_mean = float(np.mean(pixels[:, 0]))
    b_mean = float(np.mean(pixels[:, 2]))
    rb_diff = (r_mean - b_mean) / 255.0

    # Consider hue distribution among sufficiently saturated pixels
    sat_mask = s > 0.15
    warm_ratio = 0.0
    cool_ratio = 0.0
    if np.any(sat_mask):
        sat_h = h[sat_mask]
        warm_pixels = (sat_h <= 60.0) | (sat_h >= 300.0)
        cool_pixels = (sat_h >= 150.0) & (sat_h <= 265.0)
        warm_ratio = float(np.mean(warm_pixels))
        cool_ratio = float(np.mean(cool_pixels))

    moods: List[str] = []

    if rb_diff >= 0.08 or (mean_sat >= 0.18 and warm_ratio >= 0.55 and warm_ratio > cool_ratio + 0.15):
        moods.append("warm")
    elif rb_diff <= -0.08 or (mean_sat >= 0.18 and cool_ratio >= 0.55 and cool_ratio > warm_ratio + 0.15):
        moods.append("cool")
    else:
        moods.append("neutral")

    if mean_sat >= 0.45:
        moods.append("vibrant")
    elif mean_sat <= 0.22:
        moods.append("muted")

    if contrast >= 0.25:
        moods.append("high_contrast")
    if brightness <= 0.30:
        moods.append("low_key")
    elif brightness >= 0.72:
        moods.append("high_key")

    return deduplicate_tags(moods)


def classify_orientation(width: int, height: int) -> Tuple[float, str]:
    """Compute aspect ratio and orientation (`landscape`, `portrait`, `square`)."""
    if width <= 0 or height <= 0:
        return 0.0, "square"
    aspect_ratio = round(float(width) / float(height), 4)
    if aspect_ratio > 1.05:
        orientation = "landscape"
    elif aspect_ratio < 0.95:
        orientation = "portrait"
    else:
        orientation = "square"
    return aspect_ratio, orientation


def _invoke_annotator(
    annotator: Optional[AnnotatorHook],
    keyframes: List[np.ndarray],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Invoke a pluggable VLM/captioner hook safely and normalize its output."""
    if annotator is None:
        return {"tags": [], "caption": None, "extra": {}, "error": None}

    try:
        if hasattr(annotator, "annotate") and callable(getattr(annotator, "annotate")):
            raw = annotator.annotate(keyframes, copy.deepcopy(metadata))
        elif callable(annotator):
            raw = annotator(keyframes, copy.deepcopy(metadata))
        else:
            raise TypeError("annotator must be a callable or expose an .annotate(keyframes, metadata) method")
    except Exception as exc:
        return {"tags": [], "caption": None, "extra": {}, "error": f"{type(exc).__name__}: {exc}"}

    if isinstance(raw, dict):
        raw_tags = raw.get("tags") or raw.get("visual_tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [raw_tags]
        caption = raw.get("caption")
        extra = {k: v for k, v in raw.items() if k not in ("tags", "visual_tags", "caption")}
        return {
            "tags": [str(t) for t in raw_tags],
            "caption": str(caption) if caption is not None else None,
            "extra": extra,
            "error": None,
        }

    if isinstance(raw, (list, tuple, set)):
        return {
            "tags": [str(t) for t in raw],
            "caption": None,
            "extra": {},
            "error": None,
        }

    if isinstance(raw, str):
        return {"tags": [raw], "caption": raw, "extra": {}, "error": None}

    return {"tags": [], "caption": None, "extra": {}, "error": None}


def build_visual_tags(
    framing: str,
    motion_level: str,
    brightness: float,
    color_mood: Sequence[str],
    orientation: str,
    extra_tags: Sequence[str] = (),
) -> List[str]:
    """Combine framing, motion, lighting, color mood, orientation, and custom
    annotator tags into a deduplicated, normalized tag list.
    """
    raw_tags: List[str] = [framing]

    if motion_level == "static":
        raw_tags.append("static")
    else:
        raw_tags.append(f"{motion_level}_motion")

    if brightness <= 0.30:
        raw_tags.append("dark")
    elif brightness >= 0.72:
        raw_tags.append("bright")
    else:
        raw_tags.append("balanced_lighting")

    raw_tags.extend(color_mood)
    raw_tags.append(orientation)
    raw_tags.extend(extra_tags)
    return deduplicate_tags(raw_tags)


def tag_media(
    path: Union[str, Path],
    max_frames: int = 8,
    num_colors: int = 5,
    annotator: Optional[AnnotatorHook] = None,
) -> Dict[str, Any]:
    """Analyze a single image or video file and return structured visual metadata."""
    media_path = Path(path)
    extracted = extract_keyframes(media_path, max_frames=max_frames)
    frames: List[np.ndarray] = extracted["frames"]
    width = int(extracted["width"])
    height = int(extracted["height"])
    duration_s = float(extracted["duration_s"])
    media_type = str(extracted["media_type"])

    aspect_ratio, orientation = classify_orientation(width, height)
    stats = compute_image_stats(frames)
    brightness = stats["brightness"]
    contrast = stats["contrast"]
    sharpness = stats["sharpness"]

    framing, framing_metrics = classify_framing(frames)
    motion_level, motion_score = compute_motion(frames)
    color_palette = analyze_color_palette(frames, num_colors=num_colors)
    color_mood = classify_color_mood(frames, brightness=brightness, contrast=contrast)

    base_metadata: Dict[str, Any] = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "path": str(media_path),
        "media_type": media_type,
        "backend": extracted["backend"],
        "keyframes_analyzed": len(frames),
        "width": width,
        "height": height,
        "duration_s": duration_s,
        "aspect_ratio": aspect_ratio,
        "orientation": orientation,
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "framing": framing,
        "framing_metrics": framing_metrics,
        "motion_level": motion_level,
        "motion_score": motion_score,
        "color_palette": color_palette,
        "color_mood": color_mood,
    }

    ann = _invoke_annotator(annotator, frames, base_metadata)
    visual_tags = build_visual_tags(
        framing=framing,
        motion_level=motion_level,
        brightness=brightness,
        color_mood=color_mood,
        orientation=orientation,
        extra_tags=ann["tags"],
    )

    result = dict(base_metadata)
    result["visual_tags"] = visual_tags
    if ann["caption"] is not None:
        result["caption"] = ann["caption"]
    if ann["extra"]:
        result["annotator_metadata"] = ann["extra"]
    if ann["error"] is not None:
        result["annotator_error"] = ann["error"]
    return result


def discover_media_files(
    directory: Union[str, Path],
    recursive: bool = True,
    extensions: Optional[Iterable[str]] = None,
) -> List[str]:
    """Discover supported image and video files in deterministic sorted order."""
    root = Path(directory).resolve()
    if not root.exists() or not root.is_dir():
        return []

    allowed = (
        {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        if extensions is not None
        else set(SUPPORTED_EXTENSIONS)
    )

    iterator = root.rglob("*") if recursive else root.glob("*")
    found = [
        str(p)
        for p in sorted(iterator)
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in allowed
    ]
    return sorted(found)


def tag_directory(
    directory: Union[str, Path],
    recursive: bool = True,
    max_frames: int = 8,
    num_colors: int = 5,
    annotator: Optional[AnnotatorHook] = None,
    extensions: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Batch-scan a directory of images and videos and tag each media file."""
    root = Path(directory).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {directory}")

    files = discover_media_files(root, recursive=recursive, extensions=extensions)
    items: List[Dict[str, Any]] = []
    succeeded = 0
    failed = 0

    for file_path in files:
        try:
            entry = tag_media(
                file_path,
                max_frames=max_frames,
                num_colors=num_colors,
                annotator=annotator,
            )
            items.append(entry)
            succeeded += 1
        except Exception as exc:
            items.append(
                {
                    "schema_version": CURRENT_SCHEMA_VERSION,
                    "path": file_path,
                    "error": f"{type(exc).__name__}: {exc}",
                    "visual_tags": [],
                }
            )
            failed += 1

    return {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "directory": str(root),
        "total_files": len(files),
        "succeeded": succeeded,
        "failed": failed,
        "items": items,
    }


def enrich_material_index(
    index_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    max_frames: int = 8,
    num_colors: int = 5,
    annotator: Optional[AnnotatorHook] = None,
) -> Dict[str, Any]:
    """Non-destructively enrich an existing material index JSON with visual metadata.

    Preserves all existing top-level keys, asset fields (`asset_id`,
    `source_fingerprint`, `sampled_frames`, `semantic_segments`, etc.), and
    existing `features` entries while adding/merging `visual_tags`, `framing`,
    `motion_level`, `color_palette`, `color_mood`, and `visual_stats`.
    """
    src_path = Path(index_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Material index not found: {src_path}")

    doc = json.loads(src_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("assets"), list):
        raise ValueError("Invalid material index JSON: expected an object with an 'assets' list")

    enriched = copy.deepcopy(doc)
    enriched_count = 0
    skipped_missing = 0
    failed_count = 0

    for asset in enriched["assets"]:
        if not isinstance(asset, dict):
            continue
        asset_path = asset.get("path")
        if not asset_path or not Path(asset_path).is_file():
            skipped_missing += 1
            continue

        try:
            tagged = tag_media(
                asset_path,
                max_frames=max_frames,
                num_colors=num_colors,
                annotator=annotator,
            )
        except Exception as exc:
            asset["visual_tagging_error"] = f"{type(exc).__name__}: {exc}"
            failed_count += 1
            continue

        existing_tags = asset.get("visual_tags")
        merged_tags = deduplicate_tags(
            list(existing_tags) + list(tagged["visual_tags"])
            if isinstance(existing_tags, list)
            else tagged["visual_tags"]
        )

        visual_stats = {
            "brightness": tagged["brightness"],
            "contrast": tagged["contrast"],
            "sharpness": tagged["sharpness"],
            "motion_score": tagged["motion_score"],
            "aspect_ratio": tagged["aspect_ratio"],
            "orientation": tagged["orientation"],
            "width": tagged["width"],
            "height": tagged["height"],
            "duration_s": tagged["duration_s"],
        }

        asset["visual_tags"] = merged_tags
        asset["framing"] = tagged["framing"]
        asset["motion_level"] = tagged["motion_level"]
        asset["color_palette"] = tagged["color_palette"]
        asset["color_mood"] = tagged["color_mood"]
        asset["visual_stats"] = visual_stats
        if "caption" in tagged:
            asset["caption"] = tagged["caption"]
        if "annotator_metadata" in tagged:
            asset["annotator_metadata"] = tagged["annotator_metadata"]

        features = asset.get("features")
        if not isinstance(features, dict):
            features = {}
            asset["features"] = features

        existing_feat_tags = features.get("visual_tags")
        features["visual_tags"] = deduplicate_tags(
            list(existing_feat_tags) + merged_tags
            if isinstance(existing_feat_tags, list)
            else merged_tags
        )
        features["framing"] = tagged["framing"]
        features["motion_level"] = tagged["motion_level"]
        features["color_palette"] = tagged["color_palette"]
        features["color_mood"] = tagged["color_mood"]
        features["sharpness"] = tagged["sharpness"]
        features["contrast"] = tagged["contrast"]
        features["orientation"] = tagged["orientation"]

        enriched_count += 1

    enriched["visual_enrichment"] = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "enriched": enriched_count,
        "skipped_missing": skipped_missing,
        "failed": failed_count,
    }

    dest = Path(output_path) if output_path is not None else src_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    return enriched


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multimodal Visual Tagging & Auto-Annotation for revideo",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to a single image/video file or a directory to scan",
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path (prints to stdout when omitted for input tagging; updates in-place for --enrich-index)",
    )
    parser.add_argument(
        "--enrich-index",
        dest="enrich_index",
        help="Path to an existing material_index.json to enrich non-destructively",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Maximum representative keyframes to sample per video (default: 8)",
    )
    parser.add_argument(
        "--num-colors",
        type=int,
        default=5,
        help="Number of dominant colors to extract in color_palette (default: 5)",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Disable recursive scanning when input is a directory",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.enrich_index:
        try:
            result = enrich_material_index(
                args.enrich_index,
                output_path=args.output,
                max_frames=args.max_frames,
                num_colors=args.num_colors,
            )
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        dest = args.output or args.enrich_index
        summary = result.get("visual_enrichment", {})
        print(
            f"Enriched material index -> {dest} "
            f"(enriched={summary.get('enriched', 0)}, "
            f"skipped_missing={summary.get('skipped_missing', 0)}, "
            f"failed={summary.get('failed', 0)})"
        )
        return 0

    if not args.input:
        parser.error("Either <input> or --enrich-index must be provided")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input path does not exist: {input_path}", file=sys.stderr)
        return 1

    try:
        if input_path.is_dir():
            result = tag_directory(
                input_path,
                recursive=not args.no_recursive,
                max_frames=args.max_frames,
                num_colors=args.num_colors,
            )
        else:
            result = tag_media(
                input_path,
                max_frames=args.max_frames,
                num_colors=args.num_colors,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized, encoding="utf-8")
        print(f"Visual tags written to: {out_path}")
    else:
        print(serialized)
    return 0


if __name__ == "__main__":
    sys.exit(main())
