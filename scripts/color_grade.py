"""Auto Color Grading & Style Matching for revideo.

Extracts CIE LAB & RGB color profiles from reference media (images or videos),
performs Reinhard CIE LAB statistical color transfer with safe std-ratio clamping,
generates standard Adobe ``.cube`` 3D LUT files, builds FFmpeg grading filters,
and grades single videos or clip batches.

CLI usage:
    python scripts/color_grade.py profile <ref> [--sample-frames 16] [--output profile.json]
    python scripts/color_grade.py match <src> --reference <ref> --output <out> [--strength 0.6]
    python scripts/color_grade.py lut <src> --reference <ref> --output <file.cube> [--size 17]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv"}
DEFAULT_COLOR_GRADE_STRENGTH: float = 0.6

# Standard D65 illuminant reference white for CIE XYZ <-> CIE L*a*b*
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# IEC 61966-2-1 sRGB <-> XYZ (D65) matrices
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)

_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA_CUBED = _LAB_DELTA ** 3
_LAB_FACTOR = 1.0 / (3.0 * (_LAB_DELTA ** 2))
_LAB_OFFSET = 4.0 / 29.0


@dataclass
class ColorProfile:
    """Structured, JSON-serializable color profile of an image or video."""

    # CIE L*a*b* channel statistics (L* in [0, 100], a*/b* in [-128, 127])
    l_mean: float
    l_std: float
    a_mean: float
    a_std: float
    b_mean: float
    b_std: float

    # RGB channel percentiles (0..255 scale) at 5th (shadows), 50th (midtones), 95th (highlights)
    rgb_percentiles: Dict[str, Dict[str, float]]

    # Derived photographic metrics
    brightness: float        # [0.0, 1.0]
    contrast: float          # [0.0, 1.0]
    saturation: float        # [0.0, 1.0]
    temperature_bias: float  # [-1.0, 1.0], positive = warm (yellow), negative = cool (blue)
    tint_bias: float         # [-1.0, 1.0], positive = magenta, negative = green

    # Optional metadata
    sample_frames: int = 0
    source_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColorProfile":
        return cls(
            l_mean=float(data["l_mean"]),
            l_std=float(data["l_std"]),
            a_mean=float(data["a_mean"]),
            a_std=float(data["a_std"]),
            b_mean=float(data["b_mean"]),
            b_std=float(data["b_std"]),
            rgb_percentiles={
                ch: {
                    k: float(v)
                    for k, v in data["rgb_percentiles"][ch].items()
                }
                for ch in ("r", "g", "b")
            },
            brightness=float(data["brightness"]),
            contrast=float(data["contrast"]),
            saturation=float(data["saturation"]),
            temperature_bias=float(data["temperature_bias"]),
            tint_bias=float(data["tint_bias"]),
            sample_frames=int(data.get("sample_frames", 0)),
            source_path=data.get("source_path"),
        )

    @classmethod
    def from_json(cls, text: str) -> "ColorProfile":
        return cls.from_dict(json.loads(text))


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(np.maximum(linear, 0.0), 1.0 / 2.4) - 0.055,
    )


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array in [0, 1] (float) or [0, 255] (uint8) to CIE L*a*b* (float64)."""
    arr = np.asarray(rgb)
    if arr.ndim < 2 or arr.shape[-1] != 3:
        raise ValueError(f"Expected array with last dimension 3 (RGB), got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.integer):
        srgb = np.clip(arr.astype(np.float64) / 255.0, 0.0, 1.0)
    else:
        srgb = np.clip(arr.astype(np.float64), 0.0, 1.0)

    linear = _srgb_to_linear(srgb)
    xyz = np.tensordot(linear, _RGB_TO_XYZ.T, axes=([-1], [0]))
    xyz_norm = xyz / _D65_WHITE

    f = np.where(
        xyz_norm > _LAB_DELTA_CUBED,
        np.cbrt(np.maximum(xyz_norm, 0.0)),
        _LAB_FACTOR * xyz_norm + _LAB_OFFSET,
    )

    l_ch = 116.0 * f[..., 1] - 16.0
    a_ch = 500.0 * (f[..., 0] - f[..., 1])
    b_ch = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_ch, a_ch, b_ch], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* array to sRGB float64 in [0.0, 1.0]."""
    arr = np.asarray(lab, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != 3:
        raise ValueError(f"Expected array with last dimension 3 (LAB), got shape {arr.shape}")

    l_ch = arr[..., 0]
    a_ch = arr[..., 1]
    b_ch = arr[..., 2]

    fy = (l_ch + 16.0) / 116.0
    fx = fy + (a_ch / 500.0)
    fz = fy - (b_ch / 200.0)

    f = np.stack([fx, fy, fz], axis=-1)
    xyz_norm = np.where(
        f > _LAB_DELTA,
        np.power(f, 3.0),
        3.0 * (_LAB_DELTA ** 2) * (f - _LAB_OFFSET),
    )
    xyz = xyz_norm * _D65_WHITE
    linear = np.tensordot(xyz, _XYZ_TO_RGB.T, axes=([-1], [0]))
    srgb = _linear_to_srgb(linear)
    return np.clip(srgb, 0.0, 1.0)


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _read_image_rgb(path: Path, max_dim: int = 512) -> np.ndarray:
    """Read an image file into an RGB uint8 numpy array."""
    try:
        import cv2

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max_dim > 0 and max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return rgb
    except ImportError:
        from PIL import Image

        with Image.open(path) as img:
            img = img.convert("RGB")
            if max_dim > 0 and max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim))
            return np.asarray(img, dtype=np.uint8)


def _write_image_rgb(path: Path, rgb: np.ndarray) -> None:
    """Write an RGB uint8 numpy array to an image file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb)
    if not np.issubdtype(arr.dtype, np.integer):
        arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    try:
        import cv2

        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr):
            raise RuntimeError(f"Failed to write image: {path}")
    except ImportError:
        from PIL import Image

        Image.fromarray(arr, mode="RGB").save(path)


def _probe_video(path: Path) -> Tuple[int, int, float, float]:
    """Return (width, height, duration_sec, fps) for a video using ffprobe."""
    try:
        from scripts.media_probe import parse_fps_fraction, probe_video_stream
    except ImportError:
        from media_probe import parse_fps_fraction, probe_video_stream
    try:
        meta = probe_video_stream(
            path,
            entries="stream=width,height,r_frame_rate,duration:format=duration",
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        stderr = getattr(exc, "stderr", b"")
        err_msg = stderr.decode("utf-8", errors="replace").strip() if isinstance(stderr, (bytes, bytearray)) else str(exc)
        raise RuntimeError(f"ffprobe failed for {path}: {err_msg}") from exc
    streams = meta.get("streams") or []
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    s = streams[0]
    w = int(s["width"])
    h = int(s["height"])
    dur_str = s.get("duration") or meta.get("format", {}).get("duration")
    duration = float(dur_str) if dur_str and dur_str != "N/A" else 0.0
    fps = parse_fps_fraction(s.get("r_frame_rate"), default=30.0) or 30.0
    return w, h, duration, max(fps, 1.0)


def _sample_video_frames_rgb(
    path: Path, sample_frames: int = 16, max_width: int = 320
) -> List[np.ndarray]:
    """Decode up to ``sample_frames`` evenly spaced RGB frames from a video via FFmpeg."""
    if sample_frames < 1:
        raise ValueError("sample_frames must be >= 1")

    w, h, duration, native_fps = _probe_video(path)
    if w > max_width:
        out_w = max_width
        out_h = max(2, int(round(h * max_width / float(w))))
    else:
        out_w, out_h = w, h

    vf_parts: List[str] = []
    if duration > 0.0:
        target_fps = min(native_fps, max(sample_frames / duration, 0.1))
        vf_parts.append(f"fps={target_fps:.6f}")
    if out_w != w or out_h != h:
        vf_parts.append(f"scale={out_w}:{out_h}")
    vf_parts.append("format=rgb24")

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vf",
        ",".join(vf_parts),
        "-frames:v",
        str(sample_frames),
        "-f",
        "rawvideo",
        "-",
    ]
    frame_bytes = out_w * out_h * 3
    frames: List[np.ndarray] = []

    with tempfile.TemporaryFile() as err_file:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err_file)
        assert proc.stdout is not None
        try:
            while len(frames) < sample_frames:
                raw = proc.stdout.read(frame_bytes)
                if not raw:
                    break
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                frames.append(frame)
            ret = proc.wait()
            if ret != 0 and not frames:
                err_file.seek(0)
                stderr_msg = err_file.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed decoding {path}: {stderr_msg}")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait()

    if not frames:
        raise ValueError(f"Could not decode any video frames from {path}")
    return frames


def extract_color_profile_from_frames(
    frames: Sequence[np.ndarray],
    source_path: Optional[str] = None,
) -> ColorProfile:
    """Compute a ``ColorProfile`` from an in-memory sequence of RGB frames."""
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("frames must be a non-empty sequence of RGB arrays")

    rgb_chunks: List[np.ndarray] = []
    lab_chunks: List[np.ndarray] = []

    for frame in frame_list:
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Each frame must have shape (H, W, 3), got {arr.shape}")
        if np.issubdtype(arr.dtype, np.integer):
            rgb_255 = np.clip(arr.astype(np.float64), 0.0, 255.0)
            rgb_01 = rgb_255 / 255.0
        else:
            rgb_01 = np.clip(arr.astype(np.float64), 0.0, 1.0)
            rgb_255 = rgb_01 * 255.0

        lab = rgb_to_lab(rgb_01)
        rgb_chunks.append(rgb_255.reshape(-1, 3))
        lab_chunks.append(lab.reshape(-1, 3))

    all_rgb = np.concatenate(rgb_chunks, axis=0)
    all_lab = np.concatenate(lab_chunks, axis=0)

    l_vals = all_lab[:, 0]
    a_vals = all_lab[:, 1]
    b_vals = all_lab[:, 2]

    l_mean = float(np.mean(l_vals))
    l_std = float(np.std(l_vals))
    a_mean = float(np.mean(a_vals))
    a_std = float(np.std(a_vals))
    b_mean = float(np.mean(b_vals))
    b_std = float(np.std(b_vals))

    pct_names = ("p5", "p50", "p95")
    pct_values = (5, 50, 95)
    rgb_percentiles: Dict[str, Dict[str, float]] = {}
    for idx, ch_name in enumerate(("r", "g", "b")):
        p5, p50, p95 = np.percentile(all_rgb[:, idx], pct_values)
        rgb_percentiles[ch_name] = {
            pct_names[0]: float(p5),
            pct_names[1]: float(p50),
            pct_names[2]: float(p95),
        }

    # Derived photographic metrics
    brightness = float(np.clip(l_mean / 100.0, 0.0, 1.0))
    contrast = float(np.clip(l_std / 50.0, 0.0, 1.0))

    # Mean HSV saturation in [0.0, 1.0]
    rgb_01_all = all_rgb / 255.0
    c_max = np.max(rgb_01_all, axis=1)
    c_min = np.min(rgb_01_all, axis=1)
    delta = c_max - c_min
    sat_per_px = np.where(c_max > 1e-8, delta / np.maximum(c_max, 1e-8), 0.0)
    saturation = float(np.clip(np.mean(sat_per_px), 0.0, 1.0))

    # Temperature (+warm/-cool) from CIE b* axis; Tint (+magenta/-green) from CIE a* axis
    temperature_bias = float(np.clip(b_mean / 64.0, -1.0, 1.0))
    tint_bias = float(np.clip(a_mean / 64.0, -1.0, 1.0))

    return ColorProfile(
        l_mean=l_mean,
        l_std=l_std,
        a_mean=a_mean,
        a_std=a_std,
        b_mean=b_mean,
        b_std=b_std,
        rgb_percentiles=rgb_percentiles,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        temperature_bias=temperature_bias,
        tint_bias=tint_bias,
        sample_frames=len(frame_list),
        source_path=source_path,
    )


def extract_color_profile(
    media_path: Union[str, Path],
    sample_frames: int = 16,
) -> ColorProfile:
    """Extract a ``ColorProfile`` from a video or image file."""
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")
    if sample_frames < 1:
        raise ValueError("sample_frames must be >= 1")

    if _is_image_path(path):
        frames = [_read_image_rgb(path)]
    else:
        frames = _sample_video_frames_rgb(path, sample_frames=sample_frames)

    return extract_color_profile_from_frames(frames, source_path=str(path))


def _safe_std_ratio(
    src_std: float,
    ref_std: float,
    eps: float = 1e-3,
    min_ratio: float = 0.25,
    max_ratio: float = 2.5,
) -> float:
    """Compute a clamped std transfer ratio safe against zero/near-zero source std."""
    if not math.isfinite(src_std) or not math.isfinite(ref_std) or src_std < eps:
        return 0.0
    ratio = ref_std / src_std
    return float(np.clip(ratio, min_ratio, max_ratio))


def match_frame_color(
    frame: np.ndarray,
    src_profile: ColorProfile,
    ref_profile: ColorProfile,
    strength: float = DEFAULT_COLOR_GRADE_STRENGTH,
    preserve_luma: bool = False,
    min_std_ratio: float = 0.25,
    max_std_ratio: float = 2.5,
    eps: float = 1e-3,
) -> np.ndarray:
    """Apply Reinhard CIE LAB statistical color transfer to an RGB frame.

    Args:
        frame: RGB image array of shape ``(H, W, 3)`` (uint8 in ``[0, 255]`` or float in ``[0, 1]``).
        src_profile: ColorProfile of the source clip/frame.
        ref_profile: ColorProfile of the reference look.
        strength: Blend factor in ``[0.0, 1.0]`` (0.0 returns an exact copy of ``frame``).
        preserve_luma: If True, keep the original L* luminance channel unchanged.
        min_std_ratio: Minimum allowed ``ref_std / src_std`` scaling factor.
        max_std_ratio: Maximum allowed ``ref_std / src_std`` scaling factor.
        eps: Threshold below which ``src_std`` is treated as flat/monochrome (ratio = 0.0).

    Returns:
        Color-matched RGB frame with the same shape and dtype as ``frame``.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected frame with shape (H, W, 3), got {arr.shape}")
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")

    if strength == 0.0:
        return arr.copy()

    is_int = np.issubdtype(arr.dtype, np.integer)
    lab = rgb_to_lab(arr)
    transferred = lab.copy()

    if not preserve_luma:
        l_ratio = _safe_std_ratio(
            src_profile.l_std, ref_profile.l_std, eps=eps, min_ratio=min_std_ratio, max_ratio=max_std_ratio
        )
        transferred[..., 0] = np.clip(
            (lab[..., 0] - src_profile.l_mean) * l_ratio + ref_profile.l_mean,
            0.0,
            100.0,
        )

    a_ratio = _safe_std_ratio(
        src_profile.a_std, ref_profile.a_std, eps=eps, min_ratio=min_std_ratio, max_ratio=max_std_ratio
    )
    b_ratio = _safe_std_ratio(
        src_profile.b_std, ref_profile.b_std, eps=eps, min_ratio=min_std_ratio, max_ratio=max_std_ratio
    )

    transferred[..., 1] = np.clip(
        (lab[..., 1] - src_profile.a_mean) * a_ratio + ref_profile.a_mean,
        -128.0,
        127.0,
    )
    transferred[..., 2] = np.clip(
        (lab[..., 2] - src_profile.b_mean) * b_ratio + ref_profile.b_mean,
        -128.0,
        127.0,
    )

    blended_lab = lab * (1.0 - strength) + transferred * strength
    rgb_out = lab_to_rgb(blended_lab)

    if is_int:
        return np.round(rgb_out * 255.0).clip(0, 255).astype(arr.dtype)
    return rgb_out.astype(arr.dtype)


def generate_cube_lut(
    src_profile: ColorProfile,
    ref_profile: ColorProfile,
    output_path: Union[str, Path],
    size: int = 17,
    strength: float = DEFAULT_COLOR_GRADE_STRENGTH,
    preserve_luma: bool = False,
    title: str = "Revideo Auto Color Grade",
) -> str:
    """Generate a standard Adobe ``.cube`` 3D LUT representing the color transform.

    Entries are written in Adobe ``.cube`` order (Red fastest, Green middle, Blue slowest),
    ready for FFmpeg's ``lut3d=file=...`` filter.
    """
    if not isinstance(size, int) or size < 2 or size > 256:
        raise ValueError(f"LUT size must be an integer in [2, 256], got {size}")
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")

    axis = np.linspace(0.0, 1.0, size, dtype=np.float64)
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb_cube = np.stack([r_grid, g_grid, b_grid], axis=-1).reshape(-1, 1, 3)

    graded = match_frame_color(
        rgb_cube,
        src_profile=src_profile,
        ref_profile=ref_profile,
        strength=strength,
        preserve_luma=preserve_luma,
    ).reshape(-1, 3)
    graded = np.clip(graded, 0.0, 1.0)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_title = str(title).replace('"', "'").replace("\n", " ").strip()

    lines = [
        f'TITLE "{safe_title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in graded)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out_path)


def _escape_ffmpeg_filter_path(path: Union[str, Path]) -> str:
    """Escape a filesystem path for use inside an FFmpeg filter argument."""
    posix = str(path).replace("\\", "/")
    posix = posix.replace("'", r"\'").replace(":", r"\:")
    return posix


def build_ffmpeg_grade_filter(
    src_profile: ColorProfile,
    ref_profile: ColorProfile,
    lut_path: Optional[Union[str, Path]] = None,
    strength: float = DEFAULT_COLOR_GRADE_STRENGTH,
) -> str:
    """Build an FFmpeg video filter string for color grading.

    When ``lut_path`` is provided, returns a ``lut3d`` filter referencing that ``.cube`` file.
    Otherwise, returns an ``eq`` + ``colorbalance`` approximation filter chain.
    """
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")

    if lut_path is not None:
        escaped = _escape_ffmpeg_filter_path(lut_path)
        return f"lut3d=file='{escaped}'"

    brightness_delta = float(
        np.clip((ref_profile.brightness - src_profile.brightness) * strength, -0.5, 0.5)
    )
    src_contrast = max(src_profile.contrast, 0.05)
    raw_contrast = ref_profile.contrast / src_contrast
    contrast = float(np.clip(1.0 + (raw_contrast - 1.0) * strength, 0.5, 2.0))

    src_sat = max(src_profile.saturation, 0.05)
    raw_sat = ref_profile.saturation / src_sat
    saturation = float(np.clip(1.0 + (raw_sat - 1.0) * strength, 0.0, 3.0))

    temp_delta = float(
        np.clip((ref_profile.temperature_bias - src_profile.temperature_bias) * strength, -0.5, 0.5)
    )
    tint_delta = float(
        np.clip((ref_profile.tint_bias - src_profile.tint_bias) * strength, -0.5, 0.5)
    )

    rm = float(np.clip(temp_delta * 0.6 + tint_delta * 0.25, -0.5, 0.5))
    gm = float(np.clip(-tint_delta * 0.6, -0.5, 0.5))
    bm = float(np.clip(-temp_delta * 0.6 + tint_delta * 0.25, -0.5, 0.5))

    return (
        f"eq=brightness={brightness_delta:.4f}:contrast={contrast:.4f}:saturation={saturation:.4f},"
        f"colorbalance=rm={rm:.4f}:gm={gm:.4f}:bm={bm:.4f}"
    )


def _resolve_profile(
    ref: Union[ColorProfile, str, Path],
    sample_frames: int = 16,
) -> ColorProfile:
    if isinstance(ref, ColorProfile):
        return ref
    return extract_color_profile(ref, sample_frames=sample_frames)


def grade_video(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    ref_profile: Union[ColorProfile, str, Path],
    strength: float = DEFAULT_COLOR_GRADE_STRENGTH,
    lut_size: int = 17,
    preserve_luma: bool = False,
    use_lut: bool = True,
    sample_frames: int = 16,
    src_profile: Optional[ColorProfile] = None,
) -> Dict[str, Any]:
    """Color-grade a video file to match ``ref_profile`` using FFmpeg."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input video not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_ref = _resolve_profile(ref_profile, sample_frames=sample_frames)
    resolved_src = src_profile or extract_color_profile(in_path, sample_frames=sample_frames)

    with tempfile.TemporaryDirectory(prefix="revideo_lut_") as tmp_dir:
        lut_file: Optional[Path] = None
        if use_lut:
            lut_file = Path(tmp_dir) / "grade.cube"
            generate_cube_lut(
                src_profile=resolved_src,
                ref_profile=resolved_ref,
                output_path=lut_file,
                size=lut_size,
                strength=strength,
                preserve_luma=preserve_luma,
            )

        vf = build_ffmpeg_grade_filter(
            src_profile=resolved_src,
            ref_profile=resolved_ref,
            lut_path=lut_file,
            strength=strength,
        )

        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(in_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            str(out_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg grading failed for {in_path}: {res.stderr.strip()}")

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "filter": vf,
        "use_lut": use_lut,
        "strength": strength,
        "src_profile": resolved_src.to_dict(),
        "ref_profile": resolved_ref.to_dict(),
    }


def grade_clip_batch(
    clips: Iterable[Union[str, Path]],
    ref_media: Union[ColorProfile, str, Path],
    output_dir: Union[str, Path],
    strength: float = DEFAULT_COLOR_GRADE_STRENGTH,
    lut_size: int = 17,
    preserve_luma: bool = False,
    use_lut: bool = True,
    sample_frames: int = 16,
) -> List[Dict[str, Any]]:
    """Grade a batch of video clips to match a single reference profile or media file."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ref_profile = _resolve_profile(ref_media, sample_frames=sample_frames)

    results: List[Dict[str, Any]] = []
    used_names: Dict[str, int] = {}

    for clip in clips:
        clip_path = Path(clip)
        base_name = f"{clip_path.stem}_graded{clip_path.suffix}"
        count = used_names.get(base_name, 0)
        used_names[base_name] = count + 1
        if count > 0:
            out_name = f"{clip_path.stem}_graded_{count}{clip_path.suffix}"
        else:
            out_name = base_name
        out_path = out_root / out_name

        result = grade_video(
            input_path=clip_path,
            output_path=out_path,
            ref_profile=ref_profile,
            strength=strength,
            lut_size=lut_size,
            preserve_luma=preserve_luma,
            use_lut=use_lut,
            sample_frames=sample_frames,
        )
        results.append(result)

    return results


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="color_grade.py",
        description="Auto Color Grading & Style Matching for revideo.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile", help="Extract a JSON color profile from an image or video.")
    p_profile.add_argument("media", help="Path to reference image or video.")
    p_profile.add_argument("--sample-frames", type=int, default=16, help="Frames to sample for video.")
    p_profile.add_argument("--output", "-o", default=None, help="Optional JSON output path.")

    p_match = sub.add_parser("match", help="Grade a source video or image to match a reference.")
    p_match.add_argument("source", help="Path to source video or image.")
    p_match.add_argument("--reference", "-r", required=True, help="Path to reference video or image.")
    p_match.add_argument("--output", "-o", required=True, help="Path to graded output video or image.")
    p_match.add_argument(
        "--strength",
        type=float,
        default=DEFAULT_COLOR_GRADE_STRENGTH,
        help="Blend strength in [0.0, 1.0] (default: 0.6).",
    )
    p_match.add_argument("--lut-size", type=int, default=17, help="3D LUT grid size (default: 17).")
    p_match.add_argument("--preserve-luma", action="store_true", help="Keep original luminance channel.")
    p_match.add_argument("--no-lut", action="store_true", help="Use eq/colorbalance instead of 3D LUT.")
    p_match.add_argument("--sample-frames", type=int, default=16, help="Frames to sample for videos.")

    p_lut = sub.add_parser("lut", help="Generate an Adobe .cube 3D LUT from source to reference.")
    p_lut.add_argument("source", help="Path to source video or image.")
    p_lut.add_argument("--reference", "-r", required=True, help="Path to reference video or image.")
    p_lut.add_argument("--output", "-o", required=True, help="Path to output .cube LUT file.")
    p_lut.add_argument("--size", type=int, default=17, help="3D LUT grid size (default: 17).")
    p_lut.add_argument(
        "--strength",
        type=float,
        default=DEFAULT_COLOR_GRADE_STRENGTH,
        help="Blend strength in [0.0, 1.0] (default: 0.6).",
    )
    p_lut.add_argument("--preserve-luma", action="store_true", help="Keep original luminance channel.")
    p_lut.add_argument("--sample-frames", type=int, default=16, help="Frames to sample for videos.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
        prof = extract_color_profile(args.media, sample_frames=args.sample_frames)
        payload = prof.to_json(indent=2)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0

    if args.command == "lut":
        src_prof = extract_color_profile(args.source, sample_frames=args.sample_frames)
        ref_prof = extract_color_profile(args.reference, sample_frames=args.sample_frames)
        lut_path = generate_cube_lut(
            src_profile=src_prof,
            ref_profile=ref_prof,
            output_path=args.output,
            size=args.size,
            strength=args.strength,
            preserve_luma=args.preserve_luma,
        )
        print(json.dumps({"lut_path": lut_path, "size": args.size, "strength": args.strength}, indent=2))
        return 0

    if args.command == "match":
        src_path = Path(args.source)
        out_path = Path(args.output)
        if _is_image_path(src_path):
            frame = _read_image_rgb(src_path, max_dim=0)
            src_prof = extract_color_profile_from_frames([frame], source_path=str(src_path))
            ref_prof = extract_color_profile(args.reference, sample_frames=args.sample_frames)
            graded = match_frame_color(
                frame,
                src_profile=src_prof,
                ref_profile=ref_prof,
                strength=args.strength,
                preserve_luma=args.preserve_luma,
            )
            _write_image_rgb(out_path, graded)
            print(
                json.dumps(
                    {
                        "input_path": str(src_path),
                        "output_path": str(out_path),
                        "mode": "image",
                        "strength": args.strength,
                    },
                    indent=2,
                )
            )
            return 0

        result = grade_video(
            input_path=src_path,
            output_path=out_path,
            ref_profile=args.reference,
            strength=args.strength,
            lut_size=args.lut_size,
            preserve_luma=args.preserve_luma,
            use_lut=not args.no_lut,
            sample_frames=args.sample_frames,
        )
        print(json.dumps(result, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
