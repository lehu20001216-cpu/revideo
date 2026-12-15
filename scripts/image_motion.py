"""image_motion.py - Convert still images into smooth Ken Burns motion video clips.

Supports:
- Motion presets: zoom_in, zoom_out, pan_left, pan_right, pan_up, pan_down,
  zoom_in_pan_right, zoom_out_pan_left, and auto (aspect-ratio-aware).
- Easing curves: linear, ease_in_out, ease_out.
- FFmpeg ``zoompan`` filtergraph builder + optional FFmpeg render mode.
- Deterministic pure-Python/OpenCV/NumPy frame-by-frame subpixel affine renderer
  that requires no external binaries.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np

MOTION_PRESETS: Tuple[str, ...] = (
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "pan_up",
    "pan_down",
    "zoom_in_pan_right",
    "zoom_out_pan_left",
    "auto",
)

EASING_CURVES: Tuple[str, ...] = (
    "linear",
    "ease_in_out",
    "ease_out",
)

# Aspect-ratio threshold above which `auto` prefers panning over zooming.
AUTO_ASPECT_RATIO_THRESHOLD = 1.15


@dataclass(frozen=True)
class MotionClipResult:
    """Structured metadata returned after rendering a Ken Burns motion clip."""

    output_path: str
    image_path: str
    preset: str
    resolved_preset: str
    easing: str
    width: int
    height: int
    fps: float
    duration_s: float
    zoom_factor: float
    frame_count: int
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_size(size: Union[str, Tuple[int, int]]) -> Tuple[int, int]:
    """Parse a ``WxH`` string or ``(width, height)`` tuple into positive ints."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"size tuple must have length 2, got: {size!r}")
        w, h = int(size[0]), int(size[1])
    elif isinstance(size, str):
        parts = size.lower().strip().split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid size string {size!r}; expected 'WIDTHxHEIGHT' (e.g. '1280x720')")
        w, h = int(parts[0]), int(parts[1])
    else:
        raise ValueError(f"Unsupported size specification: {size!r}")
    if w <= 0 or h <= 0:
        raise ValueError(f"Target width and height must be positive, got ({w}, {h})")
    return w, h


def _validate_params(
    *,
    preset: str,
    easing: str,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    zoom_factor: float,
) -> None:
    if preset not in MOTION_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {MOTION_PRESETS}")
    if easing not in EASING_CURVES:
        raise ValueError(f"Unsupported easing {easing!r}; expected one of {EASING_CURVES}")
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError(f"width and height must be positive, got ({width}, {height})")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be finite and positive, got {fps}")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError(f"duration_s must be finite and positive, got {duration_s}")
    if not math.isfinite(zoom_factor) or zoom_factor < 1.0:
        raise ValueError(f"zoom_factor must be finite and >= 1.0, got {zoom_factor}")


def evaluate_easing(t: float, easing: str = "ease_in_out") -> float:
    """Evaluate a normalized easing curve for ``t`` in ``[0.0, 1.0]``."""
    if easing not in EASING_CURVES:
        raise ValueError(f"Unsupported easing {easing!r}; expected one of {EASING_CURVES}")
    p = max(0.0, min(1.0, float(t)))
    if easing == "linear":
        return p
    if easing == "ease_in_out":
        # Cubic smoothstep: 3p^2 - 2p^3 (zero slope at endpoints, 0.5 at midpoint).
        return p * p * (3.0 - 2.0 * p)
    # ease_out: quadratic deceleration 1 - (1 - p)^2
    inv = 1.0 - p
    return 1.0 - inv * inv


def resolve_motion_preset(
    preset: str,
    image_width: int,
    image_height: int,
    target_width: int,
    target_height: int,
) -> str:
    """Resolve ``auto`` into a concrete motion preset based on aspect ratio."""
    if preset not in MOTION_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {MOTION_PRESETS}")
    if preset != "auto":
        return preset
    if image_width <= 0 or image_height <= 0 or target_width <= 0 or target_height <= 0:
        return "zoom_in"
    img_aspect = float(image_width) / float(image_height)
    target_aspect = float(target_width) / float(target_height)
    ratio = img_aspect / target_aspect
    if ratio >= AUTO_ASPECT_RATIO_THRESHOLD:
        return "pan_right"
    if ratio <= 1.0 / AUTO_ASPECT_RATIO_THRESHOLD:
        return "pan_down"
    return "zoom_in"


def _preset_endpoints(
    resolved_preset: str,
    zoom_factor: float,
) -> Tuple[float, float, float, float, float, float]:
    """Return ``(z_start, z_end, cx_start, cx_end, cy_start, cy_end)``.

    ``cx`` and ``cy`` are normalized positions in ``[0.0, 1.0]`` along the
    available horizontal and vertical slack respectively.
    """
    z = float(zoom_factor)
    pan_z = max(z, 1.05) if z > 1.0 else 1.0
    if resolved_preset == "zoom_in":
        return (1.0, z, 0.5, 0.5, 0.5, 0.5)
    if resolved_preset == "zoom_out":
        return (z, 1.0, 0.5, 0.5, 0.5, 0.5)
    if resolved_preset == "pan_right":
        return (pan_z, pan_z, 0.0, 1.0, 0.5, 0.5)
    if resolved_preset == "pan_left":
        return (pan_z, pan_z, 1.0, 0.0, 0.5, 0.5)
    if resolved_preset == "pan_down":
        return (pan_z, pan_z, 0.5, 0.5, 0.0, 1.0)
    if resolved_preset == "pan_up":
        return (pan_z, pan_z, 0.5, 0.5, 1.0, 0.0)
    if resolved_preset == "zoom_in_pan_right":
        return (1.0, z, 0.0, 1.0, 0.5, 0.5)
    if resolved_preset == "zoom_out_pan_left":
        return (z, 1.0, 1.0, 0.0, 0.5, 0.5)
    raise ValueError(f"Unexpected resolved preset: {resolved_preset!r}")


def compute_crop_rect(
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
    progress: float,
    *,
    preset: str = "zoom_in",
    easing: str = "ease_in_out",
    zoom_factor: float = 1.15,
) -> Tuple[float, float, float, float]:
    """Compute subpixel source crop rectangle ``(x0, y0, crop_w, crop_h)``."""
    resolved = resolve_motion_preset(preset, src_width, src_height, target_width, target_height)
    e = evaluate_easing(progress, easing)
    z0, z1, cx0, cx1, cy0, cy1 = _preset_endpoints(resolved, zoom_factor)

    src_aspect = float(src_width) / float(src_height)
    dst_aspect = float(target_width) / float(target_height)
    if src_aspect >= dst_aspect:
        base_h = float(src_height)
        base_w = base_h * dst_aspect
    else:
        base_w = float(src_width)
        base_h = base_w / dst_aspect

    z = z0 + (z1 - z0) * e
    cx = cx0 + (cx1 - cx0) * e
    cy = cy0 + (cy1 - cy0) * e

    crop_w = base_w / z
    crop_h = base_h / z
    slack_x = max(0.0, float(src_width) - crop_w)
    slack_y = max(0.0, float(src_height) - crop_h)
    x0 = cx * slack_x
    y0 = cy * slack_y
    return (x0, y0, crop_w, crop_h)


def compute_affine_matrix(
    crop_rect: Tuple[float, float, float, float],
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Build a 2x3 float64 affine matrix mapping ``crop_rect`` to ``(target_width, target_height)``."""
    x0, y0, crop_w, crop_h = crop_rect
    sx = float(target_width) / float(crop_w)
    sy = float(target_height) / float(crop_h)
    return np.array(
        [
            [sx, 0.0, -x0 * sx],
            [0.0, sy, -y0 * sy],
        ],
        dtype=np.float64,
    )


def _ffmpeg_easing_expr(denom: int, easing: str) -> str:
    """Return a comma-free FFmpeg expression for eased progress in ``[0, 1]``."""
    p = f"(on/{denom})"
    if easing == "linear":
        return p
    if easing == "ease_in_out":
        return f"({p}*{p}*(3-2*{p}))"
    # ease_out
    return f"(1-(1-{p})*(1-{p}))"


def build_ken_burns_ffmpeg_filter(
    preset: str = "zoom_in",
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    duration_s: float = 3.0,
    zoom_factor: float = 1.15,
    easing: str = "ease_in_out",
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> str:
    """Build an FFmpeg ``-vf`` filtergraph string implementing Ken Burns motion.

    Uses ``scale`` (aspect-preserving cover), ``crop`` (to match target aspect
    ratio), ``zoompan``, ``setsar=1``, and ``format=yuv420p``.
    """
    _validate_params(
        preset=preset,
        easing=easing,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        zoom_factor=zoom_factor,
    )
    resolved = resolve_motion_preset(
        preset,
        image_width or width,
        image_height or height,
        width,
        height,
    )
    total_frames = max(1, int(round(duration_s * fps)))
    denom = max(1, total_frames - 1)
    e = _ffmpeg_easing_expr(denom, easing)
    z0, z1, cx0, cx1, cy0, cy1 = _preset_endpoints(resolved, zoom_factor)

    if abs(z1 - z0) < 1e-9:
        z_expr = f"{z0:.6f}"
    else:
        z_expr = f"{z0:.6f}+({z1 - z0:.6f})*{e}"

    if abs(cx1 - cx0) < 1e-9:
        x_expr = f"(iw-iw/zoom)*{cx0:.6f}"
    else:
        x_expr = f"(iw-iw/zoom)*({cx0:.6f}+({cx1 - cx0:.6f})*{e})"

    if abs(cy1 - cy0) < 1e-9:
        y_expr = f"(ih-ih/zoom)*{cy0:.6f}"
    else:
        y_expr = f"(ih-ih/zoom)*({cy0:.6f}+({cy1 - cy0:.6f})*{e})"

    # Upscale source before zoompan to preserve subpixel detail during zoom/pan.
    work_w = max(int(width) * 2, int(round(width * max(z0, z1))))
    work_h = max(int(height) * 2, int(round(height * max(z0, z1))))
    fps_str = f"{fps:g}"

    return (
        f"scale={work_w}:{work_h}:force_original_aspect_ratio=increase,"
        f"crop={work_w}:{work_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}'"
        f":d={total_frames}:s={int(width)}x{int(height)}:fps={fps_str},"
        f"setsar=1,format=yuv420p"
    )


def iter_ken_burns_frames(
    image: np.ndarray,
    *,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    duration_s: float = 3.0,
    preset: str = "zoom_in",
    easing: str = "ease_in_out",
    zoom_factor: float = 1.15,
) -> Iterable[np.ndarray]:
    """Yield BGR uint8 frames deterministically using subpixel OpenCV affine warps."""
    _validate_params(
        preset=preset,
        easing=easing,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        zoom_factor=zoom_factor,
    )
    if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
        raise ValueError("image must be a valid 2D or 3D numpy array")

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image

    src_h, src_w = bgr.shape[:2]
    total_frames = max(1, int(round(duration_s * fps)))
    denom = max(1, total_frames - 1)
    resolved = resolve_motion_preset(preset, src_w, src_h, int(width), int(height))

    for frame_idx in range(total_frames):
        t = float(frame_idx) / float(denom) if total_frames > 1 else 0.0
        rect = compute_crop_rect(
            src_w,
            src_h,
            int(width),
            int(height),
            t,
            preset=resolved,
            easing=easing,
            zoom_factor=zoom_factor,
        )
        matrix = compute_affine_matrix(rect, int(width), int(height))
        frame = cv2.warpAffine(
            bgr,
            matrix,
            (int(width), int(height)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        yield frame


def render_ken_burns_ffmpeg(
    image_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    duration_s: float = 3.0,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    preset: str = "zoom_in",
    easing: str = "ease_in_out",
    zoom_factor: float = 1.15,
    ffmpeg_bin: Optional[str] = None,
) -> MotionClipResult:
    """Render a Ken Burns MP4 clip by invoking FFmpeg with ``zoompan``."""
    src = Path(image_path)
    dst = Path(output_path)
    if not src.exists():
        raise FileNotFoundError(f"Source image not found: {src}")

    _validate_params(
        preset=preset,
        easing=easing,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        zoom_factor=zoom_factor,
    )

    binary = ffmpeg_bin or shutil.which("ffmpeg")
    if not binary:
        raise RuntimeError("ffmpeg binary not found in PATH")

    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read source image: {src}")
    src_h, src_w = img.shape[:2]
    resolved = resolve_motion_preset(preset, src_w, src_h, int(width), int(height))
    vf = build_ken_burns_ffmpeg_filter(
        preset=resolved,
        width=int(width),
        height=int(height),
        fps=float(fps),
        duration_s=float(duration_s),
        zoom_factor=float(zoom_factor),
        easing=easing,
        image_width=src_w,
        image_height=src_h,
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary,
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-i",
        str(src),
        "-vf",
        vf,
        "-t",
        f"{duration_s:.6f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}): {proc.stderr.strip()}")

    total_frames = max(1, int(round(duration_s * fps)))
    return MotionClipResult(
        output_path=str(dst),
        image_path=str(src),
        preset=preset,
        resolved_preset=resolved,
        easing=easing,
        width=int(width),
        height=int(height),
        fps=float(fps),
        duration_s=float(duration_s),
        zoom_factor=float(zoom_factor),
        frame_count=total_frames,
        backend="ffmpeg",
    )


def render_ken_burns_clip(
    image_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    duration_s: float = 3.0,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    preset: str = "zoom_in",
    easing: str = "ease_in_out",
    zoom_factor: float = 1.15,
    backend: str = "python",
    fourcc: str = "mp4v",
) -> MotionClipResult:
    """Render a still image into a smooth Ken Burns motion MP4 clip.

    Parameters
    ----------
    image_path:
        Path to the input still image.
    output_path:
        Destination ``.mp4`` file path.
    duration_s:
        Clip duration in seconds.
    fps:
        Output frames per second.
    width, height:
        Output video resolution.
    preset:
        One of :data:`MOTION_PRESETS`.
    easing:
        One of :data:`EASING_CURVES`.
    zoom_factor:
        Peak zoom factor (>= 1.0).
    backend:
        ``"python"`` (default, deterministic OpenCV/NumPy affine renderer) or
        ``"ffmpeg"`` (FFmpeg ``zoompan`` filtergraph renderer).
    fourcc:
        FourCC codec for OpenCV ``VideoWriter`` (default ``"mp4v"``).
    """
    if backend == "ffmpeg":
        return render_ken_burns_ffmpeg(
            image_path,
            output_path,
            duration_s=duration_s,
            fps=fps,
            width=width,
            height=height,
            preset=preset,
            easing=easing,
            zoom_factor=zoom_factor,
        )
    if backend != "python":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'python' or 'ffmpeg'")

    _validate_params(
        preset=preset,
        easing=easing,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        zoom_factor=zoom_factor,
    )

    src = Path(image_path)
    dst = Path(output_path)
    if not src.exists():
        raise FileNotFoundError(f"Source image not found: {src}")

    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to decode source image: {src}")

    src_h, src_w = img.shape[:2]
    resolved = resolve_motion_preset(preset, src_w, src_h, int(width), int(height))

    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(dst),
        cv2.VideoWriter_fourcc(*fourcc),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {dst} with fourcc={fourcc!r}")

    frame_count = 0
    try:
        for frame in iter_ken_burns_frames(
            img,
            width=int(width),
            height=int(height),
            fps=float(fps),
            duration_s=float(duration_s),
            preset=resolved,
            easing=easing,
            zoom_factor=float(zoom_factor),
        ):
            writer.write(frame)
            frame_count += 1
    finally:
        writer.release()

    return MotionClipResult(
        output_path=str(dst),
        image_path=str(src),
        preset=preset,
        resolved_preset=resolved,
        easing=easing,
        width=int(width),
        height=int(height),
        fps=float(fps),
        duration_s=float(duration_s),
        zoom_factor=float(zoom_factor),
        frame_count=frame_count,
        backend="python",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a still image into a smooth Ken Burns motion video clip."
    )
    parser.add_argument("image", help="Path to the input still image.")
    parser.add_argument(
        "--output",
        "-o",
        help="Path to the output MP4 video file (required unless --print-ffmpeg-filter is set).",
    )
    parser.add_argument("--duration", type=float, default=3.0, help="Clip duration in seconds (default: 3.0).")
    parser.add_argument("--fps", type=float, default=30.0, help="Output frames per second (default: 30.0).")
    parser.add_argument(
        "--preset",
        choices=MOTION_PRESETS,
        default="zoom_in",
        help="Ken Burns motion preset (default: zoom_in).",
    )
    parser.add_argument(
        "--easing",
        choices=EASING_CURVES,
        default="ease_in_out",
        help="Easing curve (default: ease_in_out).",
    )
    parser.add_argument(
        "--size",
        default="1280x720",
        help="Target output size as WIDTHxHEIGHT (default: 1280x720).",
    )
    parser.add_argument(
        "--zoom-factor",
        type=float,
        default=1.15,
        help="Peak zoom factor >= 1.0 (default: 1.15).",
    )
    parser.add_argument(
        "--backend",
        choices=("python", "ffmpeg"),
        default="python",
        help="Rendering backend: 'python' (OpenCV/NumPy) or 'ffmpeg' (default: python).",
    )
    parser.add_argument(
        "--print-ffmpeg-filter",
        action="store_true",
        help="Print the FFmpeg zoompan filtergraph string and exit without rendering.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    width, height = parse_size(args.size)

    if args.print_ffmpeg_filter:
        img_w: Optional[int] = None
        img_h: Optional[int] = None
        src = Path(args.image)
        if src.exists():
            img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            if img is not None:
                img_h, img_w = img.shape[:2]
        vf = build_ken_burns_ffmpeg_filter(
            preset=args.preset,
            width=width,
            height=height,
            fps=args.fps,
            duration_s=args.duration,
            zoom_factor=args.zoom_factor,
            easing=args.easing,
            image_width=img_w,
            image_height=img_h,
        )
        if args.json:
            print(json.dumps({"ffmpeg_filter": vf}, ensure_ascii=False))
        else:
            print(vf)
        return 0

    if not args.output:
        parser.error("--output is required unless --print-ffmpeg-filter is specified")

    result = render_ken_burns_clip(
        args.image,
        args.output,
        duration_s=args.duration,
        fps=args.fps,
        width=width,
        height=height,
        preset=args.preset,
        easing=args.easing,
        zoom_factor=args.zoom_factor,
        backend=args.backend,
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"Rendered {result.output_path} "
            f"({result.width}x{result.height} @ {result.fps:g}fps, "
            f"{result.frame_count} frames, preset={result.resolved_preset}, "
            f"easing={result.easing}, backend={result.backend})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
