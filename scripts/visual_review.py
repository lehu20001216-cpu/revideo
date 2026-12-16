"""visual_review.py - Visual Side-by-Side Comparison Review & Single-Shot Swap for revideo.

Provides:
1. Visual Side-by-Side "Reference vs. Remake" Review Report:
   - Keyframe thumbnail extraction for videos and static images with placeholder fallback.
   - Self-contained HTML review report (`generate_html_review_report`) with embedded
     base64 thumbnails, zero external CDN dependencies, per-shot Reference vs. Remake
     comparison cards, timing, match scores, status badges, Top-N alternative candidates
     with one-click copyable swap CLI commands, and summary statistics.
   - Composite PNG contact sheet (`generate_contact_sheet`) stacking side-by-side
     Reference vs. Remake rows with shot metadata labels.
2. Single-Shot Asset Swap & Partial Re-Render:
   - `swap_shot_asset(...)`: updates only the specified shot in the plan JSON, recording
     the previous asset in `swap_history` and `alternatives` without re-running analysis
     or matching for other shots.
   - `render_single_shot_segment(...)`: renders just the single shot segment (trim/loop/
     resize via OpenCV/NumPy or optional FFmpeg backend) into a segment cache directory.
   - `reassemble_segments(...)`: concatenates cached unchanged shot segments and the
     newly re-rendered shot segment into the updated final video without re-rendering
     untouched shots.
   - `swap_and_rebuild(...)`: end-to-end helper that swaps a shot, re-renders only that
     shot's segment, reassembles the full video, and refreshes the review report.

CLI Usage:
    python scripts/visual_review.py report <plan.json> --html review.html [--contact-sheet sheet.png]
    python scripts/visual_review.py swap <plan.json> --shot-id S02 --asset clip.mp4 \\
        [--segments-dir ./segments] [--out-video remake.mp4] [--html review.html]
"""

from __future__ import annotations

import argparse
import base64
import copy
import datetime
import html
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Plan I/O & Field Normalization Helpers
# ---------------------------------------------------------------------------


def load_plan(plan_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a remake plan / manifest JSON file."""
    path = Path(plan_path)
    if not path.is_file():
        raise FileNotFoundError(f"Plan file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Plan JSON must be an object, got {type(data).__name__}")
    return data


def save_plan(plan: Dict[str, Any], plan_path: Union[str, Path]) -> str:
    """Atomically write a remake plan JSON file in UTF-8."""
    out_path = Path(plan_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".plan_", suffix=".json", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(plan, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_name, str(out_path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return str(out_path)


def _resolve_plan_and_path(
    plan_or_path: Union[Dict[str, Any], str, Path],
) -> Tuple[Dict[str, Any], Optional[Path]]:
    if isinstance(plan_or_path, (str, Path)):
        p = Path(plan_or_path)
        return load_plan(p), p
    if isinstance(plan_or_path, dict):
        return copy.deepcopy(plan_or_path), None
    raise TypeError(f"Expected plan dict or path, got {type(plan_or_path).__name__}")


def _get_plan_fps(plan: Dict[str, Any], default: float = 30.0) -> float:
    fps = plan.get("fps")
    if fps is not None:
        try:
            val = float(fps)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    return float(default)


def _get_shot_id(shot: Dict[str, Any], index: int) -> str:
    raw = shot.get("shot_id")
    if raw is None:
        raw = shot.get("id")
    if raw is None:
        return f"shot_{index + 1:03d}"
    return str(raw)


def _get_shot_timing(shot: Dict[str, Any], fps: float = 30.0) -> Tuple[float, float, float]:
    """Return (start_s, end_s, duration_s) for a shot, supporting seconds or frame fields."""
    start_s = shot.get("start_s")
    end_s = shot.get("end_s")
    if start_s is None and shot.get("start") is not None:
        start_s = float(shot["start"]) / fps
    if end_s is None and shot.get("end") is not None:
        end_s = float(shot["end"]) / fps

    start_val = float(start_s) if start_s is not None else 0.0
    if end_s is not None:
        end_val = float(end_s)
    elif shot.get("duration_s") is not None:
        end_val = start_val + float(shot["duration_s"])
    else:
        end_val = start_val + 1.0

    dur_val = max(0.0, end_val - start_val)
    return start_val, end_val, dur_val


def _get_shot_selected_asset(shot: Dict[str, Any]) -> Optional[str]:
    val = shot.get("selected_asset")
    if not val:
        val = shot.get("material")
    return str(val) if val else None


def _get_shot_asset_time_s(shot: Dict[str, Any]) -> Optional[float]:
    for key in ("asset_time_s", "material_in", "in_sec"):
        if shot.get(key) is not None:
            try:
                return float(shot[key])
            except (TypeError, ValueError):
                pass
    return None


def _get_shot_match_score(shot: Dict[str, Any]) -> Optional[float]:
    if shot.get("match_score") is not None:
        try:
            return float(shot["match_score"])
        except (TypeError, ValueError):
            return None
    sel = shot.get("selection")
    if isinstance(sel, dict) and sel.get("score") is not None:
        try:
            return float(sel["score"])
        except (TypeError, ValueError):
            return None
    return None


def _get_shot_alternatives(shot: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = shot.get("alternatives")
    if raw is None:
        raw = shot.get("candidates")
    if not isinstance(raw, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            normalized.append({"asset": item, "score": None, "time_s": None})
        elif isinstance(item, dict):
            asset = item.get("asset") or item.get("selected_asset") or item.get("path") or item.get("file")
            if not asset:
                continue
            score = item.get("score", item.get("match_score"))
            try:
                score_val = float(score) if score is not None else None
            except (TypeError, ValueError):
                score_val = None
            time_raw = item.get("time_s", item.get("asset_time_s", item.get("in_sec", item.get("in"))))
            try:
                time_val = float(time_raw) if time_raw is not None else None
            except (TypeError, ValueError):
                time_val = None
            entry = dict(item)
            entry["asset"] = str(asset)
            entry["score"] = score_val
            entry["time_s"] = time_val
            normalized.append(entry)
    return normalized


def _classify_status(shot: Dict[str, Any], selected_asset: Optional[str], match_score: Optional[float]) -> Tuple[str, str]:
    """Return (status_label, status_key) for badge styling and filtering."""
    explicit_status = str(shot.get("status", "")).strip().lower()
    if explicit_status == "swapped" or shot.get("swapped") is True:
        return "SWAPPED", "swapped"
    if not selected_asset:
        return "MISSING", "missing"
    if match_score is None:
        return "UNSCORED", "review"
    norm = match_score / 100.0 if match_score > 1.0 else match_score
    if norm >= 0.75:
        return "GOOD", "good"
    if norm >= 0.45:
        return "REVIEW", "review"
    return "LOW", "low"


def _format_score(score: Optional[float]) -> str:
    if score is None:
        return "N/A"
    if score > 1.0:
        return f"{score:.1f}"
    return f"{score:.2f}"


def _safe_filename_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(token)).strip("_.")
    return cleaned or "shot"


# ---------------------------------------------------------------------------
# Image / Video Keyframe Extraction & Encoding
# ---------------------------------------------------------------------------


def _resize_cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize BGR image to exact (width, height) using aspect-preserving center crop."""
    if frame is None or frame.size == 0:
        return _make_placeholder_frame(width, height, "Empty Frame")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    src_h, src_w = frame.shape[:2]
    if src_h == height and src_w == width:
        return frame.copy()

    scale = max(width / float(src_w), height / float(src_h))
    new_w = max(width, int(round(src_w * scale)))
    new_h = max(height, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    y0 = max(0, (new_h - height) // 2)
    x0 = max(0, (new_w - width) // 2)
    return resized[y0 : y0 + height, x0 : x0 + width].copy()


def _make_placeholder_frame(width: int, height: int, label: str = "Unavailable") -> np.ndarray:
    """Create a dark studio placeholder thumbnail with centered text."""
    canvas = np.full((height, width, 3), (32, 34, 40), dtype=np.uint8)
    cv2.rectangle(canvas, (2, 2), (width - 3, height - 3), (62, 68, 80), 1)
    cv2.line(canvas, (10, 10), (width - 11, height - 11), (45, 49, 58), 1)
    cv2.line(canvas, (width - 11, 10), (10, height - 11), (45, 49, 58), 1)

    text = str(label)[:36]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.6, width / 560.0))
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    tx = max(6, (width - tw) // 2)
    ty = max(th + 6, (height + th) // 2)
    cv2.putText(canvas, text, (tx, ty), font, scale, (165, 175, 190), thickness, cv2.LINE_AA)
    return canvas


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def extract_keyframe(
    media_path: Optional[Union[str, Path]],
    time_s: Optional[float] = None,
    width: int = 320,
    height: int = 180,
    placeholder_label: str = "Unavailable",
) -> np.ndarray:
    """Extract a representative BGR keyframe from a video or image file.

    Args:
        media_path: Path to a video or image file.
        time_s: Target timestamp in seconds for videos. If None, uses the video midpoint.
        width: Output thumbnail width.
        height: Output thumbnail height.
        placeholder_label: Label shown on fallback placeholder if media is missing/unreadable.

    Returns:
        A BGR numpy ndarray of shape (height, width, 3).
    """
    if not media_path:
        return _make_placeholder_frame(width, height, placeholder_label)

    p = Path(media_path)
    if not p.is_file():
        return _make_placeholder_frame(width, height, f"Missing: {p.name}")

    if _is_image_file(p):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            return _make_placeholder_frame(width, height, f"Unreadable: {p.name}")
        return _resize_cover(img, width, height)

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return _make_placeholder_frame(width, height, f"Unreadable: {p.name}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or np.isnan(fps):
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if frame_count > 0:
            if time_s is None:
                target_idx = frame_count // 2
            else:
                target_idx = max(0, min(frame_count - 1, int(round(max(0.0, float(time_s)) * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        elif time_s is not None and float(time_s) > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(time_s) * 1000.0)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return _make_placeholder_frame(width, height, f"Decode Err: {p.name}")
        return _resize_cover(frame, width, height)
    finally:
        cap.release()


def encode_frame_base64(
    frame: np.ndarray,
    fmt: str = "jpeg",
    quality: int = 85,
) -> Tuple[str, str]:
    """Encode a BGR frame to base64 PNG or JPEG. Returns (mime_type, base64_string)."""
    fmt_lower = fmt.lower().strip(".")
    if fmt_lower in ("jpg", "jpeg"):
        ext = ".jpg"
        mime = "image/jpeg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), max(10, min(100, int(quality)))]
    elif fmt_lower == "png":
        ext = ".png"
        mime = "image/png"
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 6]
    else:
        raise ValueError(f"Unsupported thumbnail image format: {fmt!r} (expected 'jpeg' or 'png')")

    ok, buf = cv2.imencode(ext, frame, params)
    if not ok:
        raise RuntimeError(f"Failed to encode frame as {fmt_lower}")
    return mime, base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_shot_frames(
    plan: Dict[str, Any],
    shot: Dict[str, Any],
    idx: int,
    remake_video: Optional[Union[str, Path]] = None,
    thumb_width: int = 320,
    thumb_height: int = 180,
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """Extract (ref_frame, remake_frame, ref_source_desc, remake_source_desc) for a shot."""
    fps = _get_plan_fps(plan)
    start_s, end_s, dur_s = _get_shot_timing(shot, fps=fps)
    mid_s = start_s + dur_s * 0.5

    ref_media = shot.get("ref_media") or plan.get("ref_media") or plan.get("reference_video")
    ref_time_s = shot.get("ref_time_s")
    if ref_time_s is None:
        ref_time_s = mid_s
    else:
        ref_time_s = float(ref_time_s)
    ref_frame = extract_keyframe(
        ref_media,
        time_s=ref_time_s,
        width=thumb_width,
        height=thumb_height,
        placeholder_label="No Reference",
    )
    ref_desc = f"{Path(ref_media).name} @ {ref_time_s:.2f}s" if ref_media else "No reference media"

    # Remake frame priority: rendered_segment_path -> remake_video -> selected_asset -> placeholder
    rendered_seg = shot.get("rendered_segment_path")
    plan_remake = remake_video or plan.get("remake_video")
    selected_asset = _get_shot_selected_asset(shot)
    asset_time = _get_shot_asset_time_s(shot)

    if rendered_seg and Path(rendered_seg).is_file():
        remake_frame = extract_keyframe(
            rendered_seg,
            time_s=None,
            width=thumb_width,
            height=thumb_height,
            placeholder_label="Segment Err",
        )
        remake_desc = f"segment: {Path(rendered_seg).name}"
    elif plan_remake and Path(plan_remake).is_file():
        remake_frame = extract_keyframe(
            plan_remake,
            time_s=mid_s,
            width=thumb_width,
            height=thumb_height,
            placeholder_label="Remake Err",
        )
        remake_desc = f"{Path(plan_remake).name} @ {mid_s:.2f}s"
    elif selected_asset:
        sample_t = (asset_time + dur_s * 0.5) if asset_time is not None else None
        remake_frame = extract_keyframe(
            selected_asset,
            time_s=sample_t,
            width=thumb_width,
            height=thumb_height,
            placeholder_label="Asset Missing",
        )
        t_label = f" @ {asset_time:.2f}s" if asset_time is not None else ""
        remake_desc = f"{Path(selected_asset).name}{t_label}"
    else:
        remake_frame = _make_placeholder_frame(thumb_width, thumb_height, "No Asset Selected")
        remake_desc = "Unassigned"

    return ref_frame, remake_frame, ref_desc, remake_desc


# ---------------------------------------------------------------------------
# HTML Visual Side-by-Side Review Report
# ---------------------------------------------------------------------------


def _build_swap_cli_command(
    plan_cli_ref: str,
    shot_id: str,
    candidate_asset: str,
    asset_time_s: Optional[float] = None,
) -> str:
    parts = [
        "python",
        "scripts/visual_review.py",
        "swap",
        shlex.quote(plan_cli_ref),
        "--shot-id",
        shlex.quote(str(shot_id)),
        "--asset",
        shlex.quote(str(candidate_asset)),
    ]
    if asset_time_s is not None:
        parts.extend(["--asset-time", f"{asset_time_s:.3f}"])
    return " ".join(parts)


def generate_html_review_report(
    plan_or_path: Union[Dict[str, Any], str, Path],
    output_html_path: Union[str, Path],
    remake_video: Optional[Union[str, Path]] = None,
    thumb_width: int = 320,
    thumb_height: int = 180,
    image_format: str = "jpeg",
    plan_path_for_cli: Optional[Union[str, Path]] = None,
    title: str = "revideo Visual Side-by-Side Review",
) -> str:
    """Generate a self-contained HTML Reference vs. Remake review report.

    All thumbnails are embedded as base64 data URIs with zero external CDN dependencies.
    Each shot displays Reference vs. Remake frames, timing, duration, match score, status
    badge, and Top-N alternative candidates with one-click copyable swap CLI commands.
    """
    plan, source_path = _resolve_plan_and_path(plan_or_path)
    shots = plan.get("shots", [])
    fps = _get_plan_fps(plan)

    cli_plan_ref = str(plan_path_for_cli or source_path or "plan.json")
    alt_w = max(120, thumb_width // 2)
    alt_h = max(68, thumb_height // 2)

    total_duration = 0.0
    scored_values: List[float] = []
    status_counts = {"good": 0, "review": 0, "low": 0, "swapped": 0, "missing": 0}
    promoted_count = 0
    degraded_count = 0
    cards_html: List[str] = []

    # Map plan-level degraded_shots & contract_warnings by stringified shot_id
    plan_degraded_by_id: Dict[str, Dict[str, Any]] = {}
    for item in plan.get("degraded_shots") or []:
        if isinstance(item, dict) and item.get("shot_id") is not None:
            plan_degraded_by_id[str(item["shot_id"])] = item
    plan_warnings_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for item in plan.get("contract_warnings") or []:
        if isinstance(item, dict) and item.get("shot_id") is not None:
            plan_warnings_by_id.setdefault(str(item["shot_id"]), []).append(item)

    for idx, shot in enumerate(shots):
        shot_id = _get_shot_id(shot, idx)
        start_s, end_s, dur_s = _get_shot_timing(shot, fps=fps)
        total_duration += dur_s

        selected_asset = _get_shot_selected_asset(shot)
        match_score = _get_shot_match_score(shot)
        if match_score is not None:
            scored_values.append(match_score)

        status_label, status_key = _classify_status(shot, selected_asset, match_score)
        status_counts[status_key] = status_counts.get(status_key, 0) + 1

        # Detect Policy 2A (promoted_from_image) & Policy 4B (degraded / contract_warnings)
        sourcing_info = shot.get("sourcing") if isinstance(shot.get("sourcing"), dict) else {}
        image_motion = shot.get("image_motion") if isinstance(shot.get("image_motion"), dict) else {}
        is_promoted = bool(
            shot.get("promoted_from_image") is True
            or sourcing_info.get("promoted_from_image") is True
            or bool(image_motion)
        )
        if is_promoted:
            promoted_count += 1
        motion_preset = str(
            image_motion.get("motion_preset") or sourcing_info.get("motion_preset") or ""
        ).strip()
        promoted_label = (
            f"PROMOTED FROM IMAGE ({motion_preset})" if motion_preset else "PROMOTED FROM IMAGE"
        )
        promoted_badge = (
            f'<span class="meta-pill promoted-pill" data-badge="promoted_from_image">'
            f'{html.escape(promoted_label, quote=True)}</span>'
            if is_promoted
            else ""
        )

        shot_warnings: List[Dict[str, Any]] = list(plan_warnings_by_id.get(shot_id, []))
        if isinstance(shot.get("contract_warning"), dict) and not shot_warnings:
            shot_warnings.append(shot["contract_warning"])
        degraded_meta = plan_degraded_by_id.get(shot_id)
        is_degraded = bool(shot.get("degraded") is True or degraded_meta is not None or shot_warnings)
        if is_degraded:
            degraded_count += 1
        degraded_badge = (
            '<span class="meta-pill degraded-pill" data-badge="degraded">DEGRADED / CONTRACT WARNING</span>'
            if is_degraded
            else ""
        )

        warning_box_html = ""
        if is_degraded:
            warn_items: List[str] = []
            entries = shot_warnings if shot_warnings else ([degraded_meta] if degraded_meta else [])
            for w in entries:
                if not isinstance(w, dict):
                    continue
                reason_txt = str(w.get("reason") or w.get("message") or "Contract threshold not met")
                missing_list = w.get("missing_requirements") or []
                missing_txt = (
                    f" &bull; Missing: {html.escape(', '.join(str(m) for m in missing_list), quote=True)}"
                    if missing_list
                    else ""
                )
                warn_items.append(
                    f"<li><strong>Contract Warning:</strong> {html.escape(reason_txt, quote=True)}{missing_txt}</li>"
                )
            if not warn_items:
                warn_items.append("<li><strong>Contract Warning:</strong> Shot assembled in degraded mode.</li>")
            warning_box_html = f"""
            <div class="warning-box" role="alert">
              <ul>{''.join(warn_items)}</ul>
            </div>
            """

        ref_frame, remake_frame, ref_desc, remake_desc = _extract_shot_frames(
            plan,
            shot,
            idx,
            remake_video=remake_video,
            thumb_width=thumb_width,
            thumb_height=thumb_height,
        )
        ref_mime, ref_b64 = encode_frame_base64(ref_frame, fmt=image_format)
        rem_mime, rem_b64 = encode_frame_base64(remake_frame, fmt=image_format)

        alternatives = _get_shot_alternatives(shot)
        alt_items_html: List[str] = []
        for rank, alt in enumerate(alternatives, 1):
            alt_asset = alt["asset"]
            alt_score = alt.get("score")
            alt_time = alt.get("time_s")
            alt_frame = extract_keyframe(
                alt_asset,
                time_s=alt_time,
                width=alt_w,
                height=alt_h,
                placeholder_label="Alt Missing",
            )
            alt_mime, alt_b64 = encode_frame_base64(alt_frame, fmt=image_format)
            swap_cmd = _build_swap_cli_command(cli_plan_ref, shot_id, alt_asset, alt_time)
            alt_name = Path(alt_asset).name
            alt_items_html.append(
                f"""
                <div class="alt-card">
                  <img class="alt-thumb" src="data:{alt_mime};base64,{alt_b64}" alt="Alternative #{rank}" />
                  <div class="alt-meta">
                    <div class="alt-head">
                      <span class="alt-rank">#{rank}</span>
                      <span class="alt-name" title="{html.escape(alt_asset)}">{html.escape(alt_name)}</span>
                      <span class="alt-score">score: {html.escape(_format_score(alt_score))}</span>
                    </div>
                    <div class="cmd-row">
                      <code class="swap-cmd">{html.escape(swap_cmd)}</code>
                      <button type="button" class="copy-btn" data-cmd="{html.escape(swap_cmd, quote=True)}" onclick="copySwapCmd(this)">Copy Swap</button>
                    </div>
                  </div>
                </div>
                """
            )

        alts_section = ""
        if alt_items_html:
            alts_section = f"""
            <div class="alts-section">
              <div class="alts-title">Top-{len(alt_items_html)} Alternative Candidates</div>
              <div class="alts-grid">
                {''.join(alt_items_html)}
              </div>
            </div>
            """

        swap_history = shot.get("swap_history") or []
        history_badge = (
            f'<span class="meta-pill swapped-pill">Swapped ({len(swap_history)}x)</span>'
            if swap_history
            else ""
        )

        selected_display = selected_asset or "Unassigned"
        card = f"""
        <article class="shot-card{' shot-card-degraded' if is_degraded else ''}" data-status="{html.escape(status_key, quote=True)}" data-shot-id="{html.escape(shot_id, quote=True)}" data-promoted="{str(is_promoted).lower()}" data-degraded="{str(is_degraded).lower()}">
          <header class="shot-header">
            <div class="shot-title-group">
              <span class="shot-id">Shot {html.escape(shot_id, quote=True)}</span>
              <span class="meta-pill">{start_s:.2f}s &ndash; {end_s:.2f}s ({dur_s:.2f}s)</span>
              <span class="meta-pill score-pill">Match: {html.escape(_format_score(match_score), quote=True)}</span>
              {promoted_badge}
              {degraded_badge}
              {history_badge}
            </div>
            <span class="status-badge status-{html.escape(status_key, quote=True)}">{html.escape(status_label, quote=True)}</span>
          </header>

          {warning_box_html}

          <div class="compare-grid">
            <figure class="frame-box">
              <div class="frame-label">REFERENCE</div>
              <img class="frame-img" src="data:{ref_mime};base64,{ref_b64}" alt="Reference frame for {html.escape(shot_id)}" />
              <figcaption class="frame-caption" title="{html.escape(ref_desc)}">{html.escape(ref_desc)}</figcaption>
            </figure>
            <figure class="frame-box">
              <div class="frame-label remake-label">REMAKE</div>
              <img class="frame-img" src="data:{rem_mime};base64,{rem_b64}" alt="Remake frame for {html.escape(shot_id)}" />
              <figcaption class="frame-caption" title="{html.escape(selected_display)}">{html.escape(remake_desc)}</figcaption>
            </figure>
          </div>

          <div class="asset-path">
            <strong>Selected Asset:</strong> <code>{html.escape(selected_display)}</code>
          </div>

          {alts_section}
        </article>
        """
        cards_html.append(card)

    avg_score_str = _format_score(sum(scored_values) / len(scored_values)) if scored_values else "N/A"
    generated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    top_warning_banner = ""
    if degraded_count > 0 or promoted_count > 0:
        banner_parts: List[str] = []
        if degraded_count > 0:
            banner_parts.append(
                f"<strong>{degraded_count} degraded shot(s)</strong> assembled with contract warnings (human review &amp; explicit approval required before render)"
            )
        if promoted_count > 0:
            banner_parts.append(
                f"<strong>{promoted_count} shot(s) promoted from still image</strong> with Ken Burns motion"
            )
        top_warning_banner = f'<div class="warning-banner" role="alert">{" &bull; ".join(banner_parts)}</div>'

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0f1217;
      --surface: #171c24;
      --surface-alt: #1e2530;
      --border: #2b3444;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --good: #3fb950;
      --review: #d29922;
      --low: #f85149;
      --swapped: #a371f7;
      --missing: #6e7681;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.45;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    .page-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
      margin-bottom: 20px;
    }}
    .page-header h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
    .subtitle {{ color: var(--muted); font-size: 13px; }}
    .stats-bar {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .stat-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
    }}
    .stat-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    .stat-value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }}
    .filter-btn {{
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 12px;
      cursor: pointer;
    }}
    .filter-btn.active {{
      background: var(--accent);
      color: #0b1016;
      border-color: var(--accent);
      font-weight: 600;
    }}
    .shots-list {{ display: flex; flex-direction: column; gap: 18px; }}
    .shot-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }}
    .shot-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }}
    .shot-title-group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .shot-id {{ font-size: 16px; font-weight: 700; color: var(--accent); }}
    .meta-pill {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 12px;
      color: #c9d1d9;
    }}
    .swapped-pill {{ border-color: rgba(163, 113, 247, 0.45); color: #d2a8ff; }}
    .promoted-pill {{
      background: rgba(56, 139, 253, 0.18);
      border-color: rgba(88, 166, 255, 0.55);
      color: #79c0ff;
      font-weight: 600;
    }}
    .degraded-pill {{
      background: rgba(248, 81, 73, 0.18);
      border-color: rgba(248, 81, 73, 0.55);
      color: #ff7b72;
      font-weight: 700;
    }}
    .shot-card-degraded {{
      border-color: rgba(248, 81, 73, 0.55);
    }}
    .warning-banner {{
      background: rgba(210, 153, 34, 0.14);
      border: 1px solid rgba(210, 153, 34, 0.55);
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 18px;
      color: #f2cc60;
      font-size: 13px;
    }}
    .warning-banner strong {{ color: #ffd33d; }}
    .warning-box {{
      background: rgba(248, 81, 73, 0.12);
      border: 1px solid rgba(248, 81, 73, 0.45);
      border-radius: 6px;
      padding: 8px 12px;
      margin-bottom: 12px;
      font-size: 12px;
      color: #ffa198;
    }}
    .warning-box ul {{ margin: 0; padding-left: 18px; }}
    .status-badge {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      padding: 4px 10px;
      border-radius: 999px;
      text-transform: uppercase;
    }}
    .status-good {{ background: rgba(63, 185, 80, 0.18); color: var(--good); border: 1px solid rgba(63, 185, 80, 0.4); }}
    .status-review {{ background: rgba(210, 153, 34, 0.18); color: var(--review); border: 1px solid rgba(210, 153, 34, 0.4); }}
    .status-low {{ background: rgba(248, 81, 73, 0.18); color: var(--low); border: 1px solid rgba(248, 81, 73, 0.4); }}
    .status-swapped {{ background: rgba(163, 113, 247, 0.18); color: var(--swapped); border: 1px solid rgba(163, 113, 247, 0.4); }}
    .status-missing {{ background: rgba(110, 118, 129, 0.22); color: #b1bac4; border: 1px solid rgba(110, 118, 129, 0.45); }}
    .compare-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    @media (max-width: 720px) {{
      .compare-grid {{ grid-template-columns: 1fr; }}
    }}
    .frame-box {{
      margin: 0;
      background: #0b0e13;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      position: relative;
    }}
    .frame-label {{
      position: absolute;
      top: 8px;
      left: 8px;
      background: rgba(15, 18, 23, 0.82);
      color: #e6edf3;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      padding: 2px 7px;
      border-radius: 4px;
      border: 1px solid rgba(255, 255, 255, 0.14);
    }}
    .remake-label {{ color: #79c0ff; }}
    .frame-img {{
      display: block;
      width: 100%;
      aspect-ratio: {thumb_width} / {thumb_height};
      object-fit: cover;
      background: #14181f;
    }}
    .frame-caption {{
      padding: 7px 10px;
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      border-top: 1px solid var(--border);
    }}
    .asset-path {{
      margin-top: 10px;
      padding: 8px 10px;
      background: #12161d;
      border-radius: 6px;
      font-size: 12px;
      color: #c9d1d9;
      word-break: break-all;
    }}
    .alts-section {{
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }}
    .alts-title {{
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .alts-grid {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .alt-card {{
      display: flex;
      align-items: center;
      gap: 12px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px;
    }}
    .alt-thumb {{
      width: 128px;
      height: 72px;
      object-fit: cover;
      border-radius: 4px;
      flex-shrink: 0;
      background: #0d1117;
    }}
    .alt-meta {{ flex: 1; min-width: 0; }}
    .alt-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
      font-size: 13px;
    }}
    .alt-rank {{ font-weight: 700; color: var(--accent); }}
    .alt-name {{ font-weight: 600; color: var(--text); overflow: hidden; text-overflow: ellipsis; }}
    .alt-score {{
      font-size: 11px;
      background: rgba(88, 166, 255, 0.14);
      color: #79c0ff;
      padding: 2px 6px;
      border-radius: 4px;
    }}
    .cmd-row {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .swap-cmd {{
      flex: 1;
      min-width: 0;
      display: block;
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 5px 8px;
      font-size: 11px;
      color: #a5d6ff;
      overflow-x: auto;
      white-space: nowrap;
    }}
    .copy-btn {{
      flex-shrink: 0;
      background: #238636;
      color: #fff;
      border: none;
      border-radius: 4px;
      padding: 6px 10px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }}
    .copy-btn:hover {{ background: #2ea043; }}
    .copy-btn.copied {{ background: #1f6feb; }}
  </style>
</head>
<body>
  <div class="container">
    <header class="page-header">
      <div>
        <h1>{html.escape(title)}</h1>
        <div class="subtitle">Side-by-Side Reference vs. Remake Inspection &bull; Generated {html.escape(generated_at)}</div>
      </div>
      <div class="subtitle">Plan: <code>{html.escape(cli_plan_ref)}</code></div>
    </header>

    <section class="stats-bar" aria-label="Summary statistics">
      <div class="stat-card">
        <div class="stat-label">Total Shots</div>
        <div class="stat-value">{len(shots)}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Total Duration</div>
        <div class="stat-value">{total_duration:.2f}s</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Avg Match Score</div>
        <div class="stat-value">{html.escape(avg_score_str)}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Good / Review / Low</div>
        <div class="stat-value">{status_counts['good']} / {status_counts['review']} / {status_counts['low']}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Swapped</div>
        <div class="stat-value">{status_counts['swapped']}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Degraded / Image-Promoted</div>
        <div class="stat-value">{degraded_count} / {promoted_count}</div>
      </div>
    </section>

    {top_warning_banner}

    <nav class="filter-bar" aria-label="Filter shots by status">
      <button type="button" class="filter-btn active" onclick="filterShots('all', this)">All ({len(shots)})</button>
      <button type="button" class="filter-btn" onclick="filterShots('good', this)">Good ({status_counts['good']})</button>
      <button type="button" class="filter-btn" onclick="filterShots('review', this)">Review ({status_counts['review']})</button>
      <button type="button" class="filter-btn" onclick="filterShots('low', this)">Low ({status_counts['low']})</button>
      <button type="button" class="filter-btn" onclick="filterShots('swapped', this)">Swapped ({status_counts['swapped']})</button>
      <button type="button" class="filter-btn" onclick="filterShots('missing', this)">Missing ({status_counts['missing']})</button>
    </nav>

    <main class="shots-list">
      {''.join(cards_html) if cards_html else '<div class="shot-card">No shots found in plan.</div>'}
    </main>
  </div>

  <script>
    function filterShots(status, btn) {{
      document.querySelectorAll('.filter-btn').forEach(function(b) {{ b.classList.remove('active'); }});
      if (btn) btn.classList.add('active');
      document.querySelectorAll('.shot-card').forEach(function(card) {{
        var s = card.getAttribute('data-status');
        card.style.display = (status === 'all' || s === status) ? '' : 'none';
      }});
    }}

    function copySwapCmd(btn) {{
      var cmd = btn.getAttribute('data-cmd') || '';
      function markCopied() {{
        var prev = btn.textContent;
        btn.textContent = 'Copied!';
        btn.classList.add('copied');
        setTimeout(function() {{
          btn.textContent = prev;
          btn.classList.remove('copied');
        }}, 1500);
      }}
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(cmd).then(markCopied).catch(function() {{
          fallbackCopy(cmd, markCopied);
        }});
      }} else {{
        fallbackCopy(cmd, markCopied);
      }}
    }}

    function fallbackCopy(text, onDone) {{
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {{ document.execCommand('copy'); }} catch (e) {{}}
      document.body.removeChild(ta);
      onDone();
    }}
  </script>
</body>
</html>
"""
    out_p = Path(output_html_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html_doc, encoding="utf-8")
    return str(out_p)


# ---------------------------------------------------------------------------
# Composite PNG Contact Sheet Generator (Pure OpenCV + NumPy)
# ---------------------------------------------------------------------------


_STATUS_BGR_COLORS = {
    "good": (80, 185, 63),
    "review": (34, 153, 210),
    "low": (73, 81, 248),
    "swapped": (247, 113, 163),
    "missing": (129, 118, 110),
}


def generate_contact_sheet(
    plan_or_path: Union[Dict[str, Any], str, Path],
    output_png_path: Union[str, Path],
    remake_video: Optional[Union[str, Path]] = None,
    thumb_width: int = 320,
    thumb_height: int = 180,
    title: str = "revideo Reference vs. Remake Contact Sheet",
) -> str:
    """Generate a composite PNG contact sheet stacking Reference vs. Remake rows."""
    plan, _ = _resolve_plan_and_path(plan_or_path)
    shots = plan.get("shots", [])
    fps = _get_plan_fps(plan)

    pad = 16
    gap = 14
    label_col_w = 220
    header_h = 68
    col_header_h = 30
    row_h = thumb_height + 24

    canvas_w = pad * 2 + label_col_w + gap + thumb_width + gap + thumb_width
    num_rows = max(1, len(shots))
    canvas_h = header_h + col_header_h + pad + num_rows * (row_h + gap) + pad

    canvas = np.full((canvas_h, canvas_w, 3), (23, 18, 15), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Header bar
    cv2.rectangle(canvas, (0, 0), (canvas_w, header_h), (36, 28, 23), -1)
    cv2.line(canvas, (0, header_h - 1), (canvas_w, header_h - 1), (68, 52, 43), 1)
    cv2.putText(canvas, title[:70], (pad, 30), font, 0.72, (235, 240, 245), 2, cv2.LINE_AA)

    scores = [_get_shot_match_score(s) for s in shots]
    valid_scores = [sc for sc in scores if sc is not None]
    avg_str = _format_score(sum(valid_scores) / len(valid_scores)) if valid_scores else "N/A"
    subtitle = f"Shots: {len(shots)}  |  Avg Match Score: {avg_str}"
    cv2.putText(canvas, subtitle, (pad, 54), font, 0.48, (158, 148, 139), 1, cv2.LINE_AA)

    # Column headers
    ref_x = pad + label_col_w + gap
    rem_x = ref_x + thumb_width + gap
    col_y = header_h + 21
    cv2.putText(canvas, "SHOT INFO", (pad + 8, col_y), font, 0.48, (160, 170, 185), 1, cv2.LINE_AA)
    cv2.putText(canvas, "REFERENCE", (ref_x, col_y), font, 0.5, (230, 235, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "REMAKE", (rem_x, col_y), font, 0.5, (255, 192, 121), 1, cv2.LINE_AA)

    if not shots:
        cv2.putText(
            canvas,
            "No shots found in plan.",
            (pad + 12, header_h + col_header_h + 48),
            font,
            0.6,
            (180, 185, 195),
            1,
            cv2.LINE_AA,
        )
    else:
        for idx, shot in enumerate(shots):
            row_y = header_h + col_header_h + pad + idx * (row_h + gap)
            shot_id = _get_shot_id(shot, idx)
            start_s, end_s, dur_s = _get_shot_timing(shot, fps=fps)
            selected_asset = _get_shot_selected_asset(shot)
            match_score = _get_shot_match_score(shot)
            status_label, status_key = _classify_status(shot, selected_asset, match_score)
            status_bgr = _STATUS_BGR_COLORS.get(status_key, (140, 140, 140))

            # Row card background
            cv2.rectangle(
                canvas,
                (pad, row_y),
                (canvas_w - pad, row_y + row_h),
                (36, 28, 23),
                -1,
            )
            cv2.rectangle(
                canvas,
                (pad, row_y),
                (canvas_w - pad, row_y + row_h),
                (68, 52, 43),
                1,
            )
            # Left status accent stripe
            cv2.rectangle(canvas, (pad, row_y), (pad + 6, row_y + row_h), status_bgr, -1)

            # Metadata text column
            tx = pad + 16
            cv2.putText(canvas, f"Shot {shot_id}"[:22], (tx, row_y + 30), font, 0.58, (255, 166, 88), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"{start_s:.2f}s - {end_s:.2f}s ({dur_s:.2f}s)",
                (tx, row_y + 58),
                font,
                0.44,
                (210, 215, 222),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Score: {_format_score(match_score)}",
                (tx, row_y + 84),
                font,
                0.46,
                (210, 215, 222),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Status: {status_label}",
                (tx, row_y + 110),
                font,
                0.46,
                status_bgr,
                1,
                cv2.LINE_AA,
            )
            asset_label = Path(selected_asset).name if selected_asset else "Unassigned"
            cv2.putText(
                canvas,
                asset_label[:24],
                (tx, row_y + 140),
                font,
                0.40,
                (155, 165, 178),
                1,
                cv2.LINE_AA,
            )

            # Side-by-side thumbnails
            ref_frame, remake_frame, _, _ = _extract_shot_frames(
                plan,
                shot,
                idx,
                remake_video=remake_video,
                thumb_width=thumb_width,
                thumb_height=thumb_height,
            )
            thumb_y = row_y + 12
            canvas[thumb_y : thumb_y + thumb_height, ref_x : ref_x + thumb_width] = ref_frame
            canvas[thumb_y : thumb_y + thumb_height, rem_x : rem_x + thumb_width] = remake_frame
            cv2.rectangle(
                canvas,
                (ref_x, thumb_y),
                (ref_x + thumb_width - 1, thumb_y + thumb_height - 1),
                (76, 82, 94),
                1,
            )
            cv2.rectangle(
                canvas,
                (rem_x, thumb_y),
                (rem_x + thumb_width - 1, thumb_y + thumb_height - 1),
                (76, 82, 94),
                1,
            )

    out_p = Path(output_png_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_p), canvas)
    if not ok:
        raise RuntimeError(f"Failed to write contact sheet PNG to {out_p}")
    return str(out_p)


# ---------------------------------------------------------------------------
# Single-Shot Asset Swap & Partial Re-Render
# ---------------------------------------------------------------------------


def _find_shot_index(shots: Sequence[Dict[str, Any]], shot_id: Union[str, int]) -> int:
    target = str(shot_id)
    for idx, shot in enumerate(shots):
        if _get_shot_id(shot, idx) == target:
            return idx
    raise KeyError(f"Shot '{shot_id}' not found in plan (available: {[_get_shot_id(s, i) for i, s in enumerate(shots)]})")


def _has_audio_stream(media_path: Optional[Union[str, Path]]) -> bool:
    """Return True if `media_path` exists and contains at least one audio stream (via ffprobe)."""
    if not media_path:
        return False
    p = Path(media_path)
    if not p.is_file() or _is_image_file(p):
        return False
    try:
        from scripts.media_probe import has_audio_stream
    except ImportError:
        from media_probe import has_audio_stream
    return bool(has_audio_stream(p))


def _probe_media_duration(media_path: Union[str, Path], default: float = 1.0) -> float:
    """Return media duration in seconds using ffprobe, falling back to OpenCV frame count / fps."""
    p = Path(media_path)
    if p.is_file():
        try:
            from scripts.media_probe import probe_duration
        except ImportError:
            from media_probe import probe_duration
        val = probe_duration(p)
        if val is not None:
            return val

    cap = cv2.VideoCapture(str(p))
    if cap.isOpened():
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if fps > 0 and np.isfinite(fps) and frames > 0:
                return frames / fps
        finally:
            cap.release()
    return float(default)


def _import_smart_schema_helpers():
    """Import fingerprint_render_plan and CURRENT_SCHEMA_VERSION from scripts.smart_schema."""
    try:
        from scripts.smart_schema import CURRENT_SCHEMA_VERSION, fingerprint_render_plan
        return fingerprint_render_plan, CURRENT_SCHEMA_VERSION
    except ImportError:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.smart_schema import CURRENT_SCHEMA_VERSION, fingerprint_render_plan
        return fingerprint_render_plan, CURRENT_SCHEMA_VERSION


def _import_remake_validate_timeline():
    """Import validate_timeline from scripts.remake."""
    try:
        from scripts.remake import validate_timeline
        return validate_timeline
    except ImportError:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.remake import validate_timeline
        return validate_timeline


def swap_shot_asset(
    plan_path: Union[str, Path],
    shot_id: Union[str, int],
    new_asset_path: Union[str, Path],
    output_plan_path: Optional[Union[str, Path]] = None,
    asset_time_s: Optional[float] = None,
    match_score: Optional[float] = None,
    reason: Optional[str] = None,
    allow_missing: bool = False,
) -> Dict[str, Any]:
    """Update only the specified shot's asset in the plan JSON.

    Validates that `new_asset_path` exists on disk unless `allow_missing=True` (raising
    `ValueError` if empty/non-file or `FileNotFoundError` if missing). Records the previous
    asset in `shot["swap_history"]` and ensures the previous asset is preserved in
    `shot["alternatives"]` for easy rollback, without modifying any other shots in the plan.

    Safety gate & `remake.py` compatibility:
        When a plan contains `smart_workflow` metadata (or `contract_audit`), mutating a
        shot invalidates prior approval signatures and per-shot contract audits. To prevent
        stale approvals or `SMART_WORKFLOW_APPROVAL_STALE` / `CONTRACT_AUDIT_MISMATCH`
        inconsistencies when consumed by `scripts/remake.py:validate_timeline()`:
        - `plan["smart_workflow"]["status"]` is reset to `"proposed"` and
          `plan["smart_workflow"]["approval_sha256"]` is cleared to `None` (matching
          `scripts/smart_workflow.py` conventions).
        - Stale `plan["contract_audit"]` metadata is removed so it must be re-audited.
        - `shot["selection"]["confirmed"]` is set to `False` if a `selection` dict exists.

        Before passing a swapped smart-workflow plan to `scripts/remake.py`, the user must
        explicitly re-approve it either via `scripts/smart_workflow.py:approve(...)` (full
        index/decision/contract re-audit) or via `reapprove_swapped_plan(..., confirmed=True)`
        (with an explicit `override_reason` if the plan contains `contracts`).
    """
    if new_asset_path is None or not str(new_asset_path).strip():
        raise ValueError("new_asset_path must be a non-empty file path")
    new_asset_str = str(new_asset_path)
    asset_p = Path(new_asset_str)
    if not allow_missing:
        if not asset_p.exists():
            raise FileNotFoundError(f"Replacement asset file not found: {new_asset_str}")
        if not asset_p.is_file():
            raise ValueError(f"Replacement asset path is not a file: {new_asset_str}")

    plan = load_plan(plan_path)
    shots = plan.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("Plan contains no shots")

    idx = _find_shot_index(shots, shot_id)
    shot = shots[idx]

    prev_asset = _get_shot_selected_asset(shot)
    prev_score = _get_shot_match_score(shot)
    prev_time = _get_shot_asset_time_s(shot)

    # Check if new_asset matches an existing alternative to inherit its score/time_s if not specified
    existing_alts = _get_shot_alternatives(shot)
    matched_alt = None
    for alt in existing_alts:
        if alt["asset"] == new_asset_str:
            matched_alt = alt
            break

    # Record swap history
    history = shot.get("swap_history")
    if not isinstance(history, list):
        history = []
    history.append(
        {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "previous_asset": prev_asset,
            "previous_score": prev_score,
            "previous_time_s": prev_time,
            "new_asset": new_asset_str,
            "reason": reason or "manual_swap",
        }
    )
    shot["swap_history"] = history

    # Preserve previous asset in alternatives if not already listed
    if prev_asset and prev_asset != new_asset_str:
        raw_alts = shot.get("alternatives")
        if not isinstance(raw_alts, list):
            raw_alts = []
        already_present = any(
            (isinstance(a, str) and a == prev_asset)
            or (isinstance(a, dict) and (a.get("asset") or a.get("path") or a.get("file")) == prev_asset)
            for a in raw_alts
        )
        if not already_present:
            prev_entry: Dict[str, Any] = {"asset": prev_asset, "score": prev_score}
            if prev_time is not None:
                prev_entry["time_s"] = prev_time
            raw_alts.insert(0, prev_entry)
        shot["alternatives"] = raw_alts

    # Update only the targeted shot
    shot["selected_asset"] = new_asset_str
    if "material" in shot:
        shot["material"] = new_asset_str

    if asset_time_s is not None:
        shot["asset_time_s"] = float(asset_time_s)
        if "material_in" in shot or "material" in shot:
            shot["material_in"] = float(asset_time_s)
    elif matched_alt is not None and matched_alt.get("time_s") is not None:
        shot["asset_time_s"] = float(matched_alt["time_s"])
        if "material_in" in shot or "material" in shot:
            shot["material_in"] = float(matched_alt["time_s"])

    if match_score is not None:
        shot["match_score"] = float(match_score)
    elif matched_alt is not None and matched_alt.get("score") is not None:
        shot["match_score"] = float(matched_alt["score"])

    if isinstance(shot.get("selection"), dict):
        shot["selection"]["confirmed"] = False

    shot["status"] = "swapped"
    shot["swapped"] = True

    # Preserve smart_workflow / contract_audit safety gates: reset approval so stale
    # fingerprints or stale per-shot contract audits are never left on a mutated plan.
    sw = plan.get("smart_workflow")
    if isinstance(sw, dict):
        sw.setdefault("schema_version", 1)
        sw["status"] = "proposed"
        sw["approval_sha256"] = None

    if "contract_audit" in plan:
        plan.pop("contract_audit", None)

    dest_path = Path(output_plan_path) if output_plan_path is not None else Path(plan_path)
    save_plan(plan, dest_path)
    return plan


def reapprove_swapped_plan(
    plan_or_path: Union[Dict[str, Any], str, Path],
    output_plan_path: Optional[Union[str, Path]] = None,
    *,
    confirmed: bool = False,
    override_reason: Optional[str] = None,
    validate_with_remake: bool = True,
) -> Dict[str, Any]:
    """Re-approve a manually swapped plan after explicit user confirmation.

    Recomputes `smart_workflow.approval_sha256` using `scripts/smart_schema.py:fingerprint_render_plan`
    and sets `smart_workflow.status = "approved"` so `scripts/remake.py:validate_timeline()`
    can consume the updated plan.

    Safety invariants:
    - `confirmed=True` is mandatory; calling without explicit confirmation raises `ValueError`.
    - If the plan includes `"contracts"`, a non-empty `override_reason` is required to record
      an explicit `FORCED` `contract_audit` (or the caller should re-run
      `scripts/smart_workflow.py:approve()` with updated decisions, candidates, and index).
    - When `validate_with_remake=True` and the plan carries `remake.py` timeline fields
      (`frames`, `fps_str`), `scripts/remake.py:validate_timeline()` is run to verify the
      re-approved plan passes all render gates before saving.
    """
    if confirmed is not True:
        raise ValueError("Explicit user confirmation (confirmed=True) is required to re-approve a swapped plan")

    plan, source_path = _resolve_plan_and_path(plan_or_path)
    shots = plan.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("Plan contains no shots")

    for s in shots:
        if isinstance(s.get("selection"), dict):
            s["selection"]["confirmed"] = True

    if "contracts" in plan:
        if not plan.get("contracts"):
            raise ValueError("CONTRACTS_REQUIRED: Plan contains an empty contracts list")
        clean_reason = str(override_reason or "").strip()
        if not clean_reason:
            raise ValueError(
                "CONTRACT_OVERRIDE_REASON_REQUIRED: Swapped plan contains contracts; "
                "either re-approve via smart_workflow.approve() or supply a non-empty override_reason"
            )
        audit_shots: List[Dict[str, Any]] = []
        for idx, s in enumerate(shots):
            sid = s.get("id", _get_shot_id(s, idx))
            s_path = s.get("material") or s.get("selected_asset")
            if "material" not in s and s_path:
                s["material"] = s_path
            if s.get("material_in") is None:
                s["material_in"] = float(s.get("asset_time_s") or 0.0)
            audit_shots.append(
                {
                    "shot_id": sid,
                    "path": s_path,
                    "in_sec": float(s["material_in"]),
                    "status": "FORCED",
                    "semantic_status": "MANUAL_OVERRIDE",
                    "transition_status": "MANUAL_OVERRIDE",
                    "reason": clean_reason,
                }
            )
        plan["contract_audit"] = {
            "status": "FORCED",
            "shots": audit_shots,
        }

    fingerprint_render_plan, schema_version = _import_smart_schema_helpers()
    fp = fingerprint_render_plan(plan)

    sw = plan.get("smart_workflow")
    if not isinstance(sw, dict):
        sw = {}
    sw["schema_version"] = sw.get("schema_version", schema_version)
    sw["status"] = "approved"
    sw["approval_sha256"] = fp
    plan["smart_workflow"] = sw

    if validate_with_remake and "frames" in plan and "fps_str" in plan:
        validate_timeline = _import_remake_validate_timeline()
        validate_timeline(plan)

    dest = Path(output_plan_path) if output_plan_path is not None else source_path
    if dest is not None:
        save_plan(plan, dest)
    return plan


def _open_video_writer(output_path: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
    for fourcc_name in ("mp4v", "avc1", "MJPG"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (int(width), int(height)))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to open cv2.VideoWriter for {output_path} ({width}x{height} @ {fps}fps)")


def _render_segment_opencv(
    asset_path: Optional[str],
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    num_frames: int,
    asset_time_s: float = 0.0,
    preserve_audio: bool = True,
) -> None:
    tmp_path = output_path.with_name(f".tmp_{os.getpid()}_{output_path.name}")
    writer = _open_video_writer(tmp_path, width, height, fps)
    try:
        if not asset_path or not Path(asset_path).is_file():
            placeholder = _make_placeholder_frame(width, height, "Missing Asset")
            for _ in range(num_frames):
                writer.write(placeholder)
        elif _is_image_file(Path(asset_path)):
            img = cv2.imread(str(asset_path), cv2.IMREAD_COLOR)
            frame = _resize_cover(img, width, height) if img is not None else _make_placeholder_frame(width, height, "Image Err")
            for _ in range(num_frames):
                writer.write(frame)
        else:
            cap = cv2.VideoCapture(str(asset_path))
            if not cap.isOpened():
                placeholder = _make_placeholder_frame(width, height, "Decode Err")
                for _ in range(num_frames):
                    writer.write(placeholder)
            else:
                try:
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    if not src_fps or src_fps <= 0 or np.isnan(src_fps):
                        src_fps = fps
                    start_frame = max(0, int(round(max(0.0, asset_time_s) * src_fps)))
                    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if total_src > 0 and start_frame >= total_src:
                        start_frame = 0
                    if start_frame > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

                    written = 0
                    last_valid: Optional[np.ndarray] = None
                    while written < num_frames:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            # Loop from beginning of source video if shorter than target shot
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                fallback = last_valid if last_valid is not None else _make_placeholder_frame(width, height, "EOF")
                                writer.write(fallback)
                                written += 1
                                continue
                        resized = _resize_cover(frame, width, height)
                        last_valid = resized
                        writer.write(resized)
                        written += 1
                finally:
                    cap.release()
    finally:
        writer.release()

    # Remux trimmed/looped audio from the source clip when available; gracefully fall back
    # to the silent OpenCV video if no audio stream exists or ffmpeg is unavailable.
    if (
        preserve_audio
        and asset_path
        and Path(asset_path).is_file()
        and not _is_image_file(Path(asset_path))
        and shutil.which("ffmpeg") is not None
        and _has_audio_stream(asset_path)
    ):
        duration_s = num_frames / float(fps)
        muxed_path = output_path.with_name(f".mux_{os.getpid()}_{output_path.name}")
        try:
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(tmp_path),
                "-stream_loop", "-1",
                "-ss", f"{max(0.0, asset_time_s):.4f}",
                "-i", str(asset_path),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-af", f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,apad,atrim=0:{duration_s:.6f},asetpts=PTS-STARTPTS",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                "-t", f"{duration_s:.6f}",
                str(muxed_path),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0 and muxed_path.is_file():
                os.replace(str(muxed_path), str(output_path))
                if tmp_path.exists():
                    tmp_path.unlink()
                return
        except OSError:
            pass
        finally:
            if muxed_path.exists():
                muxed_path.unlink()

    os.replace(str(tmp_path), str(output_path))


def _probe_video_stream_duration(media_path: Union[str, Path], default: float = 0.0) -> float:
    """Return exact video stream duration in seconds (avoiding AAC priming padding in container duration)."""
    p = Path(media_path)
    if not p.is_file():
        return float(default)
    if shutil.which("ffprobe") is not None:
        try:
            res = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=duration",
                    "-of", "csv=p=0",
                    str(p),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if res.returncode == 0 and (res.stdout or "").strip():
                val = float(res.stdout.strip().splitlines()[0])
                if val > 0 and np.isfinite(val):
                    return val
        except (OSError, ValueError, IndexError):
            pass
    return _probe_media_duration(p, default=default)


def _render_segment_ffmpeg(
    asset_path: Optional[str],
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    num_frames: int,
    asset_time_s: float = 0.0,
    preserve_audio: bool = True,
) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg backend requested, but 'ffmpeg' was not found on PATH")

    tmp_path = output_path.with_name(f".tmp_{os.getpid()}_{output_path.name}")
    duration_s = num_frames / float(fps)
    fps_str = str(int(round(fps))) if abs(fps - round(fps)) < 1e-6 else f"{fps:.6f}".rstrip("0").rstrip(".")
    gop = max(1, int(num_frames))
    timescale = max(1000, int(round(float(fps) * 1000)))
    vf = (
        f"fps={fps_str},setpts=PTS-STARTPTS,"
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1"
    )
    v_enc = [
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.1",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-g", str(gop),
        "-keyint_min", str(gop),
        "-sc_threshold", "0",
        "-force_key_frames", "expr:eq(n,0)",
        "-fps_mode", "cfr",
        "-r", fps_str,
        "-video_track_timescale", str(timescale),
    ]

    try:
        if not asset_path or not Path(asset_path).is_file():
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"color=c=0x202228:s={width}x{height}:d={duration_s:.6f}:r={fps_str}",
                "-frames:v", str(num_frames),
                *v_enc, "-an",
                str(tmp_path),
            ]
        elif _is_image_file(Path(asset_path)):
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-loop", "1", "-framerate", fps_str, "-i", str(asset_path),
                "-frames:v", str(num_frames),
                "-vf", vf,
                *v_enc, "-an",
                str(tmp_path),
            ]
        else:
            has_audio = preserve_audio and _has_audio_stream(asset_path)
            if has_audio:
                cmd = [
                    "ffmpeg", "-v", "error", "-y",
                    "-stream_loop", "-1",
                    "-ss", f"{max(0.0, asset_time_s):.6f}",
                    "-i", str(asset_path),
                    "-map", "0:v:0",
                    "-map", "0:a:0",
                    "-frames:v", str(num_frames),
                    "-vf", vf,
                    "-af", (
                        f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                        f"aresample=async=1:first_pts=0,apad,atrim=0:{duration_s:.6f},asetpts=PTS-STARTPTS"
                    ),
                    *v_enc,
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                    "-t", f"{duration_s:.6f}",
                    str(tmp_path),
                ]
            else:
                cmd = [
                    "ffmpeg", "-v", "error", "-y",
                    "-stream_loop", "-1",
                    "-ss", f"{max(0.0, asset_time_s):.6f}",
                    "-i", str(asset_path),
                    "-frames:v", str(num_frames),
                    "-vf", vf,
                    *v_enc, "-an",
                    str(tmp_path),
                ]
        subprocess.run(cmd, check=True)
        os.replace(str(tmp_path), str(output_path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def render_single_shot_segment(
    shot: Dict[str, Any],
    output_segment_path: Union[str, Path],
    width: int = 640,
    height: int = 360,
    fps: float = 30.0,
    backend: str = "opencv",
    preserve_audio: bool = True,
) -> str:
    """Render a single shot segment (trim/loop/resize) to `output_segment_path`.

    Supports both video assets (trim from `asset_time_s`, looping if shorter than shot
    duration) and static image assets (held for the full shot duration). When
    `preserve_audio=True` (default), preserves/trims/loops the source clip's audio track
    when present (falling back gracefully to silent video if absent or ffmpeg is unavailable).
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid output dimensions: {width}x{height}")
    if fps <= 0:
        raise ValueError(f"Invalid fps: {fps}")

    _, _, dur_s = _get_shot_timing(shot, fps=fps)
    num_frames = max(1, int(round(dur_s * float(fps))))
    asset_path = _get_shot_selected_asset(shot)
    asset_time_s = _get_shot_asset_time_s(shot) or 0.0

    out_p = Path(output_segment_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    backend_norm = backend.lower().strip()
    if backend_norm == "opencv":
        _render_segment_opencv(
            asset_path,
            out_p,
            int(width),
            int(height),
            float(fps),
            num_frames,
            asset_time_s,
            preserve_audio=preserve_audio,
        )
    elif backend_norm == "ffmpeg":
        _render_segment_ffmpeg(
            asset_path,
            out_p,
            int(width),
            int(height),
            float(fps),
            num_frames,
            asset_time_s,
            preserve_audio=preserve_audio,
        )
    else:
        raise ValueError(f"Unsupported render backend: {backend!r} (expected 'opencv' or 'ffmpeg')")

    return str(out_p)


def _mux_external_audio(video_path: Path, audio_source_path: Path, output_path: Path) -> bool:
    """Mux an external audio source onto `video_path` (trimmed/padded to video duration)."""
    if shutil.which("ffmpeg") is None or not _has_audio_stream(audio_source_path):
        return False
    video_dur = _probe_media_duration(video_path, default=0.0)
    muxed_path = output_path.with_name(f".mux_{os.getpid()}_{output_path.name}")
    try:
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(video_path),
            "-i", str(audio_source_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
        ]
        if video_dur > 0:
            cmd.extend([
                "-af", f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,apad,atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS",
                "-t", f"{video_dur:.6f}",
            ])
        cmd.extend(["-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", str(muxed_path)])
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and muxed_path.is_file():
            os.replace(str(muxed_path), str(output_path))
            return True
    except OSError:
        pass
    finally:
        if muxed_path.exists():
            muxed_path.unlink()
    return False


def _mux_segment_audios_onto_video(
    video_path: Path,
    segment_paths: Sequence[Path],
    seg_has_audio: Sequence[bool],
    output_path: Path,
) -> bool:
    """Concatenate audio tracks from `segment_paths` in a single filtergraph pass and mux onto `video_path`.

    Uses each segment's exact video stream duration and trims the concatenated audio to the
    exact concatenated video duration so AAC priming drift never accumulates across segments.
    """
    if shutil.which("ffmpeg") is None or not any(seg_has_audio):
        return False

    total_video_dur = _probe_video_stream_duration(video_path, default=0.0)
    muxed_path = output_path.with_name(f".mux_{os.getpid()}_{output_path.name}")
    try:
        cmd: List[str] = ["ffmpeg", "-v", "error", "-y", "-i", str(video_path)]
        filter_parts: List[str] = []
        concat_labels: List[str] = []
        next_in_idx = 1

        for i, (seg, has_a) in enumerate(zip(segment_paths, seg_has_audio)):
            seg_dur = max(0.001, _probe_video_stream_duration(seg, default=1.0))
            if has_a:
                cmd.extend(["-i", str(seg)])
                filter_parts.append(
                    f"[{next_in_idx}:a:0]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                    f"aresample=async=1:first_pts=0,apad,atrim=0:{seg_dur:.6f},asetpts=PTS-STARTPTS[a{i}]"
                )
                next_in_idx += 1
            else:
                filter_parts.append(f"anullsrc=r=44100:cl=stereo:d={seg_dur:.6f}[a{i}]")
            concat_labels.append(f"[a{i}]")

        if total_video_dur > 0:
            filter_parts.append(
                f"{''.join(concat_labels)}concat=n={len(segment_paths)}:v=0:a=1,"
                f"apad,atrim=0:{total_video_dur:.6f},asetpts=PTS-STARTPTS[aout]"
            )
        else:
            filter_parts.append(f"{''.join(concat_labels)}concat=n={len(segment_paths)}:v=0:a=1[aout]")

        cmd.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        ])
        if total_video_dur > 0:
            cmd.extend(["-t", f"{total_video_dur:.6f}"])
        cmd.append(str(muxed_path))

        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and muxed_path.is_file():
            os.replace(str(muxed_path), str(output_path))
            return True
    except OSError:
        pass
    finally:
        if muxed_path.exists():
            muxed_path.unlink()
    return False


def verify_remux_invariants(
    video_path: Union[str, Path],
    expected_frames: Optional[int] = None,
    expected_fps: Optional[Union[float, str]] = None,
    max_av_drift_ms: float = 40.0,
) -> Dict[str, Any]:
    """Verify CFR, frame count, monotonic DTS (non_monotonic_dts == 0), and A/V duration drift."""
    from fractions import Fraction

    p = Path(video_path)
    errors: List[str] = []
    if not p.is_file():
        return {
            "ok": False,
            "error": f"Video file not found: {p}",
            "is_cfr": False,
            "frames": 0,
            "fps": 0.0,
            "r_frame_rate": None,
            "avg_frame_rate": None,
            "video_duration": None,
            "audio_duration": None,
            "av_drift_ms": None,
            "non_monotonic_dts": 0,
            "errors": [f"file_not_found:{p}"],
        }
    if shutil.which("ffprobe") is None:
        return {
            "ok": False,
            "error": "ffprobe not found on PATH",
            "is_cfr": False,
            "frames": 0,
            "fps": 0.0,
            "r_frame_rate": None,
            "avg_frame_rate": None,
            "video_duration": None,
            "audio_duration": None,
            "av_drift_ms": None,
            "non_monotonic_dts": 0,
            "errors": ["ffprobe_not_found"],
        }

    st_raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames",
        "-show_streams", "-show_format", "-of", "json", str(p),
    ])
    st_doc = json.loads(st_raw)
    streams = st_doc.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        return {
            "ok": False,
            "error": "No video stream found",
            "is_cfr": False,
            "frames": 0,
            "fps": 0.0,
            "r_frame_rate": None,
            "avg_frame_rate": None,
            "video_duration": None,
            "audio_duration": None,
            "av_drift_ms": None,
            "non_monotonic_dts": 0,
            "errors": ["no_video_stream"],
        }

    nb_frames = int(v_stream.get("nb_read_frames") or v_stream.get("nb_frames") or 0)
    r_str = str(v_stream.get("r_frame_rate") or "0/1")
    a_str = str(v_stream.get("avg_frame_rate") or "0/1")
    r_fr = Fraction(r_str)
    a_fr = Fraction(a_str)
    is_cfr = (r_fr == a_fr and r_fr > 0)
    if not is_cfr:
        errors.append(f"non_cfr:{r_str}!={a_str}")

    if expected_frames is not None and nb_frames != int(expected_frames):
        errors.append(f"frame_count:{nb_frames}!={int(expected_frames)}")

    if expected_fps is not None:
        if isinstance(expected_fps, str) and "/" in expected_fps:
            exp_fr = Fraction(expected_fps)
            fps_ok = (a_fr == exp_fr)
        else:
            exp_val = float(expected_fps)
            fps_ok = abs(float(a_fr) - exp_val) <= 1e-3
        if not fps_ok:
            errors.append(f"fps_mismatch:{float(a_fr):.4f}!={expected_fps}")

    fmt_dur_raw = (st_doc.get("format") or {}).get("duration")
    v_dur = float(v_stream["duration"]) if v_stream.get("duration") is not None else (
        float(fmt_dur_raw) if fmt_dur_raw is not None else None
    )
    a_dur = float(a_stream["duration"]) if (a_stream is not None and a_stream.get("duration") is not None) else None

    av_drift_ms: Optional[float] = None
    if v_dur is not None and a_dur is not None:
        av_drift_ms = round(abs(a_dur - v_dur) * 1000.0, 3)
        if av_drift_ms > float(max_av_drift_ms):
            errors.append(f"av_drift:{av_drift_ms:.3f}ms>{float(max_av_drift_ms):.3f}ms")

    # Check packet DTS monotonicity on video stream
    pkt_raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=dts", "-of", "csv=p=0", str(p),
    ], text=True)
    dts_vals: List[int] = []
    for line in pkt_raw.splitlines():
        tok = line.strip().split(",")[0].strip()
        if tok and tok != "N/A":
            try:
                dts_vals.append(int(tok))
            except ValueError:
                pass
    non_monotonic_dts = sum(1 for i in range(1, len(dts_vals)) if dts_vals[i] <= dts_vals[i - 1])
    if non_monotonic_dts > 0:
        errors.append(f"non_monotonic_dts:{non_monotonic_dts}")

    return {
        "ok": len(errors) == 0,
        "error": "; ".join(errors) if errors else None,
        "is_cfr": is_cfr,
        "frames": nb_frames,
        "fps": round(float(a_fr), 6) if a_fr > 0 else 0.0,
        "r_frame_rate": r_str,
        "avg_frame_rate": a_str,
        "video_duration": round(v_dur, 6) if v_dur is not None else None,
        "audio_duration": round(a_dur, 6) if a_dur is not None else None,
        "av_drift_ms": av_drift_ms,
        "non_monotonic_dts": non_monotonic_dts,
        "errors": errors,
    }


def reassemble_segments(
    segment_paths: Sequence[Union[str, Path]],
    output_video_path: Union[str, Path],
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[float] = None,
    backend: str = "opencv",
    preserve_audio: bool = True,
    audio_source: Optional[Union[str, Path]] = None,
    reference_audio_path: Optional[Union[str, Path]] = None,
) -> str:
    """Concatenate ordered shot segments into a single output video without re-rendering untouched shots.

    When `audio_source` (or `reference_audio_path`) is provided, its audio track is remuxed
    onto the concatenated video. Otherwise, when `preserve_audio=True` (default) and any
    segment contains an audio stream, segment audio tracks are concatenated (inserting
    aligned silence for silent segments) and preserved in the output video.
    """
    if not segment_paths:
        raise ValueError("segment_paths must not be empty")

    resolved_paths = [Path(p).resolve() for p in segment_paths]
    for p in resolved_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Segment file not found: {p}")

    ext_audio_raw = audio_source or reference_audio_path
    ext_audio_path: Optional[Path] = None
    if ext_audio_raw is not None:
        ext_audio_path = Path(ext_audio_raw).resolve()
        if not ext_audio_path.is_file():
            raise FileNotFoundError(f"Audio source file not found: {ext_audio_path}")

    out_p = Path(output_video_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    seg_has_audio = [_has_audio_stream(p) for p in resolved_paths] if (preserve_audio and ext_audio_path is None) else [False] * len(resolved_paths)
    any_seg_audio = any(seg_has_audio)

    backend_norm = backend.lower().strip()
    if backend_norm == "ffmpeg":
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg backend requested, but 'ffmpeg' was not found on PATH")
        tmp_dir = tempfile.mkdtemp(prefix="revideo_concat_")
        tmp_out = out_p.with_name(f".tmp_{os.getpid()}_{out_p.name}")
        try:
            concat_file = Path(tmp_dir) / "concat.txt"
            with concat_file.open("w", encoding="utf-8") as fh:
                for seg in resolved_paths:
                    escaped = seg.as_posix().replace("'", "'\\''")
                    fh.write(f"file '{escaped}'\n")

            # Always concat video bit-exact via -c:v copy -an so untouched shots stay lossless
            # and AAC priming padding never accumulates across concatenated segments.
            cmd_copy = [
                "ffmpeg", "-v", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-c:v", "copy", "-an", str(tmp_out),
            ]
            res = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode != 0:
                cmd_reencode = [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(concat_file),
                    "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
                    "-crf", "16", "-pix_fmt", "yuv420p", "-an",
                    str(tmp_out),
                ]
                subprocess.run(cmd_reencode, check=True)

            if ext_audio_path is not None and _mux_external_audio(tmp_out, ext_audio_path, out_p):
                return str(out_p)
            if ext_audio_path is None and preserve_audio and any_seg_audio:
                if _mux_segment_audios_onto_video(tmp_out, resolved_paths, seg_has_audio, out_p):
                    return str(out_p)
            os.replace(str(tmp_out), str(out_p))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if tmp_out.exists():
                tmp_out.unlink()
        return str(out_p)

    if backend_norm != "opencv":
        raise ValueError(f"Unsupported reassemble backend: {backend!r} (expected 'opencv' or 'ffmpeg')")

    # Inspect first segment to infer default width/height/fps if omitted
    first_cap = cv2.VideoCapture(str(resolved_paths[0]))
    if not first_cap.isOpened():
        raise RuntimeError(f"Unable to open segment video: {resolved_paths[0]}")
    try:
        inferred_w = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        inferred_h = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        inferred_fps = float(first_cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if inferred_fps <= 0 or np.isnan(inferred_fps):
            inferred_fps = 30.0
    finally:
        first_cap.release()

    out_w = int(width or inferred_w)
    out_h = int(height or inferred_h)
    out_fps = float(fps or inferred_fps)

    tmp_out = out_p.with_name(f".tmp_{os.getpid()}_{out_p.name}")
    writer = _open_video_writer(tmp_out, out_w, out_h, out_fps)
    try:
        for seg in resolved_paths:
            cap = cv2.VideoCapture(str(seg))
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open segment video: {seg}")
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = _resize_cover(frame, out_w, out_h)
                    writer.write(frame)
            finally:
                cap.release()
    finally:
        writer.release()

    try:
        if ext_audio_path is not None and _mux_external_audio(tmp_out, ext_audio_path, out_p):
            return str(out_p)
        if preserve_audio and any_seg_audio and _mux_segment_audios_onto_video(tmp_out, resolved_paths, seg_has_audio, out_p):
            return str(out_p)
        os.replace(str(tmp_out), str(out_p))
    finally:
        if tmp_out.exists():
            tmp_out.unlink()
    return str(out_p)


def swap_and_rebuild(
    plan_path: Union[str, Path],
    shot_id: Union[str, int],
    new_asset_path: Union[str, Path],
    segments_dir: Union[str, Path],
    output_video_path: Union[str, Path],
    output_report_path: Optional[Union[str, Path]] = None,
    output_contact_sheet_path: Optional[Union[str, Path]] = None,
    output_plan_path: Optional[Union[str, Path]] = None,
    width: int = 640,
    height: int = 360,
    fps: Optional[float] = None,
    asset_time_s: Optional[float] = None,
    match_score: Optional[float] = None,
    reason: Optional[str] = None,
    backend: str = "opencv",
    preserve_audio: bool = True,
    audio_source: Optional[Union[str, Path]] = None,
    reference_audio_path: Optional[Union[str, Path]] = None,
    allow_missing: bool = False,
) -> Dict[str, Any]:
    """End-to-end single-shot swap, partial re-render, video reassembly, and report refresh.

    Untouched shots reuse their existing cached segment files without re-rendering.
    Only the targeted shot (and any missing cache entries) are rendered. Audio tracks
    are preserved by default (`preserve_audio=True`), or an explicit `audio_source` /
    `reference_audio_path` can be remuxed onto the final video.
    """
    target_plan_path = Path(output_plan_path) if output_plan_path is not None else Path(plan_path)
    plan = swap_shot_asset(
        plan_path=plan_path,
        shot_id=shot_id,
        new_asset_path=new_asset_path,
        output_plan_path=target_plan_path,
        asset_time_s=asset_time_s,
        match_score=match_score,
        reason=reason,
        allow_missing=allow_missing,
    )

    shots = plan.get("shots", [])
    target_idx = _find_shot_index(shots, shot_id)
    render_fps = float(fps if fps is not None else _get_plan_fps(plan))

    seg_dir = Path(segments_dir).resolve()
    seg_dir.mkdir(parents=True, exist_ok=True)

    segment_paths: List[str] = []
    reused_segments: List[str] = []
    rendered_segments: List[str] = []

    for idx, shot in enumerate(shots):
        sid = _get_shot_id(shot, idx)
        existing_seg = shot.get("rendered_segment_path")
        default_seg = seg_dir / f"shot_{idx:03d}_{_safe_filename_token(sid)}.mp4"
        seg_path = Path(existing_seg).resolve() if existing_seg else default_seg

        if idx == target_idx:
            # Always re-render the swapped shot
            rendered = render_single_shot_segment(
                shot,
                seg_path,
                width=width,
                height=height,
                fps=render_fps,
                backend=backend,
                preserve_audio=preserve_audio,
            )
            shot["rendered_segment_path"] = rendered
            segment_paths.append(rendered)
            rendered_segments.append(rendered)
        elif seg_path.is_file():
            # Reuse cached segment untouched (do NOT modify or re-render)
            shot["rendered_segment_path"] = str(seg_path)
            segment_paths.append(str(seg_path))
            reused_segments.append(str(seg_path))
        else:
            # Cold cache for an untouched shot: render once into cache
            rendered = render_single_shot_segment(
                shot,
                seg_path,
                width=width,
                height=height,
                fps=render_fps,
                backend=backend,
                preserve_audio=preserve_audio,
            )
            shot["rendered_segment_path"] = rendered
            segment_paths.append(rendered)
            rendered_segments.append(rendered)

    final_video = reassemble_segments(
        segment_paths=segment_paths,
        output_video_path=output_video_path,
        width=width,
        height=height,
        fps=render_fps,
        backend=backend,
        preserve_audio=preserve_audio,
        audio_source=audio_source,
        reference_audio_path=reference_audio_path,
    )
    plan["remake_video"] = final_video
    saved_plan_path = save_plan(plan, target_plan_path)

    report_path = None
    if output_report_path is not None:
        report_path = generate_html_review_report(
            plan,
            output_report_path,
            remake_video=final_video,
            plan_path_for_cli=saved_plan_path,
        )

    sheet_path = None
    if output_contact_sheet_path is not None:
        sheet_path = generate_contact_sheet(
            plan,
            output_contact_sheet_path,
            remake_video=final_video,
        )

    history = shots[target_idx].get("swap_history", [])
    prev_asset = history[-1].get("previous_asset") if history else None

    return {
        "plan_path": saved_plan_path,
        "shot_id": _get_shot_id(shots[target_idx], target_idx),
        "previous_asset": prev_asset,
        "new_asset": str(new_asset_path),
        "rerendered_segment": shots[target_idx]["rendered_segment_path"],
        "rendered_segments": rendered_segments,
        "reused_segments": reused_segments,
        "output_video": final_video,
        "report_path": report_path,
        "contact_sheet_path": sheet_path,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visual_review.py",
        description="Visual side-by-side Reference vs. Remake review & single-shot swap tool for revideo.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # report subcommand
    p_report = sub.add_parser("report", help="Generate HTML review report and/or PNG contact sheet.")
    p_report.add_argument("plan", help="Path to remake plan JSON file.")
    p_report.add_argument("--html", dest="html_out", default=None, help="Output path for self-contained HTML report.")
    p_report.add_argument("--contact-sheet", dest="contact_sheet", default=None, help="Output path for PNG contact sheet.")
    p_report.add_argument("--remake-video", default=None, help="Optional rendered remake video path for frame sampling.")
    p_report.add_argument("--thumb-width", type=int, default=320, help="Thumbnail width in pixels (default: 320).")
    p_report.add_argument("--thumb-height", type=int, default=180, help="Thumbnail height in pixels (default: 180).")
    p_report.add_argument("--format", dest="image_format", choices=("jpeg", "png"), default="jpeg", help="Embedded thumbnail format.")
    p_report.add_argument("--title", default="revideo Visual Side-by-Side Review", help="Report title.")

    # swap subcommand
    p_swap = sub.add_parser("swap", help="Swap a single shot's asset and optionally rebuild video & report.")
    p_swap.add_argument("plan", help="Path to remake plan JSON file.")
    p_swap.add_argument("--shot-id", required=True, help="Target shot ID to swap.")
    p_swap.add_argument("--asset", required=True, help="Path to replacement video or image asset.")
    p_swap.add_argument("--out-plan", default=None, help="Output plan JSON path (defaults to updating plan in place).")
    p_swap.add_argument("--asset-time", type=float, default=None, help="Optional trim start time (seconds) in replacement asset.")
    p_swap.add_argument("--match-score", type=float, default=None, help="Optional replacement match score.")
    p_swap.add_argument("--reason", default=None, help="Optional swap reason recorded in swap_history.")
    p_swap.add_argument("--segments-dir", default=None, help="Segment cache directory for partial re-render.")
    p_swap.add_argument("--out-video", default=None, help="Output reassembled video path (requires --segments-dir).")
    p_swap.add_argument("--html", dest="html_out", default=None, help="Optional HTML review report path to refresh.")
    p_swap.add_argument("--contact-sheet", dest="contact_sheet", default=None, help="Optional PNG contact sheet path to refresh.")
    p_swap.add_argument("--width", type=int, default=640, help="Segment render width (default: 640).")
    p_swap.add_argument("--height", type=int, default=360, help="Segment render height (default: 360).")
    p_swap.add_argument("--fps", type=float, default=None, help="Segment render FPS (defaults to plan fps or 30).")
    p_swap.add_argument("--backend", choices=("opencv", "ffmpeg"), default="opencv", help="Render/reassembly backend.")
    p_swap.add_argument("--no-audio", action="store_true", help="Strip audio instead of preserving/remuxing audio tracks.")
    p_swap.add_argument("--audio-source", default=None, help="Optional external audio/video file whose audio track is remuxed onto the reassembled video.")
    p_swap.add_argument("--allow-missing", action="store_true", help="Allow swapping to a nonexistent asset path (useful for dry-run workflows).")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "report":
        if not args.html_out and not args.contact_sheet:
            parser.error("At least one of --html or --contact-sheet must be provided.")
        outputs: Dict[str, Any] = {}
        if args.html_out:
            outputs["html"] = generate_html_review_report(
                args.plan,
                args.html_out,
                remake_video=args.remake_video,
                thumb_width=args.thumb_width,
                thumb_height=args.thumb_height,
                image_format=args.image_format,
                plan_path_for_cli=args.plan,
                title=args.title,
            )
        if args.contact_sheet:
            outputs["contact_sheet"] = generate_contact_sheet(
                args.plan,
                args.contact_sheet,
                remake_video=args.remake_video,
                thumb_width=args.thumb_width,
                thumb_height=args.thumb_height,
                title=args.title,
            )
        print(json.dumps({"status": "ok", **outputs}, ensure_ascii=False))
        return 0

    if args.command == "swap":
        if args.out_video or args.segments_dir:
            if not args.out_video or not args.segments_dir:
                parser.error("--out-video and --segments-dir must be provided together for partial rebuild.")
            summary = swap_and_rebuild(
                plan_path=args.plan,
                shot_id=args.shot_id,
                new_asset_path=args.asset,
                segments_dir=args.segments_dir,
                output_video_path=args.out_video,
                output_report_path=args.html_out,
                output_contact_sheet_path=args.contact_sheet,
                output_plan_path=args.out_plan,
                width=args.width,
                height=args.height,
                fps=args.fps,
                asset_time_s=args.asset_time,
                match_score=args.match_score,
                reason=args.reason,
                backend=args.backend,
                preserve_audio=not args.no_audio,
                audio_source=args.audio_source,
                allow_missing=args.allow_missing,
            )
            print(json.dumps({"status": "ok", **summary}, ensure_ascii=False))
            return 0

        # Plan-only swap (plus optional report refresh)
        target_plan = args.out_plan or args.plan
        plan = swap_shot_asset(
            plan_path=args.plan,
            shot_id=args.shot_id,
            new_asset_path=args.asset,
            output_plan_path=target_plan,
            asset_time_s=args.asset_time,
            match_score=args.match_score,
            reason=args.reason,
            allow_missing=args.allow_missing,
        )
        result: Dict[str, Any] = {
            "status": "ok",
            "plan_path": str(Path(target_plan).resolve()),
            "shot_id": args.shot_id,
            "new_asset": args.asset,
        }
        if args.html_out:
            result["report_path"] = generate_html_review_report(
                plan,
                args.html_out,
                plan_path_for_cli=target_plan,
            )
        if args.contact_sheet:
            result["contact_sheet_path"] = generate_contact_sheet(plan, args.contact_sheet)
        print(json.dumps(result, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
