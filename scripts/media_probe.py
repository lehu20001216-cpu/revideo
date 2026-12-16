"""media_probe.py - Canonical ffprobe wrappers for stream, format, timing, and audio probing."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

PathLike = Union[str, Path]


def parse_fps_fraction(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Parse an ffprobe frame-rate string such as ``'30000/1001'`` or ``'30'`` into a positive float."""
    if value is None:
        return default
    raw = str(value).strip()
    if not raw or raw == "N/A":
        return default
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            den = float(den_s)
            if den <= 0:
                return default
            fps = float(num_s) / den
        else:
            fps = float(raw)
        if math.isfinite(fps) and fps > 0:
            return fps
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return default


def _parse_positive_int(raw: Union[bytes, str]) -> Optional[int]:
    text = raw.decode("utf-8", errors="ignore").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    if first_line.isdigit():
        val = int(first_line)
        return val if val > 0 else None
    return None


def probe_json(
    path: PathLike,
    *,
    select_streams: Optional[str] = None,
    show_entries: Optional[str] = None,
    show_streams: bool = False,
    show_format: bool = False,
    count_frames: bool = False,
    count_packets: bool = False,
    show_packets: bool = False,
    extra_args: Optional[Sequence[str]] = None,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Run ``ffprobe`` with JSON output and return the parsed dict."""
    cmd: List[str] = ["ffprobe", "-v", "error"]
    if count_frames:
        cmd.append("-count_frames")
    if count_packets:
        cmd.append("-count_packets")
    if select_streams:
        cmd.extend(["-select_streams", select_streams])
    if show_entries:
        cmd.extend(["-show_entries", show_entries])
    if show_streams:
        cmd.append("-show_streams")
    if show_format:
        cmd.append("-show_format")
    if show_packets:
        cmd.append("-show_packets")
    if extra_args:
        cmd.extend(str(a) for a in extra_args)
    cmd.extend(["-of", "json", str(path)])
    out = subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=timeout)
    return json.loads(out or b"{}")


def probe_streams_and_format(
    path: PathLike,
    *,
    count_frames: bool = False,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe full ``streams`` and ``format`` JSON metadata for ``path``."""
    return probe_json(
        path,
        show_streams=True,
        show_format=True,
        count_frames=count_frames,
        timeout=timeout,
    )


def probe_video_stream(
    path: PathLike,
    *,
    entries: str = "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,codec_name:format=duration,size",
    count_frames: bool = False,
    count_packets: bool = False,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe primary video stream ``v:0`` and return full ffprobe JSON dict."""
    return probe_json(
        path,
        select_streams="v:0",
        show_entries=entries,
        count_frames=count_frames,
        count_packets=count_packets,
        timeout=timeout,
    )


def has_audio_stream(
    path: PathLike,
    *,
    timeout: Optional[float] = None,
) -> Optional[bool]:
    """Return True/False if ffprobe detects an audio stream, or None if ffprobe is unavailable/errors."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return bool((proc.stdout or "").strip())


def probe_duration(
    path: PathLike,
    *,
    select_streams: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Optional[float]:
    """Probe positive finite duration in seconds using ffprobe, or return None on failure."""
    entries = "stream=duration:format=duration" if select_streams else "format=duration"
    try:
        meta = probe_json(
            path,
            select_streams=select_streams,
            show_entries=entries,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    streams = meta.get("streams") or []
    raw_dur = (streams[0].get("duration") if streams else None) or meta.get("format", {}).get("duration")
    if raw_dur is None or str(raw_dur).strip() in ("", "N/A"):
        return None
    try:
        val = float(raw_dur)
        return val if (math.isfinite(val) and val > 0) else None
    except (TypeError, ValueError):
        return None


def count_video_frames(path: PathLike, *, timeout: Optional[float] = None) -> int:
    """Count video frames for ``v:0`` using O(1) metadata first, then packets, then full decode."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        timeout=timeout,
    )
    val = _parse_positive_int(out)
    if val is not None:
        return val
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_packets",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(path),
        ],
        timeout=timeout,
    )
    val = _parse_positive_int(out)
    if val is not None:
        return val
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        timeout=timeout,
    )
    return int(out)
