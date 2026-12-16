"""overlay_replicator.py - Subtitle, Title Card & Text Overlay Replication for revideo.

Standalone, importable Python module and CLI entrypoint for modeling, parsing,
aligning, analyzing, and rendering subtitles, title cards, and callout overlays
matching a reference video's timing, placement, safe zones, and styling.

CLI usage:
    python scripts/overlay_replicator.py export-ass --input track.json --output out.ass
    python scripts/overlay_replicator.py export-srt --input track.json --output out.srt
    python scripts/overlay_replicator.py detect-regions --media ref.mp4
    python scripts/overlay_replicator.py render --input in.mp4 --overlays track.json --output out.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - covered in Pillow-less CI environments
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    PIL_AVAILABLE = False

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants & Safe-Zone Definitions
# ---------------------------------------------------------------------------

VALID_ZONES = ("top", "center", "lower_third", "bottom", "custom")
VALID_ALIGNMENTS = ("left", "center", "right")
VALID_KINDS = ("subtitle", "title_card", "callout")
VALID_ASPECT_RATIOS = ("16:9", "9:16", "1:1")

NAMED_COLORS: Dict[str, Tuple[int, int, int, int]] = {
    "white": (255, 255, 255, 255),
    "black": (0, 0, 0, 255),
    "red": (255, 0, 0, 255),
    "green": (0, 255, 0, 255),
    "blue": (0, 0, 255, 255),
    "yellow": (255, 255, 0, 255),
    "cyan": (0, 255, 255, 255),
    "magenta": (255, 0, 255, 255),
    "gray": (128, 128, 128, 255),
    "grey": (128, 128, 128, 255),
    "transparent": (0, 0, 0, 0),
}


@dataclass(frozen=True)
class SafeZone:
    """Normalized safe-zone margins (fractions of frame width/height)."""

    aspect_ratio: str
    left: float
    right: float
    top: float
    bottom: float

    @property
    def min_x(self) -> float:
        return self.left

    @property
    def max_x(self) -> float:
        return 1.0 - self.right

    @property
    def min_y(self) -> float:
        return self.top

    @property
    def max_y(self) -> float:
        return 1.0 - self.bottom

    def clamp_normalized(self, x: float, y: float) -> Tuple[float, float]:
        """Clamp a normalized (x, y) anchor strictly inside this safe zone."""
        cx = max(self.min_x, min(self.max_x, float(x)))
        cy = max(self.min_y, min(self.max_y, float(y)))
        return (cx, cy)

    def to_pixel_rect(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """Return (left_px, top_px, right_px, bottom_px) inside the frame."""
        w = max(1, int(width))
        h = max(1, int(height))
        x0 = int(round(self.left * w))
        y0 = int(round(self.top * h))
        x1 = int(round((1.0 - self.right) * w))
        y1 = int(round((1.0 - self.bottom) * h))
        if x1 <= x0:
            x0, x1 = 0, w
        if y1 <= y0:
            y0, y1 = 0, h
        return (x0, y0, x1, y1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "aspect_ratio": self.aspect_ratio,
            "left": self.left,
            "right": self.right,
            "top": self.top,
            "bottom": self.bottom,
        }


# Aspect-specific safe margins:
# - 16:9: standard broadcast / title-safe 5-6% inset
# - 9:16: vertical social-media UI safe area (top status/tabs, right action buttons, bottom captions/music)
# - 1:1: balanced square feed margins
SAFE_ZONES: Dict[str, SafeZone] = {
    "16:9": SafeZone(aspect_ratio="16:9", left=0.05, right=0.05, top=0.05, bottom=0.06),
    "9:16": SafeZone(aspect_ratio="9:16", left=0.06, right=0.14, top=0.12, bottom=0.20),
    "1:1": SafeZone(aspect_ratio="1:1", left=0.06, right=0.06, top=0.06, bottom=0.08),
}

# Canonical normalized y-targets for each named zone before safe-zone clamping
ZONE_DEFAULT_Y: Dict[str, float] = {
    "top": 0.10,
    "center": 0.50,
    "lower_third": 0.75,
    "bottom": 0.90,
}

# Non-overlapping vertical analysis bands for heuristic text-region detection
DETECTION_BANDS: Dict[str, Tuple[float, float]] = {
    "top": (0.04, 0.24),
    "center": (0.35, 0.62),
    "lower_third": (0.63, 0.82),
    "bottom": (0.83, 0.96),
}


def infer_aspect_preset(width: int, height: int) -> str:
    """Infer closest standard aspect preset ('16:9', '9:16', or '1:1') from dimensions."""
    if width <= 0 or height <= 0:
        return "16:9"
    ratio = float(width) / float(height)
    if ratio >= 1.25:
        return "16:9"
    if ratio <= 0.80:
        return "9:16"
    return "1:1"


def get_safe_zone(
    aspect_ratio: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> SafeZone:
    """Resolve SafeZone from an explicit aspect preset or frame dimensions."""
    if aspect_ratio is not None:
        key = str(aspect_ratio).strip()
        if key not in SAFE_ZONES:
            raise ValueError(
                f"Unsupported aspect_ratio '{aspect_ratio}'. Expected one of {VALID_ASPECT_RATIOS}."
            )
        return SAFE_ZONES[key]
    if width is not None and height is not None:
        return SAFE_ZONES[infer_aspect_preset(width, height)]
    return SAFE_ZONES["16:9"]


# ---------------------------------------------------------------------------
# Color & Alpha Utilities
# ---------------------------------------------------------------------------

def parse_color(color: str, alpha_override: Optional[float] = None) -> Tuple[int, int, int, int]:
    """Parse hex (#RGB, #RRGGBB, #RRGGBBAA) or named color to (R, G, B, A) in 0..255."""
    if not isinstance(color, str) or not color.strip():
        raise ValueError(f"Invalid color: {color!r}")
    raw = color.strip()
    lower = raw.lower()
    if lower in NAMED_COLORS:
        r, g, b, a = NAMED_COLORS[lower]
    elif raw.startswith("#"):
        hex_part = raw[1:]
        if len(hex_part) == 3:
            r = int(hex_part[0] * 2, 16)
            g = int(hex_part[1] * 2, 16)
            b = int(hex_part[2] * 2, 16)
            a = 255
        elif len(hex_part) == 6:
            r = int(hex_part[0:2], 16)
            g = int(hex_part[2:4], 16)
            b = int(hex_part[4:6], 16)
            a = 255
        elif len(hex_part) == 8:
            r = int(hex_part[0:2], 16)
            g = int(hex_part[2:4], 16)
            b = int(hex_part[4:6], 16)
            a = int(hex_part[6:8], 16)
        else:
            raise ValueError(f"Invalid hex color: {color!r}")
    else:
        raise ValueError(f"Unsupported color format: {color!r}")

    if alpha_override is not None:
        clamped = max(0.0, min(1.0, float(alpha_override)))
        a = int(round(clamped * 255))
    return (r, g, b, a)


def rgba_to_hex(rgba: Tuple[int, int, int, int], include_alpha: bool = False) -> str:
    """Convert (R, G, B, A) to #RRGGBB or #RRGGBBAA."""
    r, g, b, a = rgba
    if include_alpha:
        return f"#{r:02X}{g:02X}{b:02X}{a:02X}"
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_ass_color(color: str, alpha: float = 1.0) -> str:
    """Convert CSS hex color + opacity (0..1, 1=opaque) to ASS &HAABBGGRR."""
    r, g, b, a_byte = parse_color(color)
    effective_alpha = max(0.0, min(1.0, float(alpha) * (a_byte / 255.0)))
    # In ASS, 00 = fully opaque and FF = fully transparent
    ass_alpha = int(round((1.0 - effective_alpha) * 255))
    return f"&H{ass_alpha:02X}{b:02X}{g:02X}{r:02X}"


def ass_color_to_hex(ass_color: str) -> Tuple[str, float]:
    """Convert ASS &HAABBGGRR (or &HBBGGRR) to (#RRGGBB, alpha_0_to_1)."""
    cleaned = ass_color.strip().upper()
    if cleaned.startswith("&H"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("&")
    if len(cleaned) == 6:
        aa = 0
        bb = int(cleaned[0:2], 16)
        gg = int(cleaned[2:4], 16)
        rr = int(cleaned[4:6], 16)
    elif len(cleaned) == 8:
        aa = int(cleaned[0:2], 16)
        bb = int(cleaned[2:4], 16)
        gg = int(cleaned[4:6], 16)
        rr = int(cleaned[6:8], 16)
    else:
        return ("#FFFFFF", 1.0)
    alpha = max(0.0, min(1.0, 1.0 - (aa / 255.0)))
    return (f"#{rr:02X}{gg:02X}{bb:02X}", round(alpha, 4))


def compute_fade_alpha(
    t_s: float,
    start_s: float,
    end_s: float,
    fade_in_s: float = 0.0,
    fade_out_s: float = 0.0,
) -> float:
    """Compute smooth linear fade-in / fade-out opacity in [0.0, 1.0] at time t_s.

    Returns 0.0 outside [start_s, end_s]. Handles zero-duration fades and
    overlapping fade_in_s + fade_out_s > (end_s - start_s) gracefully.
    """
    if end_s <= start_s:
        return 0.0
    if t_s < start_s or t_s > end_s:
        return 0.0

    alpha_in = 1.0
    if fade_in_s > 0.0:
        elapsed = t_s - start_s
        if elapsed < fade_in_s:
            alpha_in = max(0.0, min(1.0, elapsed / fade_in_s))

    alpha_out = 1.0
    if fade_out_s > 0.0:
        remaining = end_s - t_s
        if remaining < fade_out_s:
            alpha_out = max(0.0, min(1.0, remaining / fade_out_s))

    return max(0.0, min(1.0, min(alpha_in, alpha_out)))


# ---------------------------------------------------------------------------
# Structured Overlay Data Model
# ---------------------------------------------------------------------------

@dataclass
class OverlayStyle:
    """Visual styling specification for a subtitle, title card, or callout."""

    font_size_ratio: float = 0.045
    text_color: str = "#FFFFFF"
    stroke_color: str = "#000000"
    stroke_width: int = 2
    box_color: Optional[str] = "#000000"
    box_alpha: float = 0.55
    alignment: str = "center"
    kind: str = "subtitle"
    font_name: str = "Sans"
    font_path: Optional[str] = None
    bold: bool = False
    padding_x: int = 16
    padding_y: int = 10
    box_radius: int = 10
    line_spacing: float = 1.25
    max_width_ratio: float = 0.85

    def __post_init__(self) -> None:
        if self.font_size_ratio <= 0 or self.font_size_ratio > 0.5:
            raise ValueError(f"font_size_ratio must be in (0, 0.5], got {self.font_size_ratio}")
        if self.alignment not in VALID_ALIGNMENTS:
            raise ValueError(f"alignment must be one of {VALID_ALIGNMENTS}, got {self.alignment!r}")
        if self.kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {VALID_KINDS}, got {self.kind!r}")
        if not (0.0 <= float(self.box_alpha) <= 1.0):
            raise ValueError(f"box_alpha must be in [0.0, 1.0], got {self.box_alpha}")
        if self.stroke_width < 0:
            raise ValueError(f"stroke_width must be >= 0, got {self.stroke_width}")
        # Validate color strings early
        parse_color(self.text_color)
        parse_color(self.stroke_color)
        if self.box_color is not None:
            parse_color(self.box_color)

    @classmethod
    def preset(cls, kind: str = "subtitle") -> "OverlayStyle":
        """Create a sensible default style preset for subtitle, title_card, or callout."""
        if kind == "title_card":
            return cls(
                font_size_ratio=0.075,
                text_color="#FFFFFF",
                stroke_color="#000000",
                stroke_width=3,
                box_color="#111111",
                box_alpha=0.65,
                alignment="center",
                kind="title_card",
                bold=True,
                padding_x=28,
                padding_y=18,
                box_radius=14,
            )
        if kind == "callout":
            return cls(
                font_size_ratio=0.040,
                text_color="#111111",
                stroke_color="#FFFFFF",
                stroke_width=1,
                box_color="#FFD54F",
                box_alpha=0.88,
                alignment="left",
                kind="callout",
                bold=True,
                padding_x=16,
                padding_y=10,
                box_radius=12,
            )
        return cls(kind="subtitle")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "font_size_ratio": self.font_size_ratio,
            "text_color": self.text_color,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width,
            "box_color": self.box_color,
            "box_alpha": self.box_alpha,
            "alignment": self.alignment,
            "kind": self.kind,
            "font_name": self.font_name,
            "font_path": self.font_path,
            "bold": self.bold,
            "padding_x": self.padding_x,
            "padding_y": self.padding_y,
            "box_radius": self.box_radius,
            "line_spacing": self.line_spacing,
            "max_width_ratio": self.max_width_ratio,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OverlayStyle":
        return cls(
            font_size_ratio=float(data.get("font_size_ratio", 0.045)),
            text_color=str(data.get("text_color", "#FFFFFF")),
            stroke_color=str(data.get("stroke_color", "#000000")),
            stroke_width=int(data.get("stroke_width", 2)),
            box_color=data.get("box_color", "#000000"),
            box_alpha=float(data.get("box_alpha", 0.55)),
            alignment=str(data.get("alignment", "center")),
            kind=str(data.get("kind", "subtitle")),
            font_name=str(data.get("font_name", "Sans")),
            font_path=data.get("font_path"),
            bold=bool(data.get("bold", False)),
            padding_x=int(data.get("padding_x", 16)),
            padding_y=int(data.get("padding_y", 10)),
            box_radius=int(data.get("box_radius", 10)),
            line_spacing=float(data.get("line_spacing", 1.25)),
            max_width_ratio=float(data.get("max_width_ratio", 0.85)),
        )


@dataclass
class OverlayEvent:
    """A single timed text overlay (subtitle cue, title card, or callout)."""

    text: str
    start_s: float
    end_s: float
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0
    zone: str = "bottom"
    anchor: Optional[Tuple[float, float]] = None
    style: OverlayStyle = field(default_factory=OverlayStyle)
    event_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.start_s = float(self.start_s)
        self.end_s = float(self.end_s)
        self.fade_in_s = float(self.fade_in_s)
        self.fade_out_s = float(self.fade_out_s)
        if self.start_s < 0.0:
            raise ValueError(f"start_s must be >= 0, got {self.start_s}")
        if self.end_s < self.start_s:
            raise ValueError(f"end_s ({self.end_s}) must be >= start_s ({self.start_s})")
        if self.fade_in_s < 0.0 or self.fade_out_s < 0.0:
            raise ValueError("fade_in_s and fade_out_s must be >= 0")
        if self.zone not in VALID_ZONES:
            raise ValueError(f"zone must be one of {VALID_ZONES}, got {self.zone!r}")
        if self.anchor is not None:
            if len(self.anchor) != 2:
                raise ValueError("anchor must be a 2-tuple (x, y)")
            self.anchor = (float(self.anchor[0]), float(self.anchor[1]))
        if isinstance(self.style, dict):
            self.style = OverlayStyle.from_dict(self.style)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def alpha_at(self, t_s: float) -> float:
        return compute_fade_alpha(t_s, self.start_s, self.end_s, self.fade_in_s, self.fade_out_s)

    def is_active(self, t_s: float) -> bool:
        return self.start_s <= t_s <= self.end_s and self.end_s > self.start_s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "text": self.text,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "fade_in_s": self.fade_in_s,
            "fade_out_s": self.fade_out_s,
            "zone": self.zone,
            "anchor": list(self.anchor) if self.anchor is not None else None,
            "style": self.style.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OverlayEvent":
        anchor_raw = data.get("anchor")
        anchor = (float(anchor_raw[0]), float(anchor_raw[1])) if anchor_raw is not None else None
        style_raw = data.get("style")
        style = OverlayStyle.from_dict(style_raw) if isinstance(style_raw, dict) else OverlayStyle()
        return cls(
            text=str(data.get("text", "")),
            start_s=float(data.get("start_s", 0.0)),
            end_s=float(data.get("end_s", 0.0)),
            fade_in_s=float(data.get("fade_in_s", 0.0)),
            fade_out_s=float(data.get("fade_out_s", 0.0)),
            zone=str(data.get("zone", "bottom")),
            anchor=anchor,
            style=style,
            event_id=data.get("event_id"),
        )


@dataclass
class OverlayTrack:
    """Ordered collection of timed overlay events with target canvas metadata."""

    events: List[OverlayEvent] = field(default_factory=list)
    width: int = 1920
    height: int = 1080
    aspect_ratio: Optional[str] = None
    title: str = "revideo overlay track"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.width = max(1, int(self.width))
        self.height = max(1, int(self.height))
        if self.aspect_ratio is None:
            self.aspect_ratio = infer_aspect_preset(self.width, self.height)
        elif self.aspect_ratio not in VALID_ASPECT_RATIOS:
            raise ValueError(
                f"aspect_ratio must be one of {VALID_ASPECT_RATIOS}, got {self.aspect_ratio!r}"
            )
        normalized_events: List[OverlayEvent] = []
        for ev in self.events:
            if isinstance(ev, dict):
                normalized_events.append(OverlayEvent.from_dict(ev))
            else:
                normalized_events.append(ev)
        self.events = normalized_events

    def active_events(self, t_s: float) -> List[OverlayEvent]:
        return [ev for ev in self.events if ev.is_active(t_s)]

    def sorted_events(self) -> List[OverlayEvent]:
        return sorted(self.events, key=lambda e: (e.start_s, e.end_s))

    def scale_timing(self, scale_factor: float = 1.0, offset_s: float = 0.0) -> "OverlayTrack":
        """Return a new OverlayTrack with scaled and shifted timestamps."""
        if scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}")
        new_events: List[OverlayEvent] = []
        for ev in self.events:
            new_start = max(0.0, ev.start_s * scale_factor + offset_s)
            new_end = max(new_start, ev.end_s * scale_factor + offset_s)
            new_events.append(
                OverlayEvent(
                    text=ev.text,
                    start_s=round(new_start, 4),
                    end_s=round(new_end, 4),
                    fade_in_s=round(ev.fade_in_s * scale_factor, 4),
                    fade_out_s=round(ev.fade_out_s * scale_factor, 4),
                    zone=ev.zone,
                    anchor=ev.anchor,
                    style=OverlayStyle.from_dict(ev.style.to_dict()),
                    event_id=ev.event_id,
                )
            )
        return OverlayTrack(
            events=new_events,
            width=self.width,
            height=self.height,
            aspect_ratio=self.aspect_ratio,
            title=self.title,
            metadata=dict(self.metadata),
        )

    def apply_region_detection(self, detection: Dict[str, Any]) -> "OverlayTrack":
        """Return a new OverlayTrack aligned to a detect_text_regions() report."""
        zone = detection.get("recommended_zone", "bottom")
        if zone not in VALID_ZONES:
            zone = "bottom"
        rec_style = detection.get("recommended_style", {})
        new_events: List[OverlayEvent] = []
        for ev in self.events:
            st = OverlayStyle.from_dict(ev.style.to_dict())
            if "text_color" in rec_style:
                st.text_color = rec_style["text_color"]
            if "stroke_color" in rec_style:
                st.stroke_color = rec_style["stroke_color"]
            if "box_color" in rec_style:
                st.box_color = rec_style["box_color"]
            if "box_alpha" in rec_style:
                st.box_alpha = float(rec_style["box_alpha"])
            new_events.append(
                OverlayEvent(
                    text=ev.text,
                    start_s=ev.start_s,
                    end_s=ev.end_s,
                    fade_in_s=ev.fade_in_s,
                    fade_out_s=ev.fade_out_s,
                    zone=zone,
                    anchor=None,
                    style=st,
                    event_id=ev.event_id,
                )
            )
        return OverlayTrack(
            events=new_events,
            width=int(detection.get("frame_width", self.width)),
            height=int(detection.get("frame_height", self.height)),
            aspect_ratio=detection.get("aspect_ratio", self.aspect_ratio),
            title=self.title,
            metadata={**self.metadata, "aligned_from_detection": True},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "title": self.title,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": self.aspect_ratio,
            "metadata": self.metadata,
            "events": [ev.to_dict() for ev in self.events],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OverlayTrack":
        events = [OverlayEvent.from_dict(e) for e in data.get("events", [])]
        return cls(
            events=events,
            width=int(data.get("width", 1920)),
            height=int(data.get("height", 1080)),
            aspect_ratio=data.get("aspect_ratio"),
            title=str(data.get("title", "revideo overlay track")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, json_text: str) -> "OverlayTrack":
        return cls.from_dict(json.loads(json_text))

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "OverlayTrack":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Placement & Safe-Zone Resolution
# ---------------------------------------------------------------------------

def resolve_placement(
    event: OverlayEvent,
    width: int,
    height: int,
    aspect_ratio: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute safe-zone clamped normalized anchor and pixel coordinates for an event.

    Returns a dict with:
        - safe_zone: SafeZone
        - safe_rect: (left_px, top_px, right_px, bottom_px)
        - raw_anchor: (raw_x, raw_y)
        - anchor: (clamped_x, clamped_y)
        - pixel_anchor: (px_x, px_y)
        - was_clamped: bool
    """
    safe = get_safe_zone(aspect_ratio=aspect_ratio, width=width, height=height)
    safe_rect = safe.to_pixel_rect(width, height)

    if event.anchor is not None:
        raw_x, raw_y = event.anchor
    else:
        if event.style.alignment == "left":
            raw_x = safe.min_x
        elif event.style.alignment == "right":
            raw_x = safe.max_x
        else:
            raw_x = 0.5 * (safe.min_x + safe.max_x)
        raw_y = ZONE_DEFAULT_Y.get(event.zone, 0.90)

    clamped_x, clamped_y = safe.clamp_normalized(raw_x, raw_y)
    was_clamped = (abs(clamped_x - raw_x) > 1e-9) or (abs(clamped_y - raw_y) > 1e-9)

    px_x = int(round(clamped_x * width))
    px_y = int(round(clamped_y * height))
    return {
        "safe_zone": safe,
        "safe_rect": safe_rect,
        "raw_anchor": (raw_x, raw_y),
        "anchor": (clamped_x, clamped_y),
        "pixel_anchor": (px_x, px_y),
        "was_clamped": was_clamped,
    }


def clamp_box_to_safe_rect(
    box_w: int,
    box_h: int,
    anchor_px: Tuple[int, int],
    alignment: str,
    zone: str,
    safe_rect: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """Position a box of size (box_w, box_h) around anchor_px and clamp inside safe_rect."""
    sx0, sy0, sx1, sy1 = safe_rect
    ax, ay = anchor_px

    if alignment == "left":
        x0 = ax
    elif alignment == "right":
        x0 = ax - box_w
    else:
        x0 = ax - box_w // 2

    if zone == "top":
        y0 = ay
    elif zone == "bottom":
        y0 = ay - box_h
    else:
        y0 = ay - box_h // 2

    # Clamp horizontally inside safe_rect
    if box_w >= (sx1 - sx0):
        x0 = sx0
    else:
        x0 = max(sx0, min(sx1 - box_w, x0))

    # Clamp vertically inside safe_rect
    if box_h >= (sy1 - sy0):
        y0 = sy0
    else:
        y0 = max(sy0, min(sy1 - box_h, y0))

    return (int(x0), int(y0), int(x0 + box_w), int(y0 + box_h))


# ---------------------------------------------------------------------------
# SRT Importer & Exporter
# ---------------------------------------------------------------------------

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_srt_ms(h: str, m: str, s: str, ms: str) -> float:
    ms_padded = ms.ljust(3, "0")[:3]
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms_padded) / 1000.0


def parse_srt(
    srt_text: str,
    default_style: Optional[OverlayStyle] = None,
    default_zone: str = "bottom",
    width: int = 1920,
    height: int = 1080,
) -> OverlayTrack:
    """Parse SubRip (.srt) text into an OverlayTrack."""
    cleaned = srt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", cleaned.strip()) if cleaned.strip() else []
    events: List[OverlayEvent] = []
    base_style = default_style if default_style is not None else OverlayStyle.preset("subtitle")

    for idx, block in enumerate(blocks, start=1):
        lines = [line for line in block.split("\n")]
        if not lines:
            continue
        time_idx = None
        for i, line in enumerate(lines):
            if _SRT_TIME_RE.match(line):
                time_idx = i
                break
        if time_idx is None:
            continue
        match = _SRT_TIME_RE.match(lines[time_idx])
        assert match is not None
        start_s = _parse_srt_ms(*match.group(1, 2, 3, 4))
        end_s = _parse_srt_ms(*match.group(5, 6, 7, 8))
        if end_s < start_s:
            end_s = start_s
        text = "\n".join(lines[time_idx + 1 :]).strip()
        if not text:
            continue
        events.append(
            OverlayEvent(
                text=text,
                start_s=round(start_s, 3),
                end_s=round(end_s, 3),
                zone=default_zone,
                style=OverlayStyle.from_dict(base_style.to_dict()),
                event_id=f"srt_{idx}",
            )
        )
    return OverlayTrack(events=events, width=width, height=height)


def export_srt(track: OverlayTrack) -> str:
    """Export an OverlayTrack to standard SubRip (.srt) format."""
    blocks: List[str] = []
    for idx, ev in enumerate(track.sorted_events(), start=1):
        start_str = _format_srt_timestamp(ev.start_s)
        end_str = _format_srt_timestamp(ev.end_s)
        text = ev.text.replace("\r\n", "\n").strip()
        blocks.append(f"{idx}\n{start_str} --> {end_str}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def load_srt(path: Union[str, Path], **kwargs: Any) -> OverlayTrack:
    return parse_srt(Path(path).read_text(encoding="utf-8-sig"), **kwargs)


def save_srt(track: OverlayTrack, path: Union[str, Path]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(export_srt(track), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# ASS (Advanced SubStation Alpha) Importer & Exporter
# ---------------------------------------------------------------------------

def _format_ass_timestamp(seconds: float) -> str:
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _parse_ass_timestamp(ts: str) -> float:
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})[.](\d{1,3})\s*$", ts)
    if not m:
        raise ValueError(f"Invalid ASS timestamp: {ts!r}")
    h, mn, s, frac = m.groups()
    frac_val = int(frac) / (10 ** len(frac))
    return int(h) * 3600.0 + int(mn) * 60.0 + int(s) + frac_val


def _zone_align_to_ass_numpad(zone: str, alignment: str) -> int:
    """Map (zone, alignment) to ASS numpad alignment 1..9."""
    col = {"left": 1, "center": 2, "right": 3}.get(alignment, 2)
    if zone == "top":
        return 6 + col  # 7, 8, 9
    if zone == "center":
        return 3 + col  # 4, 5, 6
    return col  # 1, 2, 3 (bottom / lower_third / custom)


def _ass_numpad_to_zone_align(numpad: int) -> Tuple[str, str]:
    """Map ASS numpad alignment 1..9 back to (zone, alignment)."""
    if numpad in (7, 8, 9):
        zone = "top"
    elif numpad in (4, 5, 6):
        zone = "center"
    else:
        zone = "bottom"
    mod = ((numpad - 1) % 3) + 1
    align = {1: "left", 2: "center", 3: "right"}.get(mod, "center")
    return (zone, align)


def _escape_ass_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")


def export_ass(
    track: OverlayTrack,
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
) -> str:
    """Export an OverlayTrack to Advanced SubStation Alpha (.ass) format."""
    w = int(width or track.width)
    h = int(height or track.height)
    ar = aspect_ratio or track.aspect_ratio or infer_aspect_preset(w, h)
    safe = get_safe_zone(aspect_ratio=ar, width=w, height=h)

    margin_l = int(round(safe.left * w))
    margin_r = int(round(safe.right * w))
    margin_v_bottom = int(round(safe.bottom * h))
    margin_v_top = int(round(safe.top * h))
    margin_v_lower_third = int(round((1.0 - ZONE_DEFAULT_Y["lower_third"]) * h))

    # Build deduplicated style definitions keyed by (kind, alignment, zone, colors, size, bold)
    style_map: Dict[Tuple[Any, ...], str] = {}
    style_lines: List[str] = []
    dialogue_lines: List[str] = []

    for ev in track.sorted_events():
        st = ev.style
        font_px = max(12, int(round(st.font_size_ratio * h)))
        ass_align = _zone_align_to_ass_numpad(ev.zone, st.alignment)
        if ev.zone == "top":
            margin_v = margin_v_top
        elif ev.zone == "lower_third":
            margin_v = max(margin_v_bottom, margin_v_lower_third)
        else:
            margin_v = margin_v_bottom

        primary_c = hex_to_ass_color(st.text_color, 1.0)
        secondary_c = primary_c
        outline_c = hex_to_ass_color(st.stroke_color, 1.0)
        if st.box_color is not None and st.box_alpha > 0.0:
            back_c = hex_to_ass_color(st.box_color, st.box_alpha)
            border_style = 3  # Opaque/translucent box in ASS
        else:
            back_c = "&H80000000"
            border_style = 1  # Outline + drop shadow

        style_key = (
            st.kind,
            ev.zone,
            st.alignment,
            st.font_name,
            font_px,
            primary_c,
            outline_c,
            back_c,
            border_style,
            st.stroke_width,
            st.bold,
            margin_v,
        )
        if style_key not in style_map:
            style_name = f"{st.kind}_{len(style_map) + 1}"
            style_map[style_key] = style_name
            bold_flag = -1 if st.bold else 0
            style_lines.append(
                f"Style: {style_name},{st.font_name},{font_px},{primary_c},{secondary_c},"
                f"{outline_c},{back_c},{bold_flag},0,0,0,100,100,0,0,{border_style},"
                f"{st.stroke_width},0,{ass_align},{margin_l},{margin_r},{margin_v},1"
            )
        style_name = style_map[style_key]

        tags: List[str] = []
        tags.append(f"\\an{ass_align}")
        if ev.fade_in_s > 0.0 or ev.fade_out_s > 0.0:
            in_ms = int(round(ev.fade_in_s * 1000.0))
            out_ms = int(round(ev.fade_out_s * 1000.0))
            tags.append(f"\\fad({in_ms},{out_ms})")
        if ev.anchor is not None or ev.zone == "custom":
            placed = resolve_placement(ev, w, h, aspect_ratio=ar)
            px_x, px_y = placed["pixel_anchor"]
            tags.append(f"\\pos({px_x},{px_y})")

        tag_prefix = "{" + "".join(tags) + "}" if tags else ""
        start_str = _format_ass_timestamp(ev.start_s)
        end_str = _format_ass_timestamp(ev.end_s)
        escaped_text = _escape_ass_text(ev.text)
        dialogue_lines.append(
            f"Dialogue: 0,{start_str},{end_str},{style_name},,0,0,0,,{tag_prefix}{escaped_text}"
        )

    if not style_lines:
        default_st = OverlayStyle.preset("subtitle")
        font_px = max(12, int(round(default_st.font_size_ratio * h)))
        style_lines.append(
            f"Style: Default,{default_st.font_name},{font_px},&H00FFFFFF,&H00FFFFFF,"
            f"&H00000000,&H73000000,0,0,0,0,100,100,0,0,3,2,0,2,{margin_l},{margin_r},{margin_v_bottom},1"
        )

    header = [
        "[Script Info]",
        f"Title: {track.title}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        *style_lines,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *dialogue_lines,
    ]
    return "\n".join(header) + "\n"


def parse_ass(ass_text: str) -> OverlayTrack:
    """Parse Advanced SubStation Alpha (.ass) text into an OverlayTrack."""
    cleaned = ass_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    width = 1920
    height = 1080
    title = "revideo overlay track"
    section = ""
    style_fields: List[str] = []
    event_fields: List[str] = []
    styles: Dict[str, Dict[str, Any]] = {}
    events: List[OverlayEvent] = []

    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue

        if section == "script info":
            if ":" in line:
                k, v = line.split(":", 1)
                key = k.strip().lower()
                val = v.strip()
                if key == "playresx" and val.isdigit():
                    width = int(val)
                elif key == "playresy" and val.isdigit():
                    height = int(val)
                elif key == "title" and val:
                    title = val

        elif section == "v4+ styles":
            if line.lower().startswith("format:"):
                style_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("style:"):
                parts = [p.strip() for p in line.split(":", 1)[1].split(",")]
                if style_fields and len(parts) >= len(style_fields):
                    row = dict(zip(style_fields, parts))
                else:
                    # Standard 23-column V4+ fallback
                    default_cols = [
                        "name", "fontname", "fontsize", "primarycolour", "secondarycolour",
                        "outlinecolour", "backcolour", "bold", "italic", "underline",
                        "strikeout", "scalex", "scaley", "spacing", "angle", "borderstyle",
                        "outline", "shadow", "alignment", "marginl", "marginr", "marginv", "encoding",
                    ]
                    row = dict(zip(default_cols, parts))
                name = row.get("name", "Default")
                styles[name] = row

        elif section == "events":
            if line.lower().startswith("format:"):
                event_fields = [f.strip().lower() for f in line.split(":", 1)[1].split(",")]
            elif line.lower().startswith("dialogue:"):
                body = line.split(":", 1)[1].lstrip()
                num_cols = len(event_fields) if event_fields else 10
                parts = body.split(",", maxsplit=num_cols - 1)
                if len(parts) < 10:
                    continue
                if event_fields and len(parts) == len(event_fields):
                    row = dict(zip(event_fields, parts))
                else:
                    row = {
                        "layer": parts[0],
                        "start": parts[1],
                        "end": parts[2],
                        "style": parts[3],
                        "name": parts[4],
                        "marginl": parts[5],
                        "marginr": parts[6],
                        "marginv": parts[7],
                        "effect": parts[8],
                        "text": parts[9],
                    }

                start_s = _parse_ass_timestamp(row["start"])
                end_s = max(start_s, _parse_ass_timestamp(row["end"]))
                style_name = row.get("style", "Default").strip()
                srow = styles.get(style_name, {})

                # Reconstruct OverlayStyle from ASS style row
                font_px = float(srow.get("fontsize", max(12, int(round(0.045 * height)))))
                font_size_ratio = max(0.01, min(0.5, round(font_px / float(max(1, height)), 4)))
                text_color, _ = ass_color_to_hex(srow.get("primarycolour", "&H00FFFFFF"))
                stroke_color, _ = ass_color_to_hex(srow.get("outlinecolour", "&H00000000"))
                back_color, back_alpha = ass_color_to_hex(srow.get("backcolour", "&H73000000"))
                border_style = int(float(srow.get("borderstyle", 3)))
                box_color = back_color if border_style == 3 and back_alpha > 0.0 else None
                box_alpha = back_alpha if box_color is not None else 0.0
                stroke_width = int(round(float(srow.get("outline", 2))))
                bold = str(srow.get("bold", "0")).strip() in ("-1", "1", "true", "True")
                numpad = int(float(srow.get("alignment", 2)))
                zone, alignment = _ass_numpad_to_zone_align(numpad)
                margin_v = int(float(srow.get("marginv", 0)))
                if zone == "bottom" and height > 0 and (margin_v / float(height)) >= 0.18:
                    zone = "lower_third"

                kind = "subtitle"
                lower_sname = style_name.lower()
                if "title" in lower_sname:
                    kind = "title_card"
                elif "callout" in lower_sname:
                    kind = "callout"

                raw_text = row["text"]
                fade_in_s = 0.0
                fade_out_s = 0.0
                anchor: Optional[Tuple[float, float]] = None

                # Parse override tags {...}
                tag_blocks = re.findall(r"\{([^}]*)\}", raw_text)
                for tb in tag_blocks:
                    fad_m = re.search(r"\\fad\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)", tb)
                    if fad_m:
                        fade_in_s = float(fad_m.group(1)) / 1000.0
                        fade_out_s = float(fad_m.group(2)) / 1000.0
                    an_m = re.search(r"\\an(\d)", tb)
                    if an_m:
                        t_zone, alignment = _ass_numpad_to_zone_align(int(an_m.group(1)))
                        if not (zone == "lower_third" and t_zone == "bottom"):
                            zone = t_zone
                    pos_m = re.search(r"\\pos\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)", tb)
                    if pos_m:
                        px_x = float(pos_m.group(1))
                        px_y = float(pos_m.group(2))
                        anchor = (round(px_x / float(max(1, width)), 4), round(px_y / float(max(1, height)), 4))
                        zone = "custom"

                clean_text = re.sub(r"\{[^}]*\}", "", raw_text)
                clean_text = clean_text.replace(r"\N", "\n").replace(r"\n", "\n").strip()

                events.append(
                    OverlayEvent(
                        text=clean_text,
                        start_s=round(start_s, 3),
                        end_s=round(end_s, 3),
                        fade_in_s=round(fade_in_s, 3),
                        fade_out_s=round(fade_out_s, 3),
                        zone=zone,
                        anchor=anchor,
                        style=OverlayStyle(
                            font_size_ratio=font_size_ratio,
                            text_color=text_color,
                            stroke_color=stroke_color,
                            stroke_width=stroke_width,
                            box_color=box_color,
                            box_alpha=box_alpha,
                            alignment=alignment,
                            kind=kind,
                            font_name=srow.get("fontname", "Sans"),
                            bold=bold,
                        ),
                        event_id=f"ass_{len(events) + 1}",
                    )
                )

    return OverlayTrack(
        events=events,
        width=width,
        height=height,
        aspect_ratio=infer_aspect_preset(width, height),
        title=title,
    )


def load_ass(path: Union[str, Path]) -> OverlayTrack:
    return parse_ass(Path(path).read_text(encoding="utf-8-sig"))


def save_ass(track: OverlayTrack, path: Union[str, Path], **kwargs: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(export_ass(track, **kwargs), encoding="utf-8")
    return out


def load_track(path: Union[str, Path]) -> OverlayTrack:
    """Auto-load an OverlayTrack from .json, .srt, or .ass by file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".json":
        return OverlayTrack.load_json(p)
    if ext == ".srt":
        return load_srt(p)
    if ext in (".ass", ".ssa"):
        return load_ass(p)
    raise ValueError(f"Unsupported overlay file extension: {ext!r} (expected .json, .srt, or .ass)")


# ---------------------------------------------------------------------------
# Heuristic Text-Band / Overlay-Region Analyzer
# ---------------------------------------------------------------------------

def _frame_to_gray_2d(frame: Any) -> Tuple[Any, int, int]:
    """Convert a PIL Image or NumPy BGR/RGB/gray array to a 2D float32 grayscale array (or nested list)."""
    if NUMPY_AVAILABLE:
        if PIL_AVAILABLE and isinstance(frame, Image.Image):
            arr = np.asarray(frame.convert("L"), dtype=np.float32)
            return arr, int(arr.shape[1]), int(arr.shape[0])
        arr = np.asarray(frame)
        if arr.ndim == 2:
            gray = arr.astype(np.float32)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            # Standard Rec.601 luma works reliably for both BGR and RGB contrast/brightness heuristics
            gray = (
                0.299 * arr[:, :, 2].astype(np.float32)
                + 0.587 * arr[:, :, 1].astype(np.float32)
                + 0.114 * arr[:, :, 0].astype(np.float32)
            )
        else:
            raise ValueError(f"Unsupported frame array shape: {arr.shape}")
        return gray, int(gray.shape[1]), int(gray.shape[0])

    # Pure Pillow fallback when NumPy is unavailable
    if PIL_AVAILABLE and isinstance(frame, Image.Image):
        gray_img = frame.convert("L")
        w, h = gray_img.size
        pixels = list(gray_img.tobytes())
        rows = [pixels[y * w : (y + 1) * w] for y in range(h)]
        return rows, w, h
    raise RuntimeError("Either numpy or Pillow is required to analyze frames.")


def analyze_frame_text_regions(
    frame: Any,
    edge_threshold: float = 28.0,
) -> Dict[str, Any]:
    """Analyze a single frame using high-contrast horizontal stroke/edge band heuristics.

    Inspects vertical bands (`top`, `center`, `lower_third`, `bottom`) for dense
    horizontal luminance transitions characteristic of rendered titles/subtitles.
    """
    gray, width, height = _frame_to_gray_2d(frame)
    band_metrics: Dict[str, Dict[str, Any]] = {}

    if NUMPY_AVAILABLE and isinstance(gray, np.ndarray):
        # Horizontal gradient captures vertical letter strokes; vertical gradient captures baselines/boxes
        gx = np.abs(np.diff(gray, axis=1))
        gy = np.abs(np.diff(gray, axis=0))
        min_h = min(gx.shape[0], gy.shape[0])
        min_w = min(gx.shape[1], gy.shape[1])
        gx_c = gx[:min_h, :min_w]
        gy_c = gy[:min_h, :min_w]

        # Focus on horizontal inner 84% to avoid frame border artifacts
        x0 = max(0, int(round(0.08 * min_w)))
        x1 = min(min_w, int(round(0.92 * min_w)))
        if x1 <= x0:
            x0, x1 = 0, min_w

        for zone, (y_min_n, y_max_n) in DETECTION_BANDS.items():
            y0 = max(0, int(round(y_min_n * min_h)))
            y1 = min(min_h, int(round(y_max_n * min_h)))
            if y1 <= y0:
                band_metrics[zone] = {
                    "score": 0.0,
                    "edge_density": 0.0,
                    "stroke_energy": 0.0,
                    "row_peak_density": 0.0,
                    "mean_luma": 128.0,
                    "luma_std": 0.0,
                    "y_min": y_min_n,
                    "y_max": y_max_n,
                }
                continue

            sub_gx = gx_c[y0:y1, x0:x1]
            sub_gy = gy_c[y0:y1, x0:x1]
            sub_gray = gray[y0:y1, x0:x1]

            strong_x = (sub_gx >= edge_threshold).astype(np.float32)
            strong_y = (sub_gy >= edge_threshold).astype(np.float32)
            row_x_density = strong_x.mean(axis=1)
            edge_density = float(strong_x.mean())
            row_peak = float(np.percentile(row_x_density, 90)) if row_x_density.size else 0.0
            stroke_energy = float((sub_gx.mean() * 0.7 + sub_gy.mean() * 0.3) / 255.0)
            mean_luma = float(sub_gray.mean())
            luma_std = float(sub_gray.std())

            # Combined score favors compact horizontal bands of high-contrast vertical strokes
            score = round(0.45 * row_peak + 0.35 * edge_density + 0.20 * stroke_energy, 5)
            band_metrics[zone] = {
                "score": score,
                "edge_density": round(edge_density, 5),
                "stroke_energy": round(stroke_energy, 5),
                "row_peak_density": round(row_peak, 5),
                "mean_luma": round(mean_luma, 2),
                "luma_std": round(luma_std, 2),
                "y_min": y_min_n,
                "y_max": y_max_n,
            }
    else:
        # Pure-Python fallback for environments without NumPy
        x0 = max(0, int(round(0.08 * (width - 1))))
        x1 = min(width - 1, int(round(0.92 * (width - 1))))
        for zone, (y_min_n, y_max_n) in DETECTION_BANDS.items():
            y0 = max(0, int(round(y_min_n * (height - 1))))
            y1 = min(height - 1, int(round(y_max_n * (height - 1))))
            row_densities: List[float] = []
            luma_sum = 0.0
            grad_sum = 0.0
            count = 0
            for y in range(y0, y1):
                row = gray[y]
                next_row = gray[y + 1]
                strong = 0
                row_n = max(1, x1 - x0)
                for x in range(x0, x1):
                    v = row[x]
                    gx_v = abs(row[x + 1] - v)
                    gy_v = abs(next_row[x] - v)
                    if gx_v >= edge_threshold:
                        strong += 1
                    grad_sum += 0.7 * gx_v + 0.3 * gy_v
                    luma_sum += v
                    count += 1
                row_densities.append(strong / float(row_n))
            edge_density = sum(row_densities) / float(max(1, len(row_densities)))
            sorted_d = sorted(row_densities)
            row_peak = sorted_d[int(0.9 * (len(sorted_d) - 1))] if sorted_d else 0.0
            stroke_energy = (grad_sum / float(max(1, count))) / 255.0
            mean_luma = luma_sum / float(max(1, count))
            score = round(0.45 * row_peak + 0.35 * edge_density + 0.20 * stroke_energy, 5)
            band_metrics[zone] = {
                "score": score,
                "edge_density": round(edge_density, 5),
                "stroke_energy": round(stroke_energy, 5),
                "row_peak_density": round(row_peak, 5),
                "mean_luma": round(mean_luma, 2),
                "luma_std": 0.0,
                "y_min": y_min_n,
                "y_max": y_max_n,
            }

    best_zone = max(band_metrics.items(), key=lambda kv: kv[1]["score"])[0]
    best_score = band_metrics[best_zone]["score"]
    if best_score < 0.015:
        best_zone = "bottom"

    dominant_luma = band_metrics[best_zone]["mean_luma"]
    theme = "light" if dominant_luma < 140.0 else "dark"

    return {
        "frame_width": width,
        "frame_height": height,
        "aspect_ratio": infer_aspect_preset(width, height),
        "recommended_zone": best_zone,
        "recommended_text_theme": theme,
        "zone_scores": band_metrics,
    }


def _sample_frames_from_media(
    media_path: Union[str, Path],
    num_samples: int = 8,
) -> List[Any]:
    """Sample evenly spaced frames from a video file or load a single image file."""
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    ext = path.suffix.lower()
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"}
    if ext in image_exts:
        if PIL_AVAILABLE:
            with Image.open(path) as img:
                return [img.convert("RGB").copy()]
        if CV2_AVAILABLE:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read image: {path}")
            return [img]
        raise RuntimeError("Neither Pillow nor OpenCV is installed to read image files.")

    # Video file: prefer OpenCV VideoCapture
    if CV2_AVAILABLE:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frames: List[Any] = []
            if total > 0:
                n = max(1, min(int(num_samples), total))
                indices = [int(round(i * (total - 1) / max(1, n - 1))) for i in range(n)] if n > 1 else [0]
                for idx in sorted(set(indices)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        frames.append(frame)
            else:
                # Fallback sequential read when frame count is unknown
                while len(frames) < max(1, int(num_samples)):
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    frames.append(frame)
            if frames:
                return frames
        finally:
            cap.release()

    # Fallback: extract keyframes via ffmpeg + Pillow
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and PIL_AVAILABLE:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_pattern = str(Path(tmpdir) / "frame_%03d.png")
            cmd = [
                ffmpeg_bin,
                "-v", "error",
                "-i", str(path),
                "-vf", f"fps=1,scale=iw:ih",
                "-frames:v", str(max(1, int(num_samples))),
                out_pattern,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            extracted = sorted(Path(tmpdir).glob("frame_*.png"))
            frames = []
            for fp in extracted:
                with Image.open(fp) as im:
                    frames.append(im.convert("RGB").copy())
            if frames:
                return frames

    raise RuntimeError(f"Unable to sample frames from {path} (cv2={CV2_AVAILABLE}, ffmpeg={bool(ffmpeg_bin)})")


def detect_text_regions(
    media_path: Union[str, Path, Sequence[Any]],
    num_samples: int = 8,
    edge_threshold: float = 28.0,
) -> Dict[str, Any]:
    """Inspect sampled keyframes from a video, image, or sequence of frames to
    estimate where a reference video places titles/subtitles and whether light
    or dark text styling fits best.
    """
    if isinstance(media_path, (str, Path)):
        frames = _sample_frames_from_media(media_path, num_samples=num_samples)
    elif isinstance(media_path, (list, tuple)):
        frames = list(media_path)
    else:
        # Single PIL Image or numpy array
        frames = [media_path]

    if not frames:
        raise ValueError("No frames available for text-region detection.")

    per_frame = [analyze_frame_text_regions(f, edge_threshold=edge_threshold) for f in frames]
    width = per_frame[0]["frame_width"]
    height = per_frame[0]["frame_height"]
    aspect_ratio = per_frame[0]["aspect_ratio"]

    agg_scores: Dict[str, Dict[str, Any]] = {}
    for zone, (y_min_n, y_max_n) in DETECTION_BANDS.items():
        scores = [r["zone_scores"][zone]["score"] for r in per_frame]
        densities = [r["zone_scores"][zone]["edge_density"] for r in per_frame]
        lumas = [r["zone_scores"][zone]["mean_luma"] for r in per_frame]
        mean_score = sum(scores) / float(len(scores))
        agg_scores[zone] = {
            "score": round(mean_score, 5),
            "max_score": round(max(scores), 5),
            "edge_density": round(sum(densities) / float(len(densities)), 5),
            "mean_luma": round(sum(lumas) / float(len(lumas)), 2),
            "has_text_band": mean_score >= 0.03,
            "y_min": y_min_n,
            "y_max": y_max_n,
        }

    ranked = sorted(agg_scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
    best_zone, best_info = ranked[0]
    if best_info["score"] < 0.015:
        best_zone = "bottom"
        best_info = agg_scores["bottom"]

    # Determine light vs dark text theme from background luminance of the dominant band
    dominant_luma = best_info["mean_luma"]
    theme = "light" if dominant_luma < 140.0 else "dark"
    if theme == "light":
        rec_style = {
            "text_color": "#FFFFFF",
            "stroke_color": "#000000",
            "box_color": "#000000",
            "box_alpha": 0.55,
        }
    else:
        rec_style = {
            "text_color": "#111111",
            "stroke_color": "#FFFFFF",
            "box_color": "#FFFFFF",
            "box_alpha": 0.70,
        }

    detected_bands = [
        {
            "zone": z,
            "y_min": info["y_min"],
            "y_max": info["y_max"],
            "confidence": round(min(1.0, info["score"] * 4.0), 4),
            "mean_luma": info["mean_luma"],
        }
        for z, info in ranked
        if info["has_text_band"]
    ]

    return {
        "frames_analyzed": len(frames),
        "frame_width": width,
        "frame_height": height,
        "aspect_ratio": aspect_ratio,
        "recommended_zone": best_zone,
        "recommended_text_theme": theme,
        "recommended_style": rec_style,
        "zone_scores": agg_scores,
        "detected_bands": detected_bands,
    }


# ---------------------------------------------------------------------------
# Pure-Python Pillow & OpenCV RGBA Overlay Renderer
# ---------------------------------------------------------------------------

def _candidate_system_fonts(bold: bool = False) -> List[str]:
    """Return existing system TrueType/OpenType font paths without hardcoded drive letters."""
    candidates: List[str] = []
    if bold:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
        ])
    candidates.extend([
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ])
    windir = os.environ.get("WINDIR")
    if windir:
        font_dir = Path(windir) / "Fonts"
        for fname in ("arialbd.ttf" if bold else "arial.ttf", "msyh.ttc", "segoeui.ttf"):
            candidates.append(str(font_dir / fname))
    return [p for p in candidates if Path(p).is_file()]


def _load_pil_font(style: OverlayStyle, font_px: int) -> Any:
    """Load a Pillow font, falling back hermetically to ImageFont.load_default()."""
    if not PIL_AVAILABLE:
        raise RuntimeError("Pillow is not installed.")
    size = max(10, int(font_px))

    if style.font_path:
        if Path(style.font_path).is_file():
            try:
                return ImageFont.truetype(style.font_path, size=size)
            except Exception:
                pass
        # Explicit missing/invalid font_path -> go directly to hermetic default font
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Older Pillow (<10.1) without size arg
            return ImageFont.load_default()

    for candidate in _candidate_system_fonts(bold=style.bold):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _measure_text_pil(draw: Any, text: str, font: Any, stroke_width: int = 0) -> Tuple[int, int]:
    """Measure rendered text width and height using Pillow textbbox."""
    if not text:
        bbox = draw.textbbox((0, 0), "Ay", font=font, stroke_width=stroke_width)
        return (0, max(1, int(bbox[3] - bbox[1])))
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return (max(0, int(bbox[2] - bbox[0])), max(1, int(bbox[3] - bbox[1])))


def wrap_text(
    text: str,
    max_width_px: int,
    measure_fn: Any,
) -> List[str]:
    """Wrap text into lines fitting within max_width_px while preserving explicit newlines."""
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: List[str] = []
    limit = max(20, int(max_width_px))

    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            lines.append("")
            continue
        words = stripped.split(" ")
        current = ""
        for word in words:
            if not current:
                if measure_fn(word)[0] <= limit:
                    current = word
                else:
                    # Character-level wrap for long unbroken tokens or CJK strings
                    buf = ""
                    for ch in word:
                        trial = buf + ch
                        if buf and measure_fn(trial)[0] > limit:
                            lines.append(buf)
                            buf = ch
                        else:
                            buf = trial
                    current = buf
            else:
                trial = f"{current} {word}"
                if measure_fn(trial)[0] <= limit:
                    current = trial
                else:
                    lines.append(current)
                    if measure_fn(word)[0] <= limit:
                        current = word
                    else:
                        buf = ""
                        for ch in word:
                            t2 = buf + ch
                            if buf and measure_fn(t2)[0] > limit:
                                lines.append(buf)
                                buf = ch
                            else:
                                buf = t2
                        current = buf
        if current:
            lines.append(current)

    return lines if lines else [""]


def _render_single_event_pil(
    base_rgba: Any,
    event: OverlayEvent,
    alpha: float,
    aspect_ratio: Optional[str] = None,
) -> None:
    """Composite a single OverlayEvent onto a PIL RGBA image in-place."""
    if alpha <= 0.0 or not event.text.strip():
        return

    w, h = base_rgba.size
    st = event.style
    placed = resolve_placement(event, w, h, aspect_ratio=aspect_ratio)
    safe_rect = placed["safe_rect"]
    safe_w = max(1, safe_rect[2] - safe_rect[0])
    font_ref_h = h if w >= h else int(round(w * 1.05))
    font_px = max(10, int(round(st.font_size_ratio * font_ref_h)))
    font = _load_pil_font(st, font_px)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    max_text_w = max(40, int(round(safe_w * st.max_width_ratio)) - 2 * st.padding_x)
    lines = wrap_text(
        event.text,
        max_text_w,
        lambda s: _measure_text_pil(draw, s, font, stroke_width=st.stroke_width),
    )

    line_sizes = [_measure_text_pil(draw, ln, font, stroke_width=st.stroke_width) for ln in lines]
    text_block_w = max((sz[0] for sz in line_sizes), default=0)
    line_h = max((sz[1] for sz in line_sizes), default=font_px)
    step_y = max(line_h, int(round(line_h * st.line_spacing)))
    text_block_h = line_h + step_y * max(0, len(lines) - 1)

    box_w = text_block_w + 2 * st.padding_x
    box_h = text_block_h + 2 * st.padding_y
    x0, y0, x1, y1 = clamp_box_to_safe_rect(
        box_w=box_w,
        box_h=box_h,
        anchor_px=placed["pixel_anchor"],
        alignment=st.alignment,
        zone=event.zone,
        safe_rect=safe_rect,
    )

    # Draw semi-transparent pill/box background
    if st.box_color is not None and st.box_alpha > 0.0:
        box_rgba = parse_color(st.box_color, alpha_override=st.box_alpha * alpha)
        radius = max(0, min(st.box_radius, (x1 - x0) // 2, (y1 - y0) // 2))
        if hasattr(draw, "rounded_rectangle") and radius > 0:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=box_rgba)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=box_rgba)

    text_rgba = parse_color(st.text_color, alpha_override=alpha)
    stroke_rgba = parse_color(st.stroke_color, alpha_override=alpha)

    curr_y = y0 + st.padding_y
    inner_w = max(1, (x1 - x0) - 2 * st.padding_x)
    for ln, (lw, _lh) in zip(lines, line_sizes):
        if st.alignment == "left":
            tx = x0 + st.padding_x
        elif st.alignment == "right":
            tx = x0 + st.padding_x + max(0, inner_w - lw)
        else:
            tx = x0 + st.padding_x + max(0, (inner_w - lw) // 2)
        draw.text(
            (tx, curr_y),
            ln,
            font=font,
            fill=text_rgba,
            stroke_width=st.stroke_width,
            stroke_fill=stroke_rgba if st.stroke_width > 0 else None,
        )
        curr_y += step_y

    base_rgba.alpha_composite(overlay)


def _render_single_event_opencv(
    frame_bgr: Any,
    event: OverlayEvent,
    alpha: float,
    aspect_ratio: Optional[str] = None,
) -> Any:
    """Fallback OpenCV + NumPy alpha-blended renderer (for Pillow-less environments)."""
    if not (CV2_AVAILABLE and NUMPY_AVAILABLE):
        raise RuntimeError("OpenCV and NumPy are required for the opencv rendering backend.")
    if alpha <= 0.0 or not event.text.strip():
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    st = event.style
    placed = resolve_placement(event, w, h, aspect_ratio=aspect_ratio)
    safe_rect = placed["safe_rect"]
    safe_w = max(1, safe_rect[2] - safe_rect[0])

    font_face = cv2.FONT_HERSHEY_DUPLEX if st.bold else cv2.FONT_HERSHEY_SIMPLEX
    font_ref_h = h if w >= h else int(round(w * 1.05))
    font_px = max(12, int(round(st.font_size_ratio * font_ref_h)))
    font_scale = max(0.35, font_px / 30.0)
    thickness = max(1, int(round(font_scale * (2.2 if st.bold else 1.5))))

    def _measure_cv(s: str) -> Tuple[int, int]:
        (tw, th), baseline = cv2.getTextSize(s or "Ay", font_face, font_scale, thickness)
        return (int(tw), int(th + baseline))

    max_text_w = max(40, int(round(safe_w * st.max_width_ratio)) - 2 * st.padding_x)
    lines = wrap_text(event.text, max_text_w, _measure_cv)
    line_sizes = [_measure_cv(ln) for ln in lines]
    text_block_w = max((sz[0] for sz in line_sizes), default=0)
    line_h = max((sz[1] for sz in line_sizes), default=font_px)
    step_y = max(line_h, int(round(line_h * st.line_spacing)))
    text_block_h = line_h + step_y * max(0, len(lines) - 1)

    box_w = text_block_w + 2 * st.padding_x
    box_h = text_block_h + 2 * st.padding_y
    x0, y0, x1, y1 = clamp_box_to_safe_rect(
        box_w=box_w,
        box_h=box_h,
        anchor_px=placed["pixel_anchor"],
        alignment=st.alignment,
        zone=event.zone,
        safe_rect=safe_rect,
    )

    out = frame_bgr.copy()
    has_alpha = out.ndim == 3 and out.shape[2] == 4
    rgb_view = out[:, :, :3]

    # Blend translucent background box
    if st.box_color is not None and st.box_alpha > 0.0:
        br, bg, bb, _ = parse_color(st.box_color)
        box_layer = rgb_view.copy()
        cv2.rectangle(box_layer, (x0, y0), (x1, y1), (bb, bg, br), thickness=-1)
        eff_box_a = max(0.0, min(1.0, st.box_alpha * alpha))
        rgb_view = cv2.addWeighted(box_layer, eff_box_a, rgb_view, 1.0 - eff_box_a, 0.0)

    # Blend outlined text
    text_layer = rgb_view.copy()
    tr, tg, tb, _ = parse_color(st.text_color)
    sr, sg, sb, _ = parse_color(st.stroke_color)
    inner_w = max(1, (x1 - x0) - 2 * st.padding_x)
    curr_y = y0 + st.padding_y + int(round(line_h * 0.78))

    for ln, (lw, _lh) in zip(lines, line_sizes):
        if st.alignment == "left":
            tx = x0 + st.padding_x
        elif st.alignment == "right":
            tx = x0 + st.padding_x + max(0, inner_w - lw)
        else:
            tx = x0 + st.padding_x + max(0, (inner_w - lw) // 2)
        if st.stroke_width > 0:
            cv2.putText(
                text_layer,
                ln,
                (tx, curr_y),
                font_face,
                font_scale,
                (sb, sg, sr),
                thickness=thickness + 2 * st.stroke_width,
                lineType=cv2.LINE_AA,
            )
        cv2.putText(
            text_layer,
            ln,
            (tx, curr_y),
            font_face,
            font_scale,
            (tb, tg, tr),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
        curr_y += step_y

    eff_text_a = max(0.0, min(1.0, alpha))
    blended = cv2.addWeighted(text_layer, eff_text_a, rgb_view, 1.0 - eff_text_a, 0.0)
    if has_alpha:
        out[:, :, :3] = blended
        return out
    return blended


def render_overlay_on_frame(
    frame: Any,
    overlays: Union[OverlayTrack, OverlayEvent, Sequence[OverlayEvent]],
    t_s: Optional[float] = None,
    aspect_ratio: Optional[str] = None,
    backend: str = "auto",
) -> Any:
    """Render one or more overlay events onto a PIL Image or NumPy BGR/RGB frame.

    Parameters
    ----------
    frame:
        Either a `PIL.Image.Image` or a `numpy.ndarray` (H, W, 3 or 4).
        The returned object preserves the input type and channel format.
    overlays:
        An `OverlayTrack`, a single `OverlayEvent`, or a sequence of `OverlayEvent`.
    t_s:
        Optional timestamp in seconds. When provided, only events active at `t_s`
        are rendered, with smooth fade-in/fade-out alpha applied. When `None`,
        all provided events are rendered at full opacity (alpha=1.0).
    aspect_ratio:
        Optional aspect preset override ('16:9', '9:16', '1:1').
    backend:
        'auto' (prefers Pillow when available, falls back to OpenCV), 'pillow', or 'opencv'.
    """
    if isinstance(overlays, OverlayTrack):
        events = overlays.sorted_events()
        ar = aspect_ratio or overlays.aspect_ratio
    elif isinstance(overlays, OverlayEvent):
        events = [overlays]
        ar = aspect_ratio
    else:
        events = list(overlays)
        ar = aspect_ratio

    active: List[Tuple[OverlayEvent, float]] = []
    for ev in events:
        if t_s is None:
            active.append((ev, 1.0))
        else:
            a = ev.alpha_at(t_s)
            if a > 0.0:
                active.append((ev, a))

    is_pil_input = PIL_AVAILABLE and isinstance(frame, Image.Image)
    is_np_input = NUMPY_AVAILABLE and isinstance(frame, np.ndarray)
    if not (is_pil_input or is_np_input):
        raise TypeError("frame must be a PIL.Image.Image or a numpy.ndarray")

    chosen = backend.lower()
    if chosen == "auto":
        chosen = "pillow" if PIL_AVAILABLE else "opencv"
    if chosen not in ("pillow", "opencv"):
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'auto', 'pillow', or 'opencv')")

    if not active:
        return frame.copy()

    if chosen == "pillow":
        if not PIL_AVAILABLE:
            raise RuntimeError("Pillow backend requested, but Pillow is not installed.")
        if is_pil_input:
            orig_mode = frame.mode
            canvas = frame.convert("RGBA")
            for ev, a in active:
                _render_single_event_pil(canvas, ev, a, aspect_ratio=ar)
            return canvas if orig_mode == "RGBA" else canvas.convert(orig_mode)
        else:
            # NumPy array assumed BGR/BGRA (OpenCV convention)
            arr = frame
            if arr.ndim == 3 and arr.shape[2] == 4:
                rgba_arr = arr[:, :, [2, 1, 0, 3]]
                canvas = Image.fromarray(rgba_arr, mode="RGBA")
                for ev, a in active:
                    _render_single_event_pil(canvas, ev, a, aspect_ratio=ar)
                out_rgba = np.asarray(canvas)
                return out_rgba[:, :, [2, 1, 0, 3]].copy()
            elif arr.ndim == 3 and arr.shape[2] == 3:
                rgb_arr = arr[:, :, ::-1]
                canvas = Image.fromarray(rgb_arr, mode="RGB").convert("RGBA")
                for ev, a in active:
                    _render_single_event_pil(canvas, ev, a, aspect_ratio=ar)
                out_rgb = np.asarray(canvas.convert("RGB"))
                return out_rgb[:, :, ::-1].copy()
            raise ValueError(f"Unsupported numpy frame shape: {arr.shape}")

    # OpenCV backend
    if is_pil_input:
        if not (CV2_AVAILABLE and NUMPY_AVAILABLE):
            raise RuntimeError("OpenCV backend requested, but cv2/numpy are not installed.")
        orig_mode = frame.mode
        rgb = np.asarray(frame.convert("RGB"))
        bgr = rgb[:, :, ::-1].copy()
        for ev, a in active:
            bgr = _render_single_event_opencv(bgr, ev, a, aspect_ratio=ar)
        out_img = Image.fromarray(bgr[:, :, ::-1], mode="RGB")
        return out_img if orig_mode == "RGB" else out_img.convert(orig_mode)

    out_bgr = frame.copy()
    for ev, a in active:
        out_bgr = _render_single_event_opencv(out_bgr, ev, a, aspect_ratio=ar)
    return out_bgr


def composite_overlays_on_video(
    input_video: Union[str, Path],
    output_video: Union[str, Path],
    track: OverlayTrack,
    aspect_ratio: Optional[str] = None,
    backend: str = "auto",
    fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Composite an OverlayTrack onto a video file frame-by-frame.

    Uses OpenCV VideoCapture/VideoWriter and, if `ffmpeg` is available and the
    input has an audio track, remuxes audio cleanly into the output video.
    """
    in_path = Path(input_video)
    out_path = Path(output_video)
    if not in_path.exists():
        raise FileNotFoundError(f"Input video not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not CV2_AVAILABLE:
        raise RuntimeError("OpenCV (cv2) is required for composite_overlays_on_video.")

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {in_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or track.width)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or track.height)
    src_fps = float(fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0.0 or math.isnan(src_fps):
        src_fps = 30.0
    ar = aspect_ratio or infer_aspect_preset(width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    tmp_video = out_path.with_suffix(".tmp_overlay.mp4")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, src_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for: {tmp_video}")

    frames_processed = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t_s = frames_processed / src_fps
            rendered = render_overlay_on_frame(
                frame,
                track,
                t_s=t_s,
                aspect_ratio=ar,
                backend=backend,
            )
            writer.write(rendered)
            frames_processed += 1
    finally:
        cap.release()
        writer.release()

    # Preserve input audio if ffmpeg is available
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v", "error",
            "-i", str(tmp_video),
            "-i", str(in_path),
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:v", "copy",
            "-c:a", "copy",
            "-shortest",
            str(out_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and out_path.exists():
            tmp_video.unlink(missing_ok=True)
        else:
            shutil.move(str(tmp_video), str(out_path))
    else:
        shutil.move(str(tmp_video), str(out_path))

    return {
        "output_path": str(out_path),
        "frames_processed": frames_processed,
        "width": width,
        "height": height,
        "fps": round(src_fps, 4),
        "aspect_ratio": ar,
        "events_count": len(track.events),
    }


# ---------------------------------------------------------------------------
# FFmpeg Subtitle / Overlay Filter Builder
# ---------------------------------------------------------------------------

def _escape_ffmpeg_filter_path(path: Union[str, Path]) -> str:
    """Escape a file path for use inside an FFmpeg filter argument."""
    s = str(path).replace("\\", "/")
    s = s.replace(":", r"\:").replace("'", r"\'")
    return s


def _escape_drawtext_value(text: str) -> str:
    """Escape text for FFmpeg drawtext filter."""
    s = text.replace("\\", r"\\")
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    s = s.replace("%", r"\%")
    s = s.replace(";", r"\;")
    s = s.replace("\r\n", "\n").replace("\n", r"\n")
    return s


def _build_drawtext_alpha_expr(ev: OverlayEvent) -> str:
    """Build an FFmpeg drawtext alpha expression matching compute_fade_alpha()."""
    if ev.fade_in_s <= 0.0 and ev.fade_out_s <= 0.0:
        return "1"
    s = f"{ev.start_s:.3f}"
    e = f"{ev.end_s:.3f}"
    fi = f"{ev.fade_in_s:.3f}"
    fo = f"{ev.fade_out_s:.3f}"
    if ev.fade_in_s > 0.0 and ev.fade_out_s > 0.0:
        return (
            f"if(lt(t,{s}+{fi}),(t-{s})/{fi},"
            f"if(gt(t,{e}-{fo}),({e}-t)/{fo},1))"
        )
    if ev.fade_in_s > 0.0:
        return f"if(lt(t,{s}+{fi}),(t-{s})/{fi},1)"
    return f"if(gt(t,{e}-{fo}),({e}-t)/{fo},1)"


def build_ffmpeg_overlay_filter(
    track: OverlayTrack,
    width: Optional[int] = None,
    height: Optional[int] = None,
    mode: str = "ass",
    ass_path: Optional[Union[str, Path]] = None,
    aspect_ratio: Optional[str] = None,
    write_ass: bool = False,
) -> str:
    """Build an FFmpeg video filter string for ASS burn-in or drawtext chains.

    Parameters
    ----------
    track:
        The OverlayTrack to render.
    width, height:
        Target video dimensions (defaults to track.width / track.height).
    mode:
        'ass' for `ass=<escaped_path>` burn-in, or 'drawtext' for a chained
        `drawtext=...` filter graph.
    ass_path:
        Path to the .ass file when mode='ass'. If `write_ass=True`, exports the
        track to `ass_path` automatically.
    aspect_ratio:
        Optional aspect preset ('16:9', '9:16', '1:1').
    write_ass:
        When True and mode='ass' with ass_path provided, writes the .ass file.
    """
    w = int(width or track.width)
    h = int(height or track.height)
    ar = aspect_ratio or track.aspect_ratio or infer_aspect_preset(w, h)

    if mode == "ass":
        if ass_path is None:
            raise ValueError("ass_path is required when mode='ass'")
        if write_ass:
            save_ass(track, ass_path, width=w, height=h, aspect_ratio=ar)
        escaped = _escape_ffmpeg_filter_path(ass_path)
        return f"ass='{escaped}'"

    if mode != "drawtext":
        raise ValueError(f"Unsupported FFmpeg filter mode: {mode!r} (expected 'ass' or 'drawtext')")

    chains: List[str] = []
    for ev in track.sorted_events():
        st = ev.style
        placed = resolve_placement(ev, w, h, aspect_ratio=ar)
        sx0, sy0, sx1, sy1 = placed["safe_rect"]
        ax, ay = placed["pixel_anchor"]
        font_px = max(10, int(round(st.font_size_ratio * h)))

        if st.alignment == "left":
            x_expr = f"max({sx0},min({sx1}-text_w,{ax}))"
        elif st.alignment == "right":
            x_expr = f"max({sx0},min({sx1}-text_w,{ax}-text_w))"
        else:
            x_expr = f"max({sx0},min({sx1}-text_w,{ax}-text_w/2))"

        if ev.zone == "top":
            y_expr = f"max({sy0},min({sy1}-text_h,{ay}))"
        elif ev.zone == "bottom":
            y_expr = f"max({sy0},min({sy1}-text_h,{ay}-text_h))"
        else:
            y_expr = f"max({sy0},min({sy1}-text_h,{ay}-text_h/2))"

        tr, tg, tb, _ = parse_color(st.text_color)
        sr, sg, sb, _ = parse_color(st.stroke_color)
        font_color = f"0x{tr:02X}{tg:02X}{tb:02X}"
        border_color = f"0x{sr:02X}{sg:02X}{sb:02X}"

        params = [
            f"text='{_escape_drawtext_value(ev.text)}'",
            f"fontsize={font_px}",
            f"fontcolor={font_color}",
            f"borderw={st.stroke_width}",
            f"bordercolor={border_color}",
            f"x='{x_expr}'",
            f"y='{y_expr}'",
            f"enable='between(t,{ev.start_s:.3f},{ev.end_s:.3f})'",
            f"alpha='{_build_drawtext_alpha_expr(ev)}'",
        ]
        if st.font_path:
            params.append(f"fontfile='{_escape_ffmpeg_filter_path(st.font_path)}'")
        if st.box_color is not None and st.box_alpha > 0.0:
            br, bg, bb, _ = parse_color(st.box_color)
            params.append("box=1")
            params.append(f"boxcolor=0x{br:02X}{bg:02X}{bb:02X}@{st.box_alpha:.2f}")
            params.append(f"boxborderw={st.padding_y}")

        chains.append("drawtext=" + ":".join(params))

    return ",".join(chains) if chains else "null"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="overlay_replicator.py",
        description="Model, parse, analyze, export, and render subtitles, title cards, and text overlays.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # export-ass
    p_ass = sub.add_parser("export-ass", help="Export overlay track (.json/.srt/.ass) to ASS format.")
    p_ass.add_argument("--input", required=True, help="Input overlay file (.json, .srt, or .ass).")
    p_ass.add_argument("--output", required=True, help="Output .ass file path.")
    p_ass.add_argument("--width", type=int, default=None, help="Override PlayResX width.")
    p_ass.add_argument("--height", type=int, default=None, help="Override PlayResY height.")
    p_ass.add_argument("--aspect", choices=VALID_ASPECT_RATIOS, default=None, help="Safe-zone aspect preset.")

    # export-srt
    p_srt = sub.add_parser("export-srt", help="Export overlay track (.json/.ass/.srt) to SRT format.")
    p_srt.add_argument("--input", required=True, help="Input overlay file (.json, .ass, or .srt).")
    p_srt.add_argument("--output", required=True, help="Output .srt file path.")

    # detect-regions
    p_det = sub.add_parser("detect-regions", help="Detect reference text/subtitle bands in a video or image.")
    p_det.add_argument("--media", required=True, help="Input video or image path.")
    p_det.add_argument("--samples", type=int, default=8, help="Number of keyframes to sample (default: 8).")
    p_det.add_argument("--output", default=None, help="Optional JSON output file path.")

    # render
    p_ren = sub.add_parser("render", help="Render overlays onto a video or single image frame.")
    p_ren.add_argument("--input", required=True, help="Input video or image path.")
    p_ren.add_argument("--overlays", required=True, help="Overlay track file (.json, .srt, or .ass).")
    p_ren.add_argument("--output", required=True, help="Output video or image path.")
    p_ren.add_argument("--time", type=float, default=None, help="Timestamp (s) for single-image rendering.")
    p_ren.add_argument("--aspect", choices=VALID_ASPECT_RATIOS, default=None, help="Safe-zone aspect preset.")
    p_ren.add_argument("--backend", choices=("auto", "pillow", "opencv"), default="auto", help="Rendering backend.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "export-ass":
        track = load_track(args.input)
        out_path = save_ass(
            track,
            args.output,
            width=args.width,
            height=args.height,
            aspect_ratio=args.aspect,
        )
        print(json.dumps({"status": "ok", "command": "export-ass", "output": str(out_path), "events": len(track.events)}))
        return 0

    if args.command == "export-srt":
        track = load_track(args.input)
        out_path = save_srt(track, args.output)
        print(json.dumps({"status": "ok", "command": "export-srt", "output": str(out_path), "events": len(track.events)}))
        return 0

    if args.command == "detect-regions":
        report = detect_text_regions(args.media, num_samples=args.samples)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.command == "render":
        track = load_track(args.overlays)
        in_path = Path(args.input)
        out_path = Path(args.output)
        image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        if in_path.suffix.lower() in image_exts:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if PIL_AVAILABLE and args.backend != "opencv":
                with Image.open(in_path) as img:
                    rendered = render_overlay_on_frame(
                        img.convert("RGB"),
                        track,
                        t_s=args.time,
                        aspect_ratio=args.aspect,
                        backend=args.backend,
                    )
                    rendered.save(out_path)
                    w, h = rendered.size
            elif CV2_AVAILABLE:
                frame = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
                if frame is None:
                    raise RuntimeError(f"Failed to read image: {in_path}")
                rendered = render_overlay_on_frame(
                    frame,
                    track,
                    t_s=args.time,
                    aspect_ratio=args.aspect,
                    backend=args.backend,
                )
                cv2.imwrite(str(out_path), rendered)
                h, w = rendered.shape[:2]
            else:
                raise RuntimeError("Neither Pillow nor OpenCV is available to render images.")
            print(json.dumps({"status": "ok", "command": "render", "mode": "image", "output": str(out_path), "width": w, "height": h}))
            return 0

        summary = composite_overlays_on_video(
            in_path,
            out_path,
            track,
            aspect_ratio=args.aspect,
            backend=args.backend,
        )
        print(json.dumps({"status": "ok", "command": "render", "mode": "video", **summary}))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
