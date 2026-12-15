"""smart_reference.py - 参考片目标特征推导 (M2)"""

from fractions import Fraction
from typing import Any, Dict, List, Optional

from scripts.material_index import classify_orientation, compute_aspect_ratio


def derive_targets(
    events: Dict[str, Any],
    reference_video: Optional[str] = None,
    manual_labels: Optional[Dict[str, Any]] = None,
    contracts: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """从参考片事件表（及可选契约/手工标注）推导各个镜头槽位的目标特征画像。"""
    targets = []
    shots = events.get("shots", [])
    raw_fps = events.get("fps_str") or events.get("fps") or 30.0
    try:
        fps = float(Fraction(str(raw_fps)))
        if fps <= 0:
            fps = 30.0
    except Exception:
        fps = 30.0

    size = events.get("size")
    ref_width = size[0] if isinstance(size, (list, tuple)) and len(size) >= 2 else None
    ref_height = size[1] if isinstance(size, (list, tuple)) and len(size) >= 2 else None
    default_orientation = classify_orientation(ref_width, ref_height)
    default_aspect = compute_aspect_ratio(ref_width, ref_height)

    contract_by_id: Dict[Any, Dict[str, Any]] = {}
    raw_contracts = contracts if contracts is not None else events.get("contracts")
    if isinstance(raw_contracts, list):
        for item in raw_contracts:
            c_dict = item.to_dict() if hasattr(item, "to_dict") else (item if isinstance(item, dict) else None)
            if c_dict and "id" in c_dict:
                contract_by_id[c_dict["id"]] = c_dict

    labels_map = manual_labels if isinstance(manual_labels, dict) else {}

    for shot in shots:
        sid = shot.get("id")
        start = int(shot.get("start", 0))
        end = int(shot.get("end", 0))
        dur_frames = max(0, end - start)
        dur_sec = round(dur_frames / fps, 4) if dur_frames > 0 else 0.0

        c_dict = contract_by_id.get(sid, {})
        manual = labels_map.get(sid) or labels_map.get(str(sid)) or {}
        if not isinstance(manual, dict):
            manual = {}

        visual_style = c_dict.get("visual_style") if isinstance(c_dict.get("visual_style"), dict) else {}
        target_orientation = (
            manual.get("target_orientation")
            or shot.get("target_orientation")
            or visual_style.get("orientation")
            or default_orientation
        )
        target_aspect = (
            manual.get("target_aspect_ratio")
            or shot.get("target_aspect_ratio")
            or visual_style.get("aspect_ratio")
            or default_aspect
        )
        target_scene = (
            manual.get("target_scene")
            or shot.get("target_scene")
            or shot.get("scene")
            or c_dict.get("scene_type")
        )
        target_direction = (
            manual.get("target_direction")
            or shot.get("target_direction")
            or c_dict.get("camera_motion")
        )
        subject = manual.get("subject") or shot.get("subject") or c_dict.get("subject")
        action = manual.get("action") or shot.get("action") or c_dict.get("action")
        framing = manual.get("framing") or shot.get("framing") or c_dict.get("framing")
        visual_tags = list(
            manual.get("visual_tags")
            or shot.get("visual_tags")
            or visual_style.get("tags")
            or []
        )
        has_structured = bool(c_dict or manual or target_scene or subject or action)

        target = {
            "shot_id": sid,
            "duration_frames": dur_frames,
            "duration_seconds": dur_sec,
            "role": manual.get("role") or shot.get("role") or c_dict.get("narrative_role") or "unknown",
            "target_scale": shot.get("scale_ref", "unknown"),
            "target_motion": target_direction or "unknown",
            "target_direction": target_direction,
            "target_energy": float(manual.get("target_energy", shot.get("target_energy", 0.5))),
            "target_orientation": target_orientation,
            "target_aspect_ratio": target_aspect,
            "target_scene": target_scene,
            "subject": subject,
            "action": action,
            "camera_motion": c_dict.get("camera_motion") or manual.get("camera_motion") or shot.get("camera_motion"),
            "framing": framing,
            "visual_tags": visual_tags,
            "notes": manual.get("notes") or shot.get("notes") or c_dict.get("notes") or "",
            "needs_review": not has_structured,
        }
        targets.append(target)
    return targets
