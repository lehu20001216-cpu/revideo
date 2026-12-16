"""material_index.py - 素材批量发现、ffprobe/ffmpeg解帧与真实视听特征抽取 (M1)"""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path
import numpy as np
from typing import Any, Dict, List, Optional

CURRENT_SCHEMA_VERSION = 1
SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
_PRESERVED_FEATURE_FIELDS = (
    "subject", "action", "actions", "action_tags",
    "camera_motion", "dominant_scene", "scene_tags",
    "start_pose", "end_pose", "subject_position",
    "visual_tags", "framing", "motion_type",
    "motion_level", "color_mood", "color_palette",
    "sharpness", "contrast",
)
_PRESERVED_TOP_LEVEL_FIELDS = (
    "semantic_segments", "semantic_scope", "semantic_verified", "transition_anchors",
    "visual_tags", "framing", "motion_level", "color_mood", "color_palette", "visual_stats",
)


def classify_orientation(width: Optional[int], height: Optional[int]) -> str:
    """根据宽高判定画面方向：landscape / portrait / square / unknown。"""
    try:
        w = int(width) if width is not None else 0
        h = int(height) if height is not None else 0
    except (TypeError, ValueError):
        return "unknown"
    if w <= 0 or h <= 0:
        return "unknown"
    ratio = w / float(h)
    if ratio > 1.05:
        return "landscape"
    if ratio < 0.95:
        return "portrait"
    return "square"


def compute_aspect_ratio(width: Optional[int], height: Optional[int]) -> Optional[float]:
    """计算宽高比（保留 4 位小数）；无效尺寸返回 None。"""
    try:
        w = int(width) if width is not None else 0
        h = int(height) if height is not None else 0
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return round(w / float(h), 4)


def compute_source_fingerprint(path: str) -> str:
    """计算素材文件的快速指纹（文件大小 + mtime_ns + 首尾64KB内容），检测素材是否被替换或篡改。"""
    try:
        stat = os.stat(path)
        h = hashlib.sha256()
        h.update(f"{stat.st_size}_{stat.st_mtime_ns}".encode("utf-8"))
        with open(path, "rb") as f:
            head = f.read(65536)
            h.update(head)
            if stat.st_size > 65536:
                f.seek(max(0, stat.st_size - 65536))
                tail = f.read(65536)
                h.update(tail)
        return h.hexdigest()
    except Exception:
        return ""


def discover_assets(root: str) -> List[str]:
    """按路径字典序递归发现常见视频格式，不跟随目录符号链接。"""
    found = []
    root_path = Path(root).resolve()
    if not root_path.exists():
        return []

    for p in sorted(root_path.rglob("*")):
        if p.is_file() and not p.is_symlink():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(str(p))
    return sorted(found)


def probe_asset(path: str) -> Dict[str, Any]:
    """通过 ffprobe 获取视频时长、编码、帧率与分辨率。"""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration,codec_name:format=duration,size",
        "-of", "json",
        path
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        meta = json.loads(res.stdout)
    except Exception as e:
        return {"error": f"ffprobe_failed: {str(e)}", "valid": False}

    streams = meta.get("streams", [])
    if not streams:
        return {"error": "no_video_stream", "valid": False}

    s = streams[0]
    fmt = meta.get("format", {})
    dur_str = s.get("duration") or fmt.get("duration")
    duration = float(dur_str) if dur_str else 0.0

    return {
        "valid": True,
        "width": s.get("width"),
        "height": s.get("height"),
        "fps_str": s.get("r_frame_rate", "30/1"),
        "codec": s.get("codec_name", "unknown"),
        "duration_seconds": duration,
        "size_bytes": int(fmt.get("size", 0))
    }


def sample_asset(path: str, sample_fps: int = 8, target_w: int = 160, target_h: int = 90) -> List[Dict[str, Any]]:
    """分块读取 FFmpeg 灰度帧，避免把长视频全部像素加载到内存。

    基于半屏差分的方向只是一种 screen-motion 代理信号，不等于 camera_motion。
    """
    if min(sample_fps, target_w, target_h) <= 0:
        raise ValueError("采样帧率与图像尺寸必须大于 0")
    frame_size = target_w * target_h
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", f"fps={sample_fps},scale={target_w}:{target_h},format=gray",
        "-f", "rawvideo", "-"
    ]
    proc = None
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        samples = []
        prev_frame = None
        while True:
            chunk = proc.stdout.read(frame_size)
            if not chunk:
                break
            if len(chunk) != frame_size:
                break
            frame = np.frombuffer(chunk, dtype=np.uint8).reshape(
                (target_h, target_w)
            ).astype(np.int16)
            avg_lum = float(np.mean(frame)) / 255.0
            motion = 0.0
            direction = "static"
            if prev_frame is not None:
                diffs = np.abs(frame - prev_frame)
                motion = float(np.mean(diffs)) / 255.0
                if motion > 0.02:
                    left_diff = float(diffs[:, :target_w // 2].sum())
                    right_diff = float(diffs[:, target_w // 2:].sum())
                    if left_diff > right_diff * 1.25:
                        direction = "right_to_left"
                    elif right_diff > left_diff * 1.25:
                        direction = "left_to_right"
                    else:
                        direction = "pan"
            prev_frame = frame
            samples.append({
                "timestamp": round((len(samples)) / float(sample_fps), 3),
                "luminance": round(avg_lum, 3),
                "motion": round(motion, 3),
                "direction": direction
            })
        if proc.wait() != 0:
            return []
        return samples
    except Exception:
        if proc is not None:
            proc.kill()
            proc.wait()
        return []
    finally:
        if proc is not None and proc.stdout is not None:
            proc.stdout.close()


def extract_features(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """根据真实采样切片聚合素材的特征标签（亮度、运动强度、优势动向与能量曲线）。"""
    if not frames:
        return {
            "motion_intensity": 0.0,
            "motion_direction": "unknown",
            "dominant_direction": "unknown",
            "brightness": 0.0,
            "energy_curve": [],
            "needs_review": True
        }

    lums = [f["luminance"] for f in frames if "luminance" in f]
    motions = [f["motion"] for f in frames if "motion" in f]
    directions = [f["direction"] for f in frames if "direction" in f and f["direction"] != "static"]

    avg_lum = sum(lums) / len(lums) if lums else 0.5
    avg_motion = sum(motions) / len(motions) if motions else 0.0
    
    # 统计出现次数最多的非静止动向
    dom_dir = "static"
    if directions:
        from collections import Counter
        dom_dir = Counter(directions).most_common(1)[0][0]

    # 能量曲线由亮度和运动共同决定
    energy_curve = [round(l * m * 2.0, 3) for l, m in zip(lums, motions)]

    return {
        "motion_intensity": round(avg_motion, 3),
        "motion_direction": dom_dir,
        "dominant_direction": dom_dir,
        "brightness": round(avg_lum, 3),
        "energy_curve": energy_curve[:16],
        "needs_review": False
    }


def _save_index_atomic(doc: Dict[str, Any], index_path: str) -> None:
    """先写临时文件再原子替换，防止中途中断破坏既有索引与人工语义标注。"""
    out_p = Path(index_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    os.replace(tmp_p, out_p)


_DEFAULT_INDEX_PARAMS = {"sample_fps": 8, "target_w": 160, "target_h": 90}


def _prior_matches_index_params(prior: Dict[str, Any], params: Dict[str, int]) -> bool:
    prior_params = prior.get("index_params")
    if isinstance(prior_params, dict):
        return (
            prior_params.get("sample_fps") == params["sample_fps"]
            and prior_params.get("target_w") == params["target_w"]
            and prior_params.get("target_h") == params["target_h"]
        )
    # 兼容不含 index_params 的历史缓存条目：仅在使用默认采样参数时直接复用
    return params == _DEFAULT_INDEX_PARAMS


def _apply_semantic_annotations(asset_entry: Dict[str, Any], semantic_annotations: Optional[Dict[str, Any]]) -> None:
    if isinstance(semantic_annotations, dict):
        if isinstance(semantic_annotations.get("features"), dict):
            for k, v in semantic_annotations["features"].items():
                if v is not None:
                    asset_entry["features"][k] = v
        if isinstance(semantic_annotations.get("semantic_segments"), list):
            asset_entry["semantic_segments"] = list(semantic_annotations["semantic_segments"])
        if "semantic_scope" in semantic_annotations:
            asset_entry["semantic_scope"] = semantic_annotations["semantic_scope"]
        if "semantic_verified" in semantic_annotations:
            asset_entry["semantic_verified"] = bool(semantic_annotations["semantic_verified"])


def index_single_asset(
    path: str,
    source_origin: str = "local",
    sourcing_meta: Optional[Dict[str, Any]] = None,
    semantic_annotations: Optional[Dict[str, Any]] = None,
    prior: Optional[Dict[str, Any]] = None,
    force: bool = False,
    sample_fps: int = 8,
    target_w: int = 160,
    target_h: int = 90,
) -> Dict[str, Any]:
    """探测、采样并构建单个素材的标准化索引条目，支持来源 provenance 与语义标注。
    先计算快速 source_fingerprint：若文件未变且采样参数一致，直接复用 prior 缓存跳过 ffprobe 与解帧。
    """
    current_params = {"sample_fps": sample_fps, "target_w": target_w, "target_h": target_h}
    sf = compute_source_fingerprint(path)

    if (
        not force
        and sf
        and isinstance(prior, dict)
        and prior.get("source_fingerprint") == sf
        and prior.get("valid") is True
        and isinstance(prior.get("sampled_frames"), list)
        and isinstance(prior.get("features"), dict)
        and "duration_seconds" in prior
        and _prior_matches_index_params(prior, current_params)
    ):
        asset_entry = copy.deepcopy(prior)
        asset_entry["asset_id"] = hashlib.md5(path.encode("utf-8")).hexdigest()[:12]
        asset_entry["path"] = path
        asset_entry["source_fingerprint"] = sf
        asset_entry["index_params"] = dict(current_params)
        if source_origin != "local":
            asset_entry["source_origin"] = source_origin
        if sourcing_meta:
            asset_entry["sourcing"] = dict(sourcing_meta)
        _apply_semantic_annotations(asset_entry, semantic_annotations)
        return asset_entry

    info = probe_asset(path)
    frames = sample_asset(path, sample_fps=sample_fps, target_w=target_w, target_h=target_h) if info.get("valid") else []
    feats = extract_features(frames)
    width = info.get("width")
    height = info.get("height")
    aspect_ratio = compute_aspect_ratio(width, height)
    orientation = classify_orientation(width, height)

    asset_entry: Dict[str, Any] = {
        "asset_id": hashlib.md5(path.encode("utf-8")).hexdigest()[:12],
        "path": path,
        "source_fingerprint": sf,
        "source_origin": source_origin,
        "valid": info.get("valid", False),
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "orientation": orientation,
        "duration_seconds": info.get("duration_seconds", 0.0),
        "fps_str": info.get("fps_str", "unknown"),
        "codec": info.get("codec", "unknown"),
        "sampled_frames": frames,
        "index_params": dict(current_params),
        "semantic_segments": [],
        "semantic_scope": "unknown",
        "semantic_verified": False,
        "features": {
            "motion_direction": feats.get("dominant_direction", "unknown"),
            "motion_intensity": feats.get("motion_intensity", 0.0),
            "brightness": feats.get("brightness", 0.5),
            "energy_curve": feats.get("energy_curve", []),
            "scale_type": "medium",
            "orientation": orientation,
            "aspect_ratio": aspect_ratio,
            "needs_review": feats.get("needs_review", False),
        },
        "quality_flags": [] if info.get("valid") else [info.get("error", "invalid")],
    }
    if sourcing_meta:
        asset_entry["sourcing"] = dict(sourcing_meta)

    if (
        sf and isinstance(prior, dict)
        and prior.get("source_fingerprint") == sf
        and prior.get("valid") is True
        and asset_entry["valid"]
    ):
        for field in _PRESERVED_TOP_LEVEL_FIELDS:
            if field in prior:
                asset_entry[field] = prior[field]
        if "sourcing" in prior and "sourcing" not in asset_entry:
            asset_entry["sourcing"] = prior["sourcing"]
        if "source_origin" in prior and source_origin == "local":
            asset_entry["source_origin"] = prior["source_origin"]
        prior_feats = prior.get("features")
        if isinstance(prior_feats, dict):
            for field in _PRESERVED_FEATURE_FIELDS:
                if field in prior_feats:
                    asset_entry["features"][field] = prior_feats[field]

    _apply_semantic_annotations(asset_entry, semantic_annotations)

    return asset_entry


def enrich_index_with_visual_tags(
    index: Dict[str, Any],
    index_path: Optional[str] = None,
    annotator: Optional[Any] = None,
) -> Dict[str, Any]:
    """使用 visual_tagger.enrich_material_index 为索引中的素材补充视觉标签、景别、运动强度与色彩情绪。"""
    import tempfile
    try:
        from scripts.visual_tagger import enrich_material_index
    except ImportError:
        from visual_tagger import enrich_material_index

    with tempfile.TemporaryDirectory(prefix="revideo_vtag_") as tmp_dir:
        tmp_idx = str(Path(tmp_dir) / "material_index.json")
        _save_index_atomic(index, tmp_idx)
        enriched = enrich_material_index(tmp_idx, output_path=tmp_idx, annotator=annotator)

    if index_path:
        _save_index_atomic(enriched, index_path)
    return enriched


def build_index(
    media_roots: List[str],
    index_path: str,
    events: Optional[Dict[str, Any]] = None,
    auto_tag: bool = False,
    annotator: Optional[Any] = None,
    force: bool = False,
    sample_fps: int = 8,
    target_w: int = 160,
    target_h: int = 90,
) -> Dict[str, Any]:
    """构建素材库全局特征索引并持久化，记录 source_fingerprint 防篡改。
    当 auto_tag=True 时，调用 visual_tagger.enrich_material_index 自动补充 visual_tags、framing、motion_level 与 color_mood。
    """
    # 在同一素材指纹下保留人工审核/AI 生成的语义标注。
    # 否则用户补录或复核后重新索引，会把动作证据无声清空。
    previous_assets = {}
    try:
        previous_doc = json.loads(Path(index_path).read_text(encoding="utf-8"))
        if previous_doc.get("schema_version") == CURRENT_SCHEMA_VERSION:
            previous_assets = {
                a.get("path"): a for a in previous_doc.get("assets", [])
                if isinstance(a, dict)
            }
    except (OSError, ValueError, TypeError, AttributeError):
        pass

    assets = []
    seen_paths = set()
    for root in media_roots:
        paths = discover_assets(root)
        for p in paths:
            if p in seen_paths:
                continue
            seen_paths.add(p)
            asset_entry = index_single_asset(
                p,
                prior=previous_assets.get(p),
                force=force,
                sample_fps=sample_fps,
                target_w=target_w,
                target_h=target_h,
            )
            assets.append(asset_entry)

    doc = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "assets": assets
    }
    _save_index_atomic(doc, index_path)
    if auto_tag:
        doc = enrich_index_with_visual_tags(doc, index_path=index_path, annotator=annotator)
    return doc


def merge_assets_into_index(
    index: Dict[str, Any],
    new_assets: List[Dict[str, Any]],
    index_path: Optional[str] = None,
) -> Dict[str, Any]:
    """将新获取/新索引的素材无损合并进现有素材索引（按路径去重更新），可选原子落盘。"""
    existing = list(index.get("assets", [])) if isinstance(index, dict) else []
    by_path: Dict[str, int] = {}
    merged: List[Dict[str, Any]] = []
    for item in existing:
        if not isinstance(item, dict):
            continue
        p = item.get("path")
        if p:
            by_path[p] = len(merged)
        merged.append(dict(item))

    for item in new_assets:
        if not isinstance(item, dict):
            continue
        p = item.get("path")
        if p and p in by_path:
            merged[by_path[p]] = dict(item)
        else:
            if p:
                by_path[p] = len(merged)
            merged.append(dict(item))

    doc = {
        "schema_version": index.get("schema_version", CURRENT_SCHEMA_VERSION) if isinstance(index, dict) else CURRENT_SCHEMA_VERSION,
        "assets": merged,
    }
    if index_path:
        _save_index_atomic(doc, index_path)
    return doc


def load_index(index_path: str) -> Dict[str, Any]:
    """加载 index.json。"""
    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f)
