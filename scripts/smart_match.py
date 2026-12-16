"""smart_match.py - 镜头审美打分、波束搜索候选装配与自主时间轴生成 (M2)"""

from bisect import bisect_left, bisect_right
from fractions import Fraction
import hashlib
import types
from scripts.gap_analyzer import semantic_segment_verified
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_WEIGHTS = {
    "motif": 0.28,
    "action": 0.23,
    "direction": 0.10,
    "color": 0.12,
    "energy": 0.15,
    "scale": 0.12
}


# 特征算法版本契约
FEATURE_ALGO_VERSION = "v2"

# 全局窗口特征缓存：键为 (asset_identity, sample_version, algo_version, in_sec, out_sec) -> Dict[str, Any]
_WINDOW_FEATURE_CACHE: Dict[Tuple[str, str, str, float, float], Dict[str, Any]] = {}

# 素材采样帧预计算索引缓存：键为 id(all_frames) -> (all_frames_ref, frame_count, prepared_dict)
_ASSET_FRAME_INDEX_CACHE: Dict[int, Tuple[List[Dict[str, Any]], int, Dict[str, Any]]] = {}
_MAX_ASSET_FRAME_CACHE = 512


def clear_window_feature_cache() -> None:
    """清空窗口特征缓存与素材预计算帧索引缓存，供单元测试隔离使用。"""
    global _WINDOW_FEATURE_CACHE, _ASSET_FRAME_INDEX_CACHE
    _WINDOW_FEATURE_CACHE.clear()
    _ASSET_FRAME_INDEX_CACHE.clear()


def _prepare_asset_frame_index(all_frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """为素材采样帧一次性预计算内容哈希、有序时间戳与前缀和数组，消除重复哈希与 O(W*F) 线性扫描。"""
    cache_id = id(all_frames)
    cached = _ASSET_FRAME_INDEX_CACHE.get(cache_id)
    if cached is not None and cached[0] is all_frames and cached[1] == len(all_frames):
        return cached[2]

    frame_sigs = [
        f"{f.get('timestamp', 0):.3f}:{f.get('luminance', 0):.3f}:{f.get('motion', 0):.3f}:{f.get('direction', '')}"
        for f in all_frames
    ]
    sample_hash = hashlib.sha256(";".join(frame_sigs).encode("utf-8")).hexdigest()[:16]
    sample_version = f"frames_{len(all_frames)}_{sample_hash}"

    # 检查是否已按 timestamp 非降序排列，若未排序则仅排序一次
    raw_ts = [float(f.get("timestamp", 0.0)) for f in all_frames]
    is_sorted = all(raw_ts[i] <= raw_ts[i + 1] for i in range(len(raw_ts) - 1))
    if is_sorted:
        sorted_frames = all_frames
        timestamps = raw_ts
    else:
        order = sorted(range(len(all_frames)), key=raw_ts.__getitem__)
        sorted_frames = [all_frames[i] for i in order]
        timestamps = [raw_ts[i] for i in order]

    n = len(sorted_frames)
    lum_prefix = [0.0] * (n + 1)
    lum_cnt_prefix = [0] * (n + 1)
    mot_prefix = [0.0] * (n + 1)
    mot_cnt_prefix = [0] * (n + 1)
    energy_vals: List[float] = []
    all_have_lum_mot = True
    non_static_dirs: List[str] = []
    dir_seen = set()

    for i, f in enumerate(sorted_frames):
        has_l = "luminance" in f
        has_m = "motion" in f
        lv = float(f["luminance"]) if has_l else 0.0
        mv = float(f["motion"]) if has_m else 0.0
        lum_prefix[i + 1] = lum_prefix[i] + lv
        lum_cnt_prefix[i + 1] = lum_cnt_prefix[i] + (1 if has_l else 0)
        mot_prefix[i + 1] = mot_prefix[i] + mv
        mot_cnt_prefix[i + 1] = mot_cnt_prefix[i] + (1 if has_m else 0)
        if has_l and has_m:
            energy_vals.append(round(lv * mv * 2.0, 3))
        else:
            all_have_lum_mot = False
            energy_vals.append(0.0)
        d = f.get("direction")
        if d is not None and d != "static" and d not in dir_seen:
            dir_seen.add(d)
            non_static_dirs.append(d)

    dir_prefixes: Dict[str, List[int]] = {}
    for d in non_static_dirs:
        arr = [0] * (n + 1)
        acc = 0
        for i, f in enumerate(sorted_frames):
            if f.get("direction") == d:
                acc += 1
            arr[i + 1] = acc
        dir_prefixes[d] = arr

    prepared = {
        "sample_version": sample_version,
        "sorted_frames": sorted_frames,
        "timestamps": timestamps,
        "lum_prefix": lum_prefix,
        "lum_cnt_prefix": lum_cnt_prefix,
        "mot_prefix": mot_prefix,
        "mot_cnt_prefix": mot_cnt_prefix,
        "dir_prefixes": dir_prefixes,
        "all_have_lum_mot": all_have_lum_mot,
        "energy_vals": energy_vals,
    }
    if len(_ASSET_FRAME_INDEX_CACHE) >= _MAX_ASSET_FRAME_CACHE:
        _ASSET_FRAME_INDEX_CACHE.pop(next(iter(_ASSET_FRAME_INDEX_CACHE)))
    _ASSET_FRAME_INDEX_CACHE[cache_id] = (all_frames, len(all_frames), prepared)
    return prepared


def _extract_window_features_fast(prepared: Dict[str, Any], lo: int, hi: int) -> Dict[str, Any]:
    """利用前缀和在 O(1) 内计算窗口 [lo, hi) 的局部特征，与 material_index.extract_features 数值等价。"""
    lum_cnt = prepared["lum_cnt_prefix"][hi] - prepared["lum_cnt_prefix"][lo]
    mot_cnt = prepared["mot_cnt_prefix"][hi] - prepared["mot_cnt_prefix"][lo]
    avg_lum = (prepared["lum_prefix"][hi] - prepared["lum_prefix"][lo]) / lum_cnt if lum_cnt else 0.5
    avg_motion = (prepared["mot_prefix"][hi] - prepared["mot_prefix"][lo]) / mot_cnt if mot_cnt else 0.0

    best_dir = "static"
    best_cnt = 0
    tied_dirs: List[str] = []
    for d, arr in prepared["dir_prefixes"].items():
        c = arr[hi] - arr[lo]
        if c > best_cnt:
            best_cnt = c
            best_dir = d
            tied_dirs = [d]
        elif c > 0 and c == best_cnt:
            tied_dirs.append(d)

    if len(tied_dirs) > 1:
        # 严格对齐 Counter.most_common(1) 的首次出现顺序
        tied_set = set(tied_dirs)
        for f in prepared["sorted_frames"][lo:hi]:
            fd = f.get("direction")
            if fd in tied_set:
                best_dir = fd
                break

    if prepared["all_have_lum_mot"]:
        energy_curve = prepared["energy_vals"][lo:min(hi, lo + 16)]
    else:
        win = prepared["sorted_frames"][lo:hi]
        lums = [f["luminance"] for f in win if "luminance" in f]
        motions = [f["motion"] for f in win if "motion" in f]
        energy_curve = [round(lum * m * 2.0, 3) for lum, m in zip(lums, motions)][:16]

    return {
        "motion_intensity": round(avg_motion, 3),
        "motion_direction": best_dir,
        "dominant_direction": best_dir,
        "brightness": round(avg_lum, 3),
        "energy_curve": energy_curve,
        "needs_review": False,
    }


def enumerate_windows(asset: Dict[str, Any], required_duration: float, step: float = 0.5) -> List[Dict[str, Any]]:
    """在素材中滑动切出满足目标时长的候选窗口，提取窗口时间区间的局部真实特征（带防碰撞缓存）。"""
    dur = float(asset.get("duration_seconds", 0.0))
    windows = []
    if required_duration <= 0 or dur < required_duration or not asset.get("valid", False):
        return []

    global_feats = asset.get("features", {})
    all_frames = asset.get("sampled_frames", [])

    # 严格确立唯一素材身份，防止空指纹导致多素材共用缓存 (F-011)
    raw_fp = str(asset.get("source_fingerprint") or "").strip()
    raw_id = str(asset.get("asset_id") or "").strip()
    raw_path = str(asset.get("path") or "").strip()
    asset_identity = raw_fp if raw_fp else (raw_id if raw_id else raw_path)
    if not asset_identity:
        asset_identity = f"anon_{id(asset)}"

    # 采样配置与内容版本：预计算采样帧内容指纹与前缀和索引，避免每次调用重复哈希与 O(W*F) 扫描
    prepared = _prepare_asset_frame_index(all_frames) if all_frames else None
    sample_version = prepared["sample_version"] if prepared is not None else "no_frames"

    # 覆盖整段录屏，而不是永远只取前 10 秒；候选数量有上界。
    max_start = max(0.0, dur - required_duration)
    count = max(1, min(120, int(max_start / step) + 1))
    offsets = [max_start * i / (count - 1) for i in range(count)] if count > 1 else [0.0]
    # 优先包含手工或模型标注的关键动作事件，不能由均匀采样遗漏远端动作。
    segments = asset.get("semantic_segments") or []
    verified_segments: List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]] = []
    if isinstance(segments, list) and segments:
        for seg in segments:
            if isinstance(seg, dict):
                try:
                    start = float(seg["start"])
                    end = float(seg["end"])
                except (ValueError, TypeError, KeyError):
                    continue
                if end - start >= required_duration:
                    offsets.append(min(max_start, max(0.0, start)))
                    offsets.append(min(max_start, max(0.0, end - required_duration)))
                if semantic_segment_verified(seg):
                    verified_segments.append((
                        start,
                        end,
                        seg.get("features") or {},
                        {
                            "start": start,
                            "end": end,
                            "source": seg.get("source", "annotated"),
                            "confidence": seg.get("confidence"),
                        },
                    ))
    offsets = sorted({round(x, 4) for x in offsets})

    # Match Cut 只能用实际剪切边界附近人工复核过的姿态标记。
    anchors = asset.get("transition_anchors") or []
    if isinstance(anchors, list) and anchors:
        try:
            source_fps = float(Fraction(str(asset.get("fps_str") or 30)))
            anchor_tolerance = 0.5 / source_fps + 0.005 if source_fps > 0 else 0.02
        except (ValueError, ZeroDivisionError):
            anchor_tolerance = 0.02
        verified_anchors = []
        for marker in anchors:
            if not isinstance(marker, dict) or marker.get("verified") is not True:
                continue
            try:
                verified_anchors.append((float(marker["time"]), marker))
            except (ValueError, TypeError, KeyError):
                continue
    else:
        anchor_tolerance = 0.02
        verified_anchors = []

    def boundary_anchor(target_sec):
        if not verified_anchors:
            return None
        best = None
        best_err = anchor_tolerance
        for m_time, marker in verified_anchors:
            err = abs(m_time - target_sec)
            if err <= best_err:
                best_err = err
                best = marker
        return best

    extract_fn = None
    use_fast_prefix = False
    if prepared is not None:
        from scripts.material_index import extract_features as _cur_extract
        extract_fn = _cur_extract
        use_fast_prefix = (
            isinstance(_cur_extract, types.FunctionType)
            and _cur_extract.__module__ == "scripts.material_index"
            and _cur_extract.__name__ == "extract_features"
        )

    timestamps = prepared["timestamps"] if prepared is not None else None
    sorted_frames = prepared["sorted_frames"] if prepared is not None else None

    full_verified = (
        asset.get("semantic_scope") == "full_asset"
        and asset.get("semantic_verified") is True
    )
    unverified_fields = (
        "subject", "action", "actions", "action_tags",
        "camera_motion", "dominant_scene", "scene_tags",
        "start_pose", "end_pose", "subject_position",
    )
    base_global_feats = dict(global_feats)
    if not full_verified:
        for field in unverified_fields:
            base_global_feats.pop(field, None)

    asset_w = asset.get("width")
    asset_h = asset.get("height")
    base_orientation = asset.get("orientation") or global_feats.get("orientation")
    base_aspect = asset.get("aspect_ratio") or global_feats.get("aspect_ratio")
    if not base_orientation and asset_w and asset_h:
        from scripts.material_index import classify_orientation, compute_aspect_ratio
        base_orientation = classify_orientation(asset_w, asset_h)
        base_aspect = compute_aspect_ratio(asset_w, asset_h)
    if base_orientation:
        base_global_feats["orientation"] = base_orientation
    if base_aspect is not None:
        base_global_feats["aspect_ratio"] = base_aspect

    cand_prefix = raw_id or raw_path or "cand"
    asset_id = asset.get("asset_id")
    asset_path = asset.get("path")
    asset_fp = asset.get("source_fingerprint", "")
    asset_origin = asset.get("source_origin", "local")
    default_orient_out = base_orientation or "unknown"
    verified_full_evidence = {"source": "verified_full_asset"} if full_verified else None
    no_frames_default = None
    if prepared is None:
        no_frames_default = dict(base_global_feats)
        m_dir = no_frames_default.get("motion_direction") or no_frames_default.get("dominant_direction") or "static"
        no_frames_default["motion_direction"] = m_dir
        no_frames_default["dominant_direction"] = m_dir

    cache = _WINDOW_FEATURE_CACHE
    algo_ver = FEATURE_ALGO_VERSION
    has_anchors = bool(verified_anchors)

    for cur_in in offsets:
        cur_out = cur_in + required_duration
        r_out = round(cur_out, 4)

        if prepared is not None:
            cache_key = (asset_identity, sample_version, algo_ver, cur_in, r_out)
            cached_feats = cache.get(cache_key)
            if cached_feats is not None:
                win_feats = cached_feats
            else:
                lo = bisect_left(timestamps, cur_in)
                hi = bisect_right(timestamps, cur_out)
                if lo < hi:
                    if use_fast_prefix:
                        win_feats = _extract_window_features_fast(prepared, lo, hi)
                    else:
                        raw_feats = extract_fn(sorted_frames[lo:hi])
                        m_dir = raw_feats.get("motion_direction") or raw_feats.get("dominant_direction") or "static"
                        raw_feats["motion_direction"] = m_dir
                        raw_feats["dominant_direction"] = m_dir
                        win_feats = raw_feats
                else:
                    win_feats = dict(global_feats)
                cache[cache_key] = win_feats
            local_feats = dict(base_global_feats)
            local_feats.update(win_feats)
            if not full_verified and not use_fast_prefix:
                for field in unverified_fields:
                    if field in win_feats:
                        local_feats.pop(field, None)
        else:
            local_feats = dict(no_frames_default)

        # 全片语义标签不能直接证明每个时间窗口都有相同动作。
        # 仅覆盖窗口的语义片段才有资格作为动作门禁的证据。
        semantic_evidence = None
        if verified_segments:
            for s0, s1, seg_feats, seg_ev in verified_segments:
                if s0 <= cur_in + 1e-4 and s1 + 1e-4 >= cur_out:
                    if seg_feats:
                        local_feats.update(seg_feats)
                    semantic_evidence = seg_ev
                    break
        if semantic_evidence is None and verified_full_evidence is not None:
            semantic_evidence = verified_full_evidence

        asset_orientation = base_orientation or local_feats.get("orientation")
        asset_aspect = base_aspect if base_aspect is not None else local_feats.get("aspect_ratio")
        if asset_orientation:
            local_feats["orientation"] = asset_orientation
        if asset_aspect is not None:
            local_feats["aspect_ratio"] = asset_aspect

        windows.append({
            "candidate_id": f"{cand_prefix}@{cur_in:.4f}",
            "duration_seconds": required_duration,
            "semantic_evidence": semantic_evidence,
            "start_anchor": boundary_anchor(cur_in) if has_anchors else None,
            "end_anchor": boundary_anchor(cur_out) if has_anchors else None,
            "asset_id": asset_id,
            "path": asset_path,
            "source_fingerprint": asset_fp,
            "source_origin": asset_origin,
            "width": asset_w,
            "height": asset_h,
            "aspect_ratio": asset_aspect,
            "orientation": asset_orientation or default_orient_out,
            "in_sec": cur_in,
            "out_sec": r_out,
            "features": local_feats,
            "score": 0.5,
            "reason_codes": ["duration_match"],
            "needs_review": local_feats.get("needs_review", False),
        })

    return windows


def _norm_tokens(value: Any) -> List[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip().lower()]
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip().lower() for x in value if isinstance(x, str) and x.strip()]
    return []


def _parse_score_target(target: Dict[str, Any]) -> Tuple[Any, ...]:
    target_energy = float(target.get("target_energy", 0.5))
    target_role = target.get("role", "ambient")
    target_dir = target.get("target_direction")
    target_scene = target.get("target_scene") or target.get("scene")
    raw_orient = target.get("target_orientation") or target.get("orientation")
    target_orientation = str(raw_orient).strip().lower() if raw_orient else ""
    if target_orientation in ("any", "unknown"):
        target_orientation = ""
    target_aspect = target.get("target_aspect_ratio")
    raw_subj = target.get("subject")
    target_subject = str(raw_subj).strip().lower() if raw_subj else ""
    if target_subject in ("any", "unknown"):
        target_subject = ""
    raw_act = target.get("action")
    target_action = str(raw_act).strip().lower() if raw_act else ""
    if target_action in ("any", "unknown", "none", "static"):
        target_action = ""
    raw_fram = target.get("framing")
    target_framing = str(raw_fram).strip().lower() if raw_fram else ""
    if target_framing in ("any", "unknown"):
        target_framing = ""
    raw_vtags = target.get("visual_tags")
    target_vtags = set(_norm_tokens(raw_vtags)) if raw_vtags else None
    has_semantic = bool(target_subject or target_action or target_framing or target_vtags)
    return (
        target_energy,
        target_role,
        target_dir,
        target_scene,
        target_orientation,
        target_aspect,
        target_subject,
        target_action,
        target_framing,
        target_vtags,
        has_semantic,
    )


def _score_candidate_parsed(
    parsed_target: Tuple[Any, ...],
    candidate: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
    preset: str = "default",
) -> float:
    (
        target_energy,
        target_role,
        target_dir,
        target_scene,
        target_orientation,
        target_aspect,
        target_subject,
        target_action,
        target_framing,
        target_vtags,
        has_semantic,
    ) = parsed_target

    cand_feats = candidate.get("features") or {}
    cand_motion = float(cand_feats.get("motion_intensity", 0.3))
    cand_dir = cand_feats.get("motion_direction") or cand_feats.get("dominant_direction") or "static"
    cand_bright = float(cand_feats.get("brightness", 0.5))

    reasons = ["duration_match"]

    # 1. 能量与动作匹配分
    diff_e = target_energy - cand_motion
    if diff_e < 0.0:
        diff_e = -diff_e
    energy_score = 1.0 - (1.0 if diff_e > 1.0 else diff_e)

    # 2. 动向匹配分
    if target_dir:
        dir_score = 1.0 if target_dir == cand_dir else 0.3
    else:
        # 高能量偏好运动，低能量偏好平稳
        dir_score = 0.9 if (target_energy > 0.6 and cand_dir != "static") or (target_energy <= 0.6 and cand_dir == "static") else 0.6

    # 3. 场景语义匹配分
    if target_scene:
        cand_scene = cand_feats.get("dominant_scene", "scenic_neutral")
        cand_tags = cand_feats.get("scene_tags", (cand_scene,))
        scene_score = 1.0 if target_scene in cand_tags or target_scene == cand_scene else 0.25
        if scene_score > 0.8:
            reasons.append("scene_match")
    else:
        scene_score = 0.8

    # 4. 角色意图匹配分
    if target_role == "highlight":
        role_score = 0.9 if cand_motion > 0.25 or cand_bright > 0.4 else 0.4
    else:
        role_score = 0.8

    # 5. 画面方向与宽高比匹配分（仅当目标与候选均具备有效方向时生效）
    orientation_score: Optional[float] = None
    if target_orientation:
        raw_cand_orient = candidate.get("orientation") or cand_feats.get("orientation") or "unknown"
        cand_orientation = raw_cand_orient if isinstance(raw_cand_orient, str) and raw_cand_orient.islower() else str(raw_cand_orient).lower()
        if cand_orientation not in ("", "unknown"):
            if target_orientation == cand_orientation:
                orientation_score = 1.0
                cand_aspect = candidate.get("aspect_ratio")
                if cand_aspect is None:
                    cand_aspect = cand_feats.get("aspect_ratio")
                if target_aspect and cand_aspect:
                    try:
                        ar_diff = abs(float(target_aspect) - float(cand_aspect)) / max(float(target_aspect), 0.1)
                        orientation_score = max(0.75, round(1.0 - ar_diff * 0.5, 3))
                    except (TypeError, ValueError):
                        pass
                reasons.append("orientation_match")
            elif target_orientation == "square" or cand_orientation == "square":
                orientation_score = 0.65
            else:
                orientation_score = 0.20
                reasons.append("orientation_mismatch")

    # 6. 主体 / 动作 / 景别 / 视觉标签匹配分（仅当目标显式声明时生效）
    semantic_tag_score: Optional[float] = None
    if has_semantic:
        semantic_subscores: List[float] = []
        if target_subject:
            cand_subjects = _norm_tokens(cand_feats.get("subject"))
            if cand_subjects:
                if target_subject in cand_subjects or (target_subject == "scenery_empty" and "environment" in cand_subjects):
                    semantic_subscores.append(1.0)
                    reasons.append("subject_match")
                else:
                    semantic_subscores.append(0.2)

        if target_action:
            cand_actions = (
                _norm_tokens(cand_feats.get("action"))
                + _norm_tokens(cand_feats.get("actions"))
                + _norm_tokens(cand_feats.get("action_tags"))
            )
            if cand_actions:
                if target_action in cand_actions:
                    semantic_subscores.append(1.0)
                    reasons.append("action_match")
                else:
                    semantic_subscores.append(0.2)

        if target_framing:
            cand_framings = _norm_tokens(cand_feats.get("framing")) + _norm_tokens(cand_feats.get("scale_type"))
            if cand_framings:
                if target_framing in cand_framings:
                    semantic_subscores.append(1.0)
                    reasons.append("framing_match")
                else:
                    semantic_subscores.append(0.45)

        if target_vtags:
            cand_scene_v = cand_feats.get("dominant_scene", "scenic_neutral")
            cand_tags_v = cand_feats.get("scene_tags", (cand_scene_v,))
            cand_vtags = set(
                _norm_tokens(cand_feats.get("visual_tags"))
                + _norm_tokens(cand_tags_v)
                + _norm_tokens(cand_scene_v)
            )
            if cand_vtags:
                overlap = len(target_vtags & cand_vtags) / float(len(target_vtags))
                semantic_subscores.append(round(0.25 + 0.75 * overlap, 3))
                if overlap > 0:
                    reasons.append("visual_tag_match")

        if semantic_subscores:
            semantic_tag_score = sum(semantic_subscores) / len(semantic_subscores)

    # 权重配置：显式传入 weights 时按自定义权重归一计算；否则按预设与扩展维度平滑融合
    if isinstance(weights, dict) and weights:
        dim_values = {
            "energy": energy_score,
            "direction": dir_score,
            "scene": scene_score,
            "role": role_score,
            "orientation": orientation_score if orientation_score is not None else 0.8,
            "tags": semantic_tag_score if semantic_tag_score is not None else 0.8,
            "motif": scene_score,
            "action": semantic_tag_score if semantic_tag_score is not None else role_score,
            "scale": role_score,
            "color": 1.0 - abs(0.5 - cand_bright),
        }
        total_w = 0.0
        weighted_sum = 0.0
        for k, w in weights.items():
            if k in dim_values and isinstance(w, (int, float)) and w > 0:
                weighted_sum += dim_values[k] * float(w)
                total_w += float(w)
        final_score = (weighted_sum / total_w) if total_w > 0 else (energy_score * 0.45 + dir_score * 0.3 + role_score * 0.25)
    else:
        if preset == "travelogue":
            base_score = scene_score * 0.50 + role_score * 0.20 + dir_score * 0.15 + energy_score * 0.15
        else:
            base_score = energy_score * 0.45 + dir_score * 0.3 + role_score * 0.25

        extra_weight = 0.0
        extra_sum = 0.0
        if preset != "travelogue" and target_scene:
            extra_weight += 0.22
            extra_sum += scene_score * 0.22
        if orientation_score is not None:
            extra_weight += 0.20
            extra_sum += orientation_score * 0.20
        if semantic_tag_score is not None:
            extra_weight += 0.20
            extra_sum += semantic_tag_score * 0.20

        if extra_weight > 0:
            final_score = base_score * (1.0 - extra_weight) + extra_sum
        else:
            final_score = base_score

    if energy_score > 0.7:
        reasons.append("energy_match")
    if dir_score > 0.8:
        reasons.append("direction_match")
    candidate["reason_codes"] = reasons
    return round(final_score, 3)


def score_candidate(target: Dict[str, Any], candidate: Dict[str, Any], weights: Optional[Dict[str, float]] = None, preset: str = "default") -> float:
    """根据目标镜头的能量、动向、景别、画面方向、视觉标签与场景语义，对候选素材进行动态打分。"""
    return _score_candidate_parsed(_parse_score_target(target), candidate, weights=weights, preset=preset)


def score_transition(prev_cand: Optional[Dict[str, Any]], cur_cand: Dict[str, Any]) -> float:
    """评估相邻镜头间的动向连续性与重复惩罚。"""
    if not prev_cand:
        return 1.0

    # 强烈惩罚相邻镜头重复使用同一素材
    if prev_cand.get("asset_id") == cur_cand.get("asset_id") or prev_cand.get("path") == cur_cand.get("path"):
        return 0.25

    # 运镜对冲与衔接
    p_dir = prev_cand.get("features", {}).get("motion_direction", "static")
    c_dir = cur_cand.get("features", {}).get("motion_direction", "static")
    if p_dir == c_dir and p_dir != "static":
        return 0.95  # 顺接奖励
    return 0.80


def propose(
    events: Dict[str, Any],
    index: Dict[str, Any],
    top_k: int = 3,
    contract_threshold: float = 0.60,
    allow_degraded: bool = False,
) -> Dict[str, Any]:
    """契约优先的逐镜候选列表。没有契约的旧工作流保持兼容。"""
    from scripts.shot_contract import blend_contract_window_score, preflight_contracts
    from scripts.gap_analyzer import (
        MaterialDeficitError, analyze_material_gaps, evaluate_contract_match
    )

    shots = events.get("shots", [])
    fps = float(Fraction(str(events.get("fps_str") or events.get("fps") or 30.0)))
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    raw_contracts = events.get("contracts")
    contracts_required = ("contracts" in events) or bool(events.get("contract_required"))
    contracts = preflight_contracts(
        raw_contracts,
        fps=fps,
        shots=shots,
        required=contracts_required,
        required_message="CONTRACTS_REQUIRED: 叙事候选生成缺少契约",
        error_cls=MaterialDeficitError,
    )
    if contracts and not allow_degraded:
        gap_report = analyze_material_gaps(contracts, index, threshold=contract_threshold)
        if gap_report["status"] != "PASSED":
            raise MaterialDeficitError(
                "CONTRACT_PREFLIGHT_FAILED: 素材库未满足契约或关键语义未核验",
                report=gap_report,
            )

    slots_output = []
    assets = index.get("assets", [])
    ref_size = events.get("size")
    default_orientation = None
    default_aspect = None
    if isinstance(ref_size, (list, tuple)) and len(ref_size) >= 2:
        from scripts.material_index import classify_orientation, compute_aspect_ratio
        default_orientation = classify_orientation(ref_size[0], ref_size[1])
        default_aspect = compute_aspect_ratio(ref_size[0], ref_size[1])

    import heapq
    windows_by_asset_dur: Dict[Tuple[int, float], List[Dict[str, Any]]] = {}

    for i, shot in enumerate(shots):
        dur_sec = (shot.get("end", 30) - shot.get("start", 0)) / fps
        dur_key = round(dur_sec, 6)
        contract = contracts[i] if contracts else None
        shot_target = dict(shot)
        if default_orientation and default_orientation != "unknown" and not shot_target.get("target_orientation"):
            shot_target["target_orientation"] = default_orientation
        if default_aspect is not None and not shot_target.get("target_aspect_ratio"):
            shot_target["target_aspect_ratio"] = default_aspect
        parsed_target = _parse_score_target(shot_target)
        scored_items: List[Tuple[int, float, str, Dict[str, Any], float, List[str], Optional[Dict[str, Any]]]] = []
        for a_idx, asset in enumerate(assets):
            w_key = (a_idx, dur_key)
            asset_windows = windows_by_asset_dur.get(w_key)
            if asset_windows is None:
                asset_windows = enumerate_windows(asset, dur_sec)
                windows_by_asset_dur[w_key] = asset_windows
            for window in asset_windows:
                ev_match = None
                is_pass = 0
                if contract:
                    ev_match = evaluate_contract_match(
                        window, contract,
                        threshold=contract_threshold,
                        require_window_evidence=True,
                    )
                    if ev_match["status"] != "PASS":
                        if not allow_degraded:
                            continue
                        is_pass = 1
                base = _score_candidate_parsed(parsed_target, window)
                final_sc = blend_contract_window_score(
                    base,
                    ev_match["score"] if (contract and ev_match is not None) else None,
                    contract_passed=bool(contract and ev_match is not None and ev_match["status"] == "PASS"),
                )
                scored_items.append((
                    is_pass,
                    -final_sc,
                    str(window.get("candidate_id") or ""),
                    window,
                    final_sc,
                    window["reason_codes"],
                    ev_match,
                ))
        if contract and not scored_items:
            raise MaterialDeficitError(
                f"NO_COMPLIANT_WINDOWS: 镜头 #{contract.id} 未找到语义合格的时间窗口"
            )
        top_items = heapq.nsmallest(top_k, scored_items, key=lambda item: (item[0], item[1], item[2]))
        top_candidates = []
        for _pass_rank, _neg_sc, _cid, base_win, final_sc, reasons, ev_match in top_items:
            win_copy = dict(base_win)
            win_copy["score"] = final_sc
            win_copy["reason_codes"] = list(reasons)
            if ev_match is not None:
                win_copy["contract_status"] = ev_match["status"]
                win_copy["contract_score"] = ev_match["score"]
                win_copy["contract_reason"] = ev_match.get("reason")
            top_candidates.append(win_copy)
        slots_output.append({
            "shot_id": shot.get("id"),
            "candidates": top_candidates,
        })
    return {
        "schema_version": 1,
        "slots": slots_output,
    }
