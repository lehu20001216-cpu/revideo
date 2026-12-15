"""smart_match.py - 镜头审美打分、波束搜索候选装配与自主时间轴生成 (M2)"""

from fractions import Fraction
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

def clear_window_feature_cache() -> None:
    """清空窗口特征缓存，供单元测试隔离使用。"""
    global _WINDOW_FEATURE_CACHE
    _WINDOW_FEATURE_CACHE.clear()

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
        
    # 采样配置与内容版本：计算采样帧全量内容指纹，任何中间帧变化均自动使缓存失效 (F-011)
    if all_frames:
        import hashlib
        frame_sigs = [
            f"{f.get('timestamp', 0):.3f}:{f.get('luminance', 0):.3f}:{f.get('motion', 0):.3f}:{f.get('direction', '')}"
            for f in all_frames
        ]
        sample_hash = hashlib.sha256(";".join(frame_sigs).encode('utf-8')).hexdigest()[:16]
        sample_version = f"frames_{len(all_frames)}_{sample_hash}"
    else:
        sample_version = "no_frames"

    # 覆盖整段录屏，而不是永远只取前 10 秒；候选数量有上界。
    max_start = max(0.0, dur - required_duration)
    count = max(1, min(120, int(max_start / step) + 1))
    offsets = [max_start * i / (count - 1) for i in range(count)] if count > 1 else [0.0]
    # 优先包含手工或模型标注的关键动作事件，不能由均匀采样遗漏远端动作。
    segments = asset.get("semantic_segments") or []
    if isinstance(segments, list):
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
    offsets = sorted({round(x, 4) for x in offsets})

    # Match Cut 只能用实际剪切边界附近人工复核过的姿态标记。
    try:
        source_fps = float(Fraction(str(asset.get("fps_str") or 30)))
        anchor_tolerance = 0.5 / source_fps + 0.005 if source_fps > 0 else 0.02
    except (ValueError, ZeroDivisionError):
        anchor_tolerance = 0.02
    anchors = asset.get("transition_anchors") or []
    def boundary_anchor(target_sec):
        if not isinstance(anchors, list):
            return None
        eligible = []
        for marker in anchors:
            if not isinstance(marker, dict) or marker.get("verified") is not True:
                continue
            try:
                error = abs(float(marker["time"]) - target_sec)
            except (ValueError, TypeError, KeyError):
                continue
            if error <= anchor_tolerance:
                eligible.append((error, marker))
        return min(eligible, key=lambda item: item[0])[1] if eligible else None

    for cur_in in offsets:
        cur_out = cur_in + required_duration
        cand_id = f"{raw_id or raw_path or 'cand'}@{cur_in:.4f}"
        cache_key = (asset_identity, sample_version, FEATURE_ALGO_VERSION, round(cur_in, 4), round(cur_out, 4))

        # 优先读取缓存
        if cache_key in _WINDOW_FEATURE_CACHE:
            local_feats = dict(_WINDOW_FEATURE_CACHE[cache_key])
        elif all_frames:
            win_frames = [f for f in all_frames if cur_in <= f.get("timestamp", 0.0) <= cur_out]
            if win_frames:
                from scripts.material_index import extract_features
                raw_feats = extract_features(win_frames)
                m_dir = raw_feats.get("motion_direction") or raw_feats.get("dominant_direction") or "static"
                raw_feats["motion_direction"] = m_dir
                raw_feats["dominant_direction"] = m_dir
                local_feats = raw_feats
            else:
                local_feats = dict(global_feats)
            _WINDOW_FEATURE_CACHE[cache_key] = dict(local_feats)
        else:
            local_feats = dict(global_feats)
            m_dir = local_feats.get("motion_direction") or local_feats.get("dominant_direction") or "static"
            local_feats["motion_direction"] = m_dir
            local_feats["dominant_direction"] = m_dir

        # 全片语义标签不能直接证明每个时间窗口都有相同动作。
        # 仅覆盖窗口的语义片段才有资格作为动作门禁的证据。
        semantic_evidence = None
        local_feats = dict(global_feats) | dict(local_feats)
        # 未核验的全素材语义不能直接当作时间窗口的事实。
        # 仅 local semantic_segments 或已审核的 full_asset 标签允许参与硬门禁。
        full_verified = (
            asset.get("semantic_scope") == "full_asset"
            and asset.get("semantic_verified") is True
        )
        if not full_verified:
            for field in (
                "subject", "action", "actions", "action_tags",
                "camera_motion", "dominant_scene", "scene_tags",
                "start_pose", "end_pose", "subject_position",
            ):
                local_feats.pop(field, None)
        for seg in segments if isinstance(segments, list) else []:
            if not semantic_segment_verified(seg):
                continue
            try:
                s0, s1 = float(seg["start"]), float(seg["end"])
            except (ValueError, TypeError, KeyError):
                continue
            if s0 <= cur_in + 1e-4 and s1 + 1e-4 >= cur_out:
                local_feats.update(seg.get("features") or {})
                semantic_evidence = {
                    "start": s0, "end": s1,
                    "source": seg.get("source", "annotated"),
                    "confidence": seg.get("confidence"),
                }
                break
        if not semantic_evidence and asset.get("semantic_scope") == "full_asset" and asset.get("semantic_verified") is True:
            semantic_evidence = {"source": "verified_full_asset"}
        asset_w = asset.get("width")
        asset_h = asset.get("height")
        asset_orientation = asset.get("orientation") or local_feats.get("orientation")
        asset_aspect = asset.get("aspect_ratio") or local_feats.get("aspect_ratio")
        if not asset_orientation and asset_w and asset_h:
            from scripts.material_index import classify_orientation, compute_aspect_ratio
            asset_orientation = classify_orientation(asset_w, asset_h)
            asset_aspect = compute_aspect_ratio(asset_w, asset_h)
        if asset_orientation:
            local_feats["orientation"] = asset_orientation
        if asset_aspect is not None:
            local_feats["aspect_ratio"] = asset_aspect

        windows.append({
            "candidate_id": cand_id,
            "duration_seconds": required_duration,
            "semantic_evidence": semantic_evidence,
            "start_anchor": boundary_anchor(cur_in),
            "end_anchor": boundary_anchor(cur_out),
            "asset_id": asset.get("asset_id"),
            "path": asset.get("path"),
            "source_fingerprint": asset.get("source_fingerprint", ""),
            "source_origin": asset.get("source_origin", "local"),
            "width": asset_w,
            "height": asset_h,
            "aspect_ratio": asset_aspect,
            "orientation": asset_orientation or "unknown",
            "in_sec": round(cur_in, 4),
            "out_sec": round(cur_out, 4),
            "features": local_feats,
            "score": 0.5,
            "reason_codes": ["duration_match"],
            "needs_review": local_feats.get("needs_review", False)
        })
            
    return windows


def _norm_tokens(value: Any) -> List[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip().lower()]
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip().lower() for x in value if isinstance(x, str) and x.strip()]
    return []


def score_candidate(target: Dict[str, Any], candidate: Dict[str, Any], weights: Optional[Dict[str, float]] = None, preset: str = "default") -> float:
    """根据目标镜头的能量、动向、景别、画面方向、视觉标签与场景语义，对候选素材进行动态打分。"""
    cand_feats = candidate.get("features", {})
    cand_motion = float(cand_feats.get("motion_intensity", 0.3))
    cand_dir = cand_feats.get("motion_direction") or cand_feats.get("dominant_direction") or "static"
    cand_bright = float(cand_feats.get("brightness", 0.5))
    cand_scene = cand_feats.get("dominant_scene", "scenic_neutral")
    cand_tags = cand_feats.get("scene_tags", [cand_scene])
    cand_orientation = str(candidate.get("orientation") or cand_feats.get("orientation") or "unknown").lower()
    cand_aspect = candidate.get("aspect_ratio") if candidate.get("aspect_ratio") is not None else cand_feats.get("aspect_ratio")

    target_energy = float(target.get("target_energy", 0.5))
    target_role = target.get("role", "ambient")
    target_dir = target.get("target_direction")
    target_scene = target.get("target_scene") or target.get("scene")
    target_orientation = str(target.get("target_orientation") or target.get("orientation") or "").strip().lower()
    target_aspect = target.get("target_aspect_ratio")

    reasons = ["duration_match"]

    # 1. 能量与动作匹配分
    energy_score = 1.0 - min(1.0, abs(target_energy - cand_motion))

    # 2. 动向匹配分
    if target_dir:
        dir_score = 1.0 if target_dir == cand_dir else 0.3
    else:
        # 高能量偏好运动，低能量偏好平稳
        dir_score = 0.9 if (target_energy > 0.6 and cand_dir != "static") or (target_energy <= 0.6 and cand_dir == "static") else 0.6

    # 3. 场景语义匹配分
    if target_scene:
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
    if target_orientation and target_orientation not in ("any", "unknown") and cand_orientation not in ("", "unknown"):
        if target_orientation == cand_orientation:
            orientation_score = 1.0
            if target_aspect and cand_aspect:
                try:
                    ar_diff = abs(float(target_aspect) - float(cand_aspect)) / max(float(target_aspect), 0.1)
                    orientation_score = max(0.75, round(1.0 - ar_diff * 0.5, 3))
                except (TypeError, ValueError):
                    pass
            reasons.append("orientation_match")
        elif "square" in (target_orientation, cand_orientation):
            orientation_score = 0.65
        else:
            orientation_score = 0.20
            reasons.append("orientation_mismatch")

    # 6. 主体 / 动作 / 景别 / 视觉标签匹配分（仅当目标显式声明时生效）
    semantic_subscores: List[float] = []
    target_subject = str(target.get("subject") or "").strip().lower()
    if target_subject and target_subject not in ("any", "unknown"):
        cand_subjects = _norm_tokens(cand_feats.get("subject"))
        if cand_subjects:
            if target_subject in cand_subjects or (target_subject == "scenery_empty" and "environment" in cand_subjects):
                semantic_subscores.append(1.0)
                reasons.append("subject_match")
            else:
                semantic_subscores.append(0.2)

    target_action = str(target.get("action") or "").strip().lower()
    if target_action and target_action not in ("any", "unknown", "none", "static"):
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

    target_framing = str(target.get("framing") or "").strip().lower()
    if target_framing and target_framing not in ("any", "unknown"):
        cand_framings = _norm_tokens(cand_feats.get("framing")) + _norm_tokens(cand_feats.get("scale_type"))
        if cand_framings:
            if target_framing in cand_framings:
                semantic_subscores.append(1.0)
                reasons.append("framing_match")
            else:
                semantic_subscores.append(0.45)

    target_vtags = set(_norm_tokens(target.get("visual_tags")))
    if target_vtags:
        cand_vtags = set(
            _norm_tokens(cand_feats.get("visual_tags"))
            + _norm_tokens(cand_tags)
            + _norm_tokens(cand_scene)
        )
        if cand_vtags:
            overlap = len(target_vtags & cand_vtags) / float(len(target_vtags))
            semantic_subscores.append(round(0.25 + 0.75 * overlap, 3))
            if overlap > 0:
                reasons.append("visual_tag_match")

    semantic_tag_score: Optional[float] = (
        sum(semantic_subscores) / len(semantic_subscores) if semantic_subscores else None
    )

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
) -> Dict[str, Any]:
    """契约优先的逐镜候选列表。没有契约的旧工作流保持兼容。"""
    from scripts.shot_contract import ShotContract, validate_contracts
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
    if ("contracts" in events and not raw_contracts) or (
        events.get("contract_required") and not raw_contracts
    ):
        raise MaterialDeficitError("CONTRACTS_REQUIRED: 叙事候选生成缺少契约")
    contracts = []
    if raw_contracts:
        contracts = [
            item if isinstance(item, ShotContract) else ShotContract.from_dict(item)
            for item in raw_contracts
        ]
        validate_contracts(contracts, fps=fps, shots=shots)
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

    for i, shot in enumerate(shots):
        dur_sec = (shot.get("end", 30) - shot.get("start", 0)) / fps
        contract = contracts[i] if contracts else None
        shot_target = dict(shot)
        if default_orientation and default_orientation != "unknown" and not shot_target.get("target_orientation"):
            shot_target["target_orientation"] = default_orientation
        if default_aspect is not None and not shot_target.get("target_aspect_ratio"):
            shot_target["target_aspect_ratio"] = default_aspect
        candidates = []
        for asset in assets:
            for window in enumerate_windows(asset, dur_sec):
                if contract:
                    ev = evaluate_contract_match(
                        window, contract,
                        threshold=contract_threshold,
                        require_window_evidence=True,
                    )
                    if ev["status"] != "PASS":
                        continue
                    window["contract_status"] = ev["status"]
                    window["contract_score"] = ev["score"]
                base = score_candidate(shot_target, window)
                window["score"] = (
                    round(base * 0.45 + window["contract_score"] * 0.55, 3)
                    if contract else base
                )
                candidates.append(window)
        candidates.sort(
            key=lambda w: (-w["score"], str(w.get("candidate_id") or ""))
        )
        if contract and not candidates:
            raise MaterialDeficitError(
                f"NO_COMPLIANT_WINDOWS: 镜头 #{contract.id} 未找到语义合格的时间窗口"
            )
        slots_output.append({
            "shot_id": shot.get("id"),
            "candidates": candidates[:top_k],
        })
    return {
        "schema_version": 1,
        "slots": slots_output,
    }
