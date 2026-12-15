"""smart_timeline.py - 原创自主时间轴生成器与音频节拍卡点对齐引擎 (双模自主创作模式核心)"""

import copy
from fractions import Fraction
import json
import math
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from scripts.peaks import analyze_audio_rhythm, parse_fps
from scripts.smart_schema import CURRENT_SCHEMA_VERSION


def probe_audio_duration_and_beats(
    bgm_path: str,
    fps_str: str = "30/1",
    *,
    min_interval_sec: float = 0.15,
    noise_floor_db: float = -50.0,
) -> Tuple[float, List[int], str]:
    """探测音频真实时长并基于音频起音峰值提取节拍帧索引。

    返回 (duration_sec, beat_frames, source_label)。
    若音频读取失败或无音轨，优雅返回 (0.0, [], "none")。
    """
    fps_frac = parse_fps(fps_str)
    try:
        rhythm = analyze_audio_rhythm(
            bgm_path,
            fps=fps_frac,
            min_interval_sec=min_interval_sec,
            noise_floor_db=noise_floor_db,
        )
        if rhythm["has_audio"] and rhythm["duration_sec"] > 0:
            beats = [int(f) for f in rhythm["beat_frames"] if 0 < int(f) < rhythm["total_frames"]]
            return float(rhythm["duration_sec"]), beats, "audio_peaks"
    except Exception:
        pass

    # 回退：仅用 ffprobe 获取时长（无真实峰值时返回空节拍）
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=duration:format=duration",
        "-of", "json",
        bgm_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        meta = json.loads(res.stdout)
        dur_str = (meta.get("streams") or [{}])[0].get("duration") or meta.get("format", {}).get("duration")
        dur = float(dur_str) if dur_str else 0.0
        return (dur, [], "ffprobe_fallback") if dur > 0 else (0.0, [], "none")
    except Exception:
        return 0.0, [], "none"


def _filter_beats_min_spacing(
    beat_frames: Sequence[int],
    total_frames: Optional[int],
    min_shot_frames: int,
    peak_strengths: Optional[Dict[int, float]] = None,
) -> List[int]:
    """将节拍帧去重、过滤越界点并保证相邻切点间距 >= min_shot_frames。"""
    min_len = max(1, int(min_shot_frames))
    unique_beats = sorted({
        int(b) for b in beat_frames
        if int(b) > 0 and (total_frames is None or int(b) < total_frames)
    })
    if not unique_beats:
        return []

    strengths = peak_strengths or {}
    kept: List[int] = []
    for b in unique_beats:
        if not kept:
            if b >= min_len and (total_frames is None or total_frames - b >= min_len):
                kept.append(b)
        else:
            if b - kept[-1] >= min_len:
                if total_frames is None or total_frames - b >= min_len:
                    kept.append(b)
            elif strengths.get(b, 0.0) > strengths.get(kept[-1], 0.0):
                # 同簇内若当前节拍更强且不破坏前一个间隔约束，则替换为更强节拍
                prev_anchor = kept[-2] if len(kept) >= 2 else 0
                if b - prev_anchor >= min_len and (total_frames is None or total_frames - b >= min_len):
                    kept[-1] = b
    return kept


def snap_cuts_to_beats(
    cut_points: Sequence[int],
    beat_frames: Sequence[int],
    total_frames: int,
    *,
    tolerance_frames: int = 4,
    min_shot_frames: int = 1,
    peak_strengths: Optional[Dict[int, float]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """使用约束动态规划将内部切点精准吸附到音频节拍/峰值帧。

    硬性不变量保证：
    1. 严格保持总时长 [0, total_frames] 不变（首帧 0 与尾帧 total_frames 不移动）；
    2. 返回切点严格递增且位于 (0, total_frames) 内（镜头区间连续、无重叠、无空隙）；
    3. 所有被吸附的镜头均满足长度 >= min_shot_frames（不会因吸附制造过短闪帧）；
    4. 任意切点偏移量不超过 tolerance_frames。
    """
    total = int(total_frames)
    if total <= 0:
        raise ValueError(f"total_frames 必须为正整数: {total_frames}")
    tol = int(tolerance_frames)
    if tol < 0:
        raise ValueError(f"tolerance_frames 不能为负: {tolerance_frames}")
    min_len = int(min_shot_frames)
    if min_len < 1:
        raise ValueError(f"min_shot_frames 必须 >= 1: {min_shot_frames}")

    orig = [int(c) for c in cut_points]
    # 校验输入内部切点严格递增且在 (0, total) 范围内
    prev = 0
    for c in orig:
        if c <= prev or c >= total:
            raise ValueError(f"内部切点无效或未严格递增: {orig} (total_frames={total})")
        prev = c

    m = len(orig)
    if m == 0:
        return [], {
            "tolerance_frames": tol,
            "min_shot_frames": min_len,
            "aligned_cuts": 0,
            "total_interior_cuts": 0,
            "max_shift_frames": 0,
            "mean_shift_frames": 0.0,
            "beat_count": len(beat_frames),
        }

    beats_sorted = sorted({int(b) for b in beat_frames if 0 < int(b) < total})
    beats_set = set(beats_sorted)
    strengths = peak_strengths or {}

    if not beats_sorted:
        return list(orig), {
            "tolerance_frames": tol,
            "min_shot_frames": min_len,
            "aligned_cuts": 0,
            "total_interior_cuts": m,
            "max_shift_frames": 0,
            "mean_shift_frames": 0.0,
            "beat_count": 0,
        }

    # 为每个内部切点构造候选集合：{原切点} ∪ {容差内的节拍帧}
    # 若原镜头本身短于 min_shot_frames，保留原切点仍合法，避免无解；但任何吸附动作不得违反 min_shot_frames。
    orig_lengths = [orig[0]] + [orig[i] - orig[i - 1] for i in range(1, m)] + [total - orig[-1]]

    candidates: List[List[Tuple[int, bool]]] = []
    for i, c in enumerate(orig):
        cands: List[Tuple[int, bool]] = []
        seen = set()
        for b in beats_sorted:
            if abs(b - c) <= tol:
                cands.append((b, True))
                seen.add(b)
        if c not in seen:
            cands.append((c, False))
        # 确定性排序：优先按位置升序
        cands.sort(key=lambda item: (item[0], not item[1]))
        candidates.append(cands)

    # 吸附收益远大于未吸附惩罚，确保尽可能多地合法对齐节拍；同距离偏好更强节拍、更早帧
    unsnapped_penalty = float(tol + 1000)

    def _node_cost(orig_c: int, pos: int, is_beat: bool) -> float:
        if is_beat:
            dist = abs(pos - orig_c)
            strength_bonus = 0.05 * min(1.0, max(0.0, float(strengths.get(pos, 0.0))))
            return float(dist) - strength_bonus + 1e-6 * pos
        return unsnapped_penalty

    def _edge_valid(shot_idx: int, left_pos: int, right_pos: int, left_snapped: bool, right_snapped: bool) -> bool:
        length = right_pos - left_pos
        if length < 1:
            return False
        if left_snapped or right_snapped:
            return length >= min_len
        # 两侧都维持原切点时，允许沿用原有长度
        return length >= min(min_len, orig_lengths[shot_idx])

    inf = float("inf")
    dp: List[List[float]] = []
    parent: List[List[int]] = []

    # 初始化第 0 个内部切点（校验首镜头 [0, pos]）
    dp0: List[float] = []
    p0: List[int] = []
    for pos, is_beat in candidates[0]:
        moved = pos != orig[0]
        if _edge_valid(0, 0, pos, False, moved):
            dp0.append(_node_cost(orig[0], pos, is_beat))
        else:
            dp0.append(inf)
        p0.append(-1)
    dp.append(dp0)
    parent.append(p0)

    # 状态转移
    for i in range(1, m):
        cur_dp: List[float] = []
        cur_par: List[int] = []
        for pos, is_beat in candidates[i]:
            moved_r = pos != orig[i]
            best_cost = inf
            best_prev = -1
            node_c = _node_cost(orig[i], pos, is_beat)
            for j, (prev_pos, _) in enumerate(candidates[i - 1]):
                if not math.isfinite(dp[i - 1][j]):
                    continue
                moved_l = prev_pos != orig[i - 1]
                if not _edge_valid(i, prev_pos, pos, moved_l, moved_r):
                    continue
                cand_cost = dp[i - 1][j] + node_c
                if cand_cost < best_cost:
                    best_cost = cand_cost
                    best_prev = j
            cur_dp.append(best_cost)
            cur_par.append(best_prev)
        dp.append(cur_dp)
        parent.append(cur_par)

    # 校验尾镜头 [pos, total] 并回溯最优解
    best_final_cost = inf
    best_final_idx = -1
    for j, (pos, _) in enumerate(candidates[m - 1]):
        if not math.isfinite(dp[m - 1][j]):
            continue
        moved_l = pos != orig[m - 1]
        if not _edge_valid(m, pos, total, moved_l, False):
            continue
        if dp[m - 1][j] < best_final_cost:
            best_final_cost = dp[m - 1][j]
            best_final_idx = j

    if best_final_idx < 0:
        snapped = list(orig)
    else:
        snapped = [0] * m
        cur = best_final_idx
        for i in range(m - 1, -1, -1):
            snapped[i] = candidates[i][cur][0]
            cur = parent[i][cur]

    shifts = [abs(s - o) for s, o in zip(snapped, orig)]
    aligned_count = sum(1 for s in snapped if s in beats_set)
    stats = {
        "tolerance_frames": tol,
        "min_shot_frames": min_len,
        "aligned_cuts": aligned_count,
        "total_interior_cuts": m,
        "max_shift_frames": max(shifts) if shifts else 0,
        "mean_shift_frames": round(sum(shifts) / float(m), 3) if m else 0.0,
        "beat_count": len(beats_sorted),
    }
    return snapped, stats


def align_timeline_to_beats(
    timeline: Dict[str, Any],
    beat_frames: Optional[Sequence[int]] = None,
    *,
    bgm_path: Optional[str] = None,
    tolerance_frames: Optional[int] = None,
    tolerance_sec: float = 0.12,
    min_shot_frames: int = 1,
    peak_strengths: Optional[Dict[int, float]] = None,
    assign_accent_frames: bool = True,
    mutate: bool = False,
) -> Dict[str, Any]:
    """将时间轴的镜头切点与重音帧 (beat_peak_frame) 对齐到检测到的音频节拍。

    默认不原地修改输入 timeline（返回深拷贝），严格保持：
    - 总帧数不变；
    - 镜头起止帧连续无缝、无重叠；
    - 最小镜头时长约束 (min_shot_frames)；
    - 每个镜头的 beat_peak_frame 严格落在 [start, end) 区间内。
    """
    if not isinstance(timeline, dict) or not isinstance(timeline.get("shots"), list):
        raise ValueError("timeline 必须是包含 'shots' 列表的字典")

    doc = timeline if mutate else copy.deepcopy(timeline)
    shots = doc["shots"]
    if not shots:
        raise ValueError("timeline['shots'] 不能为空")

    fps_raw = doc.get("fps_str") or doc.get("fps") or "30/1"
    fps_frac = parse_fps(fps_raw)

    # 校验并提取原始连续边界
    expected_start = 0
    for idx, s in enumerate(shots):
        st, en = int(s["start"]), int(s["end"])
        if st != expected_start or en <= st:
            raise ValueError(f"镜头 #{idx} 边界不连续或无效: start={st}, end={en}, expected_start={expected_start}")
        expected_start = en

    total_frames = int(doc.get("frames") or expected_start)
    if total_frames != expected_start:
        raise ValueError(f"时间轴总帧数 ({total_frames}) 与镜头末尾帧 ({expected_start}) 不一致")

    strengths_map: Dict[int, float] = dict(peak_strengths or {})
    resolved_beats: List[int]
    if beat_frames is not None:
        resolved_beats = sorted({int(b) for b in beat_frames if 0 <= int(b) < total_frames})
    elif bgm_path:
        rhythm = analyze_audio_rhythm(bgm_path, fps=fps_frac)
        resolved_beats = [int(f) for f in rhythm["beat_frames"] if 0 <= int(f) < total_frames]
        for p in rhythm["peaks"]:
            f_idx = int(p["frame"])
            strengths_map[f_idx] = max(strengths_map.get(f_idx, 0.0), float(p["strength"]))
    else:
        resolved_beats = []

    if tolerance_frames is None:
        if tolerance_sec < 0 or not math.isfinite(tolerance_sec):
            raise ValueError(f"tolerance_sec 必须有限且非负: {tolerance_sec!r}")
        tol_f = int(round(Fraction(str(tolerance_sec)) * fps_frac))
    else:
        tol_f = int(tolerance_frames)

    interior_cuts = [int(s["end"]) for s in shots[:-1]]
    snapped_cuts, stats = snap_cuts_to_beats(
        interior_cuts,
        resolved_beats,
        total_frames,
        tolerance_frames=tol_f,
        min_shot_frames=min_shot_frames,
        peak_strengths=strengths_map,
    )

    # 重建连续镜头起止帧并同步重音帧 (beat_peak_frame)
    boundaries = [0, *snapped_cuts, total_frames]
    for i, shot in enumerate(shots):
        new_start = boundaries[i]
        new_end = boundaries[i + 1]
        shot["start"] = new_start
        shot["end"] = new_end

        if assign_accent_frames:
            in_shot_beats = [b for b in resolved_beats if new_start <= b < new_end]
            existing_accent = shot.get("beat_peak_frame")
            if existing_accent is not None:
                acc = int(existing_accent)
                # 优先将已有重音帧吸附到镜头内容差范围内的节拍
                near = [b for b in in_shot_beats if abs(b - acc) <= tol_f]
                if near:
                    shot["beat_peak_frame"] = min(near, key=lambda b: (abs(b - acc), -strengths_map.get(b, 0.0), b))
                elif new_start <= acc < new_end:
                    shot["beat_peak_frame"] = acc
                elif in_shot_beats:
                    shot["beat_peak_frame"] = max(in_shot_beats, key=lambda b: (strengths_map.get(b, 0.0), -b))
                else:
                    # 保证契约不变量: start <= beat_peak_frame < end
                    shot["beat_peak_frame"] = min(max(acc, new_start), new_end - 1)
            elif in_shot_beats:
                # 选取镜头内最强节拍作为重音帧（同强度优先更靠近镜头内靠前重音）
                shot["beat_peak_frame"] = max(in_shot_beats, key=lambda b: (strengths_map.get(b, 0.0), -b))

    doc["frames"] = total_frames
    doc["beat_alignment"] = stats
    return doc


def generate_original_timeline(
    highlights: Optional[List[Dict[str, Any]]] = None,
    fps_str: str = "30/1",
    target_frames: Optional[int] = None,
    beat_frames: Optional[List[int]] = None,
    bgm_path: Optional[str] = None,
    narrative: str = "auto",
    min_shot_frames: int = 1,
) -> Dict[str, Any]:
    """无参考片自主创作模式：根据素材高光、节奏卡点与叙事逻辑，自动生成连续完整的原创时间线。
    严格保证帧数覆盖与契约规范，初始化 smart_workflow 状态为 proposed，杜绝越权跳过审批。
    """
    fps_frac = parse_fps(fps_str)
    fps = float(fps_frac)
    min_len = max(1, int(min_shot_frames))

    # 若指定了 bgm_path 且未显式提供 beat_frames，优先分析真实音频时长与节拍峰值
    if bgm_path and not beat_frames:
        dur, detected_beats, _ = probe_audio_duration_and_beats(bgm_path, fps_str=fps_str)
        if dur > 0:
            if target_frames is None:
                target_frames = max(1, int(round(Fraction(str(dur)) * fps_frac)))
            if detected_beats:
                beat_frames = detected_beats
            else:
                # 音频存在但无明显打击乐峰值时，回退至 120 BPM 均匀节拍网格
                beat_sec = Fraction(1, 2)
                step_count = int(Fraction(str(dur)) / beat_sec)
                beat_frames = [
                    int(round(beat_sec * i * fps_frac))
                    for i in range(1, step_count)
                ]

    has_audio_beats = bool(beat_frames)

    # 1. 确定分镜切点
    if beat_frames:
        # 有外部或检测到的音频节奏点时，去重并遵守最小镜头时长约束
        if target_frames is not None:
            interior = _filter_beats_min_spacing(beat_frames, target_frames, min_len)
            cut_points = [*interior, int(target_frames)]
        else:
            cut_points = _filter_beats_min_spacing(beat_frames, None, min_len)
            if not cut_points:
                # 若所有节拍均因过短被过滤，保留最后一个正节拍以防空镜头
                pos_beats = sorted({int(b) for b in beat_frames if int(b) > 0})
                cut_points = [pos_beats[-1]] if pos_beats else [max(min_len, int(round(fps_frac * 2)))]
    else:
        # 无音频时：按高光与叙事节奏自动生成分镜
        desired_shots = len(highlights) if highlights else 4
        if target_frames is not None:
            # 严格控制镜头数不超过 target_frames // min_len，解决极短 target_frames 越界缺陷
            max_shots = max(1, target_frames // min_len)
            num_shots = max(1, min(desired_shots, target_frames, max_shots))
            shot_len = target_frames // num_shots
            remainder = target_frames % num_shots
            cut_points = []
            curr = 0
            for i in range(num_shots):
                # 均分余数，保证刚好填满 target_frames
                cur_len = shot_len + (1 if i < remainder else 0)
                curr += cur_len
                cut_points.append(curr)
        else:
            default_shot_len = max(min_len, int(round(fps_frac * 2)))  # 默认每镜 2.0s
            cut_points = [default_shot_len * i for i in range(1, desired_shots + 1)]

    # 2. 构建连续镜头序列（保证 1..N 连续镜号）
    shots = []
    start = 0
    shot_id = 1
    for end in cut_points:
        if end <= start:
            continue
        idx = shot_id - 1
        shots.append({
            "id": shot_id,
            "start": start,
            "end": end,
            "role": "highlight" if idx % 2 == 1 else "ambient",
            "scale_ref": 1.0,
            "target_energy": 0.8 if idx % 2 == 1 else 0.4,
        })
        start = end
        shot_id += 1

    total_frames = start
    audio_cfg: Dict[str, Any] = {
        "mode": "bgm" if (has_audio_beats or bgm_path) else "none"
    }
    if bgm_path:
        audio_cfg["source"] = bgm_path

    return {
        "mode": "original",
        "fps": fps,
        "fps_str": fps_str,
        "frames": total_frames,
        "audio": audio_cfg,
        "shots": shots,
        "smart_workflow": {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "status": "proposed",
            "mode": "original",
            "approved_at": None,
            "approval_sha256": None,
        },
    }
