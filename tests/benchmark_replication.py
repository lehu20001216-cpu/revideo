"""benchmark_replication.py - 轻量级确定性参考片复刻端到端基准测试。

可独立运行：
  python -X utf8 tests/benchmark_replication.py [--json] [--out report.json]

覆盖完整链路：
  合成多镜参考片与候选素材 -> analyze.py -> material_index -> smart_match / smart_workflow
  (proposed -> approved) -> remake.py -> check.summary / scorecard.evaluate
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import check as revideo_check
from scripts import scorecard as revideo_scorecard
from scripts.material_index import build_index
from scripts.smart_match import propose
from scripts.smart_schema import fingerprint_render_plan
from scripts.smart_workflow import approve, build_proposed_plan

SCRIPTS_DIR = REPO_ROOT / "scripts"


def _render_scene_frame(scene_idx: int, frame_idx: int, width: int, height: int) -> np.ndarray:
    """确定性生成第 scene_idx 个镜头的第 frame_idx 帧 BGR 图像，确保镜间亮度/纹理差异明显。"""
    palette = [
        ((25, 35, 70), (40, 230, 250)),     # 0: 深蓝底 + 亮黄滑块（低亮度）
        ((225, 235, 245), (30, 35, 190)),   # 1: 亮白底 + 深红竖条（高亮度）
        ((35, 115, 45), (245, 245, 245)),   # 2: 深绿底 + 白色菱形（中低亮度）
        ((185, 45, 175), (250, 235, 40)),   # 3: 品红底 + 亮青方块（中高亮度）
        ((20, 20, 20), (230, 230, 230)),    # 4: 黑底 + 亮白脉冲（极低亮度）
        ((215, 215, 160), (60, 40, 120)),   # 5: 暖沙底 + 深紫斜杠（高亮度）
    ]
    bg, fg = palette[scene_idx % len(palette)]
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = bg

    phase = frame_idx % 60
    kind = scene_idx % 4
    if kind == 0:
        cx = int((width * 0.15) + (width * 0.70) * (phase / 59.0))
        cy = height // 2
        cv2.circle(img, (cx, cy), max(10, height // 6), fg, -1)
        cv2.rectangle(img, (0, height - 18), (width, height), fg, -1)
    elif kind == 1:
        offset = (phase * 4) % 40
        for x in range(-40, width + 40, 40):
            cv2.rectangle(img, (x + offset, 12), (x + offset + 14, height - 12), fg, -1)
    elif kind == 2:
        r = int(max(12, height // 8) + (phase % 30) * 1.2)
        cx, cy = width // 2, height // 2
        pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], dtype=np.int32)
        cv2.fillConvexPoly(img, pts, fg)
    else:
        bx = int(width * 0.2 + (width * 0.5) * abs((phase / 30.0) - 1.0))
        by = int(height * 0.25 + (height * 0.4) * (phase / 59.0))
        cv2.rectangle(img, (bx, by), (bx + width // 5, by + height // 4), fg, -1)
        cv2.line(img, (0, 0), (width - 1, height - 1), fg, 3)

    return img


def synthesize_rhythmic_wav(
    out_wav: Path,
    duration_sec: float,
    beat_times: List[float],
    sr: int = 22050,
) -> Path:
    """合成带清晰鼓点瞬态与稳定底噪铺底的单声道 WAV 音轨。"""
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    # 稳定底铺避免全静音段导致响度异常
    signal = 0.06 * np.sin(2.0 * np.pi * 220.0 * t)
    rng = np.random.default_rng(42)
    hit_len = int(0.08 * sr)
    hit_t = np.arange(hit_len, dtype=np.float64) / float(sr)
    env = np.exp(-hit_t / 0.018)
    drum = env * (0.65 * np.sin(2.0 * np.pi * 110.0 * hit_t) + 0.15 * rng.standard_normal(hit_len))

    for bt in beat_times:
        start = int(round(bt * sr))
        if 0 <= start < n_samples:
            end = min(n_samples, start + hit_len)
            signal[start:end] += drum[: end - start]

    signal = np.clip(signal, -0.95, 0.95)
    pcm = (signal * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


def encode_frames_to_mp4(
    frames: List[np.ndarray],
    out_mp4: Path,
    fps: int = 30,
    audio_wav: Optional[Path] = None,
) -> Path:
    """将 BGR 帧列表编码为严格 CFR 的 H.264 MP4（可选混入音轨）。"""
    assert frames, "frames must not be empty"
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
    ]
    if audio_wav is not None:
        cmd += ["-i", str(audio_wav)]
    cmd += [
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(max(1, fps // 2)),
    ]
    if audio_wav is not None:
        cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        cmd += ["-an"]
    cmd.append(str(out_mp4))

    raw_bytes = b"".join(f.tobytes() for f in frames)
    subprocess.run(cmd, input=raw_bytes, check=True)
    return out_mp4


def synthesize_replication_fixture(
    work_dir: Path,
    shots: int = 4,
    frames_per_shot: int = 30,
    fps: int = 30,
    width: int = 320,
    height: int = 180,
    identity_candidates: bool = False,
) -> Dict[str, Any]:
    """在临时目录中确定性合成多镜头参考片、节奏音轨和候选素材池。"""
    work_dir = Path(work_dir)
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    total_frames = shots * frames_per_shot
    duration_sec = total_frames / float(fps)
    true_cuts = [i * frames_per_shot for i in range(1, shots)]

    # 在切点与半拍位置放置鼓点瞬态
    beat_times = []
    step_sec = frames_per_shot / float(fps)
    for i in range(shots):
        beat_times.append(i * step_sec)
        beat_times.append((i + 0.5) * step_sec)

    ref_wav = synthesize_rhythmic_wav(work_dir / "ref_audio.wav", duration_sec, beat_times)

    ref_frames: List[np.ndarray] = []
    for s_idx in range(shots):
        for f_idx in range(frames_per_shot):
            ref_frames.append(_render_scene_frame(s_idx, f_idx, width, height))

    ref_mp4 = encode_frames_to_mp4(ref_frames, work_dir / "reference.mp4", fps=fps, audio_wav=ref_wav)

    # 候选素材池：每个镜头一段略长于目标镜长的匹配素材 + 一段干扰素材
    candidate_paths: List[str] = []
    cand_frames_count = frames_per_shot + max(15, frames_per_shot // 2)
    for s_idx in range(shots):
        if identity_candidates:
            clip_frames = [_render_scene_frame(s_idx, f_idx, width, height) for f_idx in range(cand_frames_count)]
        else:
            # 略带相位偏移的同风格素材，模拟真实异源复刻
            clip_frames = [_render_scene_frame(s_idx, (f_idx + 3) % 60, width, height) for f_idx in range(cand_frames_count)]
        clip_path = encode_frames_to_mp4(
            clip_frames,
            clips_dir / f"scene_{s_idx + 1:02d}.mp4",
            fps=fps,
            audio_wav=None,
        )
        candidate_paths.append(str(clip_path))

    # 干扰素材（中性灰静止画面）
    distractor_frames = [np.full((height, width, 3), 128, dtype=np.uint8) for _ in range(cand_frames_count)]
    distractor_path = encode_frames_to_mp4(
        distractor_frames,
        clips_dir / "distractor_static.mp4",
        fps=fps,
        audio_wav=None,
    )
    candidate_paths.append(str(distractor_path))

    return {
        "ref_mp4": str(ref_mp4),
        "ref_wav": str(ref_wav),
        "clips_dir": str(clips_dir),
        "candidate_paths": candidate_paths,
        "true_cuts": true_cuts,
        "shots": shots,
        "frames_per_shot": frames_per_shot,
        "total_frames": total_frames,
        "fps": fps,
        "duration_sec": duration_sec,
        "size": [width, height],
    }


def detect_visual_cuts(video_path: str, threshold_mad: float = 20.0, min_scene_len: int = 4) -> List[int]:
    """用 OpenCV 逐帧计算灰度均值差分，独立测量输出视频中的真实视觉硬切帧号。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    prev = None
    mads: List[float] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is None:
                mads.append(0.0)
            else:
                mads.append(float(np.abs(gray - prev).mean()))
            prev = gray
            idx += 1
    finally:
        cap.release()

    if len(mads) < 2:
        return []
    mad_arr = np.asarray(mads, dtype=np.float64)
    base_mad = np.array([
        np.median(np.r_[mad_arr[max(0, i - 4):i], mad_arr[i + 1:i + 5]])
        for i in range(len(mad_arr))
    ])
    cuts: List[int] = []
    for i in range(1, len(mad_arr)):
        if mad_arr[i] >= threshold_mad and mad_arr[i] >= base_mad[i] * 2.2 + 10.0:
            if not cuts or i - cuts[-1] >= min_scene_len:
                cuts.append(i)
            elif mad_arr[i] > mad_arr[cuts[-1]]:
                cuts[-1] = i
    return cuts


def evaluate_cut_fidelity(detected: List[int], truth: List[int], tol: int = 1) -> Dict[str, Any]:
    """评估切点召回率、精确率与平均帧误差（MAE）。"""
    hit, extra = revideo_check.match(detected, truth, tol=tol)
    recall = len(hit) / len(truth) if truth else 1.0
    precision = len(hit) / len(detected) if detected else (1.0 if not truth else 0.0)
    errors = []
    for g in hit:
        nearest = min(detected, key=lambda f: abs(f - g))
        errors.append(abs(nearest - g))
    mae = float(np.mean(errors)) if errors else 0.0
    return {
        "detected": detected,
        "truth": truth,
        "matched": hit,
        "extra": extra,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "mae_frames": round(mae, 3),
        "ok": recall >= 1.0 and len(extra) == 0,
    }


def run_replication_benchmark(
    work_dir: Optional[str] = None,
    shots: int = 4,
    frames_per_shot: int = 30,
    fps: int = 30,
    width: int = 320,
    height: int = 180,
    identity_candidates: bool = True,
) -> Dict[str, Any]:
    """执行端到端参考复刻基准，返回各阶段耗时与质量指标。"""
    managed_tmp = None
    if work_dir is None:
        managed_tmp = tempfile.TemporaryDirectory(prefix="revideo_bench_")
        root = Path(managed_tmp.name)
    else:
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)

    timings: Dict[str, float] = {}
    t_total = time.perf_counter()

    try:
        # 1. 合成参考片与候选素材
        t0 = time.perf_counter()
        fixture = synthesize_replication_fixture(
            root,
            shots=shots,
            frames_per_shot=frames_per_shot,
            fps=fps,
            width=width,
            height=height,
            identity_candidates=identity_candidates,
        )
        timings["synthesize_sec"] = round(time.perf_counter() - t0, 4)

        # 2. 参考片分析 (analyze.py)
        t0 = time.perf_counter()
        analysis_dir = root / "analysis"
        res_analyze = subprocess.run(
            [
                sys.executable, "-X", "utf8",
                str(SCRIPTS_DIR / "analyze.py"),
                fixture["ref_mp4"],
                str(analysis_dir),
                "--no-inspect",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if res_analyze.returncode != 0:
            raise RuntimeError(f"analyze.py 失败: {res_analyze.stderr or res_analyze.stdout}")
        events_path = analysis_dir / "events.json"
        source_events = json.loads(events_path.read_text(encoding="utf-8"))
        timings["analyze_sec"] = round(time.perf_counter() - t0, 4)

        # 3. 候选素材索引 (material_index.py)
        t0 = time.perf_counter()
        index_path = root / "index.json"
        index = build_index([fixture["clips_dir"]], str(index_path))
        timings["index_sec"] = round(time.perf_counter() - t0, 4)

        # 4. 候选匹配与方案提议 (smart_match.py + smart_workflow.py)
        t0 = time.perf_counter()
        source_events["mode"] = "reference"
        candidates = propose(source_events, index, top_k=24)
        proposed = build_proposed_plan(source_events, candidates)
        timings["match_propose_sec"] = round(time.perf_counter() - t0, 4)

        # 5. 人工审查决策与审批门禁 (proposed -> approved)
        t0 = time.perf_counter()
        decisions_list = []
        for idx_slot, slot in enumerate(candidates["slots"]):
            # 优先选择对应编号的 scene 素材以评估保真复刻上限，否则取 Top-1
            expected_name = f"scene_{idx_slot + 1:02d}.mp4"
            chosen = next(
                (c for c in slot["candidates"] if Path(c["path"]).name == expected_name and abs(c.get("in_sec", 0.0)) < 1e-3),
                slot["candidates"][0],
            )
            decisions_list.append({
                "shot_id": slot["shot_id"],
                "selected_candidate_id": chosen["candidate_id"],
                "confirmed": True,
            })
        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(candidates),
            "source_events_sha256": fingerprint_render_plan(source_events),
            "decisions": decisions_list,
        }
        approved = approve(proposed, decisions, candidates, source_events, index)
        approved_path = root / "events.approved.json"
        approved_path.write_text(json.dumps(approved, ensure_ascii=False, indent=2), encoding="utf-8")
        timings["approve_sec"] = round(time.perf_counter() - t0, 4)

        # 6. 正式渲染 (remake.py)
        t0 = time.perf_counter()
        out_mp4 = root / "remake_output.mp4"
        res_remake = subprocess.run(
            [
                sys.executable, "-X", "utf8",
                str(SCRIPTS_DIR / "remake.py"),
                str(approved_path),
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if res_remake.returncode != 0:
            raise RuntimeError(f"remake.py 失败: {res_remake.stderr or res_remake.stdout}")
        timings["remake_sec"] = round(time.perf_counter() - t0, 4)

        # 7. 质量与保真验证 (check.summary + 切点保真 + scorecard.evaluate)
        t0 = time.perf_counter()
        analysis_cuts = [s["start"] for s in source_events["shots"][1:]]
        output_cuts = detect_visual_cuts(str(out_mp4))
        analysis_cut_fidelity = evaluate_cut_fidelity(analysis_cuts, fixture["true_cuts"], tol=1)
        output_cut_fidelity = evaluate_cut_fidelity(output_cuts, fixture["true_cuts"], tol=1)

        quality = revideo_check.summary(
            fixture["ref_mp4"],
            str(out_mp4),
            events_path=str(approved_path),
            min_ssim=0.9,
            require_ssim=identity_candidates,
        )

        # 基于客观测量生成结构化评分表并通过 scorecard.evaluate 校验
        ssim_med = quality["ssim"]["median_ssim"] or 0.0
        loud_delta = abs(quality["loudness"]["delta_lufs"]) if quality["loudness"]["delta_lufs"] is not None else 99.0
        score_doc = {
            "version": "bench-v1",
            "reviewer": "automated-e2e-benchmark",
            "scores": {
                "action": round(min(10.0, 6.0 + 4.0 * output_cut_fidelity["recall"]), 1),
                "pacing": round(min(10.0, 6.0 + 4.0 * analysis_cut_fidelity["recall"]), 1),
                "framing": round(min(10.0, max(5.0, ssim_med * 10.0)), 1),
                "quality": round(min(10.0, max(5.0, ssim_med * 10.0)), 1),
                "audio": 9.5 if loud_delta <= 1.5 else 7.0,
            },
            "p0": [],
            "p1": [],
        }
        score_path = root / "scorecard.json"
        score_path.write_text(json.dumps(score_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        scorecard_res = revideo_scorecard.evaluate(score_path)
        timings["verify_sec"] = round(time.perf_counter() - t0, 4)
        timings["total_sec"] = round(time.perf_counter() - t_total, 4)

        overall_ok = bool(
            quality["ok"]
            and analysis_cut_fidelity["ok"]
            and output_cut_fidelity["ok"]
            and scorecard_res["ok"]
        )

        return {
            "ok": overall_ok,
            "config": {
                "shots": shots,
                "frames_per_shot": frames_per_shot,
                "total_frames": fixture["total_frames"],
                "fps": fps,
                "size": fixture["size"],
                "identity_candidates": identity_candidates,
            },
            "timings": timings,
            "analysis": {
                "detected_shots": len(source_events["shots"]),
                "detected_drums": len((source_events.get("music") or {}).get("drums") or []),
                "cut_fidelity": analysis_cut_fidelity,
            },
            "output_cut_fidelity": output_cut_fidelity,
            "quality": quality,
            "scorecard": scorecard_res,
        }
    finally:
        if managed_tmp is not None:
            managed_tmp.cleanup()


def main() -> int:
    ap = argparse.ArgumentParser(description="运行 revideo 确定性端到端复刻基准测试")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--frames-per-shot", type=int, default=30)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=180)
    ap.add_argument("--non-identity", action="store_true", help="使用带相位偏移的异源候选素材")
    ap.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 格式输出完整基准报告")
    ap.add_argument("--out", help="可选：将 JSON 基准报告写入指定路径")
    o = ap.parse_args()

    report = run_replication_benchmark(
        shots=o.shots,
        frames_per_shot=o.frames_per_shot,
        fps=o.fps,
        width=o.width,
        height=o.height,
        identity_candidates=not o.non_identity,
    )

    if o.out:
        out_path = Path(o.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if o.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"[{status}] revideo E2E replication benchmark "
            f"({report['config']['shots']} shots, {report['config']['total_frames']}f @ {report['config']['fps']}fps) "
            f"in {report['timings']['total_sec']:.2f}s"
        )
        print(
            f"  cuts: analyze_recall={report['analysis']['cut_fidelity']['recall']:.2f} "
            f"output_recall={report['output_cut_fidelity']['recall']:.2f} "
            f"mae={report['output_cut_fidelity']['mae_frames']:.2f}f"
        )
        print(
            f"  ssim: median={report['quality']['ssim']['median_ssim']} "
            f"min={report['quality']['ssim']['min_ssim']} "
            f"delta_lufs={report['quality']['loudness']['delta_lufs']} "
            f"scorecard={report['scorecard']['total']}/{report['scorecard']['max_total']}"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
