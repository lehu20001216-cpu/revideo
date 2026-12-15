"""revideo 通用工具：按时间戳曲线抽帧与 RIFE 插帧。
支持任意动作时间映射，避免非整数倍变速产生的停帧，单镜头内 120fps 毫秒级锁定采样。
当 RIFE 可执行文件不可用时，自动降级为确定性 2 倍线性帧混合插帧，保证精确输出帧数。
"""
import glob
import math
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

DEFAULT_ENGINE = os.environ.get("RIFE_ENGINE", "rife-ncnn-vulkan")
VALID_EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out", "ramp_in_out", "pulse")


def find_rife_executable(engine=DEFAULT_ENGINE):
    """跨平台定位 rife-ncnn-vulkan 可执行文件与模型目录，未找到时返回 (None, None)。"""
    if not engine:
        return None, None
    engine_str = str(engine)
    if os.path.isfile(engine_str) and os.access(engine_str, os.X_OK):
        model = os.path.join(os.path.dirname(engine_str), "rife-v4.6")
        return engine_str, model if os.path.isdir(model) else None

    if os.path.isdir(engine_str):
        for name in ("rife-ncnn-vulkan", "rife-ncnn-vulkan.exe"):
            cand = os.path.join(engine_str, name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                model = os.path.join(engine_str, "rife-v4.6")
                return cand, model if os.path.isdir(model) else None

    which_exe = shutil.which(engine_str) or shutil.which("rife-ncnn-vulkan")
    if which_exe:
        model = os.path.join(os.path.dirname(which_exe), "rife-v4.6")
        return which_exe, model if os.path.isdir(model) else None
    return None, None


def build_speed_curve(
    src_start,
    src_duration,
    n_frames,
    speed_profile=None,
    easing="linear",
    min_speed=0.1,
    max_speed=8.0,
):
    """生成长度为 n_frames 的单调不减源时间戳曲线，精确覆盖 [src_start, src_start + src_duration]。

    支持匀速、预设缓动曲线 (linear / ease_in / ease_out / ease_in_out / ramp_in_out / pulse)
    或自定义控制点 speed_profile ([(t_norm, speed), ...] 或等间距速度数组)。
    对单帧 (n_frames=1) 或零时长 (src_duration=0) 安全无 NaN/除零。
    """
    if not isinstance(n_frames, int) or n_frames <= 0:
        raise ValueError(f"n_frames 必须为正整数: {n_frames!r}")
    src_start = float(src_start)
    src_duration = float(src_duration)
    min_speed = float(min_speed)
    max_speed = float(max_speed)
    if not (math.isfinite(src_start) and src_start >= 0.0):
        raise ValueError(f"src_start 必须有限且非负: {src_start!r}")
    if not (math.isfinite(src_duration) and src_duration >= 0.0):
        raise ValueError(f"src_duration 必须有限且非负: {src_duration!r}")
    if not (math.isfinite(min_speed) and math.isfinite(max_speed) and 0.0 < min_speed <= max_speed):
        raise ValueError(f"速度范围非法: [{min_speed!r}, {max_speed!r}]")

    if n_frames == 1:
        return [src_start]
    if src_duration == 0.0:
        return [src_start] * n_frames

    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)

    if speed_profile is not None:
        if len(speed_profile) == 0:
            raise ValueError("speed_profile 不能为空")
        first = speed_profile[0]
        if isinstance(first, (list, tuple)) and len(first) == 2:
            pts = sorted((float(t), float(s)) for t, s in speed_profile)
            ts = np.array([p[0] for p in pts], dtype=np.float64)
            ss = np.array([p[1] for p in pts], dtype=np.float64)
            if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(ss))):
                raise ValueError("speed_profile 包含非有限数值")
            speeds = np.interp(u, np.clip(ts, 0.0, 1.0), np.clip(ss, min_speed, max_speed))
        else:
            arr = np.asarray(speed_profile, dtype=np.float64)
            if arr.ndim != 1 or not np.all(np.isfinite(arr)):
                raise ValueError("speed_profile 必须为一维有限数值序列或 (t, speed) 对列表")
            src_u = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
            speeds = np.interp(u, src_u, np.clip(arr, min_speed, max_speed))
    else:
        if easing not in VALID_EASINGS:
            raise ValueError(f"不支持的缓动类型 {easing!r}，可选: {VALID_EASINGS}")
        if easing == "linear":
            speeds = np.ones_like(u)
        elif easing == "ease_in":
            speeds = 0.3 + 1.4 * u
        elif easing == "ease_out":
            speeds = 1.7 - 1.4 * u
        elif easing == "ease_in_out":
            speeds = 0.3 + 1.4 * np.sin(np.pi * u)
        else:  # ramp_in_out / pulse
            speeds = 1.6 - 1.2 * np.sin(np.pi * u)
        speeds = np.clip(speeds, min_speed, max_speed)

    # 梯形积分并归一化到 [src_start, src_start + src_duration]
    seg_areas = 0.5 * (speeds[:-1] + speeds[1:])
    cum = np.concatenate(([0.0], np.cumsum(seg_areas)))
    total = float(cum[-1])
    if not math.isfinite(total) or total <= 0.0:
        norm = u
    else:
        norm = cum / total
    times = src_start + norm * src_duration
    return [float(t) for t in times]


def normalize_sample_times(sample_times, n_frames, src_start=None, src_duration=None):
    """将任意长度/帧率的参考采样时间曲线重采样并归一化到目标帧数 n_frames。"""
    if not isinstance(n_frames, int) or n_frames <= 0:
        raise ValueError(f"n_frames 必须为正整数: {n_frames!r}")
    arr = np.asarray(sample_times, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("sample_times 必须为非空一维序列")
    if not np.all(np.isfinite(arr)):
        raise ValueError("sample_times 包含 NaN 或 Inf")

    if arr.size == 1:
        resampled = np.full(n_frames, float(arr[0]), dtype=np.float64)
    elif n_frames == 1:
        resampled = np.array([float(arr[0])], dtype=np.float64)
    else:
        src_u = np.linspace(0.0, 1.0, arr.size, dtype=np.float64)
        dst_u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
        resampled = np.interp(dst_u, src_u, arr)

    if src_start is not None and src_duration is not None:
        src_start = float(src_start)
        src_duration = float(src_duration)
        if not (math.isfinite(src_start) and src_start >= 0.0):
            raise ValueError(f"src_start 必须有限且非负: {src_start!r}")
        if not (math.isfinite(src_duration) and src_duration >= 0.0):
            raise ValueError(f"src_duration 必须有限且非负: {src_duration!r}")
        span = float(resampled[-1] - resampled[0])
        if abs(span) > 1e-12:
            norm = (resampled - resampled[0]) / span
            resampled = src_start + norm * src_duration
        else:
            resampled = np.full(n_frames, src_start, dtype=np.float64)

    resampled = np.maximum(resampled, 0.0)
    return [float(t) for t in resampled]


def _clear_pngs(directory):
    for p in glob.glob(os.path.join(directory, "*.png")):
        try:
            os.remove(p)
        except OSError:
            pass


def _blend_interpolate_2x(input_frames, out_dir):
    """RIFE 不可用时的确定性 2 倍线性混合补帧回退（60fps -> 120fps）。"""
    out_paths = []
    n = len(input_frames)
    imgs = [cv2.imread(p, cv2.IMREAD_UNCHANGED) for p in input_frames]
    if any(im is None for im in imgs):
        raise RuntimeError("读取源帧 PNG 失败，无法执行线性回退插帧")
    idx = 1
    for i in range(n):
        p_even = os.path.join(out_dir, f"{idx:08d}.png")
        shutil.copyfile(input_frames[i], p_even)
        out_paths.append(p_even)
        idx += 1

        p_odd = os.path.join(out_dir, f"{idx:08d}.png")
        if i + 1 < n:
            blended = cv2.addWeighted(imgs[i], 0.5, imgs[i + 1], 0.5, 0.0)
            cv2.imwrite(p_odd, blended)
        else:
            shutil.copyfile(input_frames[i], p_odd)
        out_paths.append(p_odd)
        idx += 1
    return out_paths


def sample_curve(
    src_mp4,
    sample_times,
    n_frames,
    crop=None,
    tmp_dir=None,
    fps=30,
    engine=DEFAULT_ENGINE,
    allow_fallback=True,
):
    """根据给定的目标时间戳序列 sample_times，通过 RIFE 120fps 补帧（或回退 2x 混合插帧）提取 n_frames 帧。

    参数:
      src_mp4: 源视频路径 (必须是 ffmpeg 可读取的格式)
      sample_times: 长度为 n_frames 的非负有限浮点数列表，表示输出每一帧对应源视频的绝对时刻 (秒)
      n_frames: 输出总帧数，必须为正整数且与 len(sample_times) 一致
      crop: ffmpeg 裁切滤镜字符串，如 "crop=1280:720:384:324"
      tmp_dir: 临时缓存目录；若为 None 则在系统临时目录创建
      fps: 成片帧率，默认 30
      engine: rife-ncnn-vulkan 所在根目录或可执行文件路径
      allow_fallback: 若为 True，当 RIFE 不可用或执行失败时自动降级为 2x 线性混合插帧

    返回:
      final_dir: 包含生成的 00000001.png 到 %08d.png 的最终帧目录
    """
    if not isinstance(n_frames, int) or n_frames <= 0:
        raise ValueError(f"n_frames 必须为正整数: {n_frames!r}")
    if len(sample_times) != n_frames:
        raise ValueError(f"sample_times 长度 ({len(sample_times)}) 与 n_frames ({n_frames}) 不符")
    times = [float(t) for t in sample_times]
    if any((not math.isfinite(t)) or t < 0.0 for t in times):
        raise ValueError("sample_times 必须全部为有限非负浮点数")

    if tmp_dir is None:
        tmp_dir = tempfile.mkdtemp(prefix="revideo_rife_")

    inputs = os.path.join(tmp_dir, "input")
    outputs = os.path.join(tmp_dir, "output")
    final_dir = os.path.join(tmp_dir, "final")
    os.makedirs(inputs, exist_ok=True)
    os.makedirs(outputs, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)
    _clear_pngs(inputs)
    _clear_pngs(outputs)
    _clear_pngs(final_dir)

    # 边界预留 2 帧 margin 保证插帧边缘稳定，且严格钳位 >= 0 防止负 -ss 引发 4 帧时间漂移
    t_min = max(0.0, min(times) - 2.0 / 60.0)
    t_max = max(times) + 2.0 / 60.0
    duration = max(t_max - t_min, 1.0 / 60.0)
    count = max(1, int(math.ceil(duration * 60.0)) + 1)

    vf_chain = []
    if crop:
        vf_chain.append(crop)
    vf_chain.append("fps=60")
    vf_str = ",".join(vf_chain)

    # 1. 抽取 60fps 连续源帧
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{t_min:.6f}", "-i", str(src_mp4),
            "-frames:v", str(count), "-vf", vf_str,
            os.path.join(inputs, "%08d.png"),
        ],
        check=True,
    )
    input_frames = sorted(glob.glob(os.path.join(inputs, "*.png")))
    actual_count = len(input_frames)
    if actual_count == 0:
        raise RuntimeError(f"未能从 {src_mp4} (t_min={t_min:.4f}s) 抽取到任何源帧")
    # 靠近片尾时可能少于 count 帧：克隆尾帧补齐，避免越界崩溃并保持时间索引稳定
    while actual_count < count:
        actual_count += 1
        pad_path = os.path.join(inputs, f"{actual_count:08d}.png")
        shutil.copyfile(input_frames[-1], pad_path)
        input_frames.append(pad_path)

    # 2. 调用 RIFE 补至 120fps (2倍插帧)，不可用时安全回退
    rife_frames = None
    exe, model = find_rife_executable(engine)
    if exe:
        cmd = [exe, "-i", inputs, "-o", outputs, "-n", str(count * 2)]
        if model:
            cmd[5:5] = ["-m", model]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            cand = sorted(glob.glob(os.path.join(outputs, "*.png")))
            if len(cand) == count * 2:
                rife_frames = cand
            elif not allow_fallback:
                raise RuntimeError(f"RIFE 输出帧数不符: {len(cand)} vs {count * 2}")
        elif not allow_fallback:
            raise RuntimeError(f"RIFE 运行失败: {result.stderr[-2000:]}")
    elif not allow_fallback:
        raise FileNotFoundError(f"未找到 RIFE 可执行文件: {engine!r}")

    if rife_frames is None:
        _clear_pngs(outputs)
        rife_frames = _blend_interpolate_2x(input_frames, outputs)

    # 3. 毫秒级锁定采样到 final 序列
    for idx, t_req in enumerate(times):
        frame_idx = int(round((t_req - t_min) * 120.0))
        frame_idx = max(0, min(frame_idx, len(rife_frames) - 1))
        src_png = rife_frames[frame_idx]
        dst_png = os.path.join(final_dir, f"{idx + 1:08d}.png")
        shutil.copyfile(src_png, dst_png)

    final_frames = glob.glob(os.path.join(final_dir, "*.png"))
    if len(final_frames) != n_frames:
        raise RuntimeError(f"最终帧数异常: 预期 {n_frames}，实得 {len(final_frames)}")
    return final_dir
