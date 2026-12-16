"""在素材里找动作峰值与音频节奏/节拍峰值，给分镜单与时间轴卡点提供精准锚点。

功能模块：
1. 视觉主体动作峰值检测（原功能完整保留）：
   主体区（画面中央）和背景区（四周）分开算光流，排除环绕/平移运镜干扰，提取主体动作峰值。
2. 音频节奏 / 起音 (onset) / 节拍 (beat) 峰值检测：
   - 纯 NumPy 实现（无 scipy 硬依赖），融合对数频谱通量 (spectral flux) 与短时 RMS 起音包络；
   - 静音与底噪门限隔离（归一化前门控），杜绝静音/白噪底噪误报；
   - 跨音量电平鲁棒性（低音量与高音量混音保持一致检出）；
   - 基于 Fraction 有理数的精确帧索引换算，无 29.97 / 23.976 等分数帧率累积漂移；
   - 兼容单声道、立体声、多声道 WAV/容器文件，以及无音轨/空音频优雅降级。

用法:
  peaks.py 素材.mp4 [--top 20] [--fps 10] [--sheet 联系表.jpg]
  peaks.py 音频.wav --audio [--fps 30000/1001] [--top 20]
  peaks.py selftest
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import wave

import numpy as np

W, H = 320, 180

FpsInput = Union[int, float, str, Fraction]


# ---------------------------------------------------------------------------
# 精确帧率与时间戳换算（支持 29.97 / 23.976 / 30000/1001 / 24000/1001 零漂移）
# ---------------------------------------------------------------------------

def parse_fps(fps: FpsInput) -> Fraction:
    """将帧率解析为精确有理数 Fraction，避免分数帧率浮点累积漂移。"""
    if isinstance(fps, Fraction):
        frac = fps
    elif isinstance(fps, bool):
        raise ValueError(f"无效帧率: {fps!r}")
    elif isinstance(fps, int):
        frac = Fraction(fps, 1)
    elif isinstance(fps, float):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"帧率必须有限且为正: {fps!r}")
        frac = Fraction(str(fps))
    elif isinstance(fps, str):
        s = fps.strip()
        if not s:
            raise ValueError("帧率字符串不能为空")
        try:
            frac = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"无法解析帧率 {fps!r}: {exc}") from exc
    else:
        raise ValueError(f"不支持的帧率类型: {type(fps).__name__}")

    if frac <= 0:
        raise ValueError(f"帧率必须大于 0: {fps!r}")
    return frac


def time_to_frame(time_sec: Union[float, int, Fraction], fps: FpsInput) -> int:
    """用有理数将时间戳（秒）精确换算为最近整数帧索引。"""
    fps_frac = parse_fps(fps)
    if isinstance(time_sec, Fraction):
        t_frac = time_sec
    else:
        t_val = float(time_sec)
        if not math.isfinite(t_val):
            raise ValueError(f"时间戳必须有限: {time_sec!r}")
        t_frac = Fraction(str(t_val))
    return int(round(t_frac * fps_frac))


def sample_to_frame(sample_idx: int, sample_rate: int, fps: FpsInput) -> int:
    """直接由采样点索引与采样率精确换算为帧索引，完全消除中间浮点误差。"""
    if sample_rate <= 0:
        raise ValueError(f"采样率必须为正整数: {sample_rate}")
    fps_frac = parse_fps(fps)
    return int(round(Fraction(int(sample_idx), int(sample_rate)) * fps_frac))


def frame_to_time(frame_idx: int, fps: FpsInput) -> float:
    """将整数帧索引换算为时间戳（秒）。"""
    fps_frac = parse_fps(fps)
    return float(Fraction(int(frame_idx), 1) / fps_frac)


# ---------------------------------------------------------------------------
# 纯 NumPy 1D 局部峰值与突出度检测（无 scipy 硬依赖）
# ---------------------------------------------------------------------------

def _find_peaks_1d(
    x: np.ndarray,
    distance: int = 1,
    height: Optional[float] = None,
    prominence: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """纯 NumPy 局部极大值与拓扑突出度计算。

    返回 (indices, prominences)，indices 按升序排列。
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n < 3:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    distance = max(1, int(distance))

    # 1. 查找所有严格局部极大值及平顶极大值（取平顶中心点）
    cand_indices: List[int] = []
    i = 1
    while i < n - 1:
        if arr[i] > arr[i - 1]:
            if arr[i] > arr[i + 1]:
                cand_indices.append(i)
                i += 1
            elif arr[i] == arr[i + 1]:
                j = i + 1
                while j < n - 1 and arr[j] == arr[i]:
                    j += 1
                if arr[i] > arr[j]:
                    cand_indices.append((i + j - 1) // 2)
                i = j
            else:
                i += 1
        else:
            i += 1

    if not cand_indices:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    idx = np.asarray(cand_indices, dtype=np.int64)
    if height is not None:
        idx = idx[arr[idx] >= float(height)]
        if idx.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    # 2. 按峰值高度降序做最小距离非极大值抑制 (NMS)
    if distance > 1 and idx.size > 1:
        order = np.argsort(-arr[idx], kind="mergesort")
        keep = np.ones(idx.size, dtype=bool)
        for pos in order:
            if not keep[pos]:
                continue
            center = idx[pos]
            for other in range(idx.size):
                if other != pos and keep[other] and abs(int(idx[other]) - int(center)) < distance:
                    keep[other] = False
        idx = idx[keep]

    # 3. 计算拓扑突出度 (prominence)
    proms = np.empty(idx.size, dtype=np.float64)
    for k, p in enumerate(idx):
        val = arr[p]
        # 向左搜索直到遇到更高的点或边界，记录沿途最小值
        left_min = val
        j = int(p) - 1
        while j >= 0 and arr[j] <= val:
            if arr[j] < left_min:
                left_min = arr[j]
            j -= 1
        # 向右搜索直到遇到更高的点或边界，记录沿途最小值
        right_min = val
        j = int(p) + 1
        while j < n and arr[j] <= val:
            if arr[j] < right_min:
                right_min = arr[j]
            j += 1
        proms[k] = val - max(left_min, right_min)

    if prominence > 0.0:
        mask = proms >= float(prominence)
        idx = idx[mask]
        proms = proms[mask]

    return idx, proms


# ---------------------------------------------------------------------------
# 视觉动作峰值检测（原功能保留，scipy 缺失时自动回退至 _find_peaks_1d）
# ---------------------------------------------------------------------------

def frames(path, fps):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'fps={fps},scale={W}:{H},format=gray', '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE)
    while len(b := p.stdout.read(W * H)) == W * H:
        yield np.frombuffer(b, np.uint8).reshape(H, W)


def subject_motion(fr):
    """灰度帧序列 -> 每对相邻帧一行 (主体运动量, 背景运动量, 清晰度)。"""
    import cv2
    y0, y1, x0, x1 = H // 5, H * 4 // 5, W // 4, W * 3 // 4
    bgmask = np.ones((H, W), bool)
    bgmask[y0:y1, x0:x1] = False
    out, prev = [], None
    for g in fr:
        if prev is not None:
            f = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            bg = np.median(f[bgmask], axis=0)
            d = f[y0:y1, x0:x1]
            sub = np.percentile(np.minimum(np.linalg.norm(d, axis=2), np.linalg.norm(d - bg, axis=2)), 90)
            out.append((sub, np.linalg.norm(bg), cv2.Laplacian(g, cv2.CV_32F).var()))
        prev = g
    return np.array(out)


def peaks(sub, fps, top):
    dist = max(1, int(fps))  # 相邻候选至少隔 1 秒
    try:
        from scipy.signal import find_peaks
        idx, pr = find_peaks(sub, distance=dist, prominence=0)
        proms = pr['prominences']
    except ImportError:
        idx, proms = _find_peaks_1d(np.asarray(sub, dtype=np.float64), distance=dist, prominence=0.0)
    if len(idx) == 0:
        return []
    return sorted(int(i) for i in idx[np.argsort(-proms)[:top]])


def contact(path, times, sheet, cols=4, tw=240, th=135):
    import cv2
    rows = -(-len(times) // cols)
    canvas = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, t in enumerate(times):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', path, '-frames:v', '1', '-vf', f'scale={tw}:{th}',
                              '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
        if len(raw) == tw * th * 3:
            im = np.frombuffer(raw, np.uint8).reshape(th, tw, 3).copy()
            cv2.putText(im, f'{t:.1f}s', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            canvas[k // cols * th:(k // cols + 1) * th, k % cols * tw:(k % cols + 1) * tw] = im
    cv2.imencode('.jpg', canvas)[1].tofile(sheet)  # imwrite 写不了中文路径
    print(sheet)


# ---------------------------------------------------------------------------
# 音频加载与起音 / 节奏峰值检测
# ---------------------------------------------------------------------------

def _read_pcm_wav_mono(path: Path) -> Optional[Tuple[np.ndarray, int, int]]:
    """快速直读标准 PCM WAV（支持 8/16/24/32-bit，单/双/多声道），非标准 WAV 返回 None。"""
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getcomptype() != "NONE":
                return None
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if nchannels <= 0 or sr <= 0:
                return np.zeros(0, dtype=np.float32), max(1, sr), max(0, nchannels)
            if nframes == 0:
                return np.zeros(0, dtype=np.float32), sr, nchannels
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError):
        return None

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8)
        n_samp = raw_u8.size // 3
        raw_u8 = raw_u8[: n_samp * 3].reshape(-1, 3)
        # 24-bit little-endian 有符号扩展到 int32
        padded = np.zeros((n_samp, 4), dtype=np.uint8)
        padded[:, 1:4] = raw_u8
        data = (padded.view("<i4").ravel().astype(np.float32) / 256.0) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None

    total = (data.size // nchannels) * nchannels
    if total == 0:
        return np.zeros(0, dtype=np.float32), sr, nchannels
    data = data[:total]
    if nchannels > 1:
        data = data.reshape(-1, nchannels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr), int(nchannels)


def _resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """线性插值重采样（仅用于包络/起音分析，无需 scipy）。"""
    if src_sr == dst_sr or samples.size == 0:
        return samples
    new_len = max(1, int(round(samples.size * (dst_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def load_audio_mono(
    path: Union[str, Path],
    sample_rate: Optional[int] = 22050,
) -> Tuple[np.ndarray, int, int]:
    """读取音频或视频音轨为单声道 float32 波形 [-1, 1]。

    返回 (samples, actual_sample_rate, source_channels)。
    - 若路径不存在，抛出 FileNotFoundError。
    - 若视频文件没有音轨或音频为空，返回 (空数组, sample_rate or 22050, 0)，不崩溃。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"音频/媒体文件不存在: {path}")

    # 优先直读标准 PCM WAV，速度更快且零子进程开销
    if p.suffix.lower() == ".wav":
        wav_res = _read_pcm_wav_mono(p)
        if wav_res is not None:
            samples, src_sr, src_ch = wav_res
            if sample_rate is not None and sample_rate > 0 and src_sr != sample_rate:
                samples = _resample_linear(samples, src_sr, int(sample_rate))
                return samples, int(sample_rate), src_ch
            return samples, src_sr, src_ch

    # 非 WAV 或压缩格式：先用 ffprobe 确认是否存在音轨与原始声道数
    target_sr = int(sample_rate) if (sample_rate is not None and sample_rate > 0) else 22050
    src_ch = 0
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=channels,sample_rate",
                "-of", "json", str(p),
            ],
            capture_output=True, text=True, check=True,
        )
        meta = json.loads(probe.stdout or "{}")
        streams = meta.get("streams") or []
        if not streams:
            return np.zeros(0, dtype=np.float32), target_sr, 0
        src_ch = int(streams[0].get("channels") or 1)
        if sample_rate is None and streams[0].get("sample_rate"):
            target_sr = int(streams[0]["sample_rate"])
    except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError, ValueError):
        return np.zeros(0, dtype=np.float32), target_sr, 0

    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(p),
                "-vn", "-ac", "1", "-ar", str(target_sr),
                "-f", "f32le", "-",
            ],
            capture_output=True, check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return np.zeros(0, dtype=np.float32), target_sr, 0

    if not proc.stdout:
        return np.zeros(0, dtype=np.float32), target_sr, src_ch

    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return samples, target_sr, src_ch


def _normalize_samples_array(samples: np.ndarray) -> np.ndarray:
    """将任意通道数或整型 PCM 波形统一为单声道 float32 [-1, 1]。"""
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim == 2:
        # 支持 (N, C) 立体声/多声道
        arr = arr.astype(np.float32).mean(axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"不支持高于二维的音频波形数组: shape={arr.shape}")

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        out = arr.astype(np.float32) / scale
    else:
        out = arr.astype(np.float32, copy=False)

    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _rolling_median_mad(x: np.ndarray, half_win: int) -> Tuple[np.ndarray, np.ndarray]:
    """计算局部滑窗中位数与 MAD（中位绝对偏差），用于自适应起音门限。"""
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    half_win = max(1, int(half_win))
    med = np.empty(n, dtype=np.float64)
    mad = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        win = x[lo:hi]
        m = float(np.median(win))
        med[i] = m
        mad[i] = float(np.median(np.abs(win - m)))
    return med, mad


def detect_audio_peaks_from_samples(
    samples: np.ndarray,
    sample_rate: int,
    fps: FpsInput = "30/1",
    *,
    min_interval_sec: float = 0.15,
    noise_floor_db: float = -50.0,
    sensitivity: float = 1.0,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """从音频采样数组中检测起音/节奏峰值，返回按时间排序的峰值列表。

    每项包含:
      - time_sec: 峰值时间戳（秒）
      - sample_idx: 精确采样点索引
      - frame: 基于 Fraction 精确换算的视频帧索引
      - strength: 归一化起音强度 (0..1]
      - rms_db: 局部窗口 RMS 电平 (dBFS)
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate 必须为正整数: {sample_rate}")
    if min_interval_sec <= 0 or not math.isfinite(min_interval_sec):
        raise ValueError(f"min_interval_sec 必须有限且为正: {min_interval_sec}")
    if sensitivity <= 0 or not math.isfinite(sensitivity):
        raise ValueError(f"sensitivity 必须有限且为正: {sensitivity}")

    fps_frac = parse_fps(fps)
    mono = _normalize_samples_array(samples)
    if mono.size == 0:
        return []

    # 1. 归一化前先做静音 / 底噪绝对门控，彻底避免将静音底噪放大产生误报
    floor_lin = 10.0 ** (float(noise_floor_db) / 20.0)
    peak_amp = float(np.max(np.abs(mono)))
    if peak_amp < floor_lin:
        return []

    # 选择短时分析窗（~23ms 窗长，~5ms 步长，兼顾频率分辨与时间精度）
    hop = max(16, int(round(sample_rate * 0.005)))
    win_size = 1
    target_win = max(64, int(round(sample_rate * 0.023)))
    while win_size < target_win:
        win_size *= 2
    if mono.size < win_size:
        return []

    # 2. 按帧切窗计算短时 RMS 与 STFT 对数幅度谱
    n_frames = 1 + (mono.size - win_size) // hop
    if n_frames < 3:
        return []

    # 电平归一化（仅在通过绝对静音/底噪门控后执行，确保不同混音音量检出一致）
    norm_scale = max(peak_amp, 1e-9)
    sig = mono / norm_scale

    starts = np.arange(n_frames, dtype=np.int64) * hop
    idx_grid = starts[:, None] + np.arange(win_size, dtype=np.int64)[None, :]
    frames_raw = mono[idx_grid]
    frames_norm = sig[idx_grid]

    # 原始电平短时 RMS（用于每帧绝对门控与 dBFS 报告）
    frame_rms = np.sqrt(np.mean(frames_raw.astype(np.float64) ** 2, axis=1))
    frame_peak = np.max(np.abs(frames_raw), axis=1)
    if float(np.max(frame_rms)) < floor_lin:
        return []

    # 归一化后 Hann 窗 STFT
    hann = np.hanning(win_size).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames_norm * hann[None, :], axis=1)).astype(np.float64)
    log_spec = np.log1p(10.0 * spec)

    # 正向频谱通量 (half-wave rectified spectral flux)
    spec_diff = np.diff(log_spec, axis=0, prepend=log_spec[0:1])
    flux = np.mean(np.maximum(spec_diff, 0.0), axis=1)

    # 正向对数能量起音 (energy onset)
    norm_rms = np.sqrt(np.mean(frames_norm.astype(np.float64) ** 2, axis=1))
    log_rms = np.log1p(20.0 * norm_rms)
    rms_onset = np.maximum(np.diff(log_rms, prepend=log_rms[0]), 0.0)

    # 融合起音包络：若未归一化前的频谱通量与能量起音都极微弱（例如平稳纯音的窗相位微抖动），
    # 直接判定无节奏起音，避免将 1e-4 级微抖动归一化放大为伪峰值
    flux_scale = float(np.percentile(flux, 99.5)) if flux.size > 0 else 0.0
    rms_scale = float(np.percentile(rms_onset, 99.5)) if rms_onset.size > 0 else 0.0
    if flux_scale < 0.015 and rms_scale < 0.03:
        return []

    norm_flux = flux / flux_scale if flux_scale >= 0.015 else np.zeros_like(flux)
    norm_rms_onset = rms_onset / rms_scale if rms_scale >= 0.03 else np.zeros_like(rms_onset)
    onset = 0.65 * norm_flux + 0.35 * norm_rms_onset

    # 3. 平稳信号/白噪声判别：若起音曲线缺乏明显尖峰（峰/中位比过低），判定无节奏起音
    onset_max = float(np.max(onset))
    onset_med = float(np.median(onset))
    if onset_max <= 1e-6:
        return []
    # 平稳宽带白噪声每帧都有均匀随机频谱波动，峰/中位比通常在 1.5~2.5；真实打击乐/节拍通常 >> 5
    if onset_med > 0 and (onset_max / onset_med) < 3.5:
        return []

    # 4. 自适应局部阈值（中位数 + MAD）
    half_win_frames = max(4, int(round(0.25 / (hop / float(sample_rate)))))
    loc_med, loc_mad = _rolling_median_mad(onset, half_win_frames)
    # sensitivity 越大，门限越低（越敏感）；默认 sensitivity=1.0
    k_mad = 3.0 / float(sensitivity)
    delta = max(0.08 / float(sensitivity), 0.12 * onset_max / float(sensitivity))
    adaptive_thresh = loc_med + k_mad * np.maximum(loc_mad, 0.015) + delta

    excess = np.maximum(onset - adaptive_thresh, 0.0)
    if float(np.max(excess)) <= 0.0:
        return []

    min_dist_frames = max(1, int(round(min_interval_sec * sample_rate / float(hop))))
    peak_idx, _ = _find_peaks_1d(excess, distance=min_dist_frames, height=1e-6, prominence=0.0)
    if peak_idx.size == 0:
        return []

    # 5. 逐峰过滤局部底噪并精修起音采样点位置
    results: List[Dict[str, Any]] = []
    max_strength = float(np.max(onset[peak_idx])) if peak_idx.size > 0 else 1.0
    for p_idx in peak_idx:
        p = int(p_idx)
        # 局部静音门控：该帧（或紧邻后一帧）RMS 必须高于绝对底噪门限
        local_hi = min(n_frames, p + 2)
        loc_peak_amp = float(np.max(frame_peak[p:local_hi]))
        loc_rms = float(np.max(frame_rms[p:local_hi]))
        if loc_peak_amp < floor_lin or loc_rms < floor_lin:
            continue

        # 精修起音点：在当前分析窗内定位最陡峭的能量上升点（消除半窗长偏移）
        seg_start = int(starts[p])
        seg_end = min(mono.size, seg_start + win_size)
        seg = np.abs(mono[seg_start:seg_end])
        if seg.size > 0:
            seg_max = float(np.max(seg))
            above = np.flatnonzero(seg >= 0.35 * seg_max)
            offset = int(above[0]) if above.size > 0 else int(np.argmax(seg))
        else:
            offset = 0
        sample_idx = seg_start + offset

        t_sec = sample_idx / float(sample_rate)
        frame_idx = sample_to_frame(sample_idx, sample_rate, fps_frac)
        strength = min(1.0, float(onset[p]) / max(max_strength, 1e-9))
        rms_db = 20.0 * math.log10(max(loc_rms, 1e-12))

        results.append({
            "time_sec": round(t_sec, 6),
            "sample_idx": int(sample_idx),
            "frame": int(frame_idx),
            "strength": round(strength, 4),
            "rms_db": round(rms_db, 2),
        })

    if top_k is not None and top_k >= 0 and len(results) > top_k:
        results = sorted(results, key=lambda r: (-r["strength"], r["sample_idx"]))[:top_k]
        results.sort(key=lambda r: r["sample_idx"])

    return results


def estimate_bpm(peak_times: Sequence[float], min_bpm: float = 50.0, max_bpm: float = 220.0) -> Optional[float]:
    """根据起音时间戳序列的中位相邻间隔估算 BPM（折叠到 [min_bpm, max_bpm] 区间）。"""
    if len(peak_times) < 2:
        return None
    times = np.sort(np.asarray(peak_times, dtype=np.float64))
    ioi = np.diff(times)
    ioi = ioi[ioi > 1e-3]
    if ioi.size == 0:
        return None
    med_ioi = float(np.median(ioi))
    if med_ioi <= 0:
        return None
    bpm = 60.0 / med_ioi
    while bpm < min_bpm:
        bpm *= 2.0
    while bpm > max_bpm:
        bpm /= 2.0
    return round(bpm, 2)


def detect_audio_peaks(
    path: Union[str, Path],
    fps: FpsInput = "30/1",
    *,
    sample_rate: Optional[int] = 22050,
    min_interval_sec: float = 0.15,
    noise_floor_db: float = -50.0,
    sensitivity: float = 1.0,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """从音频或视频文件中检测音频起音/节拍峰值。无音轨时优雅返回空列表。"""
    samples, actual_sr, channels = load_audio_mono(path, sample_rate=sample_rate)
    if channels == 0 or samples.size == 0:
        return []
    return detect_audio_peaks_from_samples(
        samples,
        actual_sr,
        fps=fps,
        min_interval_sec=min_interval_sec,
        noise_floor_db=noise_floor_db,
        sensitivity=sensitivity,
        top_k=top_k,
    )


def analyze_audio_rhythm(
    path: Union[str, Path],
    fps: FpsInput = "30/1",
    *,
    sample_rate: Optional[int] = 22050,
    min_interval_sec: float = 0.15,
    noise_floor_db: float = -50.0,
    sensitivity: float = 1.0,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """完整分析音频/视频音轨的节奏信息，返回结构化字典。"""
    fps_frac = parse_fps(fps)
    fps_str = f"{fps_frac.numerator}/{fps_frac.denominator}"
    samples, actual_sr, channels = load_audio_mono(path, sample_rate=sample_rate)
    has_audio = channels > 0 and samples.size > 0
    duration_sec = (samples.size / float(actual_sr)) if has_audio else 0.0
    total_frames = sample_to_frame(samples.size, actual_sr, fps_frac) if has_audio else 0

    if not has_audio:
        return {
            "has_audio": False,
            "duration_sec": 0.0,
            "sample_rate": int(actual_sr),
            "channels": 0,
            "fps": float(fps_frac),
            "fps_str": fps_str,
            "total_frames": 0,
            "estimated_bpm": None,
            "peaks": [],
            "beat_frames": [],
        }

    detected = detect_audio_peaks_from_samples(
        samples,
        actual_sr,
        fps=fps_frac,
        min_interval_sec=min_interval_sec,
        noise_floor_db=noise_floor_db,
        sensitivity=sensitivity,
        top_k=top_k,
    )
    beat_frames = sorted({int(p["frame"]) for p in detected if p["frame"] >= 0})
    bpm = estimate_bpm([p["time_sec"] for p in detected])

    return {
        "has_audio": True,
        "duration_sec": round(duration_sec, 6),
        "sample_rate": int(actual_sr),
        "channels": int(channels),
        "fps": float(fps_frac),
        "fps_str": fps_str,
        "total_frames": int(total_frames),
        "estimated_bpm": bpm,
        "peaks": detected,
        "beat_frames": beat_frames,
    }


# ---------------------------------------------------------------------------
# CLI 入口与自检
# ---------------------------------------------------------------------------

def main(path, top, fps, sheet, audio_mode=False):
    if audio_mode:
        info = analyze_audio_rhythm(path, fps=fps, top_k=top)
        if not info["has_audio"]:
            print(f"无音轨或音频为空：{path}")
            return
        print(f"音频 {path}  时长 {info['duration_sec']:.3f}s  采样率 {info['sample_rate']}Hz  "
              f"声道 {info['channels']}  估算BPM {info['estimated_bpm']}  峰值 {len(info['peaks'])}")
        for p in info["peaks"]:
            print(f"  t={p['time_sec']:.3f}s  F{p['frame']}  强度={p['strength']:.3f}  RMS={p['rms_db']:.1f}dBFS")
        return

    fps_val = float(parse_fps(fps))
    m = subject_motion(frames(path, fps_val))
    if not len(m):
        raise SystemExit(f'没读到帧：{path}')
    pk = peaks(m[:, 0], fps_val, top)
    for i in pk:
        print(f'{path}@{(i + 1) / fps_val:.1f}  主体 {m[i, 0]:.2f}  背景 {m[i, 1]:.2f}  清晰度 {m[i, 2]:.0f}')
    if sheet:
        contact(path, [(i + 1) / fps_val for i in pk], sheet)


def selftest():
    import cv2
    rng = np.random.default_rng(0)
    def tex(h, w):
        return cv2.GaussianBlur(rng.integers(0, 255, (h, w)).astype(np.uint8), (0, 0), 3)
    bg, obj = tex(H, W + 80), tex(60, 60)
    fr = []
    for i in range(80):
        pan = 4 * max(0, min(i - 60, 5))  # 60–65 帧背景平移、中央小块不动：环绕运镜，不该算动作
        g = bg[:, pan:pan + W].copy()
        x = 130 + 6 * max(0, min(i - 30, 5))  # 30–35 帧中央小块移动：动作
        g[60:120, x:x + 60] = obj
        fr.append(g)
    m = subject_motion(fr)
    pk = peaks(m[:, 0], 10, 3)
    assert any(29 <= i <= 35 for i in pk), pk
    assert m[60:65, 0].max() < 0.5 * m[30:35, 0].max(), (m[60:65, 0].max(), m[30:35, 0].max())
    assert m[60:65, 1].max() > 2, m[60:65, 1]

    # 音频起音检测自检：合成 120 BPM 脉冲，校验静音无误报与脉冲精准检出
    sr = 22050
    sig = np.zeros(sr * 3, dtype=np.float32)
    expected_times = [0.5, 1.0, 1.5, 2.0, 2.5]
    burst_t = np.arange(int(sr * 0.04)) / float(sr)
    burst = (0.8 * np.exp(-burst_t * 60.0) * np.sin(2 * np.pi * 180.0 * burst_t)).astype(np.float32)
    for t in expected_times:
        s0 = int(round(t * sr))
        sig[s0:s0 + burst.size] += burst
    apks = detect_audio_peaks_from_samples(sig, sr, fps="30000/1001")
    assert len(apks) == len(expected_times), apks
    for det, exp in zip(apks, expected_times):
        assert abs(det["time_sec"] - exp) < 0.025, (det, exp)
    assert detect_audio_peaks_from_samples(np.zeros(sr * 2, dtype=np.float32), sr) == []
    print('selftest ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('path')
        ap.add_argument('--top', type=int, default=20)
        ap.add_argument('--fps', default='10')
        ap.add_argument('--sheet')
        ap.add_argument('--audio', action='store_true', help='检测音频起音/节拍峰值')
        a = ap.parse_args()
        main(a.path, a.top, a.fps, a.sheet, audio_mode=a.audio)
