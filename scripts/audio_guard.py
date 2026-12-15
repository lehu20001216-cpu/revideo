"""revideo 通用工具：短切片音频安全阀、视听同步/漂移校验与削波诊断。

提供：
1. safe_audio_slice: 杜绝快切蒙太奇中短切片运行 atempo 导致的 WSOLA 颗粒破碎杂音，
   以及画面反转时的怪异倒吸气音效；校验源音轨存在性、采样率与时长边界。
2. probe_audio_stream: 探测音频/视频流元数据（时长、采样率、声道、编码、视频帧率/时长）。
3. measure_audio_levels: 测量峰值/RMS 电平 (dBFS)、静音状态与削波 (clipping) 比例。
4. verify_audio_sync: 严格校验音画时长漂移、预期帧数/时长对齐、采样率合规性与削波失真，
   并输出可操作的诊断建议。
5. format_audio_guard_report: 格式化人类可读的 PASS/FAIL 诊断报告。
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Union
import wave

import numpy as np


def _parse_fps_fraction(fps: Union[int, float, str, Fraction]) -> Fraction:
    """将帧率解析为精确有理数 Fraction。"""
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
        frac = Fraction(s)
    else:
        raise ValueError(f"不支持的帧率类型: {type(fps).__name__}")
    if frac <= 0:
        raise ValueError(f"帧率必须大于 0: {fps!r}")
    return frac


def safe_audio_slice(src_mp4, start_t, duration, speed=1.0, is_reverse=False,
                     volume_db=0.0, out_wav=None, min_stretch_dur=0.233,
                     sample_rate=48000, channels=2):
    """安全生成音频切片。

    参数:
      src_mp4: 源音频/视频文件路径
      start_t: 起始时间戳 (秒)
      duration: 切片目标时长 (秒)
      speed: 目标播放速度 (倍率)
      is_reverse: 画面是否倒放；若为 True 且未显式指定反转音频，则输出静音防杂音
      volume_db: 音量增益 (dB)
      out_wav: 输出 WAV 路径
      min_stretch_dur: 允许执行 atempo 时间拉伸的最短时长门限 (秒，默认 0.233 秒即 7 帧)，低于该门限禁止慢放拉伸
      sample_rate: 输出采样率 (Hz，默认 48000)
      channels: 输出声道数 (默认 2)
    """
    if out_wav is None:
        raise ValueError('必须指定 out_wav 输出路径')
    if (not all(math.isfinite(v) for v in (duration, speed, start_t, volume_db, min_stretch_dur))
            or duration <= 0 or speed <= 0 or start_t < 0 or min_stretch_dur < 0):
        raise ValueError('duration、speed 必须有限且为正；start_t 和 min_stretch_dur 必须有限且非负')
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate < 8000:
        raise ValueError(f'输出采样率无效: {sample_rate!r}，须为 >= 8000 的整数')
    if not isinstance(channels, int) or isinstance(channels, bool) or channels not in (1, 2):
        raise ValueError(f'输出声道数无效: {channels!r}，仅支持 1 (mono) 或 2 (stereo)')

    cl_name = "mono" if channels == 1 else "stereo"

    # 1. 倒放镜头默认不倒放原声（避免吸气倒放怪音，直接生成静音垫轨）
    if is_reverse:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                        "-i", f"anullsrc=r={sample_rate}:cl={cl_name}", "-t", f"{duration:.4f}", out_wav], check=True)
        return out_wav

    # 2. 超短切片（例如 <= 7 帧，0.233 秒）若做慢速拉伸 (speed < 1.0)，禁止使用 atempo
    if duration <= min_stretch_dur and speed < 1.0:
        # 直接输出静音填充，防止 WSOLA 颗粒严重破碎失真
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                        "-i", f"anullsrc=r={sample_rate}:cl={cl_name}", "-t", f"{duration:.4f}", out_wav], check=True)
        return out_wav

    if not Path(src_mp4).is_file():
        raise FileNotFoundError(f'源音频/视频文件不存在：{src_mp4}')

    # 缺失源音频不能由 apad 静默掩盖；只允许滤镜自身的边界补齐。
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'a:0',
        '-show_entries', 'stream=duration,sample_rate,channels:format=duration', '-of', 'json', str(src_mp4)]))
    if not info.get('streams'):
        raise ValueError('源文件没有音轨')
    astream = info['streams'][0]
    src_sr_raw = astream.get('sample_rate')
    if src_sr_raw is not None:
        try:
            src_sr = int(src_sr_raw)
        except (TypeError, ValueError):
            src_sr = 0
        if src_sr <= 0:
            raise ValueError(f'源音频采样率无效：{src_sr_raw!r}')
    available = float(astream.get('duration', info.get('format', {}).get('duration', 'nan')))
    if not math.isfinite(available) or available <= 0 or start_t + duration * speed > available + 0.001:
        raise ValueError(f'源音频不足：需到 {start_t + duration * speed:.4f} 秒，源长 {available:.4f} 秒')

    # 3. 正常时长切片执行标准处理
    tempo_filters = []
    if speed != 1.0:
        curr = speed
        while curr < 0.5:
            tempo_filters.append("atempo=0.5")
            curr /= 0.5
        while curr > 2.0:
            tempo_filters.append('atempo=2.0')
            curr /= 2.0
        tempo_filters.append(f"atempo={curr:.8g}")

    af_parts = ["asetpts=PTS-STARTPTS"]
    if tempo_filters:
        af_parts.extend(tempo_filters)
    af_parts.extend(["apad", f"atrim=duration={duration:.4f}"])
    if volume_db != 0.0:
        af_parts.append(f"volume={volume_db:+.1f}dB")

    # 微淡入淡出（各 20ms）消除拼接边界直流跳变和点击音 (pop/click)
    fade_d = min(0.02, duration / 4.0)
    if fade_d > 0.005:
        af_parts.append(f"afade=t=in:st=0:d={fade_d:.4f}")
        af_parts.append(f"afade=t=out:st={duration - fade_d:.4f}:d={fade_d:.4f}")

    af_str = ",".join(af_parts)
    common = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start_t:.4f}", "-t", f"{duration * speed + 0.1:.4f}", "-i", str(src_mp4)]
    subprocess.run(common + ["-vn", "-af", af_str, "-ar", str(sample_rate), "-ac", str(channels), str(out_wav)], check=True)
    return out_wav


def _probe_pcm_wav(path: Path) -> Optional[Dict[str, Any]]:
    """直读标准 WAV 头部元数据，加速单元测试与纯 WAV 校验。"""
    try:
        with wave.open(str(path), "rb") as wf:
            sr = int(wf.getframerate())
            ch = int(wf.getnchannels())
            nframes = int(wf.getnframes())
            dur = (nframes / float(sr)) if sr > 0 else 0.0
            return {
                "has_audio": True,
                "has_video": False,
                "audio_duration": dur,
                "sample_rate": sr,
                "channels": ch,
                "codec_name": f"pcm_s{wf.getsampwidth() * 8}le",
                "video_duration": None,
                "video_fps": None,
                "video_frames": None,
                "format_duration": dur,
            }
    except (wave.Error, EOFError, OSError):
        return None


def probe_audio_stream(media_path: Union[str, Path]) -> Dict[str, Any]:
    """探测媒体文件的音频流与视频流基础元数据。"""
    p = Path(media_path)
    if not p.is_file():
        raise FileNotFoundError(f"媒体文件不存在: {media_path}")

    if p.suffix.lower() == ".wav":
        wav_meta = _probe_pcm_wav(p)
        if wav_meta is not None:
            return wav_meta

    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=codec_type,codec_name,duration,sample_rate,channels,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(p),
        ],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(res.stdout or "{}")
    streams = meta.get("streams") or []
    fmt_dur_raw = (meta.get("format") or {}).get("duration")
    fmt_dur = float(fmt_dur_raw) if fmt_dur_raw not in (None, "N/A") else None

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)

    def _safe_float(val: Any) -> Optional[float]:
        if val in (None, "N/A", ""):
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    def _safe_int(val: Any) -> Optional[int]:
        if val in (None, "N/A", ""):
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    audio_dur = None
    sample_rate = None
    channels = None
    codec_name = None
    if a_stream is not None:
        audio_dur = _safe_float(a_stream.get("duration"))
        if audio_dur is None:
            audio_dur = fmt_dur
        sample_rate = _safe_int(a_stream.get("sample_rate"))
        channels = _safe_int(a_stream.get("channels"))
        codec_name = a_stream.get("codec_name")

    video_dur = None
    video_fps = None
    video_frames = None
    if v_stream is not None:
        video_dur = _safe_float(v_stream.get("duration"))
        if video_dur is None:
            video_dur = fmt_dur
        fps_raw = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate")
        if fps_raw and fps_raw != "0/0":
            try:
                video_fps = str(Fraction(fps_raw))
            except (ValueError, ZeroDivisionError):
                video_fps = None
        video_frames = _safe_int(v_stream.get("nb_frames"))

    return {
        "has_audio": a_stream is not None,
        "has_video": v_stream is not None,
        "audio_duration": audio_dur,
        "sample_rate": sample_rate,
        "channels": channels,
        "codec_name": codec_name,
        "video_duration": video_dur,
        "video_fps": video_fps,
        "video_frames": video_frames,
        "format_duration": fmt_dur,
    }


def _read_audio_samples_for_levels(audio_path: Path) -> tuple:
    """读取音频原始浮点样本（保留多声道用于准确削波检测）。"""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getcomptype() == "NONE":
                    sr = int(wf.getframerate())
                    ch = int(wf.getnchannels())
                    sw = int(wf.getsampwidth())
                    nframes = int(wf.getnframes())
                    raw = wf.readframes(nframes)
                    if nframes == 0 or ch <= 0 or sr <= 0:
                        return np.zeros(0, dtype=np.float32), sr, ch
                    if sw == 1:
                        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                    elif sw == 2:
                        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    elif sw == 3:
                        u8 = np.frombuffer(raw, dtype=np.uint8)
                        n_s = u8.size // 3
                        padded = np.zeros((n_s, 4), dtype=np.uint8)
                        padded[:, 1:4] = u8[: n_s * 3].reshape(-1, 3)
                        data = (padded.view("<i4").ravel().astype(np.float32) / 256.0) / 8388608.0
                    elif sw == 4:
                        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
                    else:
                        data = None
                    if data is not None:
                        return data, sr, ch
        except (wave.Error, EOFError, OSError):
            pass

    meta = probe_audio_stream(audio_path)
    if not meta["has_audio"]:
        return np.zeros(0, dtype=np.float32), 0, 0
    sr = int(meta["sample_rate"] or 48000)
    ch = int(meta["channels"] or 1)
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path),
            "-vn", "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-",
        ],
        capture_output=True, check=True,
    )
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32), sr, ch
    return np.frombuffer(proc.stdout, dtype=np.float32).copy(), sr, ch


def measure_audio_levels(
    audio_path: Union[str, Path],
    *,
    clip_threshold: float = 0.999,
    max_clip_ratio: float = 0.001,
    silence_dbfs: float = -60.0,
) -> Dict[str, Any]:
    """测量音频的峰值电平、RMS 电平、削波统计与静音状态。"""
    p = Path(audio_path)
    if not p.is_file():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    samples, sr, ch = _read_audio_samples_for_levels(p)
    if samples.size == 0 or sr <= 0 or ch <= 0:
        return {
            "duration_sec": 0.0,
            "sample_rate": int(sr),
            "channels": int(ch),
            "num_samples": 0,
            "peak_linear": 0.0,
            "peak_dbfs": float("-inf"),
            "rms_dbfs": float("-inf"),
            "clipped_samples": 0,
            "clipping_ratio": 0.0,
            "is_silent": True,
            "is_clipping": False,
        }

    abs_s = np.abs(samples.astype(np.float64))
    peak_lin = float(np.max(abs_s))
    rms_lin = float(np.sqrt(np.mean(abs_s ** 2)))
    peak_dbfs = 20.0 * math.log10(peak_lin) if peak_lin > 1e-12 else float("-inf")
    rms_dbfs = 20.0 * math.log10(rms_lin) if rms_lin > 1e-12 else float("-inf")

    clipped_mask = abs_s >= float(clip_threshold)
    clipped_count = int(np.sum(clipped_mask))
    clip_ratio = clipped_count / float(samples.size)
    num_frames = samples.size // max(1, ch)
    duration_sec = num_frames / float(sr)

    return {
        "duration_sec": round(duration_sec, 6),
        "sample_rate": int(sr),
        "channels": int(ch),
        "num_samples": int(samples.size),
        "peak_linear": round(peak_lin, 6),
        "peak_dbfs": round(peak_dbfs, 2) if math.isfinite(peak_dbfs) else float("-inf"),
        "rms_dbfs": round(rms_dbfs, 2) if math.isfinite(rms_dbfs) else float("-inf"),
        "clipped_samples": clipped_count,
        "clipping_ratio": round(clip_ratio, 6),
        "is_silent": (not math.isfinite(rms_dbfs)) or rms_dbfs < float(silence_dbfs),
        "is_clipping": clipped_count > 0 and clip_ratio >= float(max_clip_ratio),
    }


def verify_audio_sync(
    media_path: Union[str, Path],
    *,
    audio_path: Optional[Union[str, Path]] = None,
    expected_duration: Optional[float] = None,
    expected_frames: Optional[int] = None,
    fps: Optional[Union[int, float, str, Fraction]] = None,
    expected_sample_rate: Optional[int] = None,
    max_drift_ms: float = 40.0,
    clip_threshold: float = 0.999,
    max_clip_ratio: float = 0.001,
    allow_silence: bool = False,
) -> Dict[str, Any]:
    """校验音频/视频同步漂移、时长、采样率与削波失真，返回结构化诊断结果。

    支持两种模式：
    - 单文件模式：传入 muxed MP4 或纯音频 WAV (`audio_path=None`)；
    - 音画分离模式：传入视频 `media_path` 与独立音轨 `audio_path`。
    """
    if max_drift_ms < 0 or not math.isfinite(max_drift_ms):
        raise ValueError(f"max_drift_ms 必须有限且非负: {max_drift_ms!r}")

    issues: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {
        "audio_duration_sec": None,
        "video_duration_sec": None,
        "expected_duration_sec": None,
        "av_drift_ms": None,
        "expected_drift_ms": None,
        "sample_rate": None,
        "channels": None,
        "peak_dbfs": None,
        "rms_dbfs": None,
        "clipped_samples": 0,
        "clipping_ratio": 0.0,
    }

    def _add_issue(severity: str, code: str, message: str, suggestion: str) -> None:
        issues.append({
            "severity": severity,
            "code": code,
            "message": message,
            "suggestion": suggestion,
        })

    media_p = Path(media_path)
    if not media_p.is_file():
        _add_issue("error", "MISSING_MEDIA", f"媒体文件不存在: {media_path}", "检查输入路径并确认渲染或导出已完成。")
        return {"ok": False, "issues": issues, "metrics": metrics}

    audio_target = Path(audio_path) if audio_path is not None else media_p
    if audio_path is not None and not audio_target.is_file():
        _add_issue("error", "MISSING_AUDIO_FILE", f"独立音频文件不存在: {audio_path}", "检查音轨路径或重新生成音频轨。")
        return {"ok": False, "issues": issues, "metrics": metrics}

    # 1. 探测视频与音频流元数据
    try:
        video_meta = probe_audio_stream(media_p)
        audio_meta = video_meta if audio_path is None else probe_audio_stream(audio_target)
    except Exception as exc:
        _add_issue("error", "PROBE_FAILED", f"无法解析媒体流: {exc}", "确认文件未损坏且 ffprobe 可正常读取。")
        return {"ok": False, "issues": issues, "metrics": metrics}

    if video_meta.get("has_video") and video_meta.get("video_duration") is not None:
        metrics["video_duration_sec"] = round(float(video_meta["video_duration"]), 6)

    if not audio_meta.get("has_audio"):
        _add_issue(
            "error",
            "MISSING_AUDIO_STREAM",
            f"文件不包含音轨: {audio_target}",
            "请确认混流命令未误加 -an，或通过 --music 指定有效参考音轨。",
        )
        return {"ok": False, "issues": issues, "metrics": metrics}

    sr = audio_meta.get("sample_rate")
    ch = audio_meta.get("channels")
    a_dur = audio_meta.get("audio_duration")
    metrics["sample_rate"] = sr
    metrics["channels"] = ch
    metrics["audio_duration_sec"] = round(float(a_dur), 6) if a_dur is not None else None

    # 2. 采样率与声道合法性校验
    if sr is None or sr <= 0:
        _add_issue("error", "INVALID_SAMPLE_RATE", f"音频采样率无效: {sr!r}", "请使用 ffmpeg -ar 48000 重新规范化采样率。")
    elif expected_sample_rate is not None and sr != int(expected_sample_rate):
        _add_issue(
            "error",
            "SAMPLE_RATE_MISMATCH",
            f"音频采样率 {sr} Hz 与预期 {expected_sample_rate} Hz 不一致",
            f"请使用 ffmpeg -ar {expected_sample_rate} 统一重采样后再混流，避免播放变速或漂移。",
        )

    if ch is None or ch <= 0:
        _add_issue("error", "INVALID_CHANNELS", f"音频声道数无效: {ch!r}", "请使用 -ac 2 输出标准立体声。")

    if a_dur is None or not math.isfinite(a_dur) or a_dur <= 0:
        _add_issue("error", "INVALID_AUDIO_DURATION", f"音频时长无效: {a_dur!r}", "请检查源音频是否为空或头信息损坏。")

    # 3. 计算预期时长（优先使用显式 expected_duration，否则用 expected_frames / Fraction(fps)）
    target_dur: Optional[float] = None
    if expected_duration is not None:
        if not math.isfinite(expected_duration) or expected_duration <= 0:
            raise ValueError(f"expected_duration 必须有限且为正: {expected_duration!r}")
        target_dur = float(expected_duration)
    elif expected_frames is not None:
        if expected_frames <= 0:
            raise ValueError(f"expected_frames 必须为正整数: {expected_frames!r}")
        fps_src = fps if fps is not None else video_meta.get("video_fps")
        if fps_src is None:
            raise ValueError("指定 expected_frames 时必须提供 fps 或包含视频流的媒体文件")
        fps_frac = _parse_fps_fraction(fps_src)
        target_dur = float(Fraction(int(expected_frames), 1) / fps_frac)

    if target_dur is not None:
        metrics["expected_duration_sec"] = round(target_dur, 6)

    # 4. 音画时长漂移与预期时长漂移校验
    if a_dur is not None and math.isfinite(a_dur) and a_dur > 0:
        v_dur = metrics["video_duration_sec"]
        if v_dur is not None:
            av_drift_ms = (a_dur - v_dur) * 1000.0
            metrics["av_drift_ms"] = round(av_drift_ms, 2)
            if abs(av_drift_ms) > max_drift_ms:
                direction = "长于" if av_drift_ms > 0 else "短于"
                _add_issue(
                    "error",
                    "AV_DURATION_DRIFT",
                    f"音画时长漂移 {av_drift_ms:+.1f} ms（音频 {a_dur:.4f}s {direction}视频 {v_dur:.4f}s，容差 ±{max_drift_ms:.1f} ms）",
                    f"请用 atrim=duration={v_dur:.4f} + apad 对齐音轨长度，或检查分数帧率/atempo 换算精度。",
                )

        if target_dur is not None:
            exp_drift_ms = (a_dur - target_dur) * 1000.0
            metrics["expected_drift_ms"] = round(exp_drift_ms, 2)
            if abs(exp_drift_ms) > max_drift_ms:
                _add_issue(
                    "error",
                    "EXPECTED_DURATION_DRIFT",
                    f"音频时长与目标时间轴偏差 {exp_drift_ms:+.1f} ms（实际 {a_dur:.4f}s vs 预期 {target_dur:.4f}s，容差 ±{max_drift_ms:.1f} ms）",
                    f"请将音轨精确裁剪/补齐至 {target_dur:.4f}s（-t {target_dur:.4f}）并核对 fps 有理数换算。",
                )

    # 5. 电平、削波与静音诊断
    try:
        levels = measure_audio_levels(audio_target, clip_threshold=clip_threshold, max_clip_ratio=max_clip_ratio)
        metrics["peak_dbfs"] = levels["peak_dbfs"]
        metrics["rms_dbfs"] = levels["rms_dbfs"]
        metrics["clipped_samples"] = levels["clipped_samples"]
        metrics["clipping_ratio"] = levels["clipping_ratio"]

        if levels["is_clipping"]:
            _add_issue(
                "error",
                "AUDIO_CLIPPING",
                f"检测到音频削波失真：峰值 {levels['peak_dbfs']} dBFS，削波样本 {levels['clipped_samples']} 个（占比 {levels['clipping_ratio'] * 100:.3f}%）",
                "请降低混音增益（如 volume=-3dB）或添加 alimiter=limit=0.95 防止数字削波。",
            )
        elif levels["clipped_samples"] > 0:
            _add_issue(
                "warning",
                "AUDIO_PEAK_NEAR_FULLSCALE",
                f"音频存在少量满幅峰值点（{levels['clipped_samples']} 个样本 >= {clip_threshold}）",
                "建议预留至少 -1.0 dBTP 峰值余量（true peak headroom）。",
            )

        if levels["is_silent"] and not allow_silence:
            _add_issue(
                "error",
                "AUDIO_SILENT",
                f"音轨几乎完全静音（RMS={levels['rms_dbfs']} dBFS）",
                "请检查是否误触发了静音安全阀（如倒放或超短慢放切片）或音量增益过低。",
            )
    except Exception as exc:
        _add_issue("warning", "LEVEL_CHECK_FAILED", f"电平测量失败: {exc}", "请检查 ffmpeg 解码环境。")

    has_error = any(it["severity"] == "error" for it in issues)
    return {
        "ok": not has_error,
        "issues": issues,
        "metrics": metrics,
    }


def format_audio_guard_report(report: Dict[str, Any]) -> str:
    """将 verify_audio_sync 的结果格式化为简洁可操作的诊断文本。"""
    status = "PASS_AUDIO_GUARD" if report.get("ok") else "FAIL_AUDIO_GUARD"
    m = report.get("metrics") or {}
    parts = [status]
    if m.get("audio_duration_sec") is not None:
        parts.append(f"audio={m['audio_duration_sec']:.3f}s")
    if m.get("video_duration_sec") is not None:
        parts.append(f"video={m['video_duration_sec']:.3f}s")
    if m.get("av_drift_ms") is not None:
        parts.append(f"av_drift={m['av_drift_ms']:+.1f}ms")
    if m.get("expected_drift_ms") is not None:
        parts.append(f"exp_drift={m['expected_drift_ms']:+.1f}ms")
    if m.get("sample_rate") is not None:
        parts.append(f"sr={m['sample_rate']}Hz")
    if m.get("peak_dbfs") is not None and math.isfinite(m["peak_dbfs"]):
        parts.append(f"peak={m['peak_dbfs']:.1f}dBFS")

    lines = [" ".join(parts)]
    for it in report.get("issues") or []:
        lines.append(f"  [{it['severity'].upper()}][{it['code']}] {it['message']} -> 建议: {it['suggestion']}")
    return "\n".join(lines)
