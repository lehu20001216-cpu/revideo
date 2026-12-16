"""tests/test_audio_rhythm_alignment.py - 音频节奏检测、音画同步安全阀与时间轴卡点对齐的完备单元测试。

全部测试均使用本地合成 WAV/MP4 信号，不依赖任何外部媒体资源，可在离线与 CI 环境中确定性运行。
"""
import copy
from fractions import Fraction
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

import numpy as np

from scripts.audio_guard import (
    format_audio_guard_report,
    measure_audio_levels,
    probe_audio_stream,
    safe_audio_slice,
    verify_audio_sync,
)
from scripts.peaks import (
    _find_peaks_1d,
    analyze_audio_rhythm,
    detect_audio_peaks,
    detect_audio_peaks_from_samples,
    frame_to_time,
    load_audio_mono,
    parse_fps,
    sample_to_frame,
    time_to_frame,
)
from scripts.smart_schema import validate_source_events
from scripts.smart_timeline import (
    align_timeline_to_beats,
    generate_original_timeline,
    probe_audio_duration_and_beats,
    snap_cuts_to_beats,
)


def _synth_drum_hits(
    duration_sec: float,
    hit_times: list,
    sample_rate: int = 22050,
    amplitude: float = 0.8,
    noise_level: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """合成包含清晰打击乐脉冲（指数衰减正弦 + 瞬态点击）的单声道音频波形。"""
    n_samples = int(round(duration_sec * sample_rate))
    rng = np.random.default_rng(seed)
    sig = np.zeros(n_samples, dtype=np.float32)
    if noise_level > 0.0:
        sig += rng.normal(0.0, noise_level, size=n_samples).astype(np.float32)

    hit_len = int(round(0.045 * sample_rate))
    t = np.arange(hit_len, dtype=np.float64) / float(sample_rate)
    # 低频鼓体 + 高频瞬态敲击，贴近真实节拍频谱
    body = np.sin(2.0 * np.pi * 150.0 * t) * np.exp(-t * 55.0)
    click = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t * 220.0)
    pulse = (0.75 * body + 0.25 * click).astype(np.float32)
    pulse /= max(float(np.max(np.abs(pulse))), 1e-9)
    pulse *= float(amplitude)

    for ht in hit_times:
        s0 = int(round(ht * sample_rate))
        if 0 <= s0 < n_samples:
            end = min(n_samples, s0 + hit_len)
            sig[s0:end] += pulse[: end - s0]

    return np.clip(sig, -1.0, 1.0)


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 22050, channels: int = 1) -> Path:
    """将 float32 波形 [-1, 1] 写为 16-bit PCM WAV（支持单声道或立体声）。"""
    arr = np.asarray(samples, dtype=np.float32)
    if channels == 2 and arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


class TestAudioPeakDetection(unittest.TestCase):
    def test_fractional_fps_conversion_zero_drift(self):
        # 29.97 (30000/1001) 与 23.976 (24000/1001) 长时间戳零漂移换算
        fps_ntsc = parse_fps("30000/1001")
        self.assertEqual(fps_ntsc, Fraction(30000, 1001))
        fps_film = parse_fps("24000/1001")
        self.assertEqual(fps_film, Fraction(24000, 1001))

        # 1001 秒 * (30000/1001) fps 精确等于 30000 帧
        self.assertEqual(time_to_frame(1001, "30000/1001"), 30000)
        self.assertEqual(sample_to_frame(1001 * 48000, 48000, "30000/1001"), 30000)
        self.assertEqual(time_to_frame(1001, "24000/1001"), 24000)
        self.assertAlmostEqual(frame_to_time(30000, "30000/1001"), 1001.0, places=9)

        # 字符串浮点也能精确解析为 Fraction
        self.assertEqual(parse_fps("29.97"), Fraction(2997, 100))
        self.assertEqual(parse_fps(23.976), Fraction(23976, 1000))

        with self.assertRaises(ValueError):
            parse_fps(0)
        with self.assertRaises(ValueError):
            parse_fps("-30/1")
        with self.assertRaises(ValueError):
            parse_fps(float("nan"))

    def test_detects_known_beats_across_varying_tempos(self):
        sr = 22050
        for bpm in (90, 120, 140):
            interval = 60.0 / bpm
            expected_times = [round(0.4 + i * interval, 6) for i in range(6)]
            dur = expected_times[-1] + 0.5
            sig = _synth_drum_hits(dur, expected_times, sample_rate=sr, amplitude=0.75)

            peaks = detect_audio_peaks_from_samples(sig, sr, fps="30000/1001")
            self.assertEqual(len(peaks), len(expected_times), f"BPM={bpm} 检出数量不匹配: {peaks}")
            for det, exp_t in zip(peaks, expected_times):
                self.assertLess(abs(det["time_sec"] - exp_t), 0.02, f"BPM={bpm}: det={det}, exp={exp_t}")
                exp_frame = time_to_frame(exp_t, "30000/1001")
                self.assertLessEqual(abs(det["frame"] - exp_frame), 1)

    def test_level_invariance_quiet_vs_loud_mix(self):
        sr = 22050
        hits = [0.5, 1.0, 1.5, 2.0, 2.5]
        # -24 dBFS (~0.063) 与 -2 dBFS (~0.794) 应检出完全一致的节拍帧
        quiet_sig = _synth_drum_hits(3.0, hits, sample_rate=sr, amplitude=10.0 ** (-24.0 / 20.0))
        loud_sig = _synth_drum_hits(3.0, hits, sample_rate=sr, amplitude=10.0 ** (-2.0 / 20.0))

        p_quiet = detect_audio_peaks_from_samples(quiet_sig, sr, fps="30/1")
        p_loud = detect_audio_peaks_from_samples(loud_sig, sr, fps="30/1")
        self.assertEqual(len(p_quiet), len(hits))
        self.assertEqual([p["frame"] for p in p_quiet], [p["frame"] for p in p_loud])

    def test_zero_false_positives_on_silence_noise_floor_and_steady_tone(self):
        sr = 22050
        rng = np.random.default_rng(123)

        # 1. 纯静音
        silence = np.zeros(sr * 2, dtype=np.float32)
        self.assertEqual(detect_audio_peaks_from_samples(silence, sr), [])

        # 2. 极低底噪 (-60 dBFS)
        low_noise = (rng.normal(0.0, 10.0 ** (-60.0 / 20.0), size=sr * 2)).astype(np.float32)
        self.assertEqual(detect_audio_peaks_from_samples(low_noise, sr, noise_floor_db=-50.0), [])

        # 3. 平稳持续纯音（无节奏起音）
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        steady_sine = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        self.assertEqual(detect_audio_peaks_from_samples(steady_sine, sr), [])

        # 4. 平稳宽带白噪声（无节拍突刺）
        white_noise = rng.normal(0.0, 0.15, size=sr * 2).astype(np.float32)
        self.assertEqual(detect_audio_peaks_from_samples(white_noise, sr), [])

    def test_mono_stereo_wav_and_missing_audio_video_handled_gracefully(self):
        sr = 22050
        hits = [0.5, 1.0, 1.5, 2.0]
        sig = _synth_drum_hits(2.5, hits, sample_rate=sr, amplitude=0.7)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mono_wav = _write_pcm16_wav(d / "mono.wav", sig, sample_rate=sr, channels=1)
            stereo_wav = _write_pcm16_wav(d / "stereo.wav", sig, sample_rate=sr, channels=2)

            r_mono = analyze_audio_rhythm(mono_wav, fps="30/1")
            r_stereo = analyze_audio_rhythm(stereo_wav, fps="30/1")
            self.assertTrue(r_mono["has_audio"])
            self.assertEqual(r_mono["channels"], 1)
            self.assertEqual(r_stereo["channels"], 2)
            self.assertEqual(r_mono["beat_frames"], r_stereo["beat_frames"])
            self.assertEqual(len(r_mono["beat_frames"]), len(hits))
            self.assertIsNotNone(r_mono["estimated_bpm"])
            self.assertAlmostEqual(r_mono["estimated_bpm"], 120.0, delta=3.0)

            # 无音轨视频文件应优雅返回 has_audio=False 与空列表，不抛异常
            silent_mp4 = d / "no_audio.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=1",
                    "-an", "-c:v", "libx264", str(silent_mp4),
                ],
                check=True,
            )
            r_no_audio = analyze_audio_rhythm(silent_mp4, fps="30/1")
            self.assertFalse(r_no_audio["has_audio"])
            self.assertEqual(r_no_audio["peaks"], [])
            self.assertEqual(r_no_audio["beat_frames"], [])
            self.assertEqual(detect_audio_peaks(silent_mp4, fps="30/1"), [])

            # 不存在的路径应抛出 FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                load_audio_mono(d / "does_not_exist.wav")

    def test_pure_numpy_find_peaks_1d(self):
        x = np.array([0.0, 0.2, 1.0, 0.2, 0.1, 0.9, 0.9, 0.1, 0.0, 0.5, 0.0])
        idx, proms = _find_peaks_1d(x, distance=2, height=0.3, prominence=0.2)
        self.assertEqual(idx.tolist(), [2, 5, 9])
        self.assertTrue(np.all(proms >= 0.4))


class TestAudioGuardVerification(unittest.TestCase):
    def test_verify_audio_sync_passes_on_aligned_av_and_wav(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. 对齐的 muxed MP4（2.0 秒视频 + 2.0 秒 48kHz 音频）
            good_mp4 = d / "good.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=30:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                    "-af", "volume=-6dB",
                    "-c:v", "libx264", "-c:a", "aac", "-ar", "48000", "-shortest",
                    str(good_mp4),
                ],
                check=True,
            )
            rep = verify_audio_sync(good_mp4, expected_frames=60, fps="30/1", expected_sample_rate=48000)
            self.assertTrue(rep["ok"], format_audio_guard_report(rep))
            self.assertIn("PASS_AUDIO_GUARD", format_audio_guard_report(rep))
            self.assertLess(abs(rep["metrics"]["av_drift_ms"]), 40.0)

            # 2. 精确分数帧率 24000/1001 预期时长校验（48 帧 ≈ 2.002s）
            sr = 48000
            exact_dur = float(Fraction(48, 1) / Fraction(24000, 1001))
            t = np.arange(int(round(exact_dur * sr)), dtype=np.float32) / float(sr)
            wav = _write_pcm16_wav(d / "film.wav", 0.3 * np.sin(2 * np.pi * 440 * t), sample_rate=sr)
            rep_wav = verify_audio_sync(wav, expected_frames=48, fps="24000/1001", expected_sample_rate=48000, max_drift_ms=5.0)
            self.assertTrue(rep_wav["ok"], format_audio_guard_report(rep_wav))

    def test_verify_audio_sync_detects_drift_sr_mismatch_clipping_and_missing_audio(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. 音画时长漂移：视频 2.0s，独立音频 2.3s (+300ms)
            vid = d / "vid.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=2",
                    "-an", "-c:v", "libx264", str(vid),
                ],
                check=True,
            )
            # 无音轨校验应报 MISSING_AUDIO_STREAM
            rep_no_audio = verify_audio_sync(vid)
            self.assertFalse(rep_no_audio["ok"])
            self.assertIn("MISSING_AUDIO_STREAM", {i["code"] for i in rep_no_audio["issues"]})

            sr = 44100
            t = np.arange(int(round(2.3 * sr)), dtype=np.float32) / float(sr)
            long_wav = _write_pcm16_wav(d / "long.wav", 0.4 * np.sin(2 * np.pi * 440 * t), sample_rate=sr)

            rep_drift = verify_audio_sync(vid, audio_path=long_wav, expected_sample_rate=48000, max_drift_ms=40.0)
            self.assertFalse(rep_drift["ok"])
            codes = {i["code"] for i in rep_drift["issues"]}
            self.assertIn("AV_DURATION_DRIFT", codes)
            self.assertIn("SAMPLE_RATE_MISMATCH", codes)
            report_text = format_audio_guard_report(rep_drift)
            self.assertIn("FAIL_AUDIO_GUARD", report_text)
            self.assertIn("48000", report_text)

            # 2. 削波音频诊断
            t_clip = np.arange(48000, dtype=np.float32) / 48000.0
            clipped = np.clip(3.0 * np.sin(2 * np.pi * 440 * t_clip), -1.0, 1.0)
            clip_wav = _write_pcm16_wav(d / "clipped.wav", clipped, sample_rate=48000)
            levels = measure_audio_levels(clip_wav)
            self.assertTrue(levels["is_clipping"])
            self.assertGreater(levels["clipped_samples"], 100)

            rep_clip = verify_audio_sync(clip_wav, expected_duration=1.0)
            self.assertFalse(rep_clip["ok"])
            self.assertIn("AUDIO_CLIPPING", {i["code"] for i in rep_clip["issues"]})

            # 3. 静音音频诊断
            silent_wav = _write_pcm16_wav(d / "silent.wav", np.zeros(48000, dtype=np.float32), sample_rate=48000)
            rep_silent = verify_audio_sync(silent_wav, expected_duration=1.0, allow_silence=False)
            self.assertFalse(rep_silent["ok"])
            self.assertIn("AUDIO_SILENT", {i["code"] for i in rep_silent["issues"]})
            rep_silent_ok = verify_audio_sync(silent_wav, expected_duration=1.0, allow_silence=True)
            self.assertTrue(rep_silent_ok["ok"])

    def test_safe_audio_slice_validation_and_output_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            t = np.arange(48000 * 2, dtype=np.float32) / 48000.0
            src = _write_pcm16_wav(d / "src.wav", 0.35 * np.sin(2 * np.pi * 440 * t), sample_rate=48000)
            out = d / "slice.wav"

            safe_audio_slice(str(src), 0.2, 0.5, speed=1.0, out_wav=str(out), sample_rate=48000, channels=2)
            meta = probe_audio_stream(out)
            self.assertTrue(meta["has_audio"])
            self.assertEqual(meta["sample_rate"], 48000)
            self.assertEqual(meta["channels"], 2)
            self.assertAlmostEqual(meta["audio_duration"], 0.5, delta=0.01)

            with self.assertRaises(ValueError):
                safe_audio_slice(str(src), 0.0, 0.5, out_wav=str(out), sample_rate=100)
            with self.assertRaises(ValueError):
                safe_audio_slice(str(src), 0.0, 0.5, out_wav=str(out), channels=5)
            with self.assertRaises(FileNotFoundError):
                safe_audio_slice(str(d / "missing.wav"), 0.0, 0.5, out_wav=str(out))


class TestTimelineBeatAlignment(unittest.TestCase):
    def test_snap_cuts_to_beats_preserves_invariants_and_tolerance(self):
        # 原始切点 [32, 61, 95]，真实节拍在 [30, 60, 120]；容差 4 帧
        # 32->30 (偏移2), 61->60 (偏移1), 95 无容差内节拍保持 95
        snapped, stats = snap_cuts_to_beats(
            cut_points=[32, 61, 95],
            beat_frames=[30, 60, 120],
            total_frames=130,
            tolerance_frames=4,
            min_shot_frames=15,
        )
        self.assertEqual(snapped, [30, 60, 95])
        self.assertEqual(stats["aligned_cuts"], 2)
        self.assertEqual(stats["total_interior_cuts"], 3)
        self.assertEqual(stats["max_shift_frames"], 2)

    def test_snap_cuts_respects_min_shot_frames_when_beats_collide(self):
        # 场景 A：任意吸附都会令中间镜头 < 12 帧，DP 必须拒绝全部冲突吸附并保持原切点
        snapped_none, _ = snap_cuts_to_beats(
            cut_points=[20, 32],
            beat_frames=[23, 31],
            total_frames=60,
            tolerance_frames=4,
            min_shot_frames=12,
        )
        self.assertEqual(snapped_none, [20, 32])

        # 场景 B：两切点相距 15 帧，各自单独吸附合法（>=12 帧），但同时吸附只剩 9 帧 (<12)
        # DP 必须恰好吸附其中一个（不违反 min_shot_frames 且无重叠）
        snapped, stats = snap_cuts_to_beats(
            cut_points=[20, 35],
            beat_frames=[23, 32],
            total_frames=60,
            tolerance_frames=4,
            min_shot_frames=12,
        )
        boundaries = [0, *snapped, 60]
        for a, b in zip(boundaries, boundaries[1:]):
            self.assertGreaterEqual(b - a, 12, f"违反最小镜头时长约束: {boundaries}")
        self.assertEqual(stats["aligned_cuts"], 1)
        self.assertTrue((23 in snapped) ^ (32 in snapped))

    def test_align_timeline_to_beats_immutability_and_accent_frames(self):
        orig = {
            "mode": "reference",
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 120,
            "shots": [
                {"id": 1, "start": 0, "end": 32, "role": "establish", "beat_peak_frame": 16},
                {"id": 2, "start": 32, "end": 63, "role": "action", "beat_peak_frame": 47},
                {"id": 3, "start": 63, "end": 91, "role": "action"},
                {"id": 4, "start": 91, "end": 120, "role": "outro"},
            ],
        }
        snapshot = copy.deepcopy(orig)
        beats = [15, 30, 45, 60, 75, 90, 105]

        aligned = align_timeline_to_beats(
            orig,
            beat_frames=beats,
            tolerance_frames=4,
            min_shot_frames=15,
            mutate=False,
        )
        # 原对象不可被原地修改
        self.assertEqual(orig, snapshot)

        # 满足 smart_schema 连续性与总帧数契约
        validate_source_events(aligned)
        self.assertEqual(aligned["frames"], 120)
        self.assertEqual([s["end"] for s in aligned["shots"][:-1]], [30, 60, 90])

        # 所有重音帧对齐到节拍且严格位于 [start, end)
        for s in aligned["shots"]:
            self.assertIn("beat_peak_frame", s)
            self.assertGreaterEqual(s["beat_peak_frame"], s["start"])
            self.assertLess(s["beat_peak_frame"], s["end"])
            self.assertIn(s["beat_peak_frame"], beats)
        self.assertEqual(aligned["shots"][0]["beat_peak_frame"], 15)
        self.assertEqual(aligned["shots"][1]["beat_peak_frame"], 45)

    def test_end_to_end_wav_beats_to_aligned_timeline_fractional_fps(self):
        sr = 22050
        fps_str = "30000/1001"
        beat_times = [1.0, 2.0, 3.0]
        sig = _synth_drum_hits(4.0, beat_times, sample_rate=sr, amplitude=0.8)

        with tempfile.TemporaryDirectory() as td:
            wav = _write_pcm16_wav(Path(td) / "bgm.wav", sig, sample_rate=sr)

            # 1. probe_audio_duration_and_beats 返回真实时长与检测到的节拍帧
            dur, beats, source = probe_audio_duration_and_beats(str(wav), fps_str=fps_str)
            self.assertAlmostEqual(dur, 4.0, delta=0.02)
            self.assertEqual(source, "audio_peaks")
            self.assertEqual(len(beats), 3)

            # 2. 对稍微偏移的草稿时间轴执行基于 WAV 的自动卡点对齐
            total_frames = time_to_frame(4.0, fps_str)
            draft = {
                "mode": "original",
                "fps": float(Fraction(fps_str)),
                "fps_str": fps_str,
                "frames": total_frames,
                "shots": [
                    {"id": 1, "start": 0, "end": 32},
                    {"id": 2, "start": 32, "end": 58},
                    {"id": 3, "start": 58, "end": 92},
                    {"id": 4, "start": 92, "end": total_frames},
                ],
            }
            aligned = align_timeline_to_beats(draft, bgm_path=str(wav), tolerance_sec=0.15, min_shot_frames=15)
            validate_source_events(aligned)
            self.assertEqual(aligned["frames"], total_frames)
            self.assertEqual(aligned["beat_alignment"]["aligned_cuts"], 3)
            for shot, exp_t in zip(aligned["shots"][:-1], beat_times):
                exp_f = time_to_frame(exp_t, fps_str)
                self.assertLessEqual(abs(shot["end"] - exp_f), 1)

            # 3. generate_original_timeline 直接读取 bgm_path 真实节拍
            tl = generate_original_timeline(bgm_path=str(wav), fps_str=fps_str, min_shot_frames=15)
            validate_source_events(tl)
            self.assertEqual(tl["audio"]["mode"], "bgm")
            self.assertEqual(len(tl["shots"]), 4)
            self.assertEqual([s["id"] for s in tl["shots"]], [1, 2, 3, 4])

    def test_generate_original_timeline_deduplicates_beats_and_keeps_contiguous_ids(self):
        tl = generate_original_timeline(
            beat_frames=[30, 30, 32, 60, 60, 90],
            target_frames=120,
            fps_str="30/1",
            min_shot_frames=10,
        )
        validate_source_events(tl)
        self.assertEqual(tl["frames"], 120)
        self.assertEqual([s["id"] for s in tl["shots"]], list(range(1, len(tl["shots"]) + 1)))
        for s in tl["shots"]:
            self.assertGreaterEqual(s["end"] - s["start"], 10)


if __name__ == "__main__":
    unittest.main()
