import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts.smart_reframe import (
    analyze_video_reframe,
    build_ffmpeg_reframe_filter,
    clamp_crop_origin,
    compute_crop_window,
    compute_saliency_map,
    detect_scene_cut,
    estimate_subject_center,
    interpolate_crop_at_frame,
    load_reframe_plan,
    parse_aspect_ratio,
    parse_resolution,
    plan_reframe_trajectory,
    reframe_frame,
    reframe_image,
    reframe_video,
    save_reframe_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "smart_reframe.py"


def _make_subject_frame(
    w: int,
    h: int,
    cx: float,
    cy: float,
    radius: int = 24,
    bg_color=(18, 22, 28),
    fg_color=(40, 235, 255),
) -> np.ndarray:
    """Create a synthetic frame with a high-contrast textured subject at (cx, cy)."""
    frame = np.full((h, w, 3), bg_color, dtype=np.uint8)
    icx, icy = int(round(cx)), int(round(cy))
    cv2.circle(frame, (icx, icy), radius, fg_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (icx, icy), max(4, radius // 2), (255, 255, 255), 2, lineType=cv2.LINE_AA)
    return frame


def _write_synthetic_video(
    path: str,
    frames: list,
    fps: float = 15.0,
) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()


def _probe_audio_streams(path: str) -> list:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return []
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type,codec_name",
            "-of", "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


class TestAspectRatioAndGeometry(unittest.TestCase):
    def test_parse_aspect_presets_aliases_and_custom(self):
        self.assertEqual(parse_aspect_ratio("9:16"), (9.0, 16.0))
        self.assertEqual(parse_aspect_ratio("16:9"), (16.0, 9.0))
        self.assertEqual(parse_aspect_ratio("1:1"), (1.0, 1.0))
        self.assertEqual(parse_aspect_ratio("4:5"), (4.0, 5.0))
        self.assertEqual(parse_aspect_ratio("4:3"), (4.0, 3.0))
        self.assertEqual(parse_aspect_ratio("portrait"), (9.0, 16.0))
        self.assertEqual(parse_aspect_ratio("square"), (1.0, 1.0))
        self.assertEqual(parse_aspect_ratio("21:9"), (21.0, 9.0))
        self.assertEqual(parse_aspect_ratio("1.85:1"), (1.85, 1.0))
        self.assertEqual(parse_aspect_ratio((3, 2)), (3.0, 2.0))

    def test_parse_aspect_invalid_raises(self):
        for bad in ("", "invalid", "0:16", "-9:16", "9:0", "a:b", "9:16:1"):
            with self.assertRaises(ValueError):
                parse_aspect_ratio(bad)

    def test_parse_resolution(self):
        self.assertEqual(parse_resolution("1080x1920"), (1080, 1920))
        self.assertEqual(parse_resolution((720, 1280)), (720, 1280))
        with self.assertRaises(ValueError):
            parse_resolution("bad")
        with self.assertRaises(ValueError):
            parse_resolution("0x100")

    def test_compute_crop_window_cross_aspect_ratios(self):
        # 16:9 -> 9:16 (height-constrained)
        self.assertEqual(compute_crop_window(1920, 1080, "9:16"), (608, 1080))
        # 16:9 -> 1:1
        self.assertEqual(compute_crop_window(1920, 1080, "1:1"), (1080, 1080))
        # 9:16 -> 16:9 (width-constrained)
        self.assertEqual(compute_crop_window(1080, 1920, "16:9"), (1080, 608))
        # 16:9 -> 4:5
        self.assertEqual(compute_crop_window(1920, 1080, "4:5"), (864, 1080))
        # 16:9 -> 4:3
        self.assertEqual(compute_crop_window(1920, 1080, "4:3"), (1440, 1080))
        # Same aspect ratio
        self.assertEqual(compute_crop_window(1280, 720, "16:9"), (1280, 720))

    def test_clamp_crop_origin_bounds(self):
        # Far left/top clamps to (0, 0)
        self.assertEqual(clamp_crop_origin(-50, -50, 100, 180, 320, 180), (0.0, 0.0))
        # Far right/bottom clamps to (src_w - crop_w, src_h - crop_h)
        self.assertEqual(clamp_crop_origin(500, 500, 100, 180, 320, 180), (220.0, 0.0))
        # Center
        self.assertEqual(clamp_crop_origin(160, 90, 100, 180, 320, 180), (110.0, 0.0))


class TestSaliencyDetection(unittest.TestCase):
    def test_saliency_tracks_subject_positions(self):
        w, h = 320, 180
        positions = [
            (55, 90),
            (160, 90),
            (265, 90),
            (160, 40),
            (160, 140),
        ]
        for target_x, target_y in positions:
            frame = _make_subject_frame(w, h, target_x, target_y, radius=22)
            est = estimate_subject_center(frame, use_face_boost=False)
            self.assertFalse(est["fallback"])
            self.assertGreater(est["confidence"], 0.2)
            self.assertLess(
                abs(est["cx"] - target_x),
                25.0,
                f"Expected cx near {target_x}, got {est['cx']:.1f}",
            )
            self.assertLess(
                abs(est["cy"] - target_y),
                25.0,
                f"Expected cy near {target_y}, got {est['cy']:.1f}",
            )

    def test_uniform_frame_falls_back_to_center(self):
        blank = np.full((180, 320, 3), 40, dtype=np.uint8)
        est = estimate_subject_center(blank, use_face_boost=False)
        self.assertTrue(est["fallback"])
        self.assertEqual(est["cx"], 160.0)
        self.assertEqual(est["cy"], 90.0)
        self.assertEqual(est["confidence"], 0.0)

    def test_motion_saliency_boosts_moving_subject(self):
        w, h = 320, 180
        # Two identical-contrast objects; only the right one moves between frames
        prev = np.full((h, w, 3), (25, 25, 25), dtype=np.uint8)
        cv2.circle(prev, (70, 90), 20, (180, 180, 180), -1)
        cv2.circle(prev, (220, 90), 20, (180, 180, 180), -1)

        curr = np.full((h, w, 3), (25, 25, 25), dtype=np.uint8)
        cv2.circle(curr, (70, 90), 20, (180, 180, 180), -1)
        cv2.circle(curr, (255, 90), 20, (180, 180, 180), -1)

        est = estimate_subject_center(curr, prev_frame=prev, use_face_boost=False)
        # Moving right object should pull estimated cx clearly to the right half
        self.assertGreater(est["cx"], 180.0)

    def test_grayscale_and_bgra_inputs_supported(self):
        bgr = _make_subject_frame(320, 180, 240, 90, radius=20)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)

        est_gray = estimate_subject_center(gray, use_face_boost=False)
        est_bgra = estimate_subject_center(bgra, use_face_boost=False)
        self.assertGreater(est_gray["cx"], 200.0)
        self.assertGreater(est_bgra["cx"], 200.0)

        sal = compute_saliency_map(bgr, use_face_boost=False)
        self.assertEqual(sal.ndim, 2)
        self.assertGreaterEqual(float(sal.min()), 0.0)
        self.assertLessEqual(float(sal.max()), 1.0)

    def test_scene_cut_detection(self):
        f1 = _make_subject_frame(320, 180, 80, 90, bg_color=(15, 20, 45), fg_color=(40, 200, 255))
        f2 = _make_subject_frame(320, 180, 88, 90, bg_color=(15, 20, 45), fg_color=(40, 200, 255))
        f3 = _make_subject_frame(320, 180, 250, 90, bg_color=(210, 180, 60), fg_color=(30, 30, 180))

        cut_small, score_small = detect_scene_cut(f1, f2, threshold=0.45)
        cut_hard, score_hard = detect_scene_cut(f2, f3, threshold=0.45)
        self.assertFalse(cut_small)
        self.assertTrue(cut_hard)
        self.assertGreater(score_hard, score_small)


class TestTrajectoryPlanner(unittest.TestCase):
    def test_deadband_suppresses_micro_jitter(self):
        # Subject jitters +/- 2 px around center on 1920x1080 -> 9:16 (crop_w=608, deadband~24px)
        samples = [
            {"frame": i, "cx": 960.0 + (2.0 if i % 2 == 0 else -2.0), "cy": 540.0}
            for i in range(30)
        ]
        plan = plan_reframe_trajectory(
            samples, 1920, 1080, "9:16", fps=30.0, deadband_ratio=0.04, ema_alpha=0.25
        )
        xs = [kf["x"] for kf in plan["keyframes"]]
        # Camera should stay completely locked despite micro-jitter
        self.assertEqual(min(xs), max(xs))

    def test_smoothing_eliminates_jitter_and_limits_velocity(self):
        # Noisy subject moving left to right with high-frequency jitter
        rng = np.random.default_rng(42)
        samples = []
        for i in range(60):
            base_cx = 350.0 + (1220.0 * i / 59.0)
            jitter = float(rng.normal(0.0, 45.0))
            samples.append({"frame": i, "cx": base_cx + jitter, "cy": 540.0})

        plan = plan_reframe_trajectory(
            samples, 1920, 1080, "9:16", fps=30.0, deadband_ratio=0.03, ema_alpha=0.2, max_velocity_ratio=0.5
        )
        crop_w = plan["crop"]["width"]
        max_x = 1920 - crop_w
        xs = [kf["x"] for kf in plan["keyframes"]]

        # Strictly within bounds
        self.assertTrue(all(0.0 <= x <= max_x for x in xs))

        # Verify smoothed trajectory has much smaller frame-to-frame jitter than raw targets
        raw_xs = [clamp_crop_origin(s["cx"], s["cy"], crop_w, 1080, 1920, 1080)[0] for s in samples]
        raw_step_std = float(np.std(np.diff(raw_xs)))
        smooth_step_std = float(np.std(np.diff(xs)))
        self.assertLess(smooth_step_std, raw_step_std * 0.35)

        # Verify velocity limit respected (0.5 * 1920 / 30 = 32 px/frame)
        max_step = float(np.max(np.abs(np.diff(xs))))
        self.assertLessEqual(max_step, 32.0 + 1e-2)

        # Verify overall camera progressed from left toward right
        self.assertGreater(xs[-1], xs[0] + 600.0)

    def test_scene_cut_snaps_cleanly(self):
        samples = [
            {"frame": i, "cx": 300.0, "cy": 540.0, "is_cut": False} for i in range(10)
        ] + [
            {"frame": i, "cx": 1620.0, "cy": 540.0, "is_cut": (i == 10)} for i in range(10, 20)
        ]
        plan = plan_reframe_trajectory(samples, 1920, 1080, "9:16", fps=30.0)
        self.assertEqual(plan["scene_cuts"], [10])
        crop_w = plan["crop"]["width"]
        expected_right_x, _ = clamp_crop_origin(1620.0, 540.0, crop_w, 1080, 1920, 1080)

        # Frame 9 stays on left, frame 10 snaps immediately to right target
        self.assertLess(plan["keyframes"][9]["x"], 100.0)
        self.assertAlmostEqual(plan["keyframes"][10]["x"], expected_right_x, places=2)

        # Interpolation across cut holds frame 9 until frame 10
        x_before, _ = interpolate_crop_at_frame(plan["keyframes"], 9)
        x_at_cut, _ = interpolate_crop_at_frame(plan["keyframes"], 10)
        self.assertLess(x_before, 100.0)
        self.assertAlmostEqual(x_at_cut, expected_right_x, places=2)


class TestFFmpegFilterAndPlanIO(unittest.TestCase):
    def test_build_ffmpeg_filter_static_and_dynamic(self):
        # Static trajectory
        static_plan = plan_reframe_trajectory(
            [{"frame": 0, "cx": 960.0, "cy": 540.0}, {"frame": 30, "cx": 960.0, "cy": 540.0}],
            1920, 1080, "9:16", fps=30.0, target_size=(1080, 1920),
        )
        vf_static = build_ffmpeg_reframe_filter(static_plan)
        self.assertIn("crop=w=608:h=1080:", vf_static)
        self.assertIn("scale=1080:1920:flags=lanczos,setsar=1", vf_static)
        self.assertNotIn("if(lt(n,", vf_static)

        # Dynamic trajectory with scene cut
        dyn_samples = [
            {"frame": i, "cx": 320.0 + i * 25.0, "cy": 540.0, "is_cut": False} for i in range(20)
        ] + [
            {"frame": 20, "cx": 1600.0, "cy": 540.0, "is_cut": True},
            {"frame": 30, "cx": 1600.0, "cy": 540.0, "is_cut": False},
        ]
        dyn_plan = plan_reframe_trajectory(
            dyn_samples, 1920, 1080, "9:16", fps=30.0, target_size=(720, 1280)
        )
        vf_dyn = build_ffmpeg_reframe_filter(dyn_plan)
        self.assertIn("crop=w=608:h=1080:x='if(lt(n,", vf_dyn)
        self.assertIn("scale=720:1280:flags=lanczos,setsar=1", vf_dyn)

    def test_plan_json_roundtrip(self):
        plan = plan_reframe_trajectory(
            [{"frame": 0, "cx": 100.0, "cy": 90.0}, {"frame": 10, "cx": 220.0, "cy": 90.0}],
            320, 180, "9:16", fps=15.0,
        )
        with tempfile.TemporaryDirectory(prefix="revideo_reframe_io_") as tmp:
            p = os.path.join(tmp, "plan.json")
            save_reframe_plan(plan, p)
            loaded = load_reframe_plan(p)
            self.assertEqual(loaded["schema_version"], plan["schema_version"])
            self.assertEqual(loaded["crop"], plan["crop"])
            self.assertEqual(len(loaded["keyframes"]), len(plan["keyframes"]))

            bad_p = os.path.join(tmp, "bad.json")
            with open(bad_p, "w", encoding="utf-8") as fh:
                json.dump({"foo": "bar"}, fh)
            with self.assertRaises(ValueError):
                load_reframe_plan(bad_p)


class TestEndToEndReframeAndCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="revideo_smart_reframe_")

        # 1. Synthetic 16:9 image with bright subject on the far right
        cls.img_16x9 = os.path.join(cls.tmp_dir, "subject_right.png")
        img = _make_subject_frame(320, 180, cx=265, cy=90, radius=22)
        cv2.imwrite(cls.img_16x9, img)

        # 2. Synthetic 16:9 video: bright subject moving smoothly left -> right
        cls.vid_16x9 = os.path.join(cls.tmp_dir, "moving_16x9.mp4")
        frames_16x9 = [
            _make_subject_frame(320, 180, cx=50 + (220 * i / 29.0), cy=90, radius=20)
            for i in range(30)
        ]
        _write_synthetic_video(cls.vid_16x9, frames_16x9, fps=15.0)

        # 3. Synthetic 9:16 portrait video: bright subject moving top -> bottom
        cls.vid_9x16 = os.path.join(cls.tmp_dir, "moving_9x16.mp4")
        frames_9x16 = [
            _make_subject_frame(180, 320, cx=90, cy=50 + (220 * i / 19.0), radius=18)
            for i in range(20)
        ]
        _write_synthetic_video(cls.vid_9x16, frames_9x16, fps=15.0)

        # 4. Synthetic 16:9 video with a hard scene cut at frame 12
        cls.vid_cut = os.path.join(cls.tmp_dir, "scene_cut.mp4")
        frames_cut = [
            _make_subject_frame(320, 180, cx=55, cy=90, radius=20, bg_color=(15, 25, 45), fg_color=(40, 230, 255))
            for _ in range(12)
        ] + [
            _make_subject_frame(320, 180, cx=265, cy=90, radius=20, bg_color=(210, 185, 70), fg_color=(20, 20, 190))
            for _ in range(12)
        ]
        _write_synthetic_video(cls.vid_cut, frames_cut, fps=15.0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_reframe_image_keeps_subject_in_frame(self):
        out_9x16 = os.path.join(self.tmp_dir, "out_9x16.png")
        plan = reframe_image(self.img_16x9, out_9x16, aspect="9:16", target_size=(180, 320), use_face_boost=False)
        self.assertTrue(os.path.isfile(out_9x16))
        out_img = cv2.imread(out_9x16)
        self.assertEqual(out_img.shape[:2], (320, 180))
        # Crop origin should have shifted right to capture subject at cx=265
        self.assertGreater(plan["keyframes"][0]["x"], 150.0)
        # Bright subject pixels (channel 2 / red > 200) must be present in reframed output
        self.assertGreater(int((out_img[:, :, 2] > 200).sum()), 200)

    def test_reframe_video_opencv_16x9_to_9x16_tracks_moving_subject(self):
        out_vid = os.path.join(self.tmp_dir, "reframed_9x16_cv.mp4")
        plan = reframe_video(
            self.vid_16x9,
            out_vid,
            aspect="9:16",
            target_size=(108, 192),
            backend="opencv",
            use_face_boost=False,
        )
        self.assertTrue(os.path.isfile(out_vid))
        self.assertEqual(plan["rendered_frames"], 30)

        # Trajectory should track from left to right
        xs = [kf["x"] for kf in plan["keyframes"]]
        self.assertLess(xs[0], 40.0)
        self.assertGreater(xs[-1], 140.0)

        # Verify output video dimensions, frame count, and subject visibility throughout
        cap = cv2.VideoCapture(out_vid)
        self.assertTrue(cap.isOpened())
        count = 0
        bright_frames = 0
        try:
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                self.assertEqual(fr.shape[:2], (192, 108))
                if int((fr[:, :, 2] > 180).sum()) > 100:
                    bright_frames += 1
                count += 1
        finally:
            cap.release()
        self.assertEqual(count, 30)
        self.assertGreaterEqual(bright_frames, 28)

    def test_reframe_video_16x9_to_1x1_and_9x16_to_16x9(self):
        out_1x1 = os.path.join(self.tmp_dir, "reframed_1x1.mp4")
        plan_1x1 = reframe_video(self.vid_16x9, out_1x1, aspect="1:1", backend="opencv", use_face_boost=False)
        self.assertEqual((plan_1x1["crop"]["width"], plan_1x1["crop"]["height"]), (180, 180))
        self.assertTrue(os.path.isfile(out_1x1))

        out_16x9 = os.path.join(self.tmp_dir, "reframed_16x9.mp4")
        plan_16x9 = reframe_video(self.vid_9x16, out_16x9, aspect="16:9", backend="opencv", use_face_boost=False)
        self.assertEqual((plan_16x9["crop"]["width"], plan_16x9["crop"]["height"]), (180, 102))
        ys = [kf["y"] for kf in plan_16x9["keyframes"]]
        self.assertLess(ys[0], 40.0)
        self.assertGreater(ys[-1], 140.0)
        self.assertTrue(os.path.isfile(out_16x9))

    def test_reframe_video_scene_cut_snaps_in_analysis(self):
        plan = analyze_video_reframe(self.vid_cut, aspect="9:16", use_face_boost=False)
        self.assertIn(12, plan["scene_cuts"])
        self.assertLess(plan["keyframes"][11]["x"], 40.0)
        self.assertGreater(plan["keyframes"][12]["x"], 160.0)

    def test_reframe_video_ffmpeg_backend(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")
        out_ff = os.path.join(self.tmp_dir, "reframed_9x16_ffmpeg.mp4")
        plan = reframe_video(
            self.vid_16x9,
            out_ff,
            aspect="9:16",
            target_size=(108, 192),
            backend="ffmpeg",
            use_face_boost=False,
        )
        self.assertTrue(os.path.isfile(out_ff))
        self.assertGreater(os.path.getsize(out_ff), 0)
        self.assertIn("crop=w=", plan["ffmpeg_filter"])

        cap = cv2.VideoCapture(out_ff)
        self.assertTrue(cap.isOpened())
        ok, fr = cap.read()
        cap.release()
        self.assertTrue(ok)
        self.assertEqual(fr.shape[:2], (192, 108))

    def test_reframe_video_preserves_audio_and_handles_video_only_gracefully(self):
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if not ffmpeg_bin or not ffprobe_bin:
            self.skipTest("ffmpeg and ffprobe are required for audio preservation test")

        # Create a synthetic 16:9 video with a sine audio track
        vid_with_audio = os.path.join(self.tmp_dir, "moving_16x9_with_audio.mp4")
        subprocess.run(
            [
                ffmpeg_bin,
                "-v", "error",
                "-y",
                "-i", self.vid_16x9,
                "-f", "lavfi",
                "-i", "sine=frequency=440:duration=2",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac",
                "-shortest",
                vid_with_audio,
            ],
            check=True,
        )
        self.assertTrue(_probe_audio_streams(vid_with_audio))

        # 1. Default opencv backend preserves audio stream when present
        out_cv_audio = os.path.join(self.tmp_dir, "reframed_cv_with_audio.mp4")
        plan_cv = reframe_video(
            vid_with_audio,
            out_cv_audio,
            aspect="9:16",
            target_size=(108, 192),
            backend="opencv",
            use_face_boost=False,
        )
        self.assertTrue(os.path.isfile(out_cv_audio))
        self.assertTrue(plan_cv["audio_preserved"])
        self.assertEqual(plan_cv["rendered_frames"], 30)
        audio_streams_cv = _probe_audio_streams(out_cv_audio)
        self.assertGreaterEqual(len(audio_streams_cv), 1)
        self.assertTrue(any("audio" in s for s in audio_streams_cv))

        cap = cv2.VideoCapture(out_cv_audio)
        self.assertTrue(cap.isOpened())
        ok, fr = cap.read()
        cap.release()
        self.assertTrue(ok)
        self.assertEqual(fr.shape[:2], (192, 108))

        # 2. Default opencv backend succeeds cleanly on video-only inputs without audio
        out_cv_no_audio = os.path.join(self.tmp_dir, "reframed_cv_no_audio.mp4")
        plan_no_audio = reframe_video(
            self.vid_16x9,
            out_cv_no_audio,
            aspect="9:16",
            target_size=(108, 192),
            backend="opencv",
            use_face_boost=False,
        )
        self.assertTrue(os.path.isfile(out_cv_no_audio))
        self.assertFalse(plan_no_audio["audio_preserved"])
        self.assertEqual(_probe_audio_streams(out_cv_no_audio), [])

        # 3. Graceful fallback when ffmpeg is unavailable
        out_cv_no_ffmpeg = os.path.join(self.tmp_dir, "reframed_cv_no_ffmpeg.mp4")
        with mock.patch("scripts.smart_reframe.shutil.which", return_value=None):
            plan_no_ff = reframe_video(
                vid_with_audio,
                out_cv_no_ffmpeg,
                aspect="9:16",
                target_size=(108, 192),
                backend="opencv",
                use_face_boost=False,
            )
        self.assertTrue(os.path.isfile(out_cv_no_ffmpeg))
        self.assertFalse(plan_no_ff["audio_preserved"])
        self.assertEqual(_probe_audio_streams(out_cv_no_ffmpeg), [])

        # 4. FFmpeg backend also preserves audio stream when present
        out_ff_audio = os.path.join(self.tmp_dir, "reframed_ff_with_audio.mp4")
        plan_ff = reframe_video(
            vid_with_audio,
            out_ff_audio,
            aspect="9:16",
            target_size=(108, 192),
            backend="ffmpeg",
            use_face_boost=False,
        )
        self.assertTrue(os.path.isfile(out_ff_audio))
        self.assertTrue(plan_ff["audio_preserved"])
        audio_streams_ff = _probe_audio_streams(out_ff_audio)
        self.assertGreaterEqual(len(audio_streams_ff), 1)
        self.assertTrue(any("audio" in s for s in audio_streams_ff))

    def test_cli_execution_image_video_and_plan_io(self):
        # 1. Image CLI
        cli_img_out = os.path.join(self.tmp_dir, "cli_img.png")
        res = subprocess.run(
            [
                sys.executable, str(SCRIPT_PATH),
                self.img_16x9, "--aspect", "4:5", "--output", cli_img_out, "--no-face-boost",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.returncode, 0)
        self.assertTrue(os.path.isfile(cli_img_out))

        # 2. Video CLI with --export-plan and --print-filter
        cli_vid_out = os.path.join(self.tmp_dir, "cli_vid.mp4")
        plan_json = os.path.join(self.tmp_dir, "cli_plan.json")
        res2 = subprocess.run(
            [
                sys.executable, str(SCRIPT_PATH),
                self.vid_16x9,
                "--aspect", "9:16",
                "--resolution", "108x192",
                "--output", cli_vid_out,
                "--export-plan", plan_json,
                "--print-filter",
                "--no-face-boost",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res2.returncode, 0)
        self.assertTrue(os.path.isfile(cli_vid_out))
        self.assertTrue(os.path.isfile(plan_json))
        self.assertIn("crop=w=", res2.stdout)

        # 3. Video CLI reusing exported plan via --load-plan
        cli_vid_out2 = os.path.join(self.tmp_dir, "cli_vid_from_plan.mp4")
        res3 = subprocess.run(
            [
                sys.executable, str(SCRIPT_PATH),
                self.vid_16x9,
                "--load-plan", plan_json,
                "--output", cli_vid_out2,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res3.returncode, 0)
        self.assertTrue(os.path.isfile(cli_vid_out2))


if __name__ == "__main__":
    unittest.main()
