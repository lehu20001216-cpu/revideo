"""Hermetic unit tests for scripts/image_motion.py."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts.image_motion import (
    EASING_CURVES,
    MOTION_PRESETS,
    build_ken_burns_ffmpeg_filter,
    compute_affine_matrix,
    compute_crop_rect,
    evaluate_easing,
    iter_ken_burns_frames,
    main as image_motion_main,
    parse_size,
    render_ken_burns_clip,
    render_ken_burns_ffmpeg,
    resolve_motion_preset,
)


def _make_synthetic_image(width: int = 640, height: int = 360) -> np.ndarray:
    """Create a rich synthetic BGR image with a gradient and distinct visual markers."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Horizontal blue->red gradient and vertical green gradient.
    xs = np.linspace(0, 255, width, dtype=np.uint8)
    ys = np.linspace(0, 255, height, dtype=np.uint8)
    img[:, :, 2] = xs[None, :]
    img[:, :, 0] = (255 - xs)[None, :]
    img[:, :, 1] = ys[:, None]

    # Bright centered square (useful for zoom verification).
    cx, cy = width // 2, height // 2
    box = min(width, height) // 8
    cv2.rectangle(img, (cx - box, cy - box), (cx + box, cy + box), (255, 255, 255), -1)

    # Distinct vertical bar at x = 40% and horizontal bar at y = 40% (useful for pan verification).
    bar_x = int(width * 0.4)
    cv2.rectangle(img, (bar_x - 6, 0), (bar_x + 6, height - 1), (0, 255, 255), -1)
    bar_y = int(height * 0.4)
    cv2.rectangle(img, (0, bar_y - 6), (width - 1, bar_y + 6), (255, 0, 255), -1)
    return img


def _read_video_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AssertionError(f"Failed to open rendered video: {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


class TestImageMotionMath(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(parse_size("1280x720"), (1280, 720))
        self.assertEqual(parse_size("1920X1080"), (1920, 1080))
        self.assertEqual(parse_size((640, 480)), (640, 480))
        with self.assertRaises(ValueError):
            parse_size("1280")
        with self.assertRaises(ValueError):
            parse_size("0x720")

    def test_easing_curves_boundaries_and_monotonicity(self):
        samples = [i / 20.0 for i in range(21)]
        for curve in EASING_CURVES:
            vals = [evaluate_easing(t, curve) for t in samples]
            self.assertAlmostEqual(vals[0], 0.0, places=6)
            self.assertAlmostEqual(vals[-1], 1.0, places=6)
            for a, b in zip(vals, vals[1:]):
                self.assertLessEqual(a, b + 1e-12, f"{curve} must be monotonic")

        # Verify distinctive curve shapes.
        self.assertAlmostEqual(evaluate_easing(0.5, "linear"), 0.5, places=6)
        self.assertAlmostEqual(evaluate_easing(0.5, "ease_in_out"), 0.5, places=6)
        # ease_in_out is slower near 0 than linear
        self.assertLess(evaluate_easing(0.1, "ease_in_out"), evaluate_easing(0.1, "linear"))
        # ease_out accelerates fast early and is ahead of linear at t=0.5
        self.assertGreater(evaluate_easing(0.5, "ease_out"), 0.5)

        with self.assertRaises(ValueError):
            evaluate_easing(0.5, "bounce_invalid")

    def test_resolve_auto_preset_by_aspect_ratio(self):
        # Wide panorama vs 16:9 target -> horizontal pan
        self.assertEqual(resolve_motion_preset("auto", 2400, 800, 1280, 720), "pan_right")
        # Tall portrait vs 16:9 target -> vertical pan
        self.assertEqual(resolve_motion_preset("auto", 800, 1600, 1280, 720), "pan_down")
        # Matching 16:9 -> zoom_in
        self.assertEqual(resolve_motion_preset("auto", 1920, 1080, 1280, 720), "zoom_in")
        # Explicit preset passes through unchanged
        self.assertEqual(resolve_motion_preset("zoom_out_pan_left", 2400, 800, 1280, 720), "zoom_out_pan_left")

    def test_crop_rect_stays_within_source_bounds_for_all_presets(self):
        for preset in MOTION_PRESETS:
            for easing in EASING_CURVES:
                for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                    x0, y0, cw, ch = compute_crop_rect(
                        800, 600, 320, 180, t, preset=preset, easing=easing, zoom_factor=1.25
                    )
                    self.assertGreaterEqual(x0, -1e-6)
                    self.assertGreaterEqual(y0, -1e-6)
                    self.assertLessEqual(x0 + cw, 800.0 + 1e-6)
                    self.assertLessEqual(y0 + ch, 600.0 + 1e-6)
                    mat = compute_affine_matrix((x0, y0, cw, ch), 320, 180)
                    self.assertEqual(mat.shape, (2, 3))

    def test_build_ken_burns_ffmpeg_filter_all_presets_and_easings(self):
        for preset in MOTION_PRESETS:
            for easing in EASING_CURVES:
                vf = build_ken_burns_ffmpeg_filter(
                    preset=preset,
                    width=1280,
                    height=720,
                    fps=24,
                    duration_s=2.0,
                    zoom_factor=1.2,
                    easing=easing,
                    image_width=1920,
                    image_height=1080,
                )
                self.assertIn("zoompan=", vf)
                self.assertIn(":d=48:", vf)
                self.assertIn(":s=1280x720:", vf)
                self.assertIn(":fps=24", vf)
                self.assertIn("format=yuv420p", vf)

        with self.assertRaises(ValueError):
            build_ken_burns_ffmpeg_filter(preset="unknown_preset")
        with self.assertRaises(ValueError):
            build_ken_burns_ffmpeg_filter(zoom_factor=0.5)


class TestImageMotionRenderer(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.img_path = self.root / "scene.png"
        cv2.imwrite(str(self.img_path), _make_synthetic_image(640, 360))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_python_renderer_all_presets_produce_valid_clips(self):
        for preset in MOTION_PRESETS:
            out_path = self.root / f"clip_{preset}.mp4"
            res = render_ken_burns_clip(
                self.img_path,
                out_path,
                duration_s=0.5,
                fps=10.0,
                width=160,
                height=90,
                preset=preset,
                easing="ease_in_out",
                zoom_factor=1.25,
                backend="python",
            )
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)
            self.assertEqual(res.frame_count, 5)
            self.assertEqual(res.backend, "python")

            frames = _read_video_frames(out_path)
            self.assertEqual(len(frames), 5)
            self.assertEqual(frames[0].shape, (90, 160, 3))
            # Motion must visibly change frame content between start and end.
            diff = float(np.mean(np.abs(frames[0].astype(np.float32) - frames[-1].astype(np.float32))))
            self.assertGreater(diff, 1.0, f"Preset {preset} produced near-identical start/end frames")

    def test_zoom_in_enlarges_center_object_and_pan_right_shifts_content_left(self):
        img = _make_synthetic_image(640, 360)

        # zoom_in: white center square should occupy more bright pixels in last frame than first frame.
        zoom_frames = list(
            iter_ken_burns_frames(
                img, width=320, height=180, fps=10, duration_s=1.0, preset="zoom_in", zoom_factor=1.4
            )
        )
        white_first = int(np.sum(np.all(zoom_frames[0] > 240, axis=2)))
        white_last = int(np.sum(np.all(zoom_frames[-1] > 240, axis=2)))
        self.assertGreater(white_last, white_first)

        # pan_right: viewport moves right across source -> bright center bar shifts LEFT in output frame.
        marker_img = np.full((360, 640, 3), 20, dtype=np.uint8)
        cv2.rectangle(marker_img, (314, 0), (326, 359), (0, 255, 255), -1)
        pan_frames = list(
            iter_ken_burns_frames(
                marker_img, width=320, height=180, fps=10, duration_s=1.0, preset="pan_right", zoom_factor=1.35
            )
        )
        # Yellow bar has high G and R, low B.
        def yellow_x_centroid(frame: np.ndarray) -> float:
            mask = (frame[:, :, 1] > 200) & (frame[:, :, 2] > 200) & (frame[:, :, 0] < 60)
            xs = np.where(mask)[1]
            self.assertGreater(len(xs), 0)
            return float(np.mean(xs))

        self.assertLess(yellow_x_centroid(pan_frames[-1]), yellow_x_centroid(pan_frames[0]))

    def test_determinism_of_python_renderer(self):
        img = _make_synthetic_image(320, 180)
        run1 = list(iter_ken_burns_frames(img, width=160, height=90, fps=10, duration_s=0.5, preset="zoom_in_pan_right"))
        run2 = list(iter_ken_burns_frames(img, width=160, height=90, fps=10, duration_s=0.5, preset="zoom_in_pan_right"))
        self.assertEqual(len(run1), len(run2))
        for f1, f2 in zip(run1, run2):
            self.assertTrue(np.array_equal(f1, f2))

    def test_ffmpeg_backend_invokes_expected_command(self):
        out_path = self.root / "ffmpeg_mock.mp4"
        fake_proc = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch("scripts.image_motion.subprocess.run", return_value=fake_proc) as run_mock:
            res = render_ken_burns_ffmpeg(
                self.img_path,
                out_path,
                duration_s=2.0,
                fps=25.0,
                width=640,
                height=360,
                preset="zoom_out",
                easing="ease_out",
                zoom_factor=1.2,
                ffmpeg_bin="/usr/bin/ffmpeg",
            )
            self.assertEqual(res.backend, "ffmpeg")
            self.assertEqual(res.frame_count, 50)
            cmd = run_mock.call_args[0][0]
            self.assertEqual(cmd[0], "/usr/bin/ffmpeg")
            self.assertIn("-vf", cmd)
            vf_val = cmd[cmd.index("-vf") + 1]
            self.assertIn("zoompan=", vf_val)
            self.assertIn("s=640x360", vf_val)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_ffmpeg_backend_real_smoke_render(self):
        out_path = self.root / "ffmpeg_real.mp4"
        res = render_ken_burns_clip(
            self.img_path,
            out_path,
            duration_s=0.5,
            fps=10.0,
            width=160,
            height=90,
            preset="zoom_in",
            easing="ease_in_out",
            zoom_factor=1.2,
            backend="ffmpeg",
        )
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 0)
        self.assertEqual(res.backend, "ffmpeg")

    def test_cli_render_and_print_filter(self):
        out_path = self.root / "cli_out.mp4"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = image_motion_main([
                str(self.img_path),
                "--output",
                str(out_path),
                "--duration",
                "0.4",
                "--fps",
                "10",
                "--preset",
                "zoom_in",
                "--size",
                "160x90",
                "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["width"], 160)
        self.assertEqual(payload["height"], 90)
        self.assertEqual(payload["frame_count"], 4)
        self.assertTrue(out_path.exists())

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            code2 = image_motion_main([
                str(self.img_path),
                "--print-ffmpeg-filter",
                "--preset",
                "pan_left",
                "--size",
                "320x180",
            ])
        self.assertEqual(code2, 0)
        self.assertIn("zoompan=", buf2.getvalue())

    def test_missing_image_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            render_ken_burns_clip(self.root / "does_not_exist.png", self.root / "out.mp4")


if __name__ == "__main__":
    unittest.main()
