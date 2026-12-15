"""Hermetic unit and synthetic-render tests for transition & visual effects fidelity."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from scripts.effects import (
    MAX_BLUR_LEN,
    detect_boundary_transitions,
    detect_flash_and_black,
    dips,
    estimate_blur_length,
    estimate_shake,
    extract_shot_effects,
    frame_metrics,
    holds,
    map_transition_params,
    normalize_blur_length,
    profile,
)
from scripts.remake import (
    build_shot_vf,
    build_xfade_filter_complex,
    parse_trans,
    probe,
)
from scripts.rife_curve import (
    build_speed_curve,
    find_rife_executable,
    normalize_sample_times,
    sample_curve,
)
from scripts.viewfinder_fx import (
    apply_viewfinder_to_frame,
    generate_viewfinder_overlay,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REMAKE_PY = str(REPO_ROOT / "scripts" / "remake.py")


def _make_synthetic_mp4(path, width=320, height=180, fps_str="30", n_frames=45, color_bgr=(60, 120, 200)):
    """Generate a deterministic textured synthetic MP4 with moving vertical bar (hermetic)."""
    rate = Fraction(fps_str)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", fps_str, "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    rng = np.random.default_rng(42)
    base = np.full((height, width, 3), color_bgr, dtype=np.uint8)
    # Add deterministic texture so Laplacian/phaseCorrelate are well-conditioned
    noise = rng.integers(-25, 26, size=(height, width, 1), dtype=np.int16)
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for i in range(n_frames):
        frame = base.copy()
        x = int((i * (width - 24)) / max(1, n_frames - 1))
        cv2.rectangle(frame, (x, 20), (x + 20, height - 20), (240, 240, 240), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Failed to synthesize {path}: rc={rc}")
    return float(n_frames / rate)


class TestViewfinderFidelity(unittest.TestCase):
    def test_central_focus_bracket_geometry_not_closed_sides(self):
        overlay = generate_viewfinder_overlay(1920, 1080, rec_red=True)
        cx, cy = 1920 // 2, 1080 // 2
        f_box = 80
        # All 4 corners of the focus bracket must be drawn
        self.assertGreater(overlay[cy - f_box, cx - f_box, 3], 0)
        self.assertGreater(overlay[cy - f_box, cx + f_box, 3], 0)
        self.assertGreater(overlay[cy + f_box, cx - f_box, 3], 0)
        self.assertGreater(overlay[cy + f_box, cx + f_box, 3], 0)
        # Midpoints of the left and right vertical walls must remain transparent (open bracket)
        self.assertEqual(overlay[cy, cx - f_box, 3], 0)
        self.assertEqual(overlay[cy, cx + f_box, 3], 0)

    def test_proportional_scaling_across_aspect_ratios(self):
        for w, h in [(1920, 1080), (1280, 720), (720, 1280), (320, 240)]:
            ov = generate_viewfinder_overlay(w, h, rec_red=True)
            self.assertEqual(ov.shape, (h, w, 4))
            self.assertEqual(ov.dtype, np.uint8)
            self.assertTrue(np.any(ov[:, :, 3] > 0))
            # Center dot should be drawn
            self.assertGreater(ov[h // 2, w // 2, 3], 0)

    def test_apply_preserves_native_frame_resolution_and_opacity(self):
        overlay_1080 = generate_viewfinder_overlay(1920, 1080, rec_red=True)
        frame_720 = np.full((720, 1280, 3), 80, dtype=np.uint8)
        blended = apply_viewfinder_to_frame(frame_720, overlay_1080, opacity=1.0)
        # Must preserve frame's native 720p resolution rather than resizing frame to 1080p
        self.assertEqual(blended.shape, (720, 1280, 3))
        self.assertFalse(np.array_equal(blended, frame_720))

        # Opacity 0 should be an exact no-op
        noop = apply_viewfinder_to_frame(frame_720, overlay_1080, opacity=0.0)
        self.assertTrue(np.array_equal(noop, frame_720))

        # Grayscale 2D frame support
        gray = np.full((360, 640), 100, dtype=np.uint8)
        blended_gray = apply_viewfinder_to_frame(gray, overlay_1080, opacity=0.5)
        self.assertEqual(blended_gray.shape, (360, 640))
        self.assertFalse(np.array_equal(blended_gray, gray))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            generate_viewfinder_overlay(0, 1080)
        with self.assertRaises(ValueError):
            generate_viewfinder_overlay(1920, 1080, opacity=float("nan"))


class TestRifeCurveFidelity(unittest.TestCase):
    def test_build_speed_curve_easings_and_edge_cases(self):
        for easing in ("linear", "ease_in", "ease_out", "ease_in_out", "ramp_in_out", "pulse"):
            curve = build_speed_curve(1.5, 2.0, 30, easing=easing)
            self.assertEqual(len(curve), 30)
            self.assertAlmostEqual(curve[0], 1.5, places=6)
            self.assertAlmostEqual(curve[-1], 3.5, places=6)
            self.assertTrue(all(math.isfinite(t) for t in curve))
            self.assertTrue(all(curve[i] <= curve[i + 1] + 1e-12 for i in range(len(curve) - 1)))

        # Custom control points
        custom = build_speed_curve(0.0, 1.0, 15, speed_profile=[(0.0, 0.5), (0.5, 3.0), (1.0, 0.5)])
        self.assertEqual(len(custom), 15)
        self.assertAlmostEqual(custom[0], 0.0, places=6)
        self.assertAlmostEqual(custom[-1], 1.0, places=6)

        # Single frame & zero duration: no NaN / ZeroDivisionError
        self.assertEqual(build_speed_curve(2.0, 1.0, 1), [2.0])
        self.assertEqual(build_speed_curve(2.0, 0.0, 5), [2.0] * 5)

    def test_normalize_sample_times(self):
        src = build_speed_curve(0.5, 1.0, 24, easing="ease_in_out")
        dst = normalize_sample_times(src, 60, src_start=2.0, src_duration=1.5)
        self.assertEqual(len(dst), 60)
        self.assertAlmostEqual(dst[0], 2.0, places=6)
        self.assertAlmostEqual(dst[-1], 3.5, places=6)
        self.assertTrue(all(dst[i] <= dst[i + 1] + 1e-12 for i in range(len(dst) - 1)))

        # Constant timestamps must not divide by zero
        const = normalize_sample_times([1.0, 1.0, 1.0], 10, src_start=0.5, src_duration=2.0)
        self.assertEqual(const, [0.5] * 10)

        with self.assertRaises(ValueError):
            normalize_sample_times([0.0, float("nan")], 5)

    def test_sample_curve_fallback_and_boundaries(self):
        self.assertEqual(find_rife_executable("/nonexistent/rife-engine-path"), (None, None))
        with tempfile.TemporaryDirectory() as d:
            src_mp4 = os.path.join(d, "src.mp4")
            dur = _make_synthetic_mp4(src_mp4, width=160, height=90, fps_str="30", n_frames=30)
            # Curve starting right at t=0.0 and reaching EOF (dur)
            curve = build_speed_curve(0.0, dur, 12, easing="ease_in_out")
            tmp_dir = os.path.join(d, "work")
            out_dir = sample_curve(
                src_mp4,
                curve,
                12,
                tmp_dir=tmp_dir,
                fps=30,
                engine="/nonexistent/rife-engine-path",
                allow_fallback=True,
            )
            pngs = sorted(p for p in os.listdir(out_dir) if p.endswith(".png"))
            self.assertEqual(len(pngs), 12)
            # Re-running with fewer frames in the same tmp_dir must not leak stale PNGs
            out_dir2 = sample_curve(
                src_mp4,
                curve[:6],
                6,
                tmp_dir=tmp_dir,
                fps=30,
                engine="/nonexistent/rife-engine-path",
                allow_fallback=True,
            )
            pngs2 = sorted(p for p in os.listdir(out_dir2) if p.endswith(".png"))
            self.assertEqual(len(pngs2), 6)

            with self.assertRaises(FileNotFoundError):
                sample_curve(
                    src_mp4,
                    curve[:4],
                    4,
                    tmp_dir=tmp_dir,
                    engine="/nonexistent/rife-engine-path",
                    allow_fallback=False,
                )


class TestEffectsExtractionAndMapping(unittest.TestCase):
    def _make_textured_frames(self, n, seed=0, luma_bias=0):
        rng = np.random.default_rng(seed)
        frames = []
        for _ in range(n):
            base = rng.integers(50, 180, size=(90, 160), dtype=np.int16) + luma_bias
            frames.append(np.clip(base, 0, 255).astype(np.uint8))
        return frames

    def test_dips_and_holds_safe_on_flat_static_and_empty(self):
        # Empty input
        self.assertEqual(dips([]), [])
        self.assertEqual(holds([]), [])
        # Flat solid frames must NOT trigger false sharpness dips or holds
        solid = [np.full((90, 160), 120, dtype=np.uint8) for _ in range(25)]
        s, m, e = profile(solid)
        self.assertEqual(dips(s), [])
        self.assertEqual(holds(m), [])
        self.assertTrue(np.all(np.isfinite(s)))

    def test_detect_boundary_transitions_classification(self):
        # 5 shots of 20 frames each = 100 frames
        # Boundaries at 20 (hard cut), 40 (flash/whiteout), 60 (dip-to-black), 80 (whip blur)
        frames = self._make_textured_frames(100, seed=7)
        # Boundary 40: 4-frame flash white
        for i in range(38, 42):
            frames[i] = np.full((90, 160), 250, dtype=np.uint8)
        # Boundary 60: 4-frame dip to black
        for i in range(58, 62):
            frames[i] = np.full((90, 160), 5, dtype=np.uint8)
        # Boundary 80: 4-frame heavy blur (whip)
        for i in range(78, 82):
            frames[i] = cv2.GaussianBlur(frames[i], (0, 0), 8.0)

        shots = [
            {"id": 0, "start": 0, "end": 20},
            {"id": 1, "start": 20, "end": 40},
            {"id": 2, "start": 40, "end": 60},
            {"id": 3, "start": 60, "end": 80},
            {"id": 4, "start": 80, "end": 100},
        ]
        trans = detect_boundary_transitions(frames, shots, fps=30.0)
        self.assertEqual(len(trans), 4)
        self.assertEqual(trans[0]["type"], "cut")
        self.assertIsNone(trans[0]["xfade"])
        self.assertEqual(trans[1]["type"], "fadewhite")
        self.assertEqual(trans[1]["xfade"]["type"], "fadewhite")
        self.assertGreaterEqual(trans[1]["frames"], 2)
        self.assertEqual(trans[2]["type"], "fadeblack")
        self.assertEqual(trans[2]["xfade"]["type"], "fadeblack")
        self.assertGreaterEqual(trans[2]["frames"], 2)
        self.assertIn(trans[3]["type"], ("whip", "fade"))
        self.assertGreaterEqual(trans[3]["frames"], 2)

        # Full extract_shot_effects schema check
        report = extract_shot_effects(frames, shots=shots, fps=30.0)
        self.assertEqual(report["frames"], 100)
        self.assertGreaterEqual(len(report["flash_segments"]), 1)
        self.assertGreaterEqual(len(report["black_segments"]), 1)
        self.assertGreaterEqual(len(report["blur_segments"]), 1)
        self.assertEqual(len(report["shots"]), 5)

    def test_estimate_shake_distinguishes_static_vs_jitter(self):
        rng = np.random.default_rng(1)
        base = rng.integers(30, 220, size=(120, 200), dtype=np.uint8)
        static_frames = [base.copy() for _ in range(15)]
        static_res = estimate_shake(static_frames)
        self.assertFalse(static_res["is_shaky"])
        self.assertLess(static_res["amplitude_px"], 0.5)

        shaky_frames = []
        for i in range(15):
            dx = 6 if i % 2 == 0 else -6
            dy = 4 if (i // 2) % 2 == 0 else -4
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shaky_frames.append(cv2.warpAffine(base, M, (200, 120), borderMode=cv2.BORDER_REFLECT))
        shaky_res = estimate_shake(shaky_frames)
        self.assertTrue(shaky_res["is_shaky"])
        self.assertGreater(shaky_res["amplitude_px"], 2.5)

    def test_parameter_mapping_and_blur_normalization(self):
        # 6 frames @ 30fps (0.2s) -> 12 frames @ 60fps
        m = map_transition_params({"type": "flash", "frames": 6, "intensity": 0.9}, 30.0, 60.0, 40, 40)
        self.assertEqual(m["type"], "fadewhite")
        self.assertEqual(m["frames"], 12)
        self.assertAlmostEqual(m["duration_sec"], 0.2, places=4)

        # Short shot clamping: min(prev=5, curr=10) - 1 = 4
        m_clamped = map_transition_params({"type": "diptoblack", "frames": 10}, 30.0, 30.0, 5, 10)
        self.assertEqual(m_clamped["type"], "fadeblack")
        self.assertEqual(m_clamped["frames"], 4)

        # Single-frame shot clamps to hard cut
        m_single = map_transition_params({"type": "fade", "frames": 6}, 30.0, 30.0, 1, 20)
        self.assertEqual(m_single["type"], "cut")
        self.assertEqual(m_single["frames"], 0)

        # Blur length estimation & resolution normalization
        self.assertEqual(estimate_blur_length(1.0), 0.0)
        self.assertAlmostEqual(estimate_blur_length(0.1), 60.0, places=4)
        self.assertEqual(estimate_blur_length(1e-6), MAX_BLUR_LEN)
        self.assertAlmostEqual(normalize_blur_length(90.0, 1080, 720), 60.0, places=4)
        self.assertEqual(normalize_blur_length(120.0, 720, 2160), MAX_BLUR_LEN)


class TestRemakeFilterAndRenderFidelity(unittest.TestCase):
    def test_parse_trans_aliases_allowlist_and_edge_cases(self):
        self.assertEqual(parse_trans("flash:4"), ("fadewhite", 4))
        self.assertEqual(parse_trans("diptoblack:5"), ("fadeblack", 5))
        self.assertEqual(parse_trans({"type": "cut", "frames": 6}), (None, 0))
        self.assertEqual(parse_trans({"type": "fade", "frames": 0}), (None, 0))
        self.assertEqual(parse_trans({"type": "fade", "duration_sec": 0.25}, fps=24.0), ("fade", 6))
        with self.assertRaises(ValueError):
            parse_trans("fade:-2")
        with self.assertRaises(ValueError):
            parse_trans("unknownfx:4")

    def test_build_shot_vf_and_xfade_filter_complex(self):
        shot = {
            "id": 0,
            "start": 0,
            "end": 30,
            "speed": 1.5,
            "effects": [
                {"type": "zoom", "start": 1.0, "end": 1.15},
                {"type": "blur", "sigma": 4.0, "start_frame": 24, "end_frame": 29},
                {"type": "flash", "frames": 3},
            ],
        }
        vf = build_shot_vf(shot, 640, 360, "30", n_frames=30, d_next=4)
        self.assertIn("setpts=(PTS-STARTPTS)/1.500000", vf)
        self.assertIn("flags=lanczos", vf)
        self.assertIn("gblur=sigma=4.000:enable='between(n,24,29)'", vf)
        self.assertIn("fade=t=in:", vf)
        self.assertIn("tpad=stop_mode=clone:stop=4", vf)

        shots = [
            {"id": 0, "start": 0, "end": 24},
            {"id": 1, "start": 24, "end": 48},
            {"id": 2, "start": 48, "end": 72},
        ]
        in_trans = [(None, 0), ("fadewhite", 5), ("fadeblack", 5)]
        fc, cur = build_xfade_filter_complex([0, 1, 2], shots, in_trans, "30000/1001")
        self.assertEqual(cur, "[v2]")
        self.assertIn("settb=1/30000,setpts=N*1001", fc)
        self.assertIn("xfade=transition=fadewhite:", fc)
        self.assertIn("xfade=transition=fadeblack:", fc)

    def test_end_to_end_remake_chained_xfade_and_effects_exact_frames(self):
        with tempfile.TemporaryDirectory() as d:
            clip_a = os.path.join(d, "a.mp4")
            clip_b = os.path.join(d, "b.mp4")
            clip_c = os.path.join(d, "c.mp4")
            _make_synthetic_mp4(clip_a, width=320, height=180, fps_str="30", n_frames=60, color_bgr=(40, 80, 180))
            _make_synthetic_mp4(clip_b, width=320, height=180, fps_str="30", n_frames=60, color_bgr=(40, 160, 80))
            _make_synthetic_mp4(clip_c, width=320, height=180, fps_str="30", n_frames=60, color_bgr=(180, 80, 40))

            # Verify exact frame count across both 24fps and NTSC 30000/1001fps with 3-shot chained xfade + FX + viewfinder
            for label, fps_str, fps_val in [("24fps", "24", 24.0), ("ntsc", "30000/1001", 30000 / 1001)]:
                ev = {
                    "fps": fps_val,
                    "fps_str": fps_str,
                    "frames": 60,
                    "size": [320, 180],
                    "audio": {"mode": "none"},
                    "shots": [
                        {
                            "id": 0, "start": 0, "end": 20, "material": clip_a,
                            "viewfinder": {"rec_red": True, "opacity": 0.9},
                            "effects": [{"type": "zoom", "start": 1.0, "end": 1.12}],
                        },
                        {
                            "id": 1, "start": 20, "end": 40, "material": clip_b,
                            "transition": "flash:5",
                            "effects": [{"type": "shake", "amplitude": 4, "frequency": 8.0}],
                        },
                        {
                            "id": 2, "start": 40, "end": 60, "material": clip_c,
                            "transition": {"type": "diptoblack", "frames": 5},
                            "effects": [{"type": "blur", "sigma": 3.0, "start_frame": 14, "end_frame": 19}],
                        },
                    ],
                }
                ev_path = os.path.join(d, f"events_{label}.json")
                out_mp4 = os.path.join(d, f"out_{label}.mp4")
                with open(ev_path, "w", encoding="utf-8") as f:
                    json.dump(ev, f)
                res = subprocess.run(
                    [sys.executable, "-X", "utf8", REMAKE_PY, ev_path, out_mp4],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, f"{label} failed: {res.stdout}\n{res.stderr}")
                info = probe(out_mp4, count=True)
                v = next(s for s in info["streams"] if s["codec_type"] == "video")
                self.assertEqual(int(v["nb_read_frames"]), 60)
                self.assertEqual(Fraction(v["avg_frame_rate"]), Fraction(fps_str))


if __name__ == "__main__":
    unittest.main()
