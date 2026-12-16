"""Hermetic unit tests for scripts/color_grade.py."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.color_grade import (
    ColorProfile,
    build_ffmpeg_grade_filter,
    extract_color_profile,
    extract_color_profile_from_frames,
    generate_cube_lut,
    grade_clip_batch,
    grade_video,
    lab_to_rgb,
    match_frame_color,
    rgb_to_lab,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_SCRIPT = REPO_ROOT / "scripts" / "color_grade.py"


def _make_textured_frame(
    base_rgb: tuple[int, int, int],
    spread: int = 24,
    width: int = 128,
    height: int = 96,
) -> np.ndarray:
    """Create a deterministic synthetic RGB frame with smooth gradients and texture."""
    y = np.linspace(-1.0, 1.0, height, dtype=np.float64)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float64)[None, :]
    grad = 0.6 * x + 0.4 * y
    wave = 0.35 * np.sin(x * math.pi * 2.0) * np.cos(y * math.pi * 1.5)
    pattern = (grad + wave) * spread

    frame = np.zeros((height, width, 3), dtype=np.float64)
    frame[..., 0] = base_rgb[0] + pattern * 1.0
    frame[..., 1] = base_rgb[1] + pattern * 0.85
    frame[..., 2] = base_rgb[2] + pattern * 0.7
    return np.clip(np.round(frame), 0, 255).astype(np.uint8)


def _write_png(path: Path, rgb: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr)
    if not ok:
        raise RuntimeError(f"Failed to write test PNG: {path}")
    return path


def _write_synthetic_mp4(path: Path, rgb_frame: np.ndarray, duration_sec: float = 0.6, fps: int = 15) -> Path:
    """Encode a deterministic synthetic MP4 from a single RGB frame via FFmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    png_path = path.with_suffix(".src.png")
    _write_png(png_path, rgb_frame)
    try:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            str(png_path),
            "-t",
            f"{duration_sec:.2f}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed creating test clip: {res.stderr}")
    finally:
        if png_path.exists():
            png_path.unlink()
    return path


def _lab_mean_distance(p1: ColorProfile, p2: ColorProfile) -> float:
    return math.sqrt(
        (p1.l_mean - p2.l_mean) ** 2
        + (p1.a_mean - p2.a_mean) ** 2
        + (p1.b_mean - p2.b_mean) ** 2
    )


class TestColorGrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_color_grade_")
        cls.tmp = Path(cls._tmpdir.name)

        # Cool / dark source frame vs warm / bright reference frame
        cls.cool_frame = _make_textured_frame((45, 72, 118), spread=22)
        cls.warm_frame = _make_textured_frame((215, 168, 108), spread=28)

        cls.cool_png = _write_png(cls.tmp / "cool_src.png", cls.cool_frame)
        cls.warm_png = _write_png(cls.tmp / "warm_ref.png", cls.warm_frame)

        cls.cool_mp4 = _write_synthetic_mp4(cls.tmp / "cool_src.mp4", cls.cool_frame)
        cls.warm_mp4 = _write_synthetic_mp4(cls.tmp / "warm_ref.mp4", cls.warm_frame)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_rgb_lab_roundtrip_accuracy(self):
        lab = rgb_to_lab(self.warm_frame)
        rgb_back = lab_to_rgb(lab) * 255.0
        max_err = float(np.max(np.abs(rgb_back - self.warm_frame.astype(np.float64))))
        self.assertLess(max_err, 0.5)

    def test_extract_color_profile_image_and_json_roundtrip(self):
        cool_prof = extract_color_profile(self.cool_png)
        warm_prof = extract_color_profile(self.warm_png)

        # Warm/bright reference should have higher L*, brightness, and positive temperature_bias
        self.assertGreater(warm_prof.l_mean, cool_prof.l_mean)
        self.assertGreater(warm_prof.brightness, cool_prof.brightness)
        self.assertGreater(warm_prof.temperature_bias, 0.0)
        self.assertLess(cool_prof.temperature_bias, 0.0)

        # RGB percentiles monotonic p5 <= p50 <= p95
        for ch in ("r", "g", "b"):
            pcts = warm_prof.rgb_percentiles[ch]
            self.assertLessEqual(pcts["p5"], pcts["p50"])
            self.assertLessEqual(pcts["p50"], pcts["p95"])

        # JSON serialization roundtrip
        as_json = warm_prof.to_json()
        restored = ColorProfile.from_json(as_json)
        self.assertEqual(restored.to_dict(), warm_prof.to_dict())

    def test_extract_color_profile_video(self):
        vid_prof = extract_color_profile(self.warm_mp4, sample_frames=6)
        img_prof = extract_color_profile(self.warm_png)
        self.assertGreaterEqual(vid_prof.sample_frames, 1)
        self.assertLess(_lab_mean_distance(vid_prof, img_prof), 6.0)

    def test_match_frame_color_moves_lab_stats_closer_to_reference(self):
        src_prof = extract_color_profile_from_frames([self.cool_frame])
        ref_prof = extract_color_profile_from_frames([self.warm_frame])

        graded = match_frame_color(self.cool_frame, src_prof, ref_prof, strength=0.85)
        self.assertEqual(graded.shape, self.cool_frame.shape)
        self.assertEqual(graded.dtype, self.cool_frame.dtype)

        graded_prof = extract_color_profile_from_frames([graded])
        dist_before = _lab_mean_distance(src_prof, ref_prof)
        dist_after = _lab_mean_distance(graded_prof, ref_prof)

        self.assertLess(dist_after, dist_before * 0.35)
        self.assertGreater(graded_prof.b_mean, src_prof.b_mean)
        self.assertGreater(graded_prof.l_mean, src_prof.l_mean)

    def test_match_frame_color_strength_zero_is_identity(self):
        src_prof = extract_color_profile_from_frames([self.cool_frame])
        ref_prof = extract_color_profile_from_frames([self.warm_frame])

        out_uint8 = match_frame_color(self.cool_frame, src_prof, ref_prof, strength=0.0)
        self.assertTrue(np.array_equal(out_uint8, self.cool_frame))

        float_frame = self.cool_frame.astype(np.float32) / 255.0
        out_float = match_frame_color(float_frame, src_prof, ref_prof, strength=0.0)
        self.assertEqual(out_float.dtype, np.float32)
        self.assertTrue(np.array_equal(out_float, float_frame))

    def test_match_frame_color_preserve_luma(self):
        src_prof = extract_color_profile_from_frames([self.cool_frame])
        ref_prof = extract_color_profile_from_frames([self.warm_frame])

        graded = match_frame_color(
            self.cool_frame, src_prof, ref_prof, strength=1.0, preserve_luma=True
        )
        graded_prof = extract_color_profile_from_frames([graded])

        # Luminance stays close to source, while b* shifts strongly warm toward reference
        self.assertLess(abs(graded_prof.l_mean - src_prof.l_mean), 4.0)
        self.assertGreater(graded_prof.b_mean, src_prof.b_mean + 15.0)

    def test_match_frame_color_flat_zero_std_frames_no_nan_or_div_zero(self):
        ref_prof = extract_color_profile_from_frames([self.warm_frame])
        for fill_rgb in [(0, 0, 0), (128, 128, 128), (30, 50, 90), (255, 255, 255)]:
            flat = np.full((32, 32, 3), fill_rgb, dtype=np.uint8)
            flat_prof = extract_color_profile_from_frames([flat])
            self.assertAlmostEqual(flat_prof.l_std, 0.0, places=6)
            self.assertAlmostEqual(flat_prof.a_std, 0.0, places=6)
            self.assertAlmostEqual(flat_prof.b_std, 0.0, places=6)

            graded = match_frame_color(flat, flat_prof, ref_prof, strength=0.8)
            self.assertEqual(graded.shape, flat.shape)
            self.assertEqual(graded.dtype, np.uint8)
            self.assertTrue(np.all(np.isfinite(graded)))

            # Float input too
            flat_f = flat.astype(np.float32) / 255.0
            graded_f = match_frame_color(flat_f, flat_prof, ref_prof, strength=0.8)
            self.assertTrue(np.all(np.isfinite(graded_f)))
            self.assertGreaterEqual(float(np.min(graded_f)), 0.0)
            self.assertLessEqual(float(np.max(graded_f)), 1.0)

    def test_match_frame_color_validation_errors(self):
        src_prof = extract_color_profile_from_frames([self.cool_frame])
        ref_prof = extract_color_profile_from_frames([self.warm_frame])
        with self.assertRaises(ValueError):
            match_frame_color(self.cool_frame, src_prof, ref_prof, strength=-0.1)
        with self.assertRaises(ValueError):
            match_frame_color(self.cool_frame, src_prof, ref_prof, strength=1.5)
        with self.assertRaises(ValueError):
            match_frame_color(np.zeros((16, 16), dtype=np.uint8), src_prof, ref_prof)

    def test_generate_cube_lut_syntax_size_and_identity(self):
        src_prof = extract_color_profile_from_frames([self.cool_frame])
        ref_prof = extract_color_profile_from_frames([self.warm_frame])

        lut_path = self.tmp / "grade_9.cube"
        out_str = generate_cube_lut(src_prof, ref_prof, lut_path, size=9, strength=0.8)
        self.assertEqual(Path(out_str), lut_path)
        self.assertTrue(lut_path.exists())

        lines = [ln.strip() for ln in lut_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertTrue(lines[0].startswith("TITLE "))
        self.assertEqual(lines[1], "LUT_3D_SIZE 9")
        self.assertEqual(lines[2], "DOMAIN_MIN 0.0 0.0 0.0")
        self.assertEqual(lines[3], "DOMAIN_MAX 1.0 1.0 1.0")

        data_lines = lines[4:]
        self.assertEqual(len(data_lines), 9 ** 3)
        for row in data_lines:
            parts = row.split()
            self.assertEqual(len(parts), 3)
            vals = [float(p) for p in parts]
            for v in vals:
                self.assertTrue(math.isfinite(v))
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)

        # Strength=0 LUT must be exact identity in R-fastest, G-middle, B-slowest order
        id_lut = self.tmp / "identity_5.cube"
        generate_cube_lut(src_prof, ref_prof, id_lut, size=5, strength=0.0)
        id_data = [ln.strip() for ln in id_lut.read_text(encoding="utf-8").splitlines() if ln.strip()][4:]
        self.assertEqual(len(id_data), 5 ** 3)
        # Index 0 -> (0,0,0), Index 1 -> (0.25,0,0) (Red fastest), Index 5 -> (0,0.25,0) (Green middle)
        self.assertEqual(id_data[0], "0.000000 0.000000 0.000000")
        self.assertEqual(id_data[1], "0.250000 0.000000 0.000000")
        self.assertEqual(id_data[5], "0.000000 0.250000 0.000000")
        self.assertEqual(id_data[25], "0.000000 0.000000 0.250000")
        self.assertEqual(id_data[-1], "1.000000 1.000000 1.000000")

    def test_build_ffmpeg_grade_filter_modes(self):
        src_prof = extract_color_profile_from_frames([self.cool_frame])
        ref_prof = extract_color_profile_from_frames([self.warm_frame])

        lut_file = self.tmp / "sample.cube"
        vf_lut = build_ffmpeg_grade_filter(src_prof, ref_prof, lut_path=lut_file)
        self.assertTrue(vf_lut.startswith("lut3d=file='"))
        self.assertIn("sample.cube", vf_lut)

        vf_eq = build_ffmpeg_grade_filter(src_prof, ref_prof, lut_path=None)
        self.assertIn("eq=brightness=", vf_eq)
        self.assertIn("contrast=", vf_eq)
        self.assertIn("saturation=", vf_eq)
        self.assertIn("colorbalance=rm=", vf_eq)

    def test_grade_video_with_lut_and_without_lut(self):
        src_prof = extract_color_profile(self.cool_mp4, sample_frames=6)
        ref_prof = extract_color_profile(self.warm_mp4, sample_frames=6)
        dist_before = _lab_mean_distance(src_prof, ref_prof)

        # 1. With 3D LUT
        out_lut_mp4 = self.tmp / "graded_lut.mp4"
        res_lut = grade_video(
            self.cool_mp4,
            out_lut_mp4,
            ref_profile=ref_prof,
            strength=0.85,
            lut_size=17,
            use_lut=True,
            sample_frames=6,
        )
        self.assertTrue(out_lut_mp4.exists())
        self.assertIn("lut3d=", res_lut["filter"])
        graded_lut_prof = extract_color_profile(out_lut_mp4, sample_frames=6)
        self.assertLess(_lab_mean_distance(graded_lut_prof, ref_prof), dist_before * 0.4)

        # 2. Without LUT (eq + colorbalance)
        out_eq_mp4 = self.tmp / "graded_eq.mp4"
        res_eq = grade_video(
            self.cool_mp4,
            out_eq_mp4,
            ref_profile=ref_prof,
            strength=0.85,
            use_lut=False,
            sample_frames=6,
        )
        self.assertTrue(out_eq_mp4.exists())
        self.assertIn("eq=", res_eq["filter"])
        graded_eq_prof = extract_color_profile(out_eq_mp4, sample_frames=6)
        self.assertLess(_lab_mean_distance(graded_eq_prof, ref_prof), dist_before)

    def test_grade_clip_batch_handles_multiple_clips_and_name_collisions(self):
        dir_a = self.tmp / "batch_in" / "a"
        dir_b = self.tmp / "batch_in" / "b"
        clip_a = _write_synthetic_mp4(dir_a / "clip.mp4", self.cool_frame, duration_sec=0.4)
        clip_b = _write_synthetic_mp4(dir_b / "clip.mp4", self.cool_frame, duration_sec=0.4)

        out_dir = self.tmp / "batch_out"
        results = grade_clip_batch(
            [clip_a, clip_b],
            ref_media=self.warm_png,
            output_dir=out_dir,
            strength=0.8,
            lut_size=9,
            sample_frames=4,
        )
        self.assertEqual(len(results), 2)
        out_paths = [Path(r["output_path"]) for r in results]
        self.assertEqual(len(set(out_paths)), 2)
        for p in out_paths:
            self.assertTrue(p.exists())

    def test_cli_subcommands(self):
        # 1. profile
        p_res = subprocess.run(
            [sys.executable, str(CLI_SCRIPT), "profile", str(self.warm_png)],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(p_res.returncode, 0, msg=p_res.stderr)
        parsed = ColorProfile.from_json(p_res.stdout)
        self.assertGreater(parsed.temperature_bias, 0.0)

        # 2. lut
        cli_lut = self.tmp / "cli_out.cube"
        l_res = subprocess.run(
            [
                sys.executable,
                str(CLI_SCRIPT),
                "lut",
                str(self.cool_png),
                "--reference",
                str(self.warm_png),
                "--output",
                str(cli_lut),
                "--size",
                "9",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(l_res.returncode, 0, msg=l_res.stderr)
        self.assertTrue(cli_lut.exists())
        lut_meta = json.loads(l_res.stdout)
        self.assertEqual(lut_meta["size"], 9)

        # 3. match (image)
        cli_img_out = self.tmp / "cli_matched.png"
        m_img = subprocess.run(
            [
                sys.executable,
                str(CLI_SCRIPT),
                "match",
                str(self.cool_png),
                "--reference",
                str(self.warm_png),
                "--output",
                str(cli_img_out),
                "--strength",
                "0.8",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(m_img.returncode, 0, msg=m_img.stderr)
        self.assertTrue(cli_img_out.exists())

        # 4. match (video)
        cli_vid_out = self.tmp / "cli_matched.mp4"
        m_vid = subprocess.run(
            [
                sys.executable,
                str(CLI_SCRIPT),
                "match",
                str(self.cool_mp4),
                "--reference",
                str(self.warm_mp4),
                "--output",
                str(cli_vid_out),
                "--strength",
                "0.8",
                "--lut-size",
                "9",
                "--sample-frames",
                "4",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(m_vid.returncode, 0, msg=m_vid.stderr)
        self.assertTrue(cli_vid_out.exists())


if __name__ == "__main__":
    unittest.main()
