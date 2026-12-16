"""Hermetic unit tests for scripts/visual_review.py."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from scripts.remake import validate_timeline
from scripts.smart_schema import fingerprint_render_plan
from scripts.visual_review import (
    encode_frame_base64,
    extract_keyframe,
    generate_contact_sheet,
    generate_html_review_report,
    load_plan,
    reapprove_swapped_plan,
    reassemble_segments,
    render_single_shot_segment,
    save_plan,
    swap_and_rebuild,
    swap_shot_asset,
)


def _make_solid_video(
    path: Path,
    bgr_color: Tuple[int, int, int],
    width: int = 160,
    height: int = 90,
    fps: float = 10.0,
    num_frames: int = 10,
) -> str:
    """Create a synthetic solid-color MP4 video using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to create synthetic video at {path}"
    frame = np.full((height, width, 3), bgr_color, dtype=np.uint8)
    for idx in range(num_frames):
        f = frame.copy()
        cv2.putText(f, f"F{idx}", (8, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(f)
    writer.release()
    return str(path)


def _make_solid_image(
    path: Path,
    bgr_color: Tuple[int, int, int],
    width: int = 160,
    height: int = 90,
) -> str:
    """Create a synthetic solid-color PNG image using OpenCV."""
    img = np.full((height, width, 3), bgr_color, dtype=np.uint8)
    ok = cv2.imwrite(str(path), img)
    assert ok, f"Failed to write synthetic image at {path}"
    return str(path)


def _read_video_info(path: Path) -> Tuple[int, int, int]:
    """Return (frame_count, width, height) by reading all frames."""
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Could not open video {path}"
    count = 0
    w, h = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            h, w = frame.shape[:2]
            count += 1
    finally:
        cap.release()
    return count, w, h


def _make_video_with_sine_audio(
    path: Path,
    hex_color: str = "0x208040",
    freq_hz: int = 440,
    width: int = 160,
    height: int = 90,
    fps: float = 10.0,
    duration_s: float = 1.5,
) -> str:
    """Create a synthetic MP4 video with a sine-wave audio track using ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={hex_color}:s={width}x{height}:d={duration_s:.3f}:r={fps}",
            "-f", "lavfi", "-i", f"sine=frequency={freq_hz}:duration={duration_s:.3f}:sample_rate=44100",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return str(path)


def _ffprobe_has_audio(path: Path) -> bool:
    """Return True if ffprobe reports an audio stream in `path`."""
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(path),
        ],
        text=True,
    )
    return "audio" in out


class TestVisualReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="revideo_visual_review_test_"))
        cls.media_dir = cls.tmp_root / "media"
        cls.media_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic reference video (3 seconds @ 10 fps = 30 frames)
        cls.ref_video = _make_solid_video(cls.media_dir / "ref.mp4", (180, 60, 40), num_frames=30, fps=10.0)
        # Synthetic candidate / selected assets (distinct colors)
        cls.asset_blue = _make_solid_video(cls.media_dir / "asset_blue.mp4", (220, 40, 20), num_frames=15, fps=10.0)
        cls.asset_red = _make_solid_video(cls.media_dir / "asset_red.mp4", (20, 30, 220), num_frames=15, fps=10.0)
        cls.asset_yellow = _make_solid_video(cls.media_dir / "asset_yellow.mp4", (20, 210, 220), num_frames=15, fps=10.0)
        cls.asset_green = _make_solid_video(cls.media_dir / "asset_green.mp4", (30, 220, 40), num_frames=15, fps=10.0)
        cls.asset_short = _make_solid_video(cls.media_dir / "asset_short.mp4", (200, 40, 200), num_frames=4, fps=10.0)
        cls.asset_img = _make_solid_image(cls.media_dir / "still_cyan.png", (210, 200, 20))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def _make_sample_plan(self, work_dir: Path) -> Path:
        plan = {
            "fps": 10.0,
            "ref_media": self.ref_video,
            "shots": [
                {
                    "shot_id": "S01",
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "ref_media": self.ref_video,
                    "ref_time_s": 0.5,
                    "selected_asset": self.asset_blue,
                    "asset_time_s": 0.1,
                    "match_score": 0.88,
                    "alternatives": [
                        {"asset": self.asset_yellow, "score": 0.74, "time_s": 0.2},
                        {"asset": self.asset_img, "score": 0.61},
                    ],
                },
                {
                    "shot_id": "S02",
                    "start_s": 1.0,
                    "end_s": 2.0,
                    "ref_media": self.ref_video,
                    "ref_time_s": 1.5,
                    "selected_asset": self.asset_red,
                    "asset_time_s": 0.0,
                    "match_score": 0.52,
                    "alternatives": [
                        {"asset": self.asset_green, "score": 0.81, "time_s": 0.1},
                        {"asset": self.asset_yellow, "score": 0.49, "time_s": 0.0},
                    ],
                },
                {
                    "shot_id": "S03",
                    "start_s": 2.0,
                    "end_s": 3.0,
                    "ref_media": self.ref_video,
                    "ref_time_s": 2.5,
                    "selected_asset": self.asset_yellow,
                    "asset_time_s": 0.0,
                    "match_score": 0.31,
                    "alternatives": [
                        {"asset": self.asset_blue, "score": 0.67},
                    ],
                },
            ],
        }
        plan_path = work_dir / "remake_plan.json"
        save_plan(plan, plan_path)
        return plan_path

    def test_extract_keyframe_video_image_and_missing(self):
        vid_frame = extract_keyframe(self.asset_green, time_s=0.5, width=120, height=68)
        self.assertEqual(vid_frame.shape, (68, 120, 3))
        # Green channel should dominate BGR
        mean_b, mean_g, mean_r = vid_frame.mean(axis=(0, 1))
        self.assertGreater(mean_g, mean_r + 80)
        self.assertGreater(mean_g, mean_b + 80)

        img_frame = extract_keyframe(self.asset_img, width=120, height=68)
        self.assertEqual(img_frame.shape, (68, 120, 3))
        b, g, r = img_frame.mean(axis=(0, 1))
        self.assertGreater(b, r + 100)
        self.assertGreater(g, r + 100)

        missing_frame = extract_keyframe(self.tmp_root / "does_not_exist.mp4", width=120, height=68)
        self.assertEqual(missing_frame.shape, (68, 120, 3))

        mime, b64 = encode_frame_base64(vid_frame, fmt="png")
        self.assertEqual(mime, "image/png")
        self.assertGreater(len(b64), 50)

    def test_generate_html_review_report_content_and_xss_safety(self):
        work_dir = self.tmp_root / "html_report_test"
        work_dir.mkdir(parents=True, exist_ok=True)
        plan_path = self._make_sample_plan(work_dir)
        out_html = work_dir / "review.html"

        result_path = generate_html_review_report(plan_path, out_html, thumb_width=160, thumb_height=90)
        self.assertTrue(Path(result_path).is_file())
        content = Path(result_path).read_text(encoding="utf-8")

        # Contains all shot cards, base64 thumbnails, Top-N alternatives, swap CLI commands, and summary stats
        for sid in ("S01", "S02", "S03"):
            self.assertIn(f"Shot {sid}", content)
        self.assertIn("data:image/jpeg;base64,", content)
        self.assertIn("Top-2 Alternative Candidates", content)
        self.assertIn("scripts/visual_review.py swap", content)
        self.assertIn("GOOD", content)
        self.assertIn("REVIEW", content)
        self.assertIn("LOW", content)
        self.assertIn("Total Shots", content)

        # Self-contained: zero external CDN links
        self.assertIsNone(re.search(r'https?://', content), "HTML report must not reference external URLs")

        # XSS safety check
        xss_plan = {
            "fps": 10.0,
            "shots": [
                {
                    "shot_id": 'S<script>alert("x")</script>',
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "ref_media": self.ref_video,
                    "selected_asset": 'bad/<script>alert(1)</script>.mp4',
                    "match_score": 0.9,
                    "alternatives": [{"asset": 'alt/<img src=x onerror=alert(1)>.mp4', "score": 0.5}],
                }
            ],
        }
        xss_html = work_dir / "xss.html"
        generate_html_review_report(xss_plan, xss_html, thumb_width=120, thumb_height=68, image_format="png")
        xss_content = xss_html.read_text(encoding="utf-8")
        self.assertNotIn("<script>alert(1)</script>", xss_content)
        self.assertNotIn('<script>alert("x")</script>', xss_content)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", xss_content)
        self.assertIn("data:image/png;base64,", xss_content)

    def test_generate_contact_sheet_png(self):
        work_dir = self.tmp_root / "contact_sheet_test"
        work_dir.mkdir(parents=True, exist_ok=True)
        plan_path = self._make_sample_plan(work_dir)
        out_png = work_dir / "contact_sheet.png"

        result_path = generate_contact_sheet(plan_path, out_png, thumb_width=160, thumb_height=90)
        self.assertTrue(Path(result_path).is_file())

        img = cv2.imread(result_path, cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)
        h, w, c = img.shape
        self.assertEqual(c, 3)
        # Width must fit label column + 2 thumbnails
        self.assertGreater(w, 160 * 2 + 200)
        # Height must fit header + 3 shot rows
        self.assertGreater(h, 90 * 3 + 100)

    def test_swap_shot_asset_updates_only_target_shot(self):
        work_dir = self.tmp_root / "swap_plan_test"
        work_dir.mkdir(parents=True, exist_ok=True)
        plan_path = self._make_sample_plan(work_dir)
        before = load_plan(plan_path)
        out_plan_path = work_dir / "swapped_plan.json"

        updated = swap_shot_asset(
            plan_path=plan_path,
            shot_id="S02",
            new_asset_path=self.asset_green,
            output_plan_path=out_plan_path,
            reason="better_color_match",
        )

        # Untouched shots must be byte-for-byte equal
        self.assertEqual(updated["shots"][0], before["shots"][0])
        self.assertEqual(updated["shots"][2], before["shots"][2])

        # Target shot updated properly
        s2 = updated["shots"][1]
        self.assertEqual(s2["selected_asset"], self.asset_green)
        self.assertEqual(s2["status"], "swapped")
        self.assertTrue(s2["swapped"])
        # Inherited score & time_s from matching alternative
        self.assertAlmostEqual(s2["match_score"], 0.81)
        self.assertAlmostEqual(s2["asset_time_s"], 0.1)
        # Swap history records previous asset
        self.assertEqual(len(s2["swap_history"]), 1)
        self.assertEqual(s2["swap_history"][0]["previous_asset"], self.asset_red)
        self.assertEqual(s2["swap_history"][0]["reason"], "better_color_match")
        # Previous asset preserved in alternatives for easy rollback
        alt_assets = [a["asset"] for a in s2["alternatives"]]
        self.assertIn(self.asset_red, alt_assets)

        # Invalid shot ID raises KeyError
        with self.assertRaises(KeyError):
            swap_shot_asset(plan_path, "NON_EXISTENT", self.asset_green)

    def test_render_single_shot_segment_trim_loop_image_and_backends(self):
        work_dir = self.tmp_root / "render_seg_test"
        work_dir.mkdir(parents=True, exist_ok=True)

        # Short video (4 frames) looped to 10 frames (1.0s @ 10fps)
        shot_loop = {
            "shot_id": "LOOP1",
            "start_s": 0.0,
            "end_s": 1.0,
            "selected_asset": self.asset_short,
        }
        seg_loop = render_single_shot_segment(shot_loop, work_dir / "loop.mp4", width=160, height=90, fps=10.0, backend="opencv")
        count, w, h = _read_video_info(Path(seg_loop))
        self.assertEqual((count, w, h), (10, 160, 90))

        # Static image held for 8 frames (0.8s @ 10fps)
        shot_img = {
            "shot_id": "IMG1",
            "start_s": 0.0,
            "end_s": 0.8,
            "selected_asset": self.asset_img,
        }
        seg_img = render_single_shot_segment(shot_img, work_dir / "img.mp4", width=160, height=90, fps=10.0, backend="opencv")
        count, w, h = _read_video_info(Path(seg_img))
        self.assertEqual((count, w, h), (8, 160, 90))

        # FFmpeg backend (if ffmpeg is available)
        if shutil.which("ffmpeg"):
            seg_ff = render_single_shot_segment(shot_loop, work_dir / "ff.mp4", width=160, height=90, fps=10.0, backend="ffmpeg")
            count, w, h = _read_video_info(Path(seg_ff))
            self.assertEqual((count, w, h), (10, 160, 90))

    def test_swap_and_rebuild_preserves_untouched_segment_cache_and_reassembles(self):
        work_dir = self.tmp_root / "swap_rebuild_test"
        seg_dir = work_dir / "segments"
        work_dir.mkdir(parents=True, exist_ok=True)
        seg_dir.mkdir(parents=True, exist_ok=True)

        plan_path = self._make_sample_plan(work_dir)
        plan = load_plan(plan_path)

        # Pre-populate segment cache for all 3 shots
        initial_segs = []
        for idx, shot in enumerate(plan["shots"]):
            seg_p = seg_dir / f"shot_{idx:03d}_{shot['shot_id']}.mp4"
            rendered = render_single_shot_segment(shot, seg_p, width=160, height=90, fps=10.0)
            shot["rendered_segment_path"] = rendered
            initial_segs.append(Path(rendered))
        save_plan(plan, plan_path)

        # Initial reassembly check
        initial_video = work_dir / "initial_remake.mp4"
        reassemble_segments(initial_segs, initial_video)
        init_count, init_w, init_h = _read_video_info(initial_video)
        self.assertEqual((init_count, init_w, init_h), (30, 160, 90))

        # Record mtimes before swap
        mtimes_before = [p.stat().st_mtime_ns for p in initial_segs]
        time.sleep(0.05)

        # Swap ONLY shot S02 to bright green asset and rebuild
        rebuilt_video = work_dir / "rebuilt_remake.mp4"
        report_html = work_dir / "review_after_swap.html"
        sheet_png = work_dir / "sheet_after_swap.png"

        summary = swap_and_rebuild(
            plan_path=plan_path,
            shot_id="S02",
            new_asset_path=self.asset_green,
            segments_dir=seg_dir,
            output_video_path=rebuilt_video,
            output_report_path=report_html,
            output_contact_sheet_path=sheet_png,
            width=160,
            height=90,
            fps=10.0,
        )

        mtimes_after = [p.stat().st_mtime_ns for p in initial_segs]

        # Untouched segments S01 and S03 must NOT have been modified
        self.assertEqual(mtimes_after[0], mtimes_before[0], "Shot S01 segment should not be re-rendered")
        self.assertEqual(mtimes_after[2], mtimes_before[2], "Shot S03 segment should not be re-rendered")
        # Swapped segment S02 MUST have been updated
        self.assertGreater(mtimes_after[1], mtimes_before[1], "Shot S02 segment must be re-rendered")

        self.assertEqual(len(summary["reused_segments"]), 2)
        self.assertEqual(len(summary["rendered_segments"]), 1)
        self.assertEqual(summary["shot_id"], "S02")
        self.assertEqual(summary["previous_asset"], self.asset_red)

        # Verify reassembled video frame count and that S02 (midpoint 1.5s) is now green
        rebuilt_count, rw, rh = _read_video_info(rebuilt_video)
        self.assertEqual((rebuilt_count, rw, rh), (30, 160, 90))
        s2_frame = extract_keyframe(rebuilt_video, time_s=1.5, width=160, height=90)
        b, g, r = s2_frame.mean(axis=(0, 1))
        self.assertGreater(g, r + 80, "Reassembled video S02 should reflect new green asset")
        self.assertGreater(g, b + 80)

        # Verify refreshed HTML report and contact sheet
        self.assertTrue(report_html.is_file())
        self.assertTrue(sheet_png.is_file())
        html_text = report_html.read_text(encoding="utf-8")
        self.assertIn("asset_green.mp4", html_text)
        self.assertIn("SWAPPED", html_text)

    def test_cli_report_and_swap_subcommands(self):
        work_dir = self.tmp_root / "cli_test"
        seg_dir = work_dir / "segments"
        work_dir.mkdir(parents=True, exist_ok=True)
        plan_path = self._make_sample_plan(work_dir)
        html_path = work_dir / "cli_report.html"
        sheet_path = work_dir / "cli_sheet.png"
        out_video = work_dir / "cli_remake.mp4"
        repo_root = Path(__file__).resolve().parent.parent

        # 1. CLI report
        res_report = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(repo_root / "scripts" / "visual_review.py"),
                "report",
                str(plan_path),
                "--html",
                str(html_path),
                "--contact-sheet",
                str(sheet_path),
                "--thumb-width",
                "160",
                "--thumb-height",
                "90",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(res_report.stdout)
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(html_path.is_file())
        self.assertTrue(sheet_path.is_file())

        # 2. CLI swap with partial rebuild & report refresh
        res_swap = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(repo_root / "scripts" / "visual_review.py"),
                "swap",
                str(plan_path),
                "--shot-id",
                "S03",
                "--asset",
                self.asset_green,
                "--segments-dir",
                str(seg_dir),
                "--out-video",
                str(out_video),
                "--html",
                str(html_path),
                "--width",
                "160",
                "--height",
                "90",
                "--fps",
                "10",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        swap_payload = json.loads(res_swap.stdout)
        self.assertEqual(swap_payload["status"], "ok")
        self.assertEqual(swap_payload["shot_id"], "S03")
        self.assertTrue(out_video.is_file())
        self.assertEqual(_read_video_info(out_video), (30, 160, 90))
        updated_plan = load_plan(plan_path)
        self.assertEqual(updated_plan["shots"][2]["selected_asset"], self.asset_green)

    def test_swap_shot_asset_validates_new_asset_path_exists(self):
        work_dir = self.tmp_root / "validate_asset_test"
        work_dir.mkdir(parents=True, exist_ok=True)
        plan_path = self._make_sample_plan(work_dir)
        before = load_plan(plan_path)
        missing_path = work_dir / "nonexistent_clip.mp4"

        # Missing file raises FileNotFoundError by default and does not mutate plan
        with self.assertRaises(FileNotFoundError):
            swap_shot_asset(plan_path, "S02", missing_path)
        self.assertEqual(load_plan(plan_path), before)

        # Empty/whitespace path or directory raises ValueError
        with self.assertRaises(ValueError):
            swap_shot_asset(plan_path, "S02", "   ")
        with self.assertRaises(ValueError):
            swap_shot_asset(plan_path, "S02", work_dir)

        # Explicit allow_missing=True succeeds
        out_missing_plan = work_dir / "plan_allow_missing.json"
        updated = swap_shot_asset(
            plan_path,
            "S02",
            missing_path,
            output_plan_path=out_missing_plan,
            allow_missing=True,
        )
        self.assertEqual(updated["shots"][1]["selected_asset"], str(missing_path))

        # CLI strict by default, allowed with --allow-missing
        repo_root = Path(__file__).resolve().parent.parent
        res_fail = subprocess.run(
            [
                sys.executable, "-X", "utf8",
                str(repo_root / "scripts" / "visual_review.py"),
                "swap", str(plan_path),
                "--shot-id", "S02",
                "--asset", str(missing_path),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_fail.returncode, 0)

        cli_out_plan = work_dir / "cli_allow_missing.json"
        res_ok = subprocess.run(
            [
                sys.executable, "-X", "utf8",
                str(repo_root / "scripts" / "visual_review.py"),
                "swap", str(plan_path),
                "--shot-id", "S02",
                "--asset", str(missing_path),
                "--out-plan", str(cli_out_plan),
                "--allow-missing",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(res_ok.stdout)["status"], "ok")
        self.assertEqual(load_plan(cli_out_plan)["shots"][1]["selected_asset"], str(missing_path))

    def test_swap_shot_asset_resets_smart_workflow_and_contract_audit_and_reapprove(self):
        work_dir = self.tmp_root / "smart_workflow_gate_test"
        work_dir.mkdir(parents=True, exist_ok=True)

        # 1. Approved smart_workflow plan without contracts
        base_plan = {
            "fps": 10.0,
            "fps_str": "10/1",
            "frames": 20,
            "shots": [
                {
                    "id": 1,
                    "start": 0,
                    "end": 10,
                    "material": self.asset_blue,
                    "material_in": 0.0,
                    "selection": {"candidate_id": "c1", "score": 0.9, "confirmed": True},
                },
                {
                    "id": 2,
                    "start": 10,
                    "end": 20,
                    "material": self.asset_red,
                    "material_in": 0.0,
                    "selection": {"candidate_id": "c2", "score": 0.7, "confirmed": True},
                },
            ],
        }
        base_fp = fingerprint_render_plan(base_plan)
        base_plan["smart_workflow"] = {
            "schema_version": 1,
            "status": "approved",
            "source_events_sha256": base_fp,
            "approval_sha256": base_fp,
        }
        # Baseline passes remake.validate_timeline
        validate_timeline(base_plan)

        sw_plan_path = work_dir / "approved_smart_plan.json"
        save_plan(base_plan, sw_plan_path)

        swapped = swap_shot_asset(
            plan_path=sw_plan_path,
            shot_id=2,
            new_asset_path=self.asset_green,
            asset_time_s=0.2,
        )
        self.assertEqual(swapped["shots"][1]["material"], self.asset_green)
        self.assertAlmostEqual(swapped["shots"][1]["material_in"], 0.2)
        self.assertFalse(swapped["shots"][1]["selection"]["confirmed"])
        self.assertEqual(swapped["smart_workflow"]["status"], "proposed")
        self.assertIsNone(swapped["smart_workflow"]["approval_sha256"])

        # remake.validate_timeline rejects unapproved swapped plan with SMART_WORKFLOW_NOT_APPROVED (not STALE)
        with self.assertRaises(ValueError) as ctx:
            validate_timeline(swapped)
        self.assertIn("SMART_WORKFLOW_NOT_APPROVED", str(ctx.exception))

        # Re-approval requires explicit confirmed=True
        with self.assertRaises(ValueError):
            reapprove_swapped_plan(sw_plan_path, confirmed=False)

        reapproved = reapprove_swapped_plan(sw_plan_path, confirmed=True)
        self.assertEqual(reapproved["smart_workflow"]["status"], "approved")
        self.assertEqual(
            reapproved["smart_workflow"]["approval_sha256"],
            fingerprint_render_plan(reapproved),
        )
        self.assertTrue(reapproved["shots"][1]["selection"]["confirmed"])
        validate_timeline(reapproved)

        # 2. Contract-governed smart_workflow plan with contract_audit
        contract_plan = {
            "fps": 10.0,
            "fps_str": "10/1",
            "frames": 20,
            "shots": [
                {
                    "id": 1,
                    "start": 0,
                    "end": 10,
                    "material": self.asset_blue,
                    "material_in": 0.0,
                    "selection": {"candidate_id": "c1", "score": 0.9, "confirmed": True},
                },
                {
                    "id": 2,
                    "start": 10,
                    "end": 20,
                    "material": self.asset_red,
                    "material_in": 0.0,
                    "selection": {"candidate_id": "c2", "score": 0.7, "confirmed": True},
                },
            ],
            "contracts": [
                {"id": 1, "start_frame": 0, "end_frame": 10, "duration_frames": 10, "duration_seconds": 1.0},
                {"id": 2, "start_frame": 10, "end_frame": 20, "duration_frames": 10, "duration_seconds": 1.0},
            ],
            "contract_audit": {
                "status": "PASSED",
                "shots": [
                    {"shot_id": 1, "path": self.asset_blue, "in_sec": 0.0, "status": "PASS", "reason": "ok"},
                    {"shot_id": 2, "path": self.asset_red, "in_sec": 0.0, "status": "PASS", "reason": "ok"},
                ],
            },
        }
        c_fp = fingerprint_render_plan(contract_plan)
        contract_plan["smart_workflow"] = {
            "schema_version": 1,
            "status": "approved",
            "source_events_sha256": c_fp,
            "approval_sha256": c_fp,
        }
        validate_timeline(contract_plan)

        c_plan_path = work_dir / "approved_contract_plan.json"
        save_plan(contract_plan, c_plan_path)

        swapped_c = swap_shot_asset(c_plan_path, shot_id=2, new_asset_path=self.asset_green, asset_time_s=0.1)
        self.assertEqual(swapped_c["smart_workflow"]["status"], "proposed")
        self.assertIsNone(swapped_c["smart_workflow"]["approval_sha256"])
        self.assertNotIn("contract_audit", swapped_c)

        with self.assertRaises(ValueError) as ctx_c:
            validate_timeline(swapped_c)
        self.assertIn("SMART_WORKFLOW_NOT_APPROVED", str(ctx_c.exception))

        # Re-approving a contract-governed plan requires an explicit non-empty override_reason
        with self.assertRaises(ValueError) as ctx_ovr:
            reapprove_swapped_plan(c_plan_path, confirmed=True)
        self.assertIn("CONTRACT_OVERRIDE_REASON_REQUIRED", str(ctx_ovr.exception))

        reapproved_c = reapprove_swapped_plan(
            c_plan_path,
            confirmed=True,
            override_reason="Director approved manual shot swap after visual review",
        )
        self.assertEqual(reapproved_c["contract_audit"]["status"], "FORCED")
        self.assertEqual(reapproved_c["contract_audit"]["shots"][1]["path"], self.asset_green)
        self.assertAlmostEqual(reapproved_c["contract_audit"]["shots"][1]["in_sec"], 0.1)
        validate_timeline(reapproved_c)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "ffmpeg and ffprobe are required for audio preservation tests",
    )
    def test_audio_preservation_in_render_reassemble_and_swap_and_rebuild(self):
        work_dir = self.tmp_root / "audio_preserve_test"
        work_dir.mkdir(parents=True, exist_ok=True)

        clip_a = _make_video_with_sine_audio(work_dir / "clip_a_440.mp4", hex_color="0x2040d0", freq_hz=440, duration_s=1.5)
        clip_b = _make_video_with_sine_audio(work_dir / "clip_b_880.mp4", hex_color="0xd03020", freq_hz=880, duration_s=1.5)
        clip_short_audio = _make_video_with_sine_audio(work_dir / "clip_short_660.mp4", hex_color="0x20c040", freq_hz=660, duration_s=0.4)
        self.assertTrue(_ffprobe_has_audio(Path(clip_a)))

        shot_a = {"shot_id": "A1", "start_s": 0.0, "end_s": 1.0, "selected_asset": clip_a, "asset_time_s": 0.1}
        shot_short = {"shot_id": "A2", "start_s": 1.0, "end_s": 2.0, "selected_asset": clip_short_audio}
        shot_img = {"shot_id": "A3", "start_s": 2.0, "end_s": 2.8, "selected_asset": self.asset_img}

        # 1. render_single_shot_segment preserves audio in both opencv and ffmpeg backends
        for backend in ("opencv", "ffmpeg"):
            seg_a = Path(render_single_shot_segment(shot_a, work_dir / f"seg_a_{backend}.mp4", width=160, height=90, fps=10.0, backend=backend, preserve_audio=True))
            self.assertEqual(_read_video_info(seg_a), (10, 160, 90))
            self.assertTrue(_ffprobe_has_audio(seg_a), f"{backend} backend should preserve audio")

            # Looping shorter audio clip still preserves audio and exact frame count
            seg_loop = Path(render_single_shot_segment(shot_short, work_dir / f"seg_loop_{backend}.mp4", width=160, height=90, fps=10.0, backend=backend, preserve_audio=True))
            self.assertEqual(_read_video_info(seg_loop), (10, 160, 90))
            self.assertTrue(_ffprobe_has_audio(seg_loop), f"{backend} looped segment should preserve audio")

            # preserve_audio=False strips audio
            seg_silent = Path(render_single_shot_segment(shot_a, work_dir / f"seg_silent_{backend}.mp4", width=160, height=90, fps=10.0, backend=backend, preserve_audio=False))
            self.assertFalse(_ffprobe_has_audio(seg_silent))

            # Mixed audio + silent image segment reassembly preserves audio
            seg_img = Path(render_single_shot_segment(shot_img, work_dir / f"seg_img_{backend}.mp4", width=160, height=90, fps=10.0, backend=backend, preserve_audio=True))
            self.assertFalse(_ffprobe_has_audio(seg_img))

            mixed_out = Path(reassemble_segments([seg_a, seg_img], work_dir / f"mixed_{backend}.mp4", width=160, height=90, fps=10.0, backend=backend, preserve_audio=True))
            self.assertEqual(_read_video_info(mixed_out), (18, 160, 90))
            self.assertTrue(_ffprobe_has_audio(mixed_out), f"{backend} mixed reassembly should retain audio")

        # 2. Explicit reference_audio_path remuxed onto silent segments
        silent_seg_1 = Path(render_single_shot_segment({"shot_id": "S1", "start_s": 0.0, "end_s": 1.0, "selected_asset": self.asset_blue}, work_dir / "s1.mp4", width=160, height=90, fps=10.0))
        silent_seg_2 = Path(render_single_shot_segment({"shot_id": "S2", "start_s": 1.0, "end_s": 2.0, "selected_asset": self.asset_red}, work_dir / "s2.mp4", width=160, height=90, fps=10.0))
        remuxed_out = Path(reassemble_segments([silent_seg_1, silent_seg_2], work_dir / "remuxed_ref_audio.mp4", width=160, height=90, fps=10.0, reference_audio_path=clip_a))
        self.assertEqual(_read_video_info(remuxed_out), (20, 160, 90))
        self.assertTrue(_ffprobe_has_audio(remuxed_out))

        # 3. End-to-end swap_and_rebuild preserves audio and untouched segment cache
        for backend in ("opencv", "ffmpeg"):
            sub_dir = work_dir / f"swap_audio_{backend}"
            seg_dir = sub_dir / "segments"
            seg_dir.mkdir(parents=True, exist_ok=True)
            audio_plan = {
                "fps": 10.0,
                "ref_media": self.ref_video,
                "shots": [
                    {"shot_id": "S01", "start_s": 0.0, "end_s": 1.0, "selected_asset": clip_a},
                    {"shot_id": "S02", "start_s": 1.0, "end_s": 2.0, "selected_asset": clip_b},
                ],
            }
            p_path = sub_dir / "audio_plan.json"
            save_plan(audio_plan, p_path)

            # Warm cache with audio-bearing segments
            cached = []
            for idx, sh in enumerate(audio_plan["shots"]):
                sp = seg_dir / f"shot_{idx:03d}_{sh['shot_id']}.mp4"
                rendered = render_single_shot_segment(sh, sp, width=160, height=90, fps=10.0, backend=backend, preserve_audio=True)
                sh["rendered_segment_path"] = rendered
                cached.append(Path(rendered))
            save_plan(audio_plan, p_path)

            mtime_s01_before = cached[0].stat().st_mtime_ns
            time.sleep(0.05)

            out_vid = sub_dir / "rebuilt_with_audio.mp4"
            summary = swap_and_rebuild(
                plan_path=p_path,
                shot_id="S02",
                new_asset_path=clip_short_audio,
                segments_dir=seg_dir,
                output_video_path=out_vid,
                width=160,
                height=90,
                fps=10.0,
                backend=backend,
                preserve_audio=True,
            )
            self.assertEqual(cached[0].stat().st_mtime_ns, mtime_s01_before)
            self.assertEqual(len(summary["reused_segments"]), 1)
            self.assertEqual(len(summary["rendered_segments"]), 1)
            self.assertEqual(_read_video_info(out_vid), (20, 160, 90))
            self.assertTrue(_ffprobe_has_audio(out_vid), f"swap_and_rebuild ({backend}) must retain audio stream")


if __name__ == "__main__":
    unittest.main()
