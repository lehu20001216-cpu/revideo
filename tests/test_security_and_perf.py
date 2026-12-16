"""Hermetic regression tests for the 6 Security & Performance Loop Insights.

Covers:
1. scripts/storyboard.py: HTML/XSS escaping of `frames` (with fps=0, fps=-1) and all untrusted fields.
2. scripts/effects.py: Single-pass video comparison (O(1) decode per video) & metric parity.
3. scripts/anchors.py: Fast metadata frame count & single-pass O(1) batch anchor extraction per video.
4. scripts/remake.py: Bounded parallel multi-stage shot & chain rendering with deterministic output and max_workers enforcement.
5. scripts/smart_match.py: Precomputed asset frame hashes + bisect/prefix-sums (no redundant rehashing, exact parity, sub-second 50x50 benchmark).
6. scripts/material_index.py: Fingerprint-first cache reuse (zero ffprobe/ffmpeg calls on unchanged re-index; re-index on modification/force/param change).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import anchors as revideo_anchors
from scripts import effects as revideo_effects
from scripts import material_index
from scripts import remake as revideo_remake
from scripts import smart_match
from scripts.storyboard import generate_storyboard_html


def _make_synthetic_video(
    out_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 30,
    frames: int = 45,
    color_offset: int = 0,
) -> Path:
    """Create a deterministic CFR H.264 MP4 video with distinct per-frame visual patterns."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_secperf_vid_"))
    try:
        raw_mp4 = tmp_dir / "raw.mp4"
        writer = cv2.VideoWriter(
            str(raw_mp4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        assert writer.isOpened(), f"Failed to open VideoWriter for {raw_mp4}"
        yy, xx = np.mgrid[0:height, 0:width]
        checker = (((xx // 12) + (yy // 12)) % 2).astype(np.int16) * 40
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = ((50 + checker + (i * 3 + color_offset) % 120) % 256).astype(np.uint8)
            frame[:, :, 1] = ((80 + checker + (i * 5 + color_offset) % 100) % 256).astype(np.uint8)
            frame[:, :, 2] = ((100 + checker + (i * 2 + color_offset) % 90) % 256).astype(np.uint8)
            cx = int(20 + (i * (width - 40)) / max(1, frames - 1))
            cv2.rectangle(frame, (cx - 15, height // 3), (cx + 15, 2 * height // 3), (250, 230, 40), -1)
            cv2.rectangle(frame, (cx - 15, height // 3), (cx + 15, 2 * height // 3), (10, 10, 10), 2)
            writer.write(frame)
        writer.release()

        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(raw_mp4),
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-fps_mode", "cfr", "-r", str(fps), "-an",
                str(out_path),
            ],
            check=True,
        )
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class TestStoryboardXSSSecurity(unittest.TestCase):
    def test_escapes_untrusted_frames_and_fields_when_fps_non_positive(self):
        xss = '<script>alert(1)</script>'
        attr_xss = '"><img src=x onerror=alert(2)>'
        with tempfile.TemporaryDirectory(prefix="revideo_sb_xss_") as td:
            td_path = Path(td)
            for fps_val in (0, -1, "<script>alert('fps')</script>"):
                ev = {
                    "fps": fps_val,
                    "frames": xss,
                    "shots": [
                        {
                            "id": f"1{xss}",
                            "start": f"0{attr_xss}",
                            "end": f"30{xss}",
                            "material": f"/tmp/{xss}.mp4",
                            "material_in": f"1.5{xss}",
                            "framing": attr_xss,
                            "motion_dir": xss,
                            "candidates": [
                                {
                                    "path": f"/tmp/{attr_xss}.mp4",
                                    "in_sec": f"0.5{xss}",
                                    "score": f"99{xss}",
                                    "framing": xss,
                                    "motion": attr_xss,
                                }
                            ],
                        }
                    ],
                }
                ev_path = td_path / f"events_{abs(hash(str(fps_val)))}.json"
                out_html = td_path / f"storyboard_{abs(hash(str(fps_val)))}.html"
                ev_path.write_text(json.dumps(ev), encoding="utf-8")

                generate_storyboard_html(str(ev_path), str(out_html))
                content = out_html.read_text(encoding="utf-8")

                self.assertNotIn("<script>", content)
                self.assertNotIn("<img src=x", content)
                self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", content)
                self.assertIn("&quot;&gt;&lt;img src=x onerror=alert(2)&gt;", content)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestEffectsSinglePassCompare(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_eff_perf_"))
        self.ref_vid = _make_synthetic_video(self.tmp_dir / "ref.mp4", frames=36, color_offset=0)
        self.out_vid = _make_synthetic_video(self.tmp_dir / "out.mp4", frames=36, color_offset=5)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_compare_decodes_each_video_once_and_preserves_metrics(self):
        # 1. Verify exact metric parity between single-pass profile_and_detail and baseline profile + detail
        rs_ref, rm_ref, re_ref = revideo_effects.profile(revideo_effects.read_gray(self.ref_vid, 0, 36))
        dr_ref = revideo_effects.detail(self.ref_vid, 0, 36, m=12)

        rs_sp, rm_sp, re_sp, dr_sp = revideo_effects.profile_and_detail(self.ref_vid, 0, 36, m=12)
        np.testing.assert_allclose(rs_sp, rs_ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rm_sp[1:], rm_ref[1:], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(re_sp, re_ref, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(dr_sp, dr_ref, places=4)

        # 2. Verify cmd_compare spawns exactly 1 ffmpeg decode per video (2 total for ref + out)
        real_popen = subprocess.Popen
        ffmpeg_calls = []

        def counting_popen(cmd, *args, **kwargs):
            if cmd and str(cmd[0]) == "ffmpeg":
                ffmpeg_calls.append(list(cmd))
            return real_popen(cmd, *args, **kwargs)

        with patch.object(revideo_effects.subprocess, "Popen", side_effect=counting_popen):
            ok = revideo_effects.cmd_compare(str(self.ref_vid), str(self.out_vid), 0, 36)

        self.assertTrue(ok)
        self.assertEqual(
            len(ffmpeg_calls),
            2,
            f"Expected exactly 2 ffmpeg decodes (1 per video), got {len(ffmpeg_calls)}",
        )


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestAnchorsSinglePassBatch(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_anc_perf_"))
        self.ref_vid = _make_synthetic_video(self.tmp_dir / "ref.mp4", frames=40, color_offset=0)
        self.out_vid = _make_synthetic_video(self.tmp_dir / "out.mp4", frames=40, color_offset=0)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_anchor_extraction_is_o1_subprocesses_regardless_of_anchor_count(self):
        # 16 distinct anchors across 4 shots
        anchor_frames = [2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31, 33, 35, 38]
        shots = []
        for s_idx in range(4):
            chunk = anchor_frames[s_idx * 4:(s_idx + 1) * 4]
            shots.append({
                "id": s_idx + 1,
                "start": s_idx * 10,
                "end": (s_idx + 1) * 10,
                "anchors": [
                    {"phase": f"p_{f}", "ref_frame": f, "out_frame": f}
                    for f in chunk
                ],
            })
        ev_path = self.tmp_dir / "events.json"
        ev_path.write_text(json.dumps({"shots": shots}), encoding="utf-8")
        out_dir = self.tmp_dir / "anchor_out"

        real_popen = subprocess.Popen
        real_check_output = subprocess.check_output
        ffmpeg_calls = []
        ffprobe_calls = []

        def counting_popen(cmd, *args, **kwargs):
            if cmd and str(cmd[0]) == "ffmpeg":
                ffmpeg_calls.append(list(cmd))
            return real_popen(cmd, *args, **kwargs)

        def counting_check_output(cmd, *args, **kwargs):
            if cmd and str(cmd[0]) == "ffprobe":
                ffprobe_calls.append(list(cmd))
            return real_check_output(cmd, *args, **kwargs)

        argv = ["anchors.py", str(ev_path), str(self.ref_vid), str(self.out_vid), str(out_dir), "--max-diff", "1"]
        with patch.object(sys, "argv", argv), \
             patch.object(revideo_anchors.subprocess, "Popen", side_effect=counting_popen), \
             patch.object(revideo_anchors.subprocess, "check_output", side_effect=counting_check_output):
            ok = revideo_anchors.main()

        self.assertTrue(ok)
        # Exactly 1 ffmpeg pass for ref and 1 for out (not 32!)
        self.assertEqual(len(ffmpeg_calls), 2, f"Expected 2 ffmpeg calls for 16 anchors, got {len(ffmpeg_calls)}")
        # Fast metadata probe (no -count_frames full decode)
        self.assertEqual(len(ffprobe_calls), 2)
        for cmd in ffprobe_calls:
            self.assertNotIn("-count_frames", cmd)

        rows = json.loads((out_dir / "anchors.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 16)
        for row in rows:
            self.assertTrue(Path(row["image"]).is_file())
            self.assertEqual(row["diff"], 0)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestRemakeParallelMultiStage(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_remake_par_"))
        self.clips = [
            _make_synthetic_video(self.tmp_dir / f"clip_{i}.mp4", width=160, height=90, fps=30, frames=30, color_offset=i * 25)
            for i in range(4)
        ]

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_run_bounded_parallel_respects_max_workers_order_and_errors(self):
        active = 0
        peak = 0
        lock = threading.Lock()

        def worker(x):
            nonlocal active, peak
            with lock:
                active += 1
                if active > peak:
                    peak = active
            time.sleep(0.03)
            with lock:
                active -= 1
            return x * 10

        out = revideo_remake._run_bounded_parallel(list(range(8)), worker, max_workers=2)
        self.assertEqual(out, [i * 10 for i in range(8)])
        self.assertLessEqual(peak, 2)
        self.assertGreaterEqual(peak, 2)

        def failing_worker(x):
            if x == 2:
                raise RuntimeError("boom")
            return x

        with self.assertRaises(RuntimeError):
            revideo_remake._run_bounded_parallel([0, 1, 2, 3], failing_worker, max_workers=2)

    def test_multi_stage_parallel_matches_serial_deterministically(self):
        ev = {
            "version": 1,
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 60,
            "size": [160, 90],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "material": str(self.clips[0]), "material_in": 0.0},
                {"id": 2, "start": 15, "end": 30, "material": str(self.clips[1]), "material_in": 0.0, "transition": "fade:4"},
                {"id": 3, "start": 30, "end": 45, "material": str(self.clips[2]), "material_in": 0.0},
                {"id": 4, "start": 45, "end": 60, "material": str(self.clips[3]), "material_in": 0.0, "transition": "fade:4"},
            ],
        }
        ev_path = self.tmp_dir / "events.json"
        ev_path.write_text(json.dumps(ev), encoding="utf-8")

        out_w1 = self.tmp_dir / "out_w1.mp4"
        out_w3 = self.tmp_dir / "out_w3.mp4"

        for workers, out_p in ((1, out_w1), (3, out_w3)):
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "remake.py"),
                    str(ev_path),
                    str(out_p),
                    "--render-mode", "multi-stage",
                    "--workers", str(workers),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

        # Decode both outputs and verify exact pixel-for-pixel frame identity
        frames_w1 = list(revideo_effects.read_gray(out_w1, 0, 60))
        frames_w3 = list(revideo_effects.read_gray(out_w3, 0, 60))
        self.assertEqual(len(frames_w1), 60)
        self.assertEqual(len(frames_w3), 60)
        for idx, (f1, f3) in enumerate(zip(frames_w1, frames_w3)):
            self.assertTrue(np.array_equal(f1, f3), f"Frame {idx} differed between workers=1 and workers=3")


class TestSmartMatchPerformanceAndParity(unittest.TestCase):
    def setUp(self):
        smart_match.clear_window_feature_cache()

    def test_prefix_sum_matches_extract_features_exactly(self):
        frames = [
            {"timestamp": 0.8, "luminance": 0.7, "motion": 0.4, "direction": "right_to_left"},
            {"timestamp": 0.1, "luminance": 0.3, "motion": 0.2, "direction": "left_to_right"},
            {"timestamp": 0.4, "luminance": 0.5, "motion": 0.6, "direction": "pan"},
            {"timestamp": 0.6, "luminance": 0.9, "motion": 0.1, "direction": "static"},
            {"timestamp": 1.2, "luminance": 0.2, "motion": 0.8, "direction": "left_to_right"},
            {"timestamp": 1.5, "luminance": 0.4, "motion": 0.5, "direction": "right_to_left"},
        ]
        prepared = smart_match._prepare_asset_frame_index(frames)
        sorted_frames = prepared["sorted_frames"]
        for lo in range(len(sorted_frames)):
            for hi in range(lo + 1, len(sorted_frames) + 1):
                fast = smart_match._extract_window_features_fast(prepared, lo, hi)
                ref = material_index.extract_features(sorted_frames[lo:hi])
                self.assertEqual(fast, ref, f"Mismatch for slice [{lo}:{hi}]")

    def test_no_redundant_rehashing_and_subsecond_50x50_workload(self):
        dirs = ("static", "left_to_right", "right_to_left", "pan")
        assets = []
        for a in range(50):
            sampled = [
                {
                    "timestamp": round(k * 0.1, 3),
                    "luminance": round(((a + k) % 10) / 10.0, 3),
                    "motion": round(((a * 3 + k) % 10) / 10.0, 3),
                    "direction": dirs[(a + k) % len(dirs)],
                }
                for k in range(200)
            ]
            assets.append({
                "asset_id": f"asset_{a:03d}",
                "path": f"/media/asset_{a:03d}.mp4",
                "source_fingerprint": f"fp_{a:03d}",
                "valid": True,
                "duration_seconds": 20.0,
                "width": 1920,
                "height": 1080,
                "orientation": "landscape",
                "aspect_ratio": 1.7778,
                "features": {"motion_intensity": 0.4, "motion_direction": "pan", "brightness": 0.5},
                "sampled_frames": sampled,
            })

        shots = [
            {
                "id": s + 1,
                "start": s * 30,
                "end": (s + 1) * 30 + (s % 5) * 6,
                "target_energy": round((s % 10) / 10.0, 2),
                "role": "highlight" if s % 3 == 0 else "ambient",
            }
            for s in range(50)
        ]
        # Fix contiguous boundaries
        cur = 0
        for s in shots:
            length = s["end"] - s["start"]
            s["start"] = cur
            s["end"] = cur + length
            cur += length

        events = {"fps": 30.0, "fps_str": "30/1", "frames": cur, "shots": shots}
        index = {"assets": assets}

        real_sha256 = hashlib.sha256
        hash_calls = 0

        def counting_sha256(*args, **kwargs):
            nonlocal hash_calls
            hash_calls += 1
            return real_sha256(*args, **kwargs)

        t0 = time.perf_counter()
        with patch.object(smart_match.hashlib, "sha256", side_effect=counting_sha256):
            res = smart_match.propose(events, index, top_k=3)
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(res["slots"]), 50)
        # Exactly 1 hash per asset across all 50 shots (50 hashes, not 2500!)
        self.assertEqual(hash_calls, 50, f"Expected 50 asset hashes, got {hash_calls}")
        # Sub-second runtime on 50 shots x 50 assets x 200 frames
        self.assertLess(elapsed, 1.0, f"50x50 workload took {elapsed:.3f}s (expected < 1.0s)")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestMaterialIndexFingerprintFirst(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_idx_fp_"))
        self.clip = _make_synthetic_video(self.tmp_dir / "clip.mp4", width=160, height=90, fps=10, frames=10)
        self.index_path = str(self.tmp_dir / "index.json")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_unchanged_reindex_skips_ffprobe_and_sampling_completely(self):
        # 1. Initial index builds normally
        doc1 = material_index.build_index([str(self.tmp_dir)], self.index_path)
        self.assertEqual(len(doc1["assets"]), 1)
        self.assertTrue(doc1["assets"][0]["valid"])
        self.assertGreater(len(doc1["assets"][0]["sampled_frames"]), 0)

        # 2. Re-index unchanged file: ZERO probe_asset and ZERO sample_asset calls
        with patch.object(material_index, "probe_asset", side_effect=AssertionError("probe_asset must not be called")), \
             patch.object(material_index, "sample_asset", side_effect=AssertionError("sample_asset must not be called")):
            doc2 = material_index.build_index([str(self.tmp_dir)], self.index_path)

        self.assertEqual(doc2["assets"][0]["source_fingerprint"], doc1["assets"][0]["source_fingerprint"])
        self.assertEqual(doc2["assets"][0]["sampled_frames"], doc1["assets"][0]["sampled_frames"])

        # 3. force=True MUST re-probe and re-sample
        with patch.object(material_index, "probe_asset", wraps=material_index.probe_asset) as m_probe, \
             patch.object(material_index, "sample_asset", wraps=material_index.sample_asset) as m_sample:
            material_index.build_index([str(self.tmp_dir)], self.index_path, force=True)
            self.assertEqual(m_probe.call_count, 1)
            self.assertEqual(m_sample.call_count, 1)

        # 4. Changed indexing parameter (sample_fps=5) MUST re-probe and re-sample
        with patch.object(material_index, "probe_asset", wraps=material_index.probe_asset) as m_probe, \
             patch.object(material_index, "sample_asset", wraps=material_index.sample_asset) as m_sample:
            doc3 = material_index.build_index([str(self.tmp_dir)], self.index_path, sample_fps=5)
            self.assertEqual(m_probe.call_count, 1)
            self.assertEqual(m_sample.call_count, 1)
            self.assertEqual(doc3["assets"][0]["index_params"]["sample_fps"], 5)

        # 5. Modifying the video file MUST invalidate fingerprint and re-index
        _make_synthetic_video(self.clip, width=160, height=90, fps=10, frames=15, color_offset=80)
        with patch.object(material_index, "probe_asset", wraps=material_index.probe_asset) as m_probe, \
             patch.object(material_index, "sample_asset", wraps=material_index.sample_asset) as m_sample:
            doc4 = material_index.build_index([str(self.tmp_dir)], self.index_path, sample_fps=5)
            self.assertEqual(m_probe.call_count, 1)
            self.assertEqual(m_sample.call_count, 1)
            self.assertNotEqual(doc4["assets"][0]["source_fingerprint"], doc3["assets"][0]["source_fingerprint"])


if __name__ == "__main__":
    unittest.main()
