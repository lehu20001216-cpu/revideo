"""Hermetic regression tests for production pipeline hardening.

Covers:
1. VFR auto-CFR normalization in scripts/analyze.py and VFR-safe conform in scripts/remake.py.
2. Strict payload hard-filtering & HybridSemanticRetriever OOV A/B regression in
   scripts/semantic_retrieval.py + scripts/asset_sourcing.py.
3. Single-pass FFmpeg filter_complex unified pipeline vs multi-stage on a 3-shot mixed fixture
   (16:9 video + still image + 16:9 video -> 9:16 with Smart Reframe, xfade, 3D LUT, ASS overlays).
4. Keyframe-aligned GOP-uniform remux & AAC drift fix in scripts/visual_review.py
   (bit-exact untouched shot SSIM >= 0.9999, non_monotonic_dts == 0, A/V drift < 10 ms,
   and smart_workflow safety-gate reset/re-approval).
5. scripts/check.py invariants & color_delta CLI + JSON output + CIEDE2000 math + summary.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import analyze as revideo_analyze
from scripts import asset_sourcing
from scripts import check as revideo_check
from scripts import remake as revideo_remake
from scripts import semantic_retrieval
from scripts import smart_schema
from scripts import visual_review


def _make_textured_video(
    out_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
    frames: int = 60,
    bg_bgr: tuple[int, int, int] = (140, 110, 80),
    subject_bgr: tuple[int, int, int] = (40, 220, 240),
    subject_side: str = "right",
    with_audio: bool = True,
    freq_hz: int = 440,
) -> Path:
    """Create a rich, textured CFR H.264 MP4 with a distinct moving subject and optional audio."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_tex_"))
    try:
        raw_mp4 = tmp_dir / "raw.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_mp4), fourcc, float(fps), (width, height))
        assert writer.isOpened(), f"Failed to open VideoWriter for {raw_mp4}"

        yy, xx = np.mgrid[0:height, 0:width]
        checker = (((xx // 16) + (yy // 16)) % 2).astype(np.int16) * 24 - 12

        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.int16)
            frame[:, :, 0] = bg_bgr[0] + checker
            frame[:, :, 1] = bg_bgr[1] + checker
            frame[:, :, 2] = bg_bgr[2] + checker
            frame = np.clip(frame, 0, 255).astype(np.uint8)

            # High-contrast textured subject block for saliency + sharpness measurement
            if subject_side == "right":
                cx = int(width * 0.78 - i * 0.4)
            elif subject_side == "left":
                cx = int(width * 0.22 + i * 0.4)
            else:
                cx = int(width * 0.50)
            cy = int(height * 0.50)
            bw, bh = max(24, width // 8), max(24, height // 3)
            x0, y0 = max(0, cx - bw // 2), max(0, cy - bh // 2)
            x1, y1 = min(width, cx + bw // 2), min(height, cy + bh // 2)
            cv2.rectangle(frame, (x0, y0), (x1, y1), subject_bgr, -1)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (20, 20, 20), 3)
            cv2.line(frame, (x0, y0), (x1, y1), (255, 255, 255), 2)
            cv2.circle(frame, (cx, cy), max(8, bw // 4), (255, 255, 255), 2)
            writer.write(frame)
        writer.release()

        dur = frames / float(fps)
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(raw_mp4)]
        if with_audio:
            cmd.extend([
                "-f", "lavfi", "-i", f"sine=frequency={freq_hz}:sample_rate=44100:duration={dur:.6f}",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-r", str(fps),
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                "-t", f"{dur:.6f}",
            ])
        else:
            cmd.extend([
                "-map", "0:v:0", "-an",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-r", str(fps),
            ])
        cmd.append(str(out_path))
        subprocess.run(cmd, check=True)
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _make_textured_image(
    out_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    bg_bgr: tuple[int, int, int] = (150, 120, 90),
    subject_bgr: tuple[int, int, int] = (50, 230, 250),
) -> Path:
    yy, xx = np.mgrid[0:height, 0:width]
    checker = (((xx // 12) + (yy // 12)) % 2).astype(np.int16) * 28 - 14
    img = np.zeros((height, width, 3), dtype=np.int16)
    img[:, :, 0] = bg_bgr[0] + checker
    img[:, :, 1] = bg_bgr[1] + checker
    img[:, :, 2] = bg_bgr[2] + checker
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (int(width * 0.68), int(height * 0.2)), (int(width * 0.90), int(height * 0.8)), subject_bgr, -1)
    cv2.rectangle(img, (int(width * 0.68), int(height * 0.2)), (int(width * 0.90), int(height * 0.8)), (10, 10, 10), 3)
    cv2.imwrite(str(out_path), img)
    return out_path


def _make_vfr_screen_recording(out_path: Path, *, audio_duration: float | None = None) -> Path:
    """Create a genuine VFR MP4 (r_frame_rate != avg_frame_rate) with audio."""
    # Use -fps_mode vfr with a strictly monotonic VFR setpts expression:
    # f(t) = 1.12*t + 0.05*sin(2*pi*t) has f'(t) = 1.12 + 0.1*pi*cos(2*pi*t) >= 0.805 > 0 everywhere,
    # guaranteeing strictly increasing PTS on FFmpeg 6.x-8.x while keeping r_frame_rate != avg_frame_rate.
    a_dur = 2.0 if audio_duration is None else float(audio_duration)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2.0",
        "-f", "lavfi", "-i", f"sine=frequency=520:sample_rate=44100:duration={a_dur:.3f}",
        "-vf", "setpts='(T*1.12 + 0.05*sin(2*PI*T))/TB'",
        "-fps_mode", "vfr",
        "-video_track_timescale", "1000",
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
    ]
    if audio_duration is None:
        cmd.append("-shortest")
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return out_path


def _mean_laplacian_sharpness(video_path: Path, sample_count: int = 12) -> float:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Could not open {video_path}"
    vals = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, total // max(1, sample_count))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            idx += 1
    finally:
        cap.release()
    return float(np.mean(vals)) if vals else 0.0


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestProductionHardening(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_prod_hardening_"))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. VFR Auto-CFR Normalization
    # ------------------------------------------------------------------
    def test_vfr_analyze_rejects_by_default_and_succeeds_with_normalize_vfr(self):
        vfr_mp4 = _make_vfr_screen_recording(self.tmp_dir / "vfr_screen.mp4")
        stream = revideo_analyze._probe_video_stream(str(vfr_mp4))
        self.assertNotEqual(
            stream["r_frame_rate"],
            stream["avg_frame_rate"],
            f"Fixture must be genuinely VFR, got {stream}",
        )

        # Default behavior: strict VFR rejection preserved
        out_default = self.tmp_dir / "analyze_default"
        res_fail = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "analyze.py"), str(vfr_mp4), str(out_default), "--no-inspect"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_fail.returncode, 0)
        self.assertIn("可变帧率", res_fail.stderr + res_fail.stdout)

        # Opt-in --normalize-vfr: auto-transcodes to exact CFR and succeeds
        out_norm = self.tmp_dir / "analyze_norm"
        res_ok = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "analyze.py"),
                str(vfr_mp4),
                str(out_norm),
                "--normalize-vfr",
                "--target-fps",
                "30",
                "--no-inspect",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr + res_ok.stdout)
        ev_path = out_norm / "events.json"
        self.assertTrue(ev_path.is_file())
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        self.assertTrue(ev.get("vfr_normalized"))
        self.assertEqual(ev["fps_str"], "30/1")
        norm_video = Path(ev["ref"])
        self.assertTrue(norm_video.is_file())

        inv = revideo_check.invariants(str(norm_video), expected_fps="30/1", max_av_drift_ms=40.0)
        self.assertTrue(inv["ok"], msg=f"Normalized CFR invariants failed: {inv}")
        self.assertTrue(inv["is_cfr"])
        self.assertEqual(inv["non_monotonic_dts"], 0)

        # Also verify remake.py safely conforms a VFR source clip to exact CFR without drift
        vfr_events = {
            "version": 1,
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 30,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [{"id": 1, "start": 0, "end": 30, "material": str(vfr_mp4), "material_in": 0.0}],
        }
        vfr_ev_path = self.tmp_dir / "vfr_remake_events.json"
        vfr_ev_path.write_text(json.dumps(vfr_events), encoding="utf-8")
        vfr_out_mp4 = self.tmp_dir / "vfr_remake_out.mp4"
        res_rm = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "remake.py"), str(vfr_ev_path), str(vfr_out_mp4)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_rm.returncode, 0, msg=res_rm.stderr + res_rm.stdout)
        inv_rm = revideo_check.invariants(str(vfr_out_mp4), expected_frames=30, expected_fps="30/1")
        self.assertTrue(inv_rm["ok"], msg=f"VFR remake invariants failed: {inv_rm}")

    def test_vfr_normalize_aligns_mismatched_short_and_long_audio_durations(self):
        # Reproduce the CI A/V drift failure mode locally:
        # VFR video (~2.17s) with audio deliberately >=150ms shorter (1.75s) and >=150ms longer (2.50s).
        for label, audio_dur, expect_shorter in [
            ("short_audio", 1.75, True),
            ("long_audio", 2.50, False),
        ]:
            with self.subTest(case=label):
                vfr_mp4 = _make_vfr_screen_recording(
                    self.tmp_dir / f"vfr_{label}.mp4",
                    audio_duration=audio_dur,
                )
                in_inv = revideo_check.invariants(str(vfr_mp4))
                self.assertFalse(in_inv["is_cfr"], msg=f"Fixture must be VFR: {in_inv}")
                self.assertIsNotNone(in_inv["video_duration"])
                self.assertIsNotNone(in_inv["audio_duration"])
                if expect_shorter:
                    self.assertGreaterEqual(
                        in_inv["video_duration"] - in_inv["audio_duration"],
                        0.15,
                        msg=f"Fixture audio must be >=150ms shorter than video: {in_inv}",
                    )
                else:
                    self.assertGreaterEqual(
                        in_inv["audio_duration"] - in_inv["video_duration"],
                        0.15,
                        msg=f"Fixture audio must be >=150ms longer than video: {in_inv}",
                    )

                cfr_mp4 = self.tmp_dir / f"cfr_{label}.mp4"
                revideo_analyze.normalize_vfr_to_cfr(str(vfr_mp4), str(cfr_mp4), target_fps="30")
                out_inv = revideo_check.invariants(str(cfr_mp4), expected_fps="30/1", max_av_drift_ms=25.0)
                self.assertTrue(out_inv["ok"], msg=f"Normalized CFR invariants failed for {label}: {out_inv}")
                self.assertTrue(out_inv["is_cfr"])
                self.assertEqual(out_inv["non_monotonic_dts"], 0)
                self.assertIsNotNone(out_inv["av_drift_ms"])
                self.assertLess(out_inv["av_drift_ms"], 25.0)

    # ------------------------------------------------------------------
    # 2. Retrieval A/B Regression: OOV Semantic + Strict Payload Hard-Filtering
    # ------------------------------------------------------------------
    def test_hybrid_semantic_retrieval_oov_and_payload_hard_filtering(self):
        retriever = semantic_retrieval.HybridSemanticRetriever(backend="hybrid")
        self.assertEqual(retriever.active_backend, "hybrid")

        # OOV query: zero exact word overlap with the true semantic match ("snowy alpine ridge glacier")
        req = asset_sourcing.AssetRequirement(
            shot_id=1,
            duration_seconds=3.0,
            min_duration_seconds=3.0,
            orientation="portrait",
            min_width=720,
            min_height=1280,
            scene_type="mountain_peak",
            visual_tags=["summit", "himalaya"],
            allowed_licenses=["CC0"],
        )

        candidates = [
            # True semantic match (OOV synonyms: snowy alpine ridge glacier), valid payload & CC0
            asset_sourcing.SourcedAssetCandidate(
                provider="local_catalog",
                provider_asset_id="c_semantic_cc0",
                title="snowy alpine ridge glacier",
                download_url="/tmp/a.mp4",
                duration_seconds=5.0,
                width=1080,
                height=1920,
                orientation="portrait",
                tags=["highland", "tundra"],
                license="CC0 1.0",
            ),
            # Unrelated topic (coffee shop), valid payload & CC0
            asset_sourcing.SourcedAssetCandidate(
                provider="local_catalog",
                provider_asset_id="c_unrelated_cc0",
                title="espresso latte barista cafe",
                download_url="/tmp/b.mp4",
                duration_seconds=5.0,
                width=1080,
                height=1920,
                orientation="portrait",
                tags=["coffee", "breakfast"],
                license="CC0",
            ),
            # Exact keyword match, but violates license (CC-BY when only CC0 allowed)
            asset_sourcing.SourcedAssetCandidate(
                provider="local_catalog",
                provider_asset_id="c_wrong_license",
                title="mountain peak summit himalaya",
                download_url="/tmp/c.mp4",
                duration_seconds=6.0,
                width=1080,
                height=1920,
                orientation="portrait",
                tags=["mountain_peak", "summit"],
                license="CC-BY 4.0",
            ),
            # Violates duration (< 3.0s)
            asset_sourcing.SourcedAssetCandidate(
                provider="local_catalog",
                provider_asset_id="c_too_short",
                title="mountain peak summit",
                download_url="/tmp/d.mp4",
                duration_seconds=1.5,
                width=1080,
                height=1920,
                orientation="portrait",
                tags=["summit"],
                license="CC0",
            ),
            # Violates orientation (landscape vs portrait)
            asset_sourcing.SourcedAssetCandidate(
                provider="local_catalog",
                provider_asset_id="c_wrong_orient",
                title="mountain peak summit",
                download_url="/tmp/e.mp4",
                duration_seconds=6.0,
                width=1920,
                height=1080,
                orientation="landscape",
                tags=["summit"],
                license="CC0",
            ),
            # Violates resolution (< 720x1280)
            asset_sourcing.SourcedAssetCandidate(
                provider="local_catalog",
                provider_asset_id="c_low_res",
                title="mountain peak summit",
                download_url="/tmp/f.mp4",
                duration_seconds=6.0,
                width=360,
                height=640,
                orientation="portrait",
                tags=["summit"],
                license="CC0",
            ),
        ]

        # Strict payload hard-filter with CC0 only -> 0 constraint violations
        passed_cc0 = semantic_retrieval.filter_candidates_by_payload(
            req,
            candidates,
            allowed_licenses=["CC0"],
            strict_orientation=True,
            strict_resolution=True,
        )
        passed_ids_cc0 = [c.provider_asset_id for c in passed_cc0]
        self.assertEqual(passed_ids_cc0, ["c_semantic_cc0", "c_unrelated_cc0"])

        # Relaxing license to ["CC0", "CC-BY"] includes c_wrong_license (CC-BY 4.0), still rejects duration/orient/res
        passed_ccby = semantic_retrieval.filter_candidates_by_payload(
            req,
            candidates,
            allowed_licenses=["CC0", "CC-BY"],
            strict_orientation=True,
            strict_resolution=True,
        )
        self.assertIn("c_wrong_license", [c.provider_asset_id for c in passed_ccby])
        self.assertNotIn("c_too_short", [c.provider_asset_id for c in passed_ccby])
        self.assertNotIn("c_wrong_orient", [c.provider_asset_id for c in passed_ccby])
        self.assertNotIn("c_low_res", [c.provider_asset_id for c in passed_ccby])

        # Hybrid ranking beats keyword baseline on OOV query
        ranked = semantic_retrieval.rank_candidates_hybrid(
            req,
            candidates,
            allowed_licenses=["CC0"],
            strict_orientation=True,
            strict_resolution=True,
            retriever=retriever,
        )
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["candidate"].provider_asset_id, "c_semantic_cc0")
        self.assertTrue(ranked[0]["payload_passed"])
        self.assertEqual(ranked[0]["backend"], "hybrid")
        self.assertGreater(ranked[0]["semantic_score"], ranked[1]["semantic_score"] + 0.1)

        # Also verify score_sourced_candidate enforces allowed_licenses and boosts OOV semantic match
        s_sem = asset_sourcing.score_sourced_candidate(req, candidates[0], retriever=retriever)
        s_unrel = asset_sourcing.score_sourced_candidate(req, candidates[1], retriever=retriever)
        s_disallowed_lic = asset_sourcing.score_sourced_candidate(req, candidates[2], retriever=retriever)
        self.assertGreater(s_sem, s_unrel)
        self.assertEqual(s_disallowed_lic, 0.0)

    # ------------------------------------------------------------------
    # 3. Single-Pass vs Multi-Stage Unified Pipeline on 3-Shot Mixed Fixture
    # ------------------------------------------------------------------
    def test_single_pass_vs_multi_stage_mixed_3shot_pipeline(self):
        # 16:9 cool-toned sources (video + still image + video) -> 9:16 portrait remake
        shot1_vid = _make_textured_video(
            self.tmp_dir / "shot1.mp4",
            width=640, height=360, fps=30, frames=60,
            bg_bgr=(190, 120, 60), subject_bgr=(210, 160, 80), subject_side="right", with_audio=False,
        )
        shot2_img = _make_textured_image(
            self.tmp_dir / "shot2.png",
            width=640, height=360,
            bg_bgr=(185, 115, 55), subject_bgr=(220, 170, 90),
        )
        shot3_vid = _make_textured_video(
            self.tmp_dir / "shot3.mp4",
            width=640, height=360, fps=30, frames=60,
            bg_bgr=(180, 125, 65), subject_bgr=(200, 150, 75), subject_side="left", with_audio=False,
        )

        # Warm golden reference image for 3D LUT color grading
        warm_ref = _make_textured_image(
            self.tmp_dir / "warm_ref.png",
            width=320, height=180,
            bg_bgr=(45, 140, 225), subject_bgr=(60, 180, 245),
        )

        # Music WAV (4.0s)
        music_wav = self.tmp_dir / "music.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=44100:duration=4.0", str(music_wav)],
            check=True,
        )

        # SRT overlay track
        srt_path = self.tmp_dir / "subs.srt"
        srt_path.write_text(
            "1\n00:00:00,200 --> 00:00:02,600\nProduction Single Pass Test\n",
            encoding="utf-8",
        )

        events = {
            "version": 1,
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 90,
            "size": [270, 480],  # 9:16 portrait target from 16:9 sources
            "shots": [
                {"id": 1, "start": 0, "end": 30, "material": str(shot1_vid), "material_in": 0.0},
                {"id": 2, "start": 30, "end": 60, "material": str(shot2_img), "material_in": 0.0},
                {"id": 3, "start": 60, "end": 90, "material": str(shot3_vid), "material_in": 0.0},
            ],
        }
        ev_path = self.tmp_dir / "mixed_events.json"
        ev_path.write_text(json.dumps(events), encoding="utf-8")

        out_sp = self.tmp_dir / "out_single_pass.mp4"
        out_ms = self.tmp_dir / "out_multi_stage.mp4"

        common_args = [
            str(ev_path),
            "--music", str(music_wav),
            "--transition", "fade:6",
            "--smart-reframe",
            "--color-grade",
            "--reference-color", str(warm_ref),
            "--color-grade-strength", "0.85",
            "--overlays", str(srt_path),
        ]

        res_sp = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "remake.py"), common_args[0], str(out_sp), *common_args[1:], "--render-mode", "single-pass"],
            capture_output=True, text=True,
        )
        self.assertEqual(res_sp.returncode, 0, msg=res_sp.stderr + res_sp.stdout)

        res_ms = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "remake.py"), common_args[0], str(out_ms), *common_args[1:], "--render-mode", "multi-stage"],
            capture_output=True, text=True,
        )
        self.assertEqual(res_ms.returncode, 0, msg=res_ms.stderr + res_ms.stdout)

        # 1. Exact CFR frame count & A/V drift < 10 ms
        inv_sp = revideo_check.invariants(str(out_sp), expected_frames=90, expected_fps="30/1", max_av_drift_ms=10.0)
        self.assertTrue(inv_sp["ok"], msg=f"Single-pass invariants failed: {inv_sp}")
        self.assertTrue(inv_sp["is_cfr"])
        self.assertEqual(inv_sp["frames"], 90)
        self.assertEqual(inv_sp["non_monotonic_dts"], 0)
        self.assertIsNotNone(inv_sp["av_drift_ms"])
        self.assertLess(inv_sp["av_drift_ms"], 10.0)

        # 2. CIEDE2000 color convergence toward warm reference vs cool ungraded source
        cd = revideo_check.color_delta(str(warm_ref), str(out_sp), source_path=str(shot1_vid), max_delta_e=30.0)
        self.assertIsNone(cd["error"])
        self.assertLess(cd["delta_e"], cd["source_delta_e"])
        self.assertGreater(cd["convergence_ratio"], 0.35, msg=f"Expected strong color convergence, got {cd}")

        # 3. Sharpness retention: single-pass avoids OpenCV mp4v blur degradation
        sharp_sp = _mean_laplacian_sharpness(out_sp)
        sharp_ms = _mean_laplacian_sharpness(out_ms)
        self.assertGreater(sharp_sp, 50.0)
        self.assertGreaterEqual(sharp_sp, sharp_ms * 0.95, msg=f"Single-pass sharpness {sharp_sp:.1f} vs multi-stage {sharp_ms:.1f}")

    # ------------------------------------------------------------------
    # 4. Keyframe-Aligned Single-Shot Swap (Bit-Exact Copy + A/V Drift + Safety Gate)
    # ------------------------------------------------------------------
    def test_keyframe_aligned_single_shot_swap_bit_exact_and_safety_gate(self):
        clip1 = _make_textured_video(
            self.tmp_dir / "clip1.mp4", width=320, height=180, fps=30, frames=45,
            bg_bgr=(120, 80, 160), subject_bgr=(40, 220, 240), with_audio=True, freq_hz=440,
        )
        clip2 = _make_textured_video(
            self.tmp_dir / "clip2.mp4", width=320, height=180, fps=30, frames=45,
            bg_bgr=(80, 160, 100), subject_bgr=(240, 180, 40), with_audio=True, freq_hz=550,
        )
        clip2_alt = _make_textured_video(
            self.tmp_dir / "clip2_alt.mp4", width=320, height=180, fps=30, frames=45,
            bg_bgr=(180, 100, 60), subject_bgr=(60, 240, 120), with_audio=True, freq_hz=660,
        )

        seg_dir = self.tmp_dir / "segments"
        seg_dir.mkdir()

        plan = {
            "version": 1,
            "mode": "original",
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 90,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "shot_id": "1", "start": 0, "end": 45, "material": str(clip1), "selected_asset": str(clip1), "material_in": 0.0},
                {"id": 2, "shot_id": "2", "start": 45, "end": 90, "material": str(clip2), "selected_asset": str(clip2), "material_in": 0.0},
            ],
        }
        # Pre-render both cached segments via FFmpeg backend
        seg1 = visual_review.render_single_shot_segment(
            plan["shots"][0], seg_dir / "shot_000_1.mp4", width=320, height=180, fps=30.0, backend="ffmpeg", preserve_audio=True,
        )
        seg2 = visual_review.render_single_shot_segment(
            plan["shots"][1], seg_dir / "shot_001_2.mp4", width=320, height=180, fps=30.0, backend="ffmpeg", preserve_audio=True,
        )
        plan["shots"][0]["rendered_segment_path"] = seg1
        plan["shots"][1]["rendered_segment_path"] = seg2

        # Approve plan before swap
        fp = smart_schema.fingerprint_render_plan(plan)
        plan["smart_workflow"] = {"schema_version": 1, "status": "approved", "approval_sha256": fp}
        plan_path = self.tmp_dir / "plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        revideo_remake.validate_timeline(plan)

        # Swap shot 2 and rebuild with backend="ffmpeg"
        out_vid = self.tmp_dir / "swapped_remake.mp4"
        res = visual_review.swap_and_rebuild(
            plan_path=plan_path,
            shot_id=2,
            new_asset_path=clip2_alt,
            segments_dir=seg_dir,
            output_video_path=out_vid,
            width=320,
            height=180,
            fps=30.0,
            backend="ffmpeg",
            preserve_audio=True,
        )
        self.assertEqual(res["reused_segments"], [seg1])
        self.assertEqual(len(res["rendered_segments"]), 1)

        # Verify remux invariants: CFR, 90 frames, non_monotonic_dts == 0, A/V drift < 10 ms
        inv = visual_review.verify_remux_invariants(out_vid, expected_frames=90, expected_fps=30.0, max_av_drift_ms=10.0)
        self.assertTrue(inv["ok"], msg=f"Remux invariants failed: {inv}")
        self.assertTrue(inv["is_cfr"])
        self.assertEqual(inv["non_monotonic_dts"], 0)
        self.assertIsNotNone(inv["av_drift_ms"])
        self.assertLess(inv["av_drift_ms"], 10.0)

        # Extract shot #1 (first 45 frames) from reassembled video and verify bit-exact SSIM >= 0.9999
        shot1_extracted = self.tmp_dir / "shot1_extracted.mkv"
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", str(out_vid),
            "-vf", "trim=start_frame=0:end_frame=45,setpts=PTS-STARTPTS",
            "-an", "-c:v", "ffv1", str(shot1_extracted),
        ], check=True)
        ssim_res = revideo_check.ssim_metrics(seg1, str(shot1_extracted), min_ssim=0.9999)
        self.assertTrue(ssim_res["ok"], msg=f"Untouched shot #1 was not bit-exact: {ssim_res}")
        self.assertGreaterEqual(ssim_res["min_ssim"], 0.9999)

        # Verify safety gate reset on swap and re-approval succeeds
        swapped_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        self.assertEqual(swapped_plan["smart_workflow"]["status"], "proposed")
        self.assertIsNone(swapped_plan["smart_workflow"]["approval_sha256"])
        with self.assertRaises(ValueError):
            revideo_remake.validate_timeline(swapped_plan)

        reapproved = visual_review.reapprove_swapped_plan(plan_path, confirmed=True)
        self.assertEqual(reapproved["smart_workflow"]["status"], "approved")
        self.assertIsNotNone(reapproved["smart_workflow"]["approval_sha256"])
        revideo_remake.validate_timeline(reapproved)

    # ------------------------------------------------------------------
    # 5. check.py invariants & color_delta CLI + JSON + CIEDE2000 math
    # ------------------------------------------------------------------
    def test_check_invariants_and_color_delta_cli_and_math(self):
        # Verify exact CIEDE2000 math against Sharma, Wu & Dalal (2005) Pair #1
        self.assertAlmostEqual(revideo_check.ciede2000((50.0, 0.0, 0.0), (50.0, 0.0, 0.0)), 0.0, places=6)
        self.assertAlmostEqual(
            revideo_check.ciede2000((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485)),
            2.0425,
            places=3,
        )

        vid_a = _make_textured_video(
            self.tmp_dir / "vid_a.mp4", width=320, height=180, fps=30, frames=30,
            bg_bgr=(60, 140, 220), subject_bgr=(40, 200, 240), with_audio=True,
        )
        vid_b = _make_textured_video(
            self.tmp_dir / "vid_b.mp4", width=320, height=180, fps=30, frames=30,
            bg_bgr=(200, 100, 50), subject_bgr=(220, 140, 60), with_audio=True,
        )

        # CLI invariants PASS
        res_inv_ok = subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "scripts" / "check.py"),
                "invariants", str(vid_a),
                "--expected-frames", "30",
                "--expected-fps", "30/1",
                "--max-av-drift-ms", "40",
                "--json",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(res_inv_ok.returncode, 0, msg=res_inv_ok.stderr + res_inv_ok.stdout)
        inv_json = json.loads(res_inv_ok.stdout)
        self.assertTrue(inv_json["ok"])
        self.assertTrue(inv_json["is_cfr"])
        self.assertEqual(inv_json["frames"], 30)
        self.assertEqual(inv_json["non_monotonic_dts"], 0)

        # CLI invariants FAIL on wrong expected frames
        res_inv_fail = subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "scripts" / "check.py"),
                "invariants", str(vid_a),
                "--expected-frames", "999",
                "--json",
            ],
            capture_output=True, text=True,
        )
        self.assertNotEqual(res_inv_fail.returncode, 0)
        self.assertFalse(json.loads(res_inv_fail.stdout)["ok"])

        # CLI color_delta PASS (identical video -> delta_e ~ 0)
        res_cd_ok = subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "scripts" / "check.py"),
                "color_delta", str(vid_a), str(vid_a),
                "--source", str(vid_b),
                "--max-delta-e", "5.0",
                "--json",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(res_cd_ok.returncode, 0, msg=res_cd_ok.stderr + res_cd_ok.stdout)
        cd_json = json.loads(res_cd_ok.stdout)
        self.assertTrue(cd_json["ok"])
        self.assertAlmostEqual(cd_json["delta_e"], 0.0, places=3)
        self.assertGreater(cd_json["source_delta_e"], 10.0)
        self.assertAlmostEqual(cd_json["convergence_ratio"], 1.0, places=3)

        # summary() includes optional invariants and ciede2000 while keeping legacy keys
        sum_rep = revideo_check.summary(str(vid_a), str(vid_a))
        self.assertTrue(sum_rep["ok"])
        self.assertIn("invariants", sum_rep)
        self.assertIn("ciede2000", sum_rep)
        self.assertTrue(sum_rep["invariants"]["ok"])
        self.assertAlmostEqual(sum_rep["ciede2000"]["delta_e"], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
