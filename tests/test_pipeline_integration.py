"""tests/test_pipeline_integration.py - Hermetic E2E integration tests for the wired revideo pipeline."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts.asset_sourcing import (
    AssetSourcer,
    ExtraProviderAdapter,
    SearchQuery,
    SourcedAssetCandidate,
)
from scripts.color_grade import extract_color_profile, generate_cube_lut
from scripts.extra_asset_providers import (
    LocalImageCatalogProvider,
    OpenverseProvider,
    UnsplashProvider,
    WikimediaCommonsProvider,
)
from scripts.material_index import (
    build_index,
    enrich_index_with_visual_tags,
    index_single_asset,
)
from scripts.remake import _maybe_smart_reframe_shot, probe
from scripts.smart_schema import fingerprint_render_plan
from scripts.smart_workflow import approve, run_smart_workflow
from scripts.visual_review import reapprove_swapped_plan, swap_shot_asset

REPO_ROOT = Path(__file__).resolve().parent.parent
REMAKE_SCRIPT = REPO_ROOT / "scripts" / "remake.py"


def _make_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 15,
    duration_s: float = 2.0,
    bgr_color=(40, 120, 200),
    with_audio: bool = False,
    moving_box: bool = False,
    right_subject: bool = False,
) -> Path:
    """Create a deterministic synthetic H.264 MP4 (optionally with sine audio)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(fps * duration_s)))
    raw_mp4 = path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    assert writer.isOpened(), f"Failed to open VideoWriter for {raw_mp4}"
    try:
        for idx in range(n_frames):
            frame = np.full((height, width, 3), bgr_color, dtype=np.uint8)
            if moving_box:
                cx = int((idx / max(1, n_frames - 1)) * (width - 40)) + 20
                cv2.rectangle(frame, (cx - 15, height // 2 - 15), (cx + 15, height // 2 + 15), (240, 240, 240), -1)
            if right_subject:
                # High-contrast bright white/yellow square near the far right edge
                x0 = int(width * 0.78)
                x1 = min(width - 4, int(width * 0.96))
                y0 = int(height * 0.25)
                y1 = int(height * 0.75)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), -1)
                cv2.circle(frame, ((x0 + x1) // 2, (y0 + y1) // 2), max(6, (x1 - x0) // 4), (0, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    if with_audio:
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(raw_mp4),
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s + 0.5}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
            "-c:a", "aac", "-shortest",
            str(path),
        ]
    else:
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(raw_mp4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
            str(path),
        ]
    subprocess.run(cmd, check=True)
    raw_mp4.unlink(missing_ok=True)
    return path


def _make_image(path: Path, *, width: int = 320, height: int = 180, bgr_color=(60, 160, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), bgr_color, dtype=np.uint8)
    cv2.rectangle(img, (width // 4, height // 4), (3 * width // 4, 3 * height // 4), (240, 220, 180), -1)
    assert cv2.imwrite(str(path), img), f"Failed to write image {path}"
    return path


def _make_decisions(events: dict, candidates: dict) -> dict:
    return {
        "schema_version": 1,
        "source_events_sha256": fingerprint_render_plan(events),
        "candidates_sha256": fingerprint_render_plan(candidates),
        "decisions": [
            {
                "shot_id": slot["shot_id"],
                "selected_candidate_id": slot["candidates"][0]["candidate_id"],
                "confirmed": True,
            }
            for slot in candidates["slots"]
        ],
    }


def _mean_bgr(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open {video_path}"
    frames = []
    try:
        while True:
            ok, f = cap.read()
            if not ok or f is None:
                break
            frames.append(f.astype(np.float64))
    finally:
        cap.release()
    assert frames, f"No frames decoded from {video_path}"
    return np.mean(np.stack(frames, axis=0), axis=(0, 1, 2))


def _read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open {video_path}"
    try:
        ok, frame = cap.read()
        assert ok and frame is not None
        return frame
    finally:
        cap.release()


class TestPipelineIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="revideo_pipe_int_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_remake(self, plan_path: Path, out_path: Path, extra_args=None, cwd=None) -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-X", "utf8", str(REMAKE_SCRIPT), str(plan_path), str(out_path)]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd)

    # ------------------------------------------------------------------
    # 1. Auto Visual Tagging -> material_index & smart_workflow
    # ------------------------------------------------------------------
    def test_auto_visual_tagging_during_index_and_workflow(self) -> None:
        media_dir = self.root / "media"
        _make_video(media_dir / "warm_clip.mp4", bgr_color=(30, 100, 230), moving_box=True, duration_s=2.0)
        _make_video(media_dir / "cool_clip.mp4", bgr_color=(220, 120, 30), moving_box=False, duration_s=2.0)

        idx_off_path = self.root / "idx_off.json"
        idx_off = build_index([str(media_dir)], str(idx_off_path), auto_tag=False)
        self.assertNotIn("visual_enrichment", idx_off)
        self.assertNotIn("color_mood", idx_off["assets"][0])

        idx_on_path = self.root / "idx_on.json"
        idx_on = build_index([str(media_dir)], str(idx_on_path), auto_tag=True)
        self.assertIn("visual_enrichment", idx_on)
        self.assertEqual(idx_on["visual_enrichment"]["enriched"], 2)
        for asset in idx_on["assets"]:
            self.assertTrue(asset.get("visual_tags"))
            self.assertIn("framing", asset)
            self.assertIn("motion_level", asset)
            self.assertIn("color_mood", asset)
            self.assertIn("visual_tags", asset["features"])
            self.assertIn("color_mood", asset["features"])

        events = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 30,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "role": "open"},
                {"id": 2, "start": 15, "end": 30, "role": "close"},
            ],
        }
        res = run_smart_workflow(
            events=events,
            asset_mode="local",
            media_roots=[str(media_dir)],
            index_path=str(self.root / "wf_index.json"),
            auto_tag=True,
        )
        self.assertEqual(res["status"], "ready")
        self.assertEqual(res["proposed"]["smart_workflow"]["status"], "proposed")
        self.assertIn("visual_enrichment", res["index"])
        for asset in res["index"]["assets"]:
            self.assertTrue(asset.get("visual_tags"))
            self.assertIn("framing", asset)
            self.assertIn("motion_level", asset)
            self.assertIn("color_mood", asset)

    # ------------------------------------------------------------------
    # 2. Extra Provider Adapter + Image-to-Ken-Burns Fallback
    # ------------------------------------------------------------------
    def test_extra_provider_adapter_bridges_all_providers_hermetically(self) -> None:
        img_dir = self.root / "img_cat"
        _make_image(img_dir / "mountain_sunrise.png", width=320, height=180)
        local_adapter = ExtraProviderAdapter(LocalImageCatalogProvider(img_dir))
        self.assertTrue(local_adapter.is_available())
        self.assertTrue(local_adapter.is_local)
        q = SearchQuery(shot_id=1, keywords=["mountain"], query_text="mountain", media_type="image")
        local_cands = local_adapter.search(q, limit=5)
        self.assertEqual(len(local_cands), 1)
        self.assertEqual(local_cands[0].provider, "local_image_catalog")
        dl_path = local_adapter.download(local_cands[0], self.root / "dl")
        self.assertTrue(dl_path.is_file())

        # Mocked Wikimedia, Unsplash, Openverse (zero network)
        wiki_payload = {
            "query": {
                "pages": {
                    "10": {
                        "pageid": 10,
                        "index": 1,
                        "title": "File:Ocean_Wave.jpg",
                        "imageinfo": [{
                            "url": "https://example.org/ocean.jpg",
                            "thumburl": "https://example.org/ocean_thumb.jpg",
                            "width": 1280,
                            "height": 720,
                            "mime": "image/jpeg",
                            "mediatype": "BITMAP",
                            "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}},
                        }],
                    }
                }
            }
        }
        wiki_adapter = ExtraProviderAdapter(WikimediaCommonsProvider(http_fetcher=lambda u, h: wiki_payload))
        self.assertTrue(wiki_adapter.is_available())
        self.assertEqual(len(wiki_adapter.search(q, limit=3)), 1)

        unsplash_unconf = ExtraProviderAdapter(UnsplashProvider(access_key=""))
        self.assertFalse(unsplash_unconf.is_available())

        unsplash_payload = {
            "results": [{
                "id": "u1",
                "width": 1200,
                "height": 800,
                "description": "Mountain ridge",
                "urls": {"regular": "https://example.org/u1.jpg"},
                "user": {"name": "Tester"},
                "tags": [{"title": "mountain"}],
            }]
        }
        unsplash_adapter = ExtraProviderAdapter(
            UnsplashProvider(access_key="fake_key", http_fetcher=lambda u, h: unsplash_payload)
        )
        self.assertTrue(unsplash_adapter.is_available())
        self.assertEqual(len(unsplash_adapter.search(q, limit=3)), 1)

        openverse_payload = {
            "results": [{
                "id": "ov1",
                "title": "Mountain peak",
                "url": "https://example.org/ov1.jpg",
                "width": 1024,
                "height": 768,
                "license": "by",
                "license_version": "4.0",
                "tags": [{"name": "mountain"}],
            }]
        }
        ov_adapter = ExtraProviderAdapter(OpenverseProvider(http_fetcher=lambda u, h: openverse_payload))
        self.assertTrue(ov_adapter.is_available())
        self.assertEqual(len(ov_adapter.search(q, limit=3)), 1)

    def test_image_to_ken_burns_fallback_in_sourced_and_hybrid_modes(self) -> None:
        img_dir = self.root / "still_images"
        _make_image(img_dir / "mountain_snow_peak.png", width=320, height=180, bgr_color=(200, 180, 160))
        _make_image(img_dir / "forest_bamboo_path.png", width=320, height=180, bgr_color=(60, 170, 70))

        events = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 30,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "role": "open", "scene": "mountain", "visual_tags": ["mountain"]},
                {"id": 2, "start": 15, "end": 30, "role": "close", "scene": "forest", "visual_tags": ["forest"]},
            ],
        }
        dl_dir = self.root / "sourced_kb"
        res = run_smart_workflow(
            events=events,
            asset_mode="sourced",
            download_dir=str(dl_dir),
            index_path=str(self.root / "kb_index.json"),
            image_catalog_dir=str(img_dir),
            allow_image_fallback=True,
            offline=True,
            use_compose=True,
        )
        self.assertEqual(res["status"], "ready")
        self.assertEqual(res["sourcing_report"]["sourced_count"], 2)
        self.assertGreaterEqual(len(res["index"]["assets"]), 2)
        for asset in res["index"]["assets"]:
            self.assertTrue(asset["valid"])
            self.assertGreaterEqual(asset["duration_seconds"], 1.0)
            self.assertTrue(asset.get("sourcing", {}).get("promoted_from_image"))
            self.assertTrue(Path(asset["path"]).is_file())

        # Approve and render with remake.py to confirm full downstream compatibility
        decisions = _make_decisions(events, res["candidates"])
        approved = approve(res["proposed"], decisions, res["candidates"], events, index=res["index"])
        plan_path = self.root / "kb_approved.json"
        plan_path.write_text(json.dumps(approved, indent=2), encoding="utf-8")
        out_mp4 = self.root / "kb_remake.mp4"
        proc = self._run_remake(plan_path, out_mp4)
        self.assertEqual(proc.returncode, 0, f"remake failed:\n{proc.stderr}")
        self.assertTrue(out_mp4.is_file())
        info = probe(out_mp4, count=True)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        self.assertEqual(int(v["nb_read_frames"]), 30)

        # Also verify hybrid mode fills only the missing shot gap via image fallback
        local_dir = self.root / "local_partial"
        _make_video(local_dir / "mountain_clip.mp4", width=320, height=180, fps=15, duration_s=2.0)
        hybrid_events = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 45,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "role": "open", "scene": "mountain"},
                {"id": 2, "start": 15, "end": 45, "role": "long", "scene": "forest", "visual_tags": ["forest"]},
            ],
        }
        # Local clip is only 1.2s (shorter than shot 2's 2.0s), so shot 2 is a duration gap
        _make_video(local_dir / "mountain_clip.mp4", width=320, height=180, fps=15, duration_s=1.2)
        hybrid_res = run_smart_workflow(
            events=hybrid_events,
            asset_mode="hybrid",
            media_roots=[str(local_dir)],
            download_dir=str(self.root / "hybrid_kb"),
            index_path=str(self.root / "hybrid_index.json"),
            image_catalog_dir=str(img_dir),
            allow_image_fallback=True,
            offline=True,
        )
        self.assertEqual(hybrid_res["status"], "ready")
        self.assertEqual(hybrid_res["sourcing_report"]["sourced_count"], 1)

    # ------------------------------------------------------------------
    # 3. Smart Reframe on mismatched aspect ratio
    # ------------------------------------------------------------------
    def test_smart_reframe_mismatched_aspect_ratio_via_remake(self) -> None:
        # 16:9 landscape clip with bright high-contrast subject on the far right edge
        wide_clip = _make_video(
            self.root / "wide_right_subject.mp4",
            width=320,
            height=180,
            fps=15,
            duration_s=2.0,
            bgr_color=(20, 20, 25),
            with_audio=True,
            right_subject=True,
        )
        plan = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [120, 200],  # Portrait target
            "ref": str(wide_clip),
            "shots": [
                {"id": 1, "start": 0, "end": 15, "material": str(wide_clip), "material_in": 0.0},
            ],
        }
        plan_path = self.root / "reframe_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

        out_naive = self.root / "out_naive.mp4"
        out_reframed = self.root / "out_reframed.mp4"

        p_naive = self._run_remake(plan_path, out_naive)
        self.assertEqual(p_naive.returncode, 0, p_naive.stderr)

        p_rf = self._run_remake(plan_path, out_reframed, ["--smart-reframe"])
        self.assertEqual(p_rf.returncode, 0, p_rf.stderr)

        info = probe(out_reframed, count=True)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
        self.assertEqual(int(v["width"]), 120)
        self.assertEqual(int(v["height"]), 200)
        self.assertEqual(int(v["nb_read_frames"]), 15)
        self.assertIsNotNone(a, "Audio stream must be preserved after smart reframe")

        # Naive center-crop misses the far-right bright subject (dark mean); smart reframe captures it (brighter mean)
        naive_mean = float(np.mean(_read_first_frame(out_naive)))
        reframed_mean = float(np.mean(_read_first_frame(out_reframed)))
        self.assertGreater(reframed_mean, naive_mean + 20.0)

    # ------------------------------------------------------------------
    # 4. Auto Color Grading against reference video & .cube LUT
    # ------------------------------------------------------------------
    def test_auto_color_grading_reference_and_cube_lut(self) -> None:
        cool_src = _make_video(
            self.root / "cool_src.mp4",
            width=160,
            height=90,
            fps=15,
            duration_s=2.0,
            bgr_color=(210, 120, 45),  # Cool blue-tinted
            with_audio=True,
        )
        warm_ref = _make_video(
            self.root / "warm_ref.mp4",
            width=160,
            height=90,
            fps=15,
            duration_s=2.0,
            bgr_color=(45, 130, 225),  # Warm orange-tinted
        )
        plan = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [160, 90],
            "ref": str(cool_src),
            "shots": [
                {"id": 1, "start": 0, "end": 15, "material": str(cool_src), "material_in": 0.0},
            ],
        }
        plan_path = self.root / "grade_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

        out_base = self.root / "out_ungraded.mp4"
        out_graded = self.root / "out_graded.mp4"
        self.assertEqual(self._run_remake(plan_path, out_base).returncode, 0)

        p_grade = self._run_remake(
            plan_path,
            out_graded,
            ["--color-grade", "--reference-color", str(warm_ref), "--color-grade-strength", "0.9"],
        )
        self.assertEqual(p_grade.returncode, 0, p_grade.stderr)

        base_bgr = _mean_bgr(out_base)
        graded_bgr = _mean_bgr(out_graded)
        # Red - Blue should shift significantly warmer (higher R, lower B)
        self.assertGreater((graded_bgr[2] - graded_bgr[0]), (base_bgr[2] - base_bgr[0]) + 40.0)

        # Also test direct .cube LUT path
        lut_path = self.root / "warm.cube"
        generate_cube_lut(
            extract_color_profile(cool_src, sample_frames=4),
            extract_color_profile(warm_ref, sample_frames=4),
            lut_path,
            size=9,
            strength=0.9,
        )
        out_lut = self.root / "out_lut.mp4"
        p_lut = self._run_remake(plan_path, out_lut, ["--reference-color", str(lut_path)])
        self.assertEqual(p_lut.returncode, 0, p_lut.stderr)
        lut_bgr = _mean_bgr(out_lut)
        self.assertGreater((lut_bgr[2] - lut_bgr[0]), (base_bgr[2] - base_bgr[0]) + 40.0)

        info = probe(out_graded, count=True)
        self.assertIsNotNone(next((s for s in info["streams"] if s["codec_type"] == "audio"), None))

    # ------------------------------------------------------------------
    # 5. Overlay / Subtitle Replication preserving audio
    # ------------------------------------------------------------------
    def test_overlay_subtitle_replication_preserves_audio(self) -> None:
        src = _make_video(
            self.root / "ov_src.mp4",
            width=320,
            height=180,
            fps=15,
            duration_s=2.0,
            bgr_color=(20, 30, 40),
            with_audio=True,
        )
        srt_path = self.root / "subs.srt"
        srt_path.write_text(
            "1\n00:00:00,000 --> 00:00:01,500\nHELLO REVIDEO OVERLAY\n",
            encoding="utf-8",
        )
        plan = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [320, 180],
            "ref": str(src),
            "shots": [
                {"id": 1, "start": 0, "end": 15, "material": str(src), "material_in": 0.0},
            ],
        }
        plan_path = self.root / "ov_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

        out_plain = self.root / "out_plain.mp4"
        out_ov = self.root / "out_ov.mp4"
        self.assertEqual(self._run_remake(plan_path, out_plain).returncode, 0)

        p_ov = self._run_remake(plan_path, out_ov, ["--overlays", str(srt_path)])
        self.assertEqual(p_ov.returncode, 0, p_ov.stderr)

        info = probe(out_ov, count=True)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
        self.assertEqual(int(v["nb_read_frames"]), 15)
        self.assertIsNotNone(a, "Audio stream must be preserved after overlay compositing")

        plain_f = _read_first_frame(out_plain)
        ov_f = _read_first_frame(out_ov)
        diff = float(np.mean(np.abs(ov_f.astype(np.float32) - plain_f.astype(np.float32))))
        self.assertGreater(diff, 0.5, "Overlay text should visibly modify rendered pixels")

    # ------------------------------------------------------------------
    # 6. Visual Review Report + Single-Shot Swap Safety Gate
    # ------------------------------------------------------------------
    def test_visual_review_report_and_single_shot_swap_safety_gate(self) -> None:
        media_dir = self.root / "review_media"
        clip1 = _make_video(media_dir / "clip1.mp4", width=240, height=136, fps=15, duration_s=2.0, bgr_color=(40, 80, 180))
        clip2 = _make_video(media_dir / "clip2.mp4", width=240, height=136, fps=15, duration_s=2.0, bgr_color=(40, 180, 80))
        swap_clip = _make_video(self.root / "swap_alt.mp4", width=240, height=136, fps=15, duration_s=2.0, bgr_color=(180, 40, 180))

        events = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 30,
            "size": [240, 136],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "role": "open"},
                {"id": 2, "start": 15, "end": 30, "role": "close"},
            ],
        }
        wf_html = self.root / "wf_review.html"
        wf_sheet = self.root / "wf_sheet.png"
        res = run_smart_workflow(
            events=events,
            asset_mode="local",
            media_roots=[str(media_dir)],
            index_path=str(self.root / "rev_index.json"),
            review_report_out=str(wf_html),
            contact_sheet_out=str(wf_sheet),
        )
        self.assertEqual(res["status"], "ready")
        self.assertTrue(wf_html.is_file())
        self.assertTrue(wf_sheet.is_file())
        self.assertIn("data:image/", wf_html.read_text(encoding="utf-8"))

        # Approve plan
        decisions = _make_decisions(events, res["candidates"])
        approved = approve(res["proposed"], decisions, res["candidates"], events, index=res["index"])
        plan_path = self.root / "approved_plan.json"
        plan_path.write_text(json.dumps(approved, indent=2), encoding="utf-8")

        # Swap shot 2 -> resets smart_workflow.status to "proposed"
        swapped = swap_shot_asset(plan_path, shot_id=2, new_asset_path=swap_clip, reason="test_swap")
        self.assertEqual(swapped["smart_workflow"]["status"], "proposed")

        # remake.py MUST block the unapproved swapped plan
        blocked_out = self.root / "blocked.mp4"
        p_blocked = self._run_remake(plan_path, blocked_out)
        self.assertNotEqual(p_blocked.returncode, 0)
        self.assertIn("SMART_WORKFLOW_NOT_APPROVED", p_blocked.stderr)
        self.assertFalse(blocked_out.exists())

        # Re-approve with explicit confirmation -> remake.py renders cleanly & emits post-render review report
        reapprove_swapped_plan(plan_path, confirmed=True)
        final_out = self.root / "swapped_final.mp4"
        post_html = self.root / "post_review.html"
        post_sheet = self.root / "post_sheet.png"
        p_ok = self._run_remake(
            plan_path,
            final_out,
            ["--review-report", str(post_html), "--contact-sheet", str(post_sheet)],
        )
        self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
        self.assertTrue(final_out.is_file())
        self.assertTrue(post_html.is_file())
        self.assertTrue(post_sheet.is_file())

    # ------------------------------------------------------------------
    # 7. Backward compatibility when all new flags are omitted
    # ------------------------------------------------------------------
    def test_backward_compatibility_all_new_flags_omitted(self) -> None:
        media_dir = self.root / "compat_media"
        _make_video(media_dir / "c1.mp4", width=160, height=90, fps=15, duration_s=2.0)
        events = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [160, 90],
            "audio": {"mode": "none"},
            "shots": [{"id": 1, "start": 0, "end": 15, "role": "open"}],
        }
        res = run_smart_workflow(
            events=events,
            asset_mode="local",
            media_roots=[str(media_dir)],
            index_path=str(self.root / "compat_index.json"),
        )
        self.assertEqual(res["status"], "ready")
        self.assertNotIn("visual_enrichment", res["index"])
        for key in ("reframe", "color_grade", "overlays"):
            self.assertNotIn(key, res["proposed"])
        self.assertNotIn("review_report_path", res)

        decisions = _make_decisions(events, res["candidates"])
        approved = approve(res["proposed"], decisions, res["candidates"], events, index=res["index"])
        plan_path = self.root / "compat_approved.json"
        plan_path.write_text(json.dumps(approved, indent=2), encoding="utf-8")
        out_mp4 = self.root / "compat_out.mp4"
        proc = self._run_remake(plan_path, out_mp4)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(out_mp4.is_file())

    # ------------------------------------------------------------------
    # 8. Audit Edge Cases (PR #11 Follow-up)
    # ------------------------------------------------------------------
    def test_per_shot_reframe_true_works_when_global_reframe_is_off(self) -> None:
        wide_clip = _make_video(
            self.root / "wide_per_shot.mp4",
            width=320,
            height=180,
            fps=15,
            duration_s=2.0,
            bgr_color=(20, 20, 25),
            right_subject=True,
        )
        plan_naive = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [120, 200],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "material": str(wide_clip), "material_in": 0.0},
            ],
        }
        plan_per_shot = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [120, 200],
            "audio": {"mode": "none"},
            "shots": [
                {
                    "id": 1,
                    "start": 0,
                    "end": 15,
                    "material": str(wide_clip),
                    "material_in": 0.0,
                    "reframe": True,
                },
            ],
        }
        p_naive_json = self.root / "per_shot_naive.json"
        p_rf_json = self.root / "per_shot_rf.json"
        p_naive_json.write_text(json.dumps(plan_naive, indent=2), encoding="utf-8")
        p_rf_json.write_text(json.dumps(plan_per_shot, indent=2), encoding="utf-8")

        out_naive = self.root / "per_shot_naive.mp4"
        out_rf = self.root / "per_shot_rf.mp4"
        self.assertEqual(self._run_remake(p_naive_json, out_naive).returncode, 0)
        # No top-level reframe and no --smart-reframe flag: per-shot "reframe": true must still take effect
        proc_rf = self._run_remake(p_rf_json, out_rf)
        self.assertEqual(proc_rf.returncode, 0, proc_rf.stderr)

        naive_mean = float(np.mean(_read_first_frame(out_naive)))
        reframed_mean = float(np.mean(_read_first_frame(out_rf)))
        self.assertGreater(reframed_mean, naive_mean + 20.0)

    def test_cli_reference_color_overrides_plan_lut_and_resolves_relative_paths_correctly(self) -> None:
        plan_dir = self.root / "plan_subdir"
        other_cwd = self.root / "other_cwd"
        plan_dir.mkdir(parents=True, exist_ok=True)
        other_cwd.mkdir(parents=True, exist_ok=True)

        cool_src = _make_video(
            plan_dir / "cool_src.mp4",
            width=160,
            height=90,
            fps=15,
            duration_s=2.0,
            bgr_color=(210, 120, 45),
        )
        warm_ref = _make_video(
            other_cwd / "warm_ref_cli.mp4",
            width=160,
            height=90,
            fps=15,
            duration_s=2.0,
            bgr_color=(45, 130, 225),
        )
        # Identity/cool LUT placed relative to events.json
        cool_lut = plan_dir / "cool_identity.cube"
        generate_cube_lut(
            extract_color_profile(cool_src, sample_frames=4),
            extract_color_profile(cool_src, sample_frames=4),
            cool_lut,
            size=9,
            strength=0.9,
        )
        # Warm LUT placed relative to events.json
        warm_lut = plan_dir / "warm_plan.cube"
        generate_cube_lut(
            extract_color_profile(cool_src, sample_frames=4),
            extract_color_profile(warm_ref, sample_frames=4),
            warm_lut,
            size=9,
            strength=0.9,
        )

        # Case A: plan has color_grade.lut (cool identity), CLI passes --reference-color (relative to CWD)
        plan_a = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [160, 90],
            "audio": {"mode": "none"},
            "color_grade": {"enabled": True, "lut": "cool_identity.cube", "strength": 0.9},
            "shots": [{"id": 1, "start": 0, "end": 15, "material": "cool_src.mp4", "material_in": 0.0}],
        }
        plan_a_path = plan_dir / "plan_a.json"
        plan_a_path.write_text(json.dumps(plan_a, indent=2), encoding="utf-8")

        out_base = self.root / "override_base.mp4"
        out_cli_override = self.root / "override_cli.mp4"
        self.assertEqual(self._run_remake(plan_a_path, out_base, cwd=str(other_cwd)).returncode, 0)
        p_override = self._run_remake(
            plan_a_path,
            out_cli_override,
            ["--reference-color", "warm_ref_cli.mp4", "--color-grade-strength", "0.9"],
            cwd=str(other_cwd),
        )
        self.assertEqual(p_override.returncode, 0, p_override.stderr)
        base_bgr = _mean_bgr(out_base)
        override_bgr = _mean_bgr(out_cli_override)
        self.assertGreater((override_bgr[2] - override_bgr[0]), (base_bgr[2] - base_bgr[0]) + 40.0)

        # Case B: plan has relative color_grade.lut, CLI passes --color-grade-strength from a different CWD
        plan_b = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [160, 90],
            "audio": {"mode": "none"},
            "color_grade": {"enabled": True, "lut": "warm_plan.cube", "strength": 0.5},
            "shots": [{"id": 1, "start": 0, "end": 15, "material": "cool_src.mp4", "material_in": 0.0}],
        }
        plan_b_path = plan_dir / "plan_b.json"
        plan_b_path.write_text(json.dumps(plan_b, indent=2), encoding="utf-8")
        out_plan_rel = self.root / "plan_rel_lut.mp4"
        p_rel = self._run_remake(
            plan_b_path,
            out_plan_rel,
            ["--color-grade-strength", "0.9"],
            cwd=str(other_cwd),
        )
        self.assertEqual(p_rel.returncode, 0, p_rel.stderr)
        rel_bgr = _mean_bgr(out_plan_rel)
        self.assertGreater((rel_bgr[2] - rel_bgr[0]), (base_bgr[2] - base_bgr[0]) + 40.0)

    def test_smart_reframe_does_not_retry_when_backend_is_already_opencv(self) -> None:
        wide_clip = _make_video(
            self.root / "wide_retry.mp4",
            width=320,
            height=180,
            fps=15,
            duration_s=1.0,
        )
        shot = {"id": 1, "start": 0, "end": 15, "material": str(wide_clip), "material_in": 0.0}
        with tempfile.TemporaryDirectory(prefix="revideo_rf_retry_") as tmp_dir:
            with mock.patch("scripts.smart_reframe.reframe_video", side_effect=RuntimeError("opencv_fail")) as m_rf:
                with self.assertRaisesRegex(RuntimeError, "opencv_fail"):
                    _maybe_smart_reframe_shot(
                        str(wide_clip),
                        shot,
                        120,
                        200,
                        "15/1",
                        15.0,
                        15,
                        False,
                        tmp_dir,
                        {"enabled": True, "backend": "opencv"},
                    )
                self.assertEqual(m_rf.call_count, 1)

            with mock.patch("scripts.smart_reframe.reframe_video", side_effect=[RuntimeError("ffmpeg_fail"), None]) as m_rf2:
                _maybe_smart_reframe_shot(
                    str(wide_clip),
                    shot,
                    120,
                    200,
                    "15/1",
                    15.0,
                    15,
                    False,
                    tmp_dir,
                    {"enabled": True, "backend": "ffmpeg"},
                )
                self.assertEqual(m_rf2.call_count, 2)
                self.assertEqual(m_rf2.call_args_list[0].kwargs["backend"], "ffmpeg")
                self.assertEqual(m_rf2.call_args_list[1].kwargs["backend"], "opencv")

    def test_extra_provider_adapter_blocks_local_file_copy_when_not_local(self) -> None:
        secret_file = self.root / "secret_local.png"
        _make_image(secret_file, width=64, height=64)
        dest_dir = self.root / "remote_dl"

        remote_adapter = ExtraProviderAdapter(
            WikimediaCommonsProvider(http_fetcher=lambda u, h: {}),
            is_local=False,
        )
        self.assertFalse(remote_adapter.is_local)
        malicious_cand = SourcedAssetCandidate(
            provider="wikimedia_commons",
            provider_asset_id="bad1",
            title="Sneaky local path",
            download_url=str(secret_file),
            duration_seconds=3.0,
            metadata={"media_type": "image", "local_path": str(secret_file)},
        )
        with self.assertRaises(ValueError):
            remote_adapter.download(malicious_cand, dest_dir)
        self.assertEqual(list(dest_dir.glob("*")), [])

    def test_image_fallback_deduplicates_candidates_across_multiple_gap_shots(self) -> None:
        img_dir = self.root / "dup_images"
        _make_image(img_dir / "mountain_alpha.png", width=320, height=180, bgr_color=(200, 120, 80))
        _make_image(img_dir / "mountain_beta.png", width=320, height=180, bgr_color=(80, 120, 200))

        events = {
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 30,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [
                {"id": 1, "start": 0, "end": 15, "role": "open", "scene": "mountain", "visual_tags": ["mountain"]},
                {"id": 2, "start": 15, "end": 30, "role": "close", "scene": "mountain", "visual_tags": ["mountain"]},
            ],
        }
        gap_report = {
            "gaps": [
                {"shot_id": 1, "shot": events["shots"][0], "reason": "no_match"},
                {"shot_id": 2, "shot": events["shots"][1], "reason": "no_match"},
            ]
        }
        sourcer = AssetSourcer(
            providers=[],
            download_dir=str(self.root / "dedup_dl"),
            offline=True,
            image_providers=[LocalImageCatalogProvider(img_dir)],
            allow_image_fallback=True,
        )
        updated_index, report = sourcer.source_for_gaps(
            gap_report,
            events,
            {"schema_version": 2, "assets": []},
        )
        self.assertEqual(report["sourced_count"], 2)
        source_images = [
            a.get("sourcing", {}).get("source_image_path")
            for a in updated_index["assets"]
        ]
        self.assertEqual(len(source_images), 2)
        self.assertEqual(len(set(source_images)), 2, f"Expected 2 distinct source images, got {source_images}")

    def test_enrich_index_with_visual_tags_preserves_atomic_write(self) -> None:
        media_dir = self.root / "atomic_media"
        clip = _make_video(media_dir / "clip.mp4", width=160, height=90, fps=15, duration_s=1.0)
        idx_path = self.root / "atomic_index.json"
        base_index = build_index([str(media_dir)], str(idx_path), auto_tag=False)

        captured_calls = []

        def fake_enrich(src_path, output_path=None, annotator=None):
            captured_calls.append((str(src_path), str(output_path)))
            doc = json.loads(Path(src_path).read_text(encoding="utf-8"))
            doc["visual_enrichment"] = {"enriched": len(doc.get("assets", []))}
            if doc.get("assets"):
                doc["assets"][0]["visual_tags"] = ["atomic_test"]
            return doc

        with mock.patch("scripts.visual_tagger.enrich_material_index", side_effect=fake_enrich), \
             mock.patch("scripts.material_index._save_index_atomic", wraps=__import__("scripts.material_index", fromlist=["_save_index_atomic"])._save_index_atomic) as m_atomic:
            enriched = enrich_index_with_visual_tags(base_index, index_path=str(idx_path))

        self.assertEqual(len(captured_calls), 1)
        src_arg, out_arg = captured_calls[0]
        self.assertNotEqual(Path(src_arg).resolve(), idx_path.resolve())
        self.assertNotEqual(Path(out_arg).resolve(), idx_path.resolve())
        # Final persistence to idx_path must go through _save_index_atomic
        atomic_targets = [Path(call.args[1]).resolve() for call in m_atomic.call_args_list]
        self.assertIn(idx_path.resolve(), atomic_targets)
        persisted = json.loads(idx_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["assets"][0]["visual_tags"], ["atomic_test"])
        self.assertEqual(enriched["assets"][0]["visual_tags"], ["atomic_test"])


if __name__ == "__main__":
    unittest.main()
