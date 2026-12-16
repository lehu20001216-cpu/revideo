"""Hermetic regression tests for finalized product & taste default policies (1B / 2A / 3B / 4B)."""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts import asset_sourcing, color_grade, remake, semantic_retrieval, smart_compose, smart_match, smart_workflow, visual_review
from scripts.asset_sourcing import AssetProvider, AssetSourcer, SourcedAssetCandidate
from scripts.extra_asset_providers import LocalImageCatalogProvider
from scripts.gap_analyzer import MaterialDeficitError
from scripts.shot_contract import ShotContract
from scripts.smart_schema import fingerprint_render_plan
from scripts.smart_workflow import approve, run_smart_workflow

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_SCRIPT = REPO_ROOT / "scripts" / "smart_workflow.py"
REMAKE_SCRIPT = REPO_ROOT / "scripts" / "remake.py"


def _make_clip(path: Path, width: int = 320, height: int = 180, duration: float = 2.0, color: str = "blue", fps: int = 15) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:d={duration}:r={fps}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def _make_image(path: Path, width: int = 320, height: int = 180, bgr: tuple[int, int, int] = (180, 140, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), bgr, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), (240, 220, 200), 2)
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"Failed to write image: {path}")
    return path


class _LicensedStubProvider(AssetProvider):
    """In-memory stub provider returning candidates with explicit licenses & attribution metadata."""

    name = "stub_external"

    def __init__(self, candidates: list[SourcedAssetCandidate]):
        self._candidates = candidates

    def is_available(self) -> bool:
        return True

    def search(self, query, limit: int = 5):
        return list(self._candidates)[:limit]

    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        src = Path(candidate.download_url)
        dst = dest_dir / f"ext_{candidate.provider_asset_id}.mp4"
        shutil.copy2(src, dst)
        return dst


class _EmptyVideoProvider(AssetProvider):
    """Stub video provider that always misses so image fallback is exercised."""

    name = "empty_video_stub"

    def is_available(self) -> bool:
        return True

    def search(self, query, limit: int = 5):
        return []

    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        raise RuntimeError("Should not download when search misses")


class TestProductPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="revideo_policies_")
        cls.root = Path(cls._tmpdir.name)
        cls.clip_a = _make_clip(cls.root / "clips" / "clip_a.mp4", duration=2.5, color="navy")
        cls.clip_b = _make_clip(cls.root / "clips" / "clip_b.mp4", duration=2.5, color="darkgreen")
        cls.still_img = _make_image(cls.root / "images" / "mountain_vista.png", bgr=(180, 140, 90))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    # ------------------------------------------------------------------
    # Policy 1B: Default CC0 + CC-BY License Allow-list & Attributions
    # ------------------------------------------------------------------
    def test_policy_1b_license_normalization_and_filtering(self) -> None:
        self.assertEqual(semantic_retrieval.DEFAULT_ALLOWED_LICENSES, ("CC0", "CC-BY"))
        self.assertEqual(asset_sourcing.DEFAULT_ALLOWED_LICENSES, ("CC0", "CC-BY"))

        req = asset_sourcing.AssetRequirement(
            shot_id=1,
            duration_seconds=1.0,
            min_duration_seconds=1.0,
            orientation="landscape",
        )

        accepted_variants = [
            "CC0", "cc0", "cc-0", "cc0-1.0", "public_domain", "public domain", "pd",
            "pexels", "Pexels License", "pixabay", "Pixabay Content License",
            "unsplash", "Unsplash License", "CC-BY", "cc-by-4.0", "cc-by-3.0", "CC BY 4.0", "by 4.0",
        ]
        for idx, lic in enumerate(accepted_variants):
            cand = SourcedAssetCandidate(
                provider="external_stock",
                provider_asset_id=f"ok_{idx}",
                title="mountain",
                download_url=str(self.clip_a),
                duration_seconds=2.5,
                width=320,
                height=180,
                orientation="landscape",
                license=lic,
            )
            ok, reasons = semantic_retrieval.check_candidate_payload(
                req, cand, allowed_licenses=semantic_retrieval.DEFAULT_ALLOWED_LICENSES
            )
            self.assertTrue(ok, msg=f"Expected license {lic!r} to pass default allow-list, got {reasons}")

        rejected_variants = [
            "CC-BY-NC", "cc-by-nc-4.0", "CC-BY-ND", "CC-BY-SA", "cc-by-sa-4.0",
            "CC-BY-NC-SA", "all_rights_reserved", "proprietary", "unknown", "",
        ]
        for idx, lic in enumerate(rejected_variants):
            cand = SourcedAssetCandidate(
                provider="external_stock",
                provider_asset_id=f"bad_{idx}",
                title="mountain",
                download_url=str(self.clip_a),
                duration_seconds=2.5,
                width=320,
                height=180,
                orientation="landscape",
                license=lic,
            )
            ok, reasons = semantic_retrieval.check_candidate_payload(
                req, cand, allowed_licenses=semantic_retrieval.DEFAULT_ALLOWED_LICENSES
            )
            self.assertFalse(ok, msg=f"Expected license {lic!r} to be rejected by default allow-list")
            self.assertTrue(any(r.startswith("license:") for r in reasons))

        # Local user asset with missing/empty license is NOT rejected
        local_cand = {
            "provider": "local",
            "source_origin": "local",
            "duration_seconds": 2.5,
            "width": 320,
            "height": 180,
            "orientation": "landscape",
            "license": "",
        }
        ok_local, _ = semantic_retrieval.check_candidate_payload(
            req, local_cand, allowed_licenses=semantic_retrieval.DEFAULT_ALLOWED_LICENSES
        )
        self.assertTrue(ok_local)

        # Explicit override to ["CC0"] rejects CC-BY 4.0 while accepting CC0
        ccby_cand = SourcedAssetCandidate(
            provider="openverse",
            provider_asset_id="ov_by",
            title="mountain",
            download_url=str(self.clip_a),
            duration_seconds=2.5,
            width=320,
            height=180,
            orientation="landscape",
            license="CC-BY 4.0",
        )
        ok_cc0_only, _ = semantic_retrieval.check_candidate_payload(req, ccby_cand, allowed_licenses=["CC0"])
        self.assertFalse(ok_cc0_only)

    def test_policy_1b_workflow_default_licenses_and_attributions_manifest(self) -> None:
        events = {
            "mode": "reference",
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [{"id": 1, "start": 0, "end": 15, "target_scene": "mountain"}],
        }
        provider = _LicensedStubProvider([
            SourcedAssetCandidate(
                provider="openverse",
                provider_asset_id="nc_reject",
                title="mountain summit perfect match",
                download_url=str(self.clip_b),
                duration_seconds=2.5,
                width=320,
                height=180,
                orientation="landscape",
                tags=["mountain", "summit"],
                license="CC-BY-NC 4.0",
                attribution="NC Author",
                preview_url="https://example.org/nc",
            ),
            SourcedAssetCandidate(
                provider="openverse",
                provider_asset_id="by_accept",
                title="Alpine Mountain Peak",
                download_url=str(self.clip_a),
                duration_seconds=2.5,
                width=320,
                height=180,
                orientation="landscape",
                tags=["mountain"],
                license="CC-BY 4.0",
                attribution="Jane Photographer",
                preview_url="https://example.org/alpine",
            ),
        ])

        out_dir = self.root / "p1b_out"
        attr_md = out_dir / "attributions.md"
        res = run_smart_workflow(
            events=events,
            asset_mode="sourced",
            download_dir=str(out_dir / "dl"),
            index_path=str(out_dir / "index.json"),
            providers=[provider],
            attributions_out=str(attr_md),
        )
        self.assertEqual(res["status"], "ready")
        # CC-BY-NC must be rejected; CC-BY 4.0 must be selected by default
        self.assertEqual(len(res["attributions"]), 1)
        attr = res["attributions"][0]
        self.assertEqual(attr["shot_id"], 1)
        self.assertEqual(attr["provider"], "stub_external")
        self.assertEqual(attr["title"], "Alpine Mountain Peak")
        self.assertEqual(attr["license"], "CC-BY 4.0")
        self.assertEqual(attr["attribution"], "Jane Photographer")
        self.assertEqual(attr["source_url"], "https://example.org/alpine")

        # Persisted in events.proposed.json and preserved through approve() into events.approved.json
        self.assertEqual(res["proposed"]["attributions"], res["attributions"])
        self.assertTrue(attr_md.is_file())
        md_text = attr_md.read_text(encoding="utf-8")
        self.assertIn("Alpine Mountain Peak", md_text)
        self.assertIn("Jane Photographer", md_text)
        self.assertIn("CC-BY 4.0", md_text)

        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(res["candidates"]),
            "source_events_sha256": fingerprint_render_plan(events),
            "decisions": [
                {
                    "shot_id": 1,
                    "selected_candidate_id": res["candidates"]["slots"][0]["candidates"][0]["candidate_id"],
                    "confirmed": True,
                }
            ],
        }
        approved = approve(res["proposed"], decisions, res["candidates"], events, res["index"])
        self.assertEqual(approved["attributions"], res["attributions"])

        # Explicit override allowed_licenses=["CC0"] rejects the CC-BY 4.0 candidate
        res_cc0 = run_smart_workflow(
            events=events,
            asset_mode="sourced",
            download_dir=str(self.root / "p1b_cc0_dl"),
            index_path=str(self.root / "p1b_cc0_idx.json"),
            providers=[provider],
            allowed_licenses=["CC0"],
        )
        self.assertEqual(res_cc0["status"], "blocked")
        self.assertEqual(res_cc0["sourcing_report"]["sourced_count"], 0)

    # ------------------------------------------------------------------
    # Policy 2A: Default Still Image + Ken Burns Fallback
    # ------------------------------------------------------------------
    def test_policy_2a_default_image_fallback_and_disable_flag(self) -> None:
        # Verify default parameter is True on AssetSourcer and run_smart_workflow
        self.assertTrue(inspect.signature(AssetSourcer.__init__).parameters["allow_image_fallback"].default)
        self.assertTrue(inspect.signature(run_smart_workflow).parameters["allow_image_fallback"].default)

        events = {
            "mode": "reference",
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [{"id": 1, "start": 0, "end": 15, "target_scene": "mountain", "visual_tags": ["mountain"]}],
        }
        out_dir = self.root / "p2a_out"
        review_html = out_dir / "review.html"

        # Default allow_image_fallback=True (not explicitly passed) promotes still image on video miss
        res = run_smart_workflow(
            events=events,
            asset_mode="sourced",
            download_dir=str(out_dir / "dl"),
            index_path=str(out_dir / "index.json"),
            providers=[_EmptyVideoProvider()],
            image_providers=[LocalImageCatalogProvider(self.still_img.parent)],
            review_report_out=str(review_html),
        )
        self.assertEqual(res["status"], "ready")
        self.assertEqual(len(res["promoted_shots"]), 1)
        self.assertEqual(res["promoted_shots"][0]["shot_id"], 1)
        shot0 = res["proposed"]["shots"][0]
        self.assertTrue(shot0.get("promoted_from_image"))
        self.assertIsInstance(shot0.get("image_motion"), dict)
        self.assertTrue(review_html.is_file())
        html_text = review_html.read_text(encoding="utf-8")
        self.assertIn('data-badge="promoted_from_image"', html_text)
        self.assertIn("PROMOTED FROM IMAGE", html_text)

        # CLI --no-image-fallback disables image fallback
        events_file = out_dir / "events_p2a.json"
        events_file.write_text(json.dumps(events, indent=2), encoding="utf-8")
        cli_out = self.root / "p2a_cli_no_fb"
        proc = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(WORKFLOW_SCRIPT),
                "--events", str(events_file),
                "--asset-mode", "sourced",
                "--image-catalog-dir", str(self.still_img.parent),
                "--no-image-fallback",
                "--offline",
                "--out-dir", str(cli_out),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        report = json.loads((cli_out / "workflow_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["promoted_shots"], [])

    # ------------------------------------------------------------------
    # Policy 3B: Default Gentle Color Grading Strength (0.6)
    # ------------------------------------------------------------------
    def test_policy_3b_default_color_grade_strength_0_6(self) -> None:
        self.assertAlmostEqual(color_grade.DEFAULT_COLOR_GRADE_STRENGTH, 0.6)
        self.assertAlmostEqual(remake.DEFAULT_COLOR_GRADE_STRENGTH, 0.6)

        for fn in (
            color_grade.match_frame_color,
            color_grade.generate_cube_lut,
            color_grade.build_ffmpeg_grade_filter,
            color_grade.grade_video,
            color_grade.grade_clip_batch,
        ):
            self.assertAlmostEqual(
                inspect.signature(fn).parameters["strength"].default,
                0.6,
                msg=f"{fn.__name__} default strength should be 0.6",
            )

        cg_parser = color_grade._build_cli_parser()
        args_match = cg_parser.parse_args(["match", "in.mp4", "-r", "ref.mp4", "-o", "out.mp4"])
        args_lut = cg_parser.parse_args(["lut", "in.mp4", "-r", "ref.mp4", "-o", "out.cube"])
        self.assertAlmostEqual(args_match.strength, 0.6)
        self.assertAlmostEqual(args_lut.strength, 0.6)

        # Explicit overrides still work
        args_match_1 = cg_parser.parse_args(["match", "in.mp4", "-r", "ref.mp4", "-o", "out.mp4", "--strength", "1.0"])
        self.assertAlmostEqual(args_match_1.strength, 1.0)

        # smart_workflow CLI & function default color_grade_strength is 0.6
        wf_parser = smart_workflow._build_cli_parser()
        wf_args = wf_parser.parse_args(["--events", "e.json", "--out-dir", "out", "--color-grade"])
        self.assertAlmostEqual(wf_args.color_grade_strength, 0.6)

        # Verify build_ffmpeg_grade_filter uses 0.6 by default and differs from 1.0 / 0.0
        cool = np.full((16, 16, 3), (40, 70, 120), dtype=np.uint8)
        warm = np.full((16, 16, 3), (210, 160, 90), dtype=np.uint8)
        p_src = color_grade.extract_color_profile_from_frames([cool])
        p_ref = color_grade.extract_color_profile_from_frames([warm])
        vf_def = color_grade.build_ffmpeg_grade_filter(p_src, p_ref)
        vf_06 = color_grade.build_ffmpeg_grade_filter(p_src, p_ref, strength=0.6)
        vf_10 = color_grade.build_ffmpeg_grade_filter(p_src, p_ref, strength=1.0)
        vf_00 = color_grade.build_ffmpeg_grade_filter(p_src, p_ref, strength=0.0)
        self.assertEqual(vf_def, vf_06)
        self.assertNotEqual(vf_def, vf_10)
        self.assertNotEqual(vf_def, vf_00)

    # ------------------------------------------------------------------
    # Policy 4B: Default Degraded Assembly + Strict Gate Preservation
    # ------------------------------------------------------------------
    def test_policy_4b_degraded_assembly_warnings_and_strict_gate(self) -> None:
        contract = ShotContract(
            id=1,
            start_frame=0,
            end_frame=15,
            duration_frames=15,
            duration_seconds=1.0,
            subject="player_character",
            action="sheathing_sword",
            camera_motion="pan_right",
            scene_type="snow_mountain",
        )
        events = {
            "mode": "reference",
            "fps": 15.0,
            "fps_str": "15/1",
            "frames": 15,
            "size": [320, 180],
            "audio": {"mode": "none"},
            "shots": [{"id": 1, "start": 0, "end": 15}],
            "contracts": [contract.to_dict()],
        }
        # Local pool has a usable-duration clip, but wrong semantics (fails contract)
        local_dir = self.root / "p4b_local"
        _make_clip(local_dir / "wrong_action.mp4", duration=2.0, color="red")

        out_dir = self.root / "p4b_out"
        review_html = out_dir / "review.html"

        # 1. Default allow_degraded=True assembles events.proposed.json with explicit warnings
        res = run_smart_workflow(
            events=events,
            asset_mode="local",
            media_roots=[str(local_dir)],
            index_path=str(out_dir / "index.json"),
            review_report_out=str(review_html),
        )
        self.assertEqual(res["status"], "ready")
        self.assertTrue(res["degraded"])
        self.assertEqual(len(res["degraded_shots"]), 1)
        self.assertEqual(len(res["contract_warnings"]), 1)

        deg = res["degraded_shots"][0]
        self.assertEqual(deg["shot_id"], 1)
        self.assertTrue(deg["reason"])
        self.assertIsInstance(deg["missing_requirements"], list)
        self.assertTrue(deg["selected_asset"])
        self.assertIsNotNone(deg["score"])

        # Present in events.proposed.json AND status MUST remain "proposed" (never auto-approved)
        proposed = res["proposed"]
        self.assertEqual(proposed["smart_workflow"]["status"], "proposed")
        self.assertIsNone(proposed["smart_workflow"]["approval_sha256"])
        self.assertEqual(proposed["degraded_shots"], res["degraded_shots"])
        self.assertEqual(proposed["contract_warnings"], res["contract_warnings"])
        self.assertTrue(proposed["shots"][0].get("degraded"))

        # Rendered prominently in visual_review.py review.html
        self.assertTrue(review_html.is_file())
        html_text = review_html.read_text(encoding="utf-8")
        self.assertIn('data-badge="degraded"', html_text)
        self.assertIn("DEGRADED / CONTRACT WARNING", html_text)
        self.assertIn("warning-box", html_text)

        # 2. remake.py MUST strictly reject the unapproved degraded proposal
        proposed_file = out_dir / "events.proposed.json"
        proposed_file.write_text(json.dumps(proposed, indent=2), encoding="utf-8")
        blocked_mp4 = out_dir / "should_not_render.mp4"
        remake_proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(REMAKE_SCRIPT), str(proposed_file), str(blocked_mp4)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertNotEqual(remake_proc.returncode, 0)
        self.assertIn("SMART_WORKFLOW_NOT_APPROVED", remake_proc.stderr)
        self.assertFalse(blocked_mp4.exists())

        # 3. approve() MUST still require explicit force_contract_override + override_reason
        decisions_no_override = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(res["candidates"]),
            "source_events_sha256": fingerprint_render_plan(events),
            "decisions": [
                {
                    "shot_id": 1,
                    "selected_candidate_id": res["candidates"]["slots"][0]["candidates"][0]["candidate_id"],
                    "confirmed": True,
                }
            ],
        }
        with self.assertRaises(MaterialDeficitError):
            approve(proposed, decisions_no_override, res["candidates"], events, res["index"])

        # 4. Low-level compose() and propose() remain strictly blocking by default
        with self.assertRaises(MaterialDeficitError):
            smart_compose.compose(events, res["index"])
        with self.assertRaises(MaterialDeficitError):
            smart_match.propose(events, res["index"])

        # 5. CLI --strict-contracts blocks as before and writes capture_task_sheet.md
        events_file = out_dir / "events_p4b.json"
        events_file.write_text(json.dumps(events, indent=2), encoding="utf-8")
        strict_out = self.root / "p4b_strict_cli"
        strict_proc = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(WORKFLOW_SCRIPT),
                "--events", str(events_file),
                "--asset-mode", "local",
                "--media-root", str(local_dir),
                "--strict-contracts",
                "--out-dir", str(strict_out),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(strict_proc.returncode, 2)
        self.assertFalse((strict_out / "events.proposed.json").exists())
        self.assertTrue((strict_out / "capture_task_sheet.md").is_file())

        # 6. CLI default (degraded allowed) writes events.proposed.json + workflow_report.json + attributions.md
        default_cli_out = self.root / "p4b_default_cli"
        default_proc = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(WORKFLOW_SCRIPT),
                "--events", str(events_file),
                "--asset-mode", "local",
                "--media-root", str(local_dir),
                "--out-dir", str(default_cli_out),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(default_proc.returncode, 0, msg=default_proc.stderr)
        self.assertTrue((default_cli_out / "events.proposed.json").is_file())
        self.assertTrue((default_cli_out / "attributions.md").is_file())
        wf_report = json.loads((default_cli_out / "workflow_report.json").read_text(encoding="utf-8"))
        self.assertTrue(wf_report["degraded"])
        self.assertEqual(len(wf_report["degraded_shots"]), 1)
        self.assertEqual(len(wf_report["contract_warnings"]), 1)

        # 7. Empty pool still blocks cleanly even with allow_degraded=True
        empty_sheet = self.root / "empty_sheet.md"
        res_empty = run_smart_workflow(
            events=events,
            asset_mode="local",
            index={"schema_version": 1, "assets": []},
            task_sheet_out=str(empty_sheet),
        )
        self.assertEqual(res_empty["status"], "blocked")
        self.assertIsNone(res_empty["proposed"])
        self.assertTrue(empty_sheet.is_file())

    def test_visual_review_html_escapes_warning_and_promoted_metadata(self) -> None:
        xss_plan = {
            "fps": 15.0,
            "shots": [
                {
                    "id": 1,
                    "start": 0,
                    "end": 15,
                    "material": str(self.clip_a),
                    "promoted_from_image": True,
                    "image_motion": {"motion_preset": '<script>alert("xss")</script>'},
                    "degraded": True,
                }
            ],
            "degraded_shots": [
                {
                    "shot_id": 1,
                    "reason": '<img src=x onerror="alert(1)">',
                    "missing_requirements": ['<b>action</b>'],
                    "selected_asset": str(self.clip_a),
                    "score": 0.25,
                }
            ],
            "contract_warnings": [
                {
                    "shot_id": 1,
                    "reason": '<img src=x onerror="alert(1)">',
                    "missing_requirements": ['<b>action</b>'],
                }
            ],
        }
        out_html = self.root / "xss_review.html"
        visual_review.generate_html_review_report(xss_plan, out_html)
        content = out_html.read_text(encoding="utf-8")
        self.assertNotIn('<script>alert("xss")</script>', content)
        self.assertNotIn('<img src=x onerror="alert(1)">', content)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", content)
        self.assertIn("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;", content)


if __name__ == "__main__":
    unittest.main()
