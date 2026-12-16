"""test_asset_sourcing.py - 素材索引、方向/标签匹配、缺口识别、自动化素材检索与三模式工作流集成测试"""

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from scripts.asset_sourcing import (
    AssetProvider,
    AssetSourcer,
    LocalCatalogProvider,
    PexelsVideoProvider,
    PixabayVideoProvider,
    SourcedAssetCandidate,
    build_search_query,
    build_shot_requirement,
    score_sourced_candidate,
)
from scripts.gap_analyzer import analyze_reference_coverage, evaluate_contract_match
from scripts.material_index import (
    build_index,
    classify_orientation,
    compute_aspect_ratio,
    load_index,
    merge_assets_into_index,
)
from scripts.shot_contract import ShotContract
from scripts.smart_match import enumerate_windows, score_candidate
from scripts.smart_reference import derive_targets
from scripts.smart_schema import fingerprint_render_plan
from scripts.smart_workflow import approve, run_smart_workflow


def _make_clip(path: str, size: str = "320x180", duration: float = 2.0, color: str = "blue") -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={size}:d={duration}:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            path,
        ],
        check=True,
    )


class _StubVideoProvider(AssetProvider):
    """确定性内存桩提供者：用于无外网环境下测试检索、去重、下载与回写索引。"""

    name = "stub_stock"

    def __init__(self, items, fail_search: bool = False):
        self._items = items
        self._fail_search = fail_search
        self.search_calls = []

    def is_available(self) -> bool:
        return True

    def search(self, query, limit: int = 5):
        self.search_calls.append(query)
        if self._fail_search:
            raise urllib.error.URLError("simulated offline network error")
        return list(self._items)[:limit]

    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        src = Path(candidate.download_url)
        dst = dest_dir / f"stub_{candidate.provider_asset_id}.mp4"
        shutil.copy2(src, dst)
        return dst


class TestAssetMatchingAndSourcing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="revideo_sourcing_")
        cls.local_dir = os.path.join(cls.tmp_dir, "local_clips")
        cls.catalog_dir = os.path.join(cls.tmp_dir, "catalog_clips")
        os.makedirs(cls.local_dir, exist_ok=True)
        os.makedirs(cls.catalog_dir, exist_ok=True)

        # 本地横屏短素材 (1.5s, 320x180 landscape) + 竖屏素材 (2.5s, 180x320 portrait)
        cls.local_landscape = os.path.join(cls.local_dir, "local_snow_mountain.mp4")
        cls.local_portrait = os.path.join(cls.local_dir, "local_portrait_clip.mp4")
        _make_clip(cls.local_landscape, size="320x180", duration=1.5, color="white")
        _make_clip(cls.local_portrait, size="180x320", duration=2.5, color="green")

        # 目录/外部模拟素材 (各 3.0s, 横屏 320x180)
        cls.cat_mountain = os.path.join(cls.catalog_dir, "snow_mountain_pan.mp4")
        cls.cat_clouds = os.path.join(cls.catalog_dir, "sea_cloud_sunrise.mp4")
        cls.cat_bamboo = os.path.join(cls.catalog_dir, "bamboo_forest_walk.mp4")
        _make_clip(cls.cat_mountain, size="320x180", duration=3.0, color="cyan")
        _make_clip(cls.cat_clouds, size="320x180", duration=3.0, color="yellow")
        _make_clip(cls.cat_bamboo, size="320x180", duration=3.0, color="olive")

        # 生成离线清单
        cls.manifest_path = os.path.join(cls.tmp_dir, "catalog_manifest.json")
        manifest = {
            "assets": [
                {
                    "id": "cat_mountain",
                    "path": cls.cat_mountain,
                    "title": "Snow Mountain Panning",
                    "tags": ["snow_mountain", "mountain", "pan_right", "scenic"],
                    "dominant_scene": "snow_mountain",
                    "subject": "player_character",
                    "action": "sheathing_sword",
                    "camera_motion": "pan_right",
                    "duration_seconds": 3.0,
                    "width": 320,
                    "height": 180,
                },
                {
                    "id": "cat_clouds",
                    "path": cls.cat_clouds,
                    "title": "Sea of Clouds Sunrise",
                    "tags": ["sea_cloud", "clouds", "sunrise", "scenic"],
                    "dominant_scene": "sea_cloud",
                    "subject": "scenery_empty",
                    "action": "static",
                    "camera_motion": "static",
                    "duration_seconds": 3.0,
                    "width": 320,
                    "height": 180,
                },
                {
                    "id": "cat_bamboo",
                    "path": cls.cat_bamboo,
                    "title": "Bamboo Forest Walk",
                    "tags": ["bamboo_forest", "forest", "walking_right"],
                    "dominant_scene": "bamboo_forest",
                    "subject": "player_character",
                    "action": "walking_right",
                    "camera_motion": "pan_right",
                    "duration_seconds": 3.0,
                    "width": 320,
                    "height": 180,
                },
            ]
        }
        Path(cls.manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_index_extracts_dimensions_orientation_and_merges_atomically(self):
        self.assertEqual(classify_orientation(1920, 1080), "landscape")
        self.assertEqual(classify_orientation(1080, 1920), "portrait")
        self.assertEqual(classify_orientation(1080, 1080), "square")
        self.assertEqual(classify_orientation(None, 1080), "unknown")
        self.assertAlmostEqual(compute_aspect_ratio(320, 180), 1.7778, places=4)

        idx_path = os.path.join(self.tmp_dir, "dim_index.json")
        idx = build_index([self.local_dir], idx_path)
        by_path = {a["path"]: a for a in idx["assets"]}
        self.assertEqual(by_path[str(Path(self.local_landscape).resolve())]["orientation"], "landscape")
        self.assertEqual(by_path[str(Path(self.local_portrait).resolve())]["orientation"], "portrait")
        self.assertEqual(by_path[str(Path(self.local_landscape).resolve())]["width"], 320)
        self.assertEqual(by_path[str(Path(self.local_landscape).resolve())]["height"], 180)

        merged = merge_assets_into_index(
            idx,
            [{"asset_id": "new1", "path": "/tmp/fake_sourced.mp4", "source_origin": "sourced", "valid": True}],
            index_path=idx_path,
        )
        self.assertEqual(len(merged["assets"]), len(idx["assets"]) + 1)
        reloaded = load_index(idx_path)
        self.assertEqual(len(reloaded["assets"]), len(merged["assets"]))

    def test_score_candidate_orientation_tags_and_custom_weights(self):
        target = {
            "target_energy": 0.4,
            "role": "ambient",
            "target_orientation": "landscape",
            "target_aspect_ratio": 1.7778,
            "target_scene": "snow_mountain",
            "visual_tags": ["snow", "mountain"],
        }
        cand_good = {
            "orientation": "landscape",
            "aspect_ratio": 1.7778,
            "features": {
                "motion_intensity": 0.4,
                "motion_direction": "static",
                "dominant_scene": "snow_mountain",
                "scene_tags": ["snow_mountain", "snow", "mountain"],
                "visual_tags": ["snow", "mountain"],
            },
        }
        cand_bad_orient = {
            "orientation": "portrait",
            "aspect_ratio": 0.5625,
            "features": {
                "motion_intensity": 0.4,
                "motion_direction": "static",
                "dominant_scene": "snow_mountain",
                "scene_tags": ["snow_mountain", "snow", "mountain"],
                "visual_tags": ["snow", "mountain"],
            },
        }
        s_good = score_candidate(target, cand_good)
        s_bad = score_candidate(target, cand_bad_orient)
        self.assertGreater(s_good, s_bad)
        self.assertIn("orientation_match", cand_good["reason_codes"])
        self.assertIn("visual_tag_match", cand_good["reason_codes"])
        self.assertIn("orientation_mismatch", cand_bad_orient["reason_codes"])

        # 验证显式自定义 weights 生效
        w_score_good = score_candidate(target, cand_good, weights={"orientation": 1.0})
        w_score_bad = score_candidate(target, cand_bad_orient, weights={"orientation": 1.0})
        self.assertGreater(w_score_good - w_score_bad, 0.5)

    def test_derive_targets_and_contract_orientation_mismatch(self):
        events = {
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 60,
            "size": [1920, 1080],
            "shots": [
                {"id": 1, "start": 0, "end": 30, "target_scene": "snow_mountain", "visual_tags": ["winter"]},
                {"id": 2, "start": 30, "end": 60, "role": "highlight", "target_energy": 0.8},
            ],
        }
        targets = derive_targets(events)
        self.assertEqual(len(targets), 2)
        self.assertEqual(targets[0]["target_orientation"], "landscape")
        self.assertAlmostEqual(targets[0]["duration_seconds"], 1.0, places=3)
        self.assertEqual(targets[0]["visual_tags"], ["winter"])

        c = ShotContract(
            id=1, start_frame=0, end_frame=30, duration_frames=30, duration_seconds=1.0,
            subject="scenery_empty", action="static", camera_motion="static",
            scene_type="snow_mountain", visual_style={"orientation": "landscape"},
        )
        portrait_asset = {
            "valid": True, "duration_seconds": 3.0, "orientation": "portrait",
            "features": {"subject": "scenery_empty", "action": "static", "dominant_scene": "snow_mountain"},
        }
        ev = evaluate_contract_match(portrait_asset, c)
        self.assertEqual(ev["status"], "GAP")
        self.assertIn("画面方向不符", ev["mismatches"])

    def test_requirement_and_query_generation(self):
        events = {"fps": 30.0, "fps_str": "30/1", "size": [1080, 1920], "shots": []}
        c = ShotContract(
            id=2, start_frame=30, end_frame=90, duration_frames=60, duration_seconds=2.0,
            subject="player_character", action="sheathing_sword", camera_motion="pan_right",
            scene_type="snow_mountain", framing="medium_shot",
        )
        req = build_shot_requirement({"id": 2, "start": 30, "end": 90, "visual_tags": ["cinematic"]}, contract=c, events=events)
        self.assertEqual(req.orientation, "portrait")
        self.assertEqual(req.duration_seconds, 2.0)
        q = build_search_query(req)
        self.assertIn("snow", q.keywords)
        self.assertIn("mountain", q.keywords)
        self.assertIn("sword", q.keywords)
        self.assertEqual(q.orientation, "portrait")

    def test_pexels_and_pixabay_providers_mocked_and_missing_keys(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(PexelsVideoProvider().is_available())
            self.assertFalse(PixabayVideoProvider().is_available())

        pexels = PexelsVideoProvider(api_key="test-key")
        self.assertTrue(pexels.is_available())
        fake_pexels_resp = json.dumps({
            "videos": [{
                "id": 101,
                "duration": 5,
                "width": 1280,
                "height": 720,
                "url": "https://www.pexels.com/video/101/",
                "user": {"name": "Alice"},
                "video_files": [
                    {"file_type": "video/mp4", "width": 1280, "height": 720, "fps": 30, "link": "https://cdn.example/v101.mp4"}
                ],
            }]
        }).encode("utf-8")

        class _FakeHTTPResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        req = build_shot_requirement({"id": 1, "start": 0, "end": 30, "target_scene": "snow_mountain"})
        q = build_search_query(req)
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(fake_pexels_resp)):
            cands = pexels.search(q, limit=3)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].provider, "pexels")
        self.assertEqual(cands[0].orientation, "landscape")

        pixabay = PixabayVideoProvider(api_key="test-key")
        fake_pixabay_resp = json.dumps({
            "hits": [{
                "id": 202,
                "duration": 6,
                "tags": "snow, mountain, winter",
                "user": "Bob",
                "pageURL": "https://pixabay.com/videos/202/",
                "videos": {
                    "medium": {"url": "https://cdn.example/p202.mp4", "width": 1280, "height": 720}
                },
            }]
        }).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(fake_pixabay_resp)):
            p_cands = pixabay.search(q, limit=3)
        self.assertEqual(len(p_cands), 1)
        self.assertEqual(p_cands[0].provider, "pixabay")
        self.assertIn("snow", p_cands[0].tags)

    def test_exact_duration_stock_clips_accepted_and_scored(self):
        class _FakeHTTPResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        # 3.0s 镜头 (90 frames @ 30fps)
        events = {"fps": 30.0, "fps_str": "30/1", "size": [1280, 720], "shots": []}
        req = build_shot_requirement(
            {"id": 1, "start": 0, "end": 90, "target_scene": "snow_mountain"},
            events=events,
        )
        self.assertEqual(req.duration_seconds, 3.0)
        self.assertEqual(req.min_duration_seconds, 3.0)
        q = build_search_query(req)
        self.assertEqual(q.min_duration, 3.0)

        # Pexels: 包含 3.0s 精确时长素材与 2.5s 过短素材
        pexels = PexelsVideoProvider(api_key="test-key")
        fake_pexels_resp = json.dumps({
            "videos": [
                {
                    "id": 301,
                    "duration": 2.5,
                    "width": 1280,
                    "height": 720,
                    "url": "https://www.pexels.com/video/301/",
                    "user": {"name": "TooShort"},
                    "video_files": [
                        {"file_type": "video/mp4", "width": 1280, "height": 720, "fps": 30, "link": "https://cdn.example/v301.mp4"}
                    ],
                },
                {
                    "id": 302,
                    "duration": 3,
                    "width": 1280,
                    "height": 720,
                    "url": "https://www.pexels.com/video/302/",
                    "user": {"name": "ExactDur"},
                    "video_files": [
                        {"file_type": "video/mp4", "width": 1280, "height": 720, "fps": 30, "link": "https://cdn.example/v302.mp4"}
                    ],
                },
            ]
        }).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(fake_pexels_resp)):
            pexels_cands = pexels.search(q, limit=5)
        self.assertEqual([c.provider_asset_id for c in pexels_cands], ["302"])
        self.assertGreater(score_sourced_candidate(req, pexels_cands[0]), 0.8)

        # Pixabay: 包含 3.0s 精确时长素材与 2.0s 过短素材
        pixabay = PixabayVideoProvider(api_key="test-key")
        fake_pixabay_resp = json.dumps({
            "hits": [
                {
                    "id": 401,
                    "duration": 2,
                    "tags": "snow, mountain",
                    "user": "TooShort",
                    "pageURL": "https://pixabay.com/videos/401/",
                    "videos": {
                        "medium": {"url": "https://cdn.example/p401.mp4", "width": 1280, "height": 720}
                    },
                },
                {
                    "id": 402,
                    "duration": 3,
                    "tags": "snow, mountain",
                    "user": "ExactDur",
                    "pageURL": "https://pixabay.com/videos/402/",
                    "videos": {
                        "medium": {"url": "https://cdn.example/p402.mp4", "width": 1280, "height": 720}
                    },
                },
            ]
        }).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(fake_pixabay_resp)):
            pixabay_cands = pixabay.search(q, limit=5)
        self.assertEqual([c.provider_asset_id for c in pixabay_cands], ["402"])
        self.assertGreater(score_sourced_candidate(req, pixabay_cands[0]), 0.8)

        # score_sourced_candidate 仍拒绝严格短于 shot 时长的素材
        short_cand = SourcedAssetCandidate(
            provider="pexels",
            provider_asset_id="short",
            title="snow mountain",
            download_url="https://cdn.example/short.mp4",
            duration_seconds=2.95,
            width=1280,
            height=720,
            orientation="landscape",
            tags=["snow", "mountain"],
        )
        self.assertEqual(score_sourced_candidate(req, short_cand), 0.0)

    def test_offline_and_network_error_fallback(self):
        events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 60, "size": [320, 180],
            "shots": [{"id": 1, "start": 0, "end": 60, "target_scene": "sea_cloud"}],
        }
        empty_idx = {"schema_version": 1, "assets": []}
        gap_report = analyze_reference_coverage(events, empty_idx)
        self.assertEqual(gap_report["status"], "BLOCKED")

        # 1. 无 API Key / 离线模式优雅回退并导出 sourcing_plan.json
        plan_file = os.path.join(self.tmp_dir, "offline_plan.json")
        sourcer = AssetSourcer(providers=[], download_dir=os.path.join(self.tmp_dir, "dl_off"), offline=True)
        updated_idx, report = sourcer.source_for_gaps(gap_report, events, empty_idx, sourcing_plan_out=plan_file)
        self.assertEqual(report["status"], "offline_fallback")
        self.assertEqual(report["unresolved_count"], 1)
        self.assertEqual(len(updated_idx["assets"]), 0)
        self.assertTrue(os.path.isfile(plan_file))

        # 2. 网络异常优雅降级
        failing_provider = _StubVideoProvider(items=[], fail_search=True)
        sourcer_err = AssetSourcer(providers=[failing_provider], download_dir=os.path.join(self.tmp_dir, "dl_err"))
        _, err_report = sourcer_err.source_for_gaps(gap_report, events, empty_idx)
        self.assertEqual(err_report["status"], "offline_fallback")
        self.assertIn("URLError", err_report["results"][0]["error"])

    def test_workflow_local_only_mode(self):
        events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 60, "size": [320, 180],
            "shots": [
                {"id": 1, "start": 0, "end": 30, "target_energy": 0.1},
                {"id": 2, "start": 30, "end": 60, "target_energy": 0.1},
            ],
        }
        # 1. 本地素材足够时（1.5s >= 1.0s）顺利产出 proposed
        res_ok = run_smart_workflow(
            events=events,
            asset_mode="local",
            media_roots=[self.local_dir],
            index_path=os.path.join(self.tmp_dir, "local_ok_idx.json"),
            min_match_score=0.50,
        )
        self.assertEqual(res_ok["status"], "ready")
        self.assertIsNone(res_ok["sourcing_report"])
        self.assertEqual(res_ok["proposed"]["smart_workflow"]["status"], "proposed")
        self.assertIsNone(res_ok["proposed"]["smart_workflow"]["approval_sha256"])

        # 2. 本地素材不足（镜头 2 要求 4.0s，本地最长 2.5s）在 local 模式下阻断且不触发外部检索
        long_events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 150, "size": [320, 180],
            "shots": [
                {"id": 1, "start": 0, "end": 30},
                {"id": 2, "start": 30, "end": 150},
            ],
        }
        res_blocked = run_smart_workflow(
            events=long_events,
            asset_mode="local",
            media_roots=[self.local_dir],
            index_path=os.path.join(self.tmp_dir, "local_blk_idx.json"),
        )
        self.assertEqual(res_blocked["status"], "blocked")
        self.assertIsNone(res_blocked["sourcing_report"])
        self.assertEqual(res_blocked["final_gaps"]["gap_count"], 1)

    def test_workflow_hybrid_mode_fills_gaps_and_approves(self):
        # 镜头 1 需 1.0s（本地 1.5s 横屏素材可满足）；镜头 2 需 2.2s（本地横屏仅 1.5s，竖屏方向不符，触发自动检索补缺）
        events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 96, "size": [320, 180],
            "shots": [
                {"id": 1, "start": 0, "end": 30, "target_energy": 0.1},
                {"id": 2, "start": 30, "end": 96, "target_scene": "sea_cloud", "target_energy": 0.1},
            ],
        }
        hybrid_idx = os.path.join(self.tmp_dir, "hybrid_idx.json")
        hybrid_dl = os.path.join(self.tmp_dir, "hybrid_dl")
        provider = LocalCatalogProvider(catalog_manifest=self.manifest_path)

        res = run_smart_workflow(
            events=events,
            asset_mode="hybrid",
            media_roots=[self.local_dir],
            index_path=hybrid_idx,
            download_dir=hybrid_dl,
            providers=[provider],
            min_match_score=0.72,
        )
        self.assertEqual(res["status"], "ready")
        self.assertEqual(res["initial_gaps"]["gap_count"], 1)
        self.assertEqual(res["sourcing_report"]["sourced_count"], 1)
        self.assertEqual(res["final_gaps"]["gap_count"], 0)
        # 验证新素材已回写到本地索引并带 provenance
        sourced_assets = [a for a in res["index"]["assets"] if a.get("source_origin") == "sourced"]
        self.assertEqual(len(sourced_assets), 1)
        self.assertEqual(sourced_assets[0]["sourcing"]["provider"], "local_catalog")

        # 验证 proposed -> approve 审批门禁完全通畅
        candidates = res["candidates"]
        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(candidates),
            "source_events_sha256": fingerprint_render_plan(events),
            "decisions": [
                {
                    "shot_id": slot["shot_id"],
                    "selected_candidate_id": slot["candidates"][0]["candidate_id"],
                    "confirmed": True,
                }
                for slot in candidates["slots"]
            ],
        }
        approved = approve(res["proposed"], decisions, candidates, events, res["index"])
        self.assertEqual(approved["smart_workflow"]["status"], "approved")

    def test_workflow_hybrid_persists_sourced_assets_when_index_path_is_none(self):
        events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 96, "size": [320, 180],
            "shots": [
                {"id": 1, "start": 0, "end": 30, "target_energy": 0.1},
                {"id": 2, "start": 30, "end": 96, "target_scene": "sea_cloud", "target_energy": 0.1},
            ],
        }
        hybrid_dl = os.path.join(self.tmp_dir, "hybrid_default_idx_dl")
        provider = LocalCatalogProvider(catalog_manifest=self.manifest_path)

        res = run_smart_workflow(
            events=events,
            asset_mode="hybrid",
            media_roots=[self.local_dir],
            index_path=None,
            download_dir=hybrid_dl,
            providers=[provider],
            min_match_score=0.72,
        )
        self.assertEqual(res["status"], "ready")
        self.assertEqual(res["sourcing_report"]["sourced_count"], 1)

        expected_idx_path = os.path.join(hybrid_dl, "material_index.json")
        self.assertTrue(os.path.isfile(expected_idx_path))
        persisted = load_index(expected_idx_path)
        sourced_persisted = [a for a in persisted["assets"] if a.get("source_origin") == "sourced"]
        self.assertEqual(len(sourced_persisted), 1)
        self.assertEqual(len(persisted["assets"]), len(res["index"]["assets"]))

    def test_workflow_sourced_only_mode_without_local_pool_and_compose(self):
        # 完全不提供本地素材目录，自动为全部 2 个契约镜头检索不同素材并通过 compose 波束搜索与 approve
        c1 = ShotContract(
            id=1, start_frame=0, end_frame=30, duration_frames=30, duration_seconds=1.0,
            subject="player_character", action="sheathing_sword", camera_motion="pan_right",
            scene_type="snow_mountain",
        )
        c2 = ShotContract(
            id=2, start_frame=30, end_frame=60, duration_frames=30, duration_seconds=1.0,
            subject="scenery_empty", action="static", camera_motion="static",
            scene_type="sea_cloud",
        )
        events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 60, "size": [320, 180],
            "shots": [
                {"id": 1, "start": 0, "end": 30},
                {"id": 2, "start": 30, "end": 60},
            ],
            "contracts": [c1.to_dict(), c2.to_dict()],
        }
        sourced_idx = os.path.join(self.tmp_dir, "sourced_idx.json")
        sourced_dl = os.path.join(self.tmp_dir, "sourced_dl")
        provider = LocalCatalogProvider(catalog_manifest=self.manifest_path)

        res = run_smart_workflow(
            events=events,
            asset_mode="sourced",
            media_roots=None,
            index_path=sourced_idx,
            download_dir=sourced_dl,
            providers=[provider],
            auto_verify_sourced=True,
            use_compose=True,
        )
        self.assertEqual(res["status"], "ready")
        self.assertEqual(res["initial_gaps"]["gap_count"], 2)
        self.assertEqual(res["sourcing_report"]["sourced_count"], 2)
        self.assertEqual(res["final_gaps"]["status"], "PASSED")
        # 两个镜头应选用不同的自动获取素材
        mats = [s["material"] for s in res["proposed"]["shots"]]
        self.assertEqual(len(set(mats)), 2)
        self.assertEqual(res["proposed"]["contract_audit"]["status"], "PASSED")

        candidates = res["candidates"]
        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(candidates),
            "source_events_sha256": fingerprint_render_plan(events),
            "decisions": [
                {
                    "shot_id": s["id"],
                    "selected_candidate_id": s["selection"]["candidate_id"],
                    "confirmed": True,
                }
                for s in res["proposed"]["shots"]
            ],
        }
        approved = approve(res["proposed"], decisions, candidates, events, res["index"])
        self.assertEqual(approved["smart_workflow"]["status"], "approved")

    def test_smart_workflow_cli_sourced_and_offline(self):
        events_file = os.path.join(self.tmp_dir, "cli_events.json")
        events = {
            "mode": "reference", "fps": 30.0, "fps_str": "30/1", "frames": 60, "size": [320, 180],
            "shots": [
                {"id": 1, "start": 0, "end": 30, "target_scene": "snow_mountain"},
                {"id": 2, "start": 30, "end": 60, "target_scene": "sea_cloud"},
            ],
        }
        Path(events_file).write_text(json.dumps(events, indent=2), encoding="utf-8")

        workflow_script = str(Path(__file__).resolve().parent.parent / "scripts" / "smart_workflow.py")
        out_sourced = os.path.join(self.tmp_dir, "cli_out_sourced")
        proc = subprocess.run(
            [
                sys.executable, "-X", "utf8", workflow_script,
                "--events", events_file,
                "--asset-mode", "sourced",
                "--catalog-manifest", self.manifest_path,
                "--compose",
                "--out-dir", out_sourced,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"CLI failed: {proc.stderr}")
        self.assertTrue(os.path.isfile(os.path.join(out_sourced, "events.proposed.json")))
        self.assertTrue(os.path.isfile(os.path.join(out_sourced, "workflow_report.json")))

        # 离线无 catalog 应以退出码 2 优雅返回并产出 sourcing_plan.json
        out_offline = os.path.join(self.tmp_dir, "cli_out_offline")
        proc_off = subprocess.run(
            [
                sys.executable, "-X", "utf8", workflow_script,
                "--events", events_file,
                "--asset-mode", "sourced",
                "--offline",
                "--out-dir", out_offline,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(proc_off.returncode, 2)
        self.assertTrue(os.path.isfile(os.path.join(out_offline, "sourcing_plan.json")))


if __name__ == "__main__":
    unittest.main()
