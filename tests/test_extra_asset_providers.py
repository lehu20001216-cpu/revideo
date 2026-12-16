"""Hermetic unit tests for scripts/extra_asset_providers.py (zero network calls)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts.extra_asset_providers import (
    AssetProvider,
    ImageToClipFallbackOrchestrator,
    LocalImageCatalogProvider,
    MediaCandidate,
    OpenverseProvider,
    ShotRequirement,
    UnsplashProvider,
    WikimediaCommonsProvider,
    main as providers_main,
)
from scripts.shot_contract import ShotContract


def _write_test_image(path: Path, width: int, height: int, color=(80, 140, 210)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.circle(img, (width // 2, height // 2), min(width, height) // 4, (255, 255, 255), -1)
    cv2.imwrite(str(path), img)


def _encode_png_bytes(width: int = 320, height: int = 180) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = 60
    img[:, :, 2] = 200
    cv2.rectangle(img, (width // 3, height // 3), (2 * width // 3, 2 * height // 3), (255, 255, 255), -1)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG")
    return buf.tobytes()


class TestMediaCandidateAndProtocol(unittest.TestCase):
    def test_media_candidate_roundtrip(self):
        cand = MediaCandidate(
            provider="openverse",
            asset_id="ov-123",
            title="Snow Mountain Sunrise",
            media_type="image",
            url="https://example.org/snow.jpg",
            preview_url="https://example.org/snow_thumb.jpg",
            width=1920,
            height=1080,
            duration_s=None,
            tags=["snow", "mountain"],
            license="CC BY 4.0",
            attribution="Alice",
            local_path=None,
        )
        restored = MediaCandidate.from_dict(cand.to_dict())
        self.assertEqual(restored, cand)

    def test_providers_satisfy_asset_provider_protocol(self):
        def noop_fetcher(url, headers):
            return {}
        self.assertIsInstance(WikimediaCommonsProvider(http_fetcher=noop_fetcher), AssetProvider)
        self.assertIsInstance(UnsplashProvider(access_key="k", http_fetcher=noop_fetcher), AssetProvider)
        self.assertIsInstance(OpenverseProvider(http_fetcher=noop_fetcher), AssetProvider)
        self.assertIsInstance(LocalImageCatalogProvider("."), AssetProvider)


class TestExternalProvidersHermetic(unittest.TestCase):
    def test_wikimedia_commons_provider_parses_image_and_video(self):
        captured = {}

        def fake_fetcher(url, headers):
            captured["url"] = url
            captured["headers"] = headers
            return {
                "query": {
                    "pages": {
                        "101": {
                            "pageid": 101,
                            "index": 1,
                            "title": "File:Alps_Peak.jpg",
                            "imageinfo": [
                                {
                                    "url": "https://upload.wikimedia.org/Alps_Peak.jpg",
                                    "thumburl": "https://upload.wikimedia.org/thumb/Alps_Peak.jpg",
                                    "width": 2048,
                                    "height": 1152,
                                    "mime": "image/jpeg",
                                    "mediatype": "BITMAP",
                                    "extmetadata": {
                                        "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                        "Artist": {"value": '<a href="#">Jane Doe</a>'},
                                        "Categories": {"value": "Alps|Mountains|Snow"},
                                    },
                                }
                            ],
                        },
                        "102": {
                            "pageid": 102,
                            "index": 2,
                            "title": "File:Alps_Flyover.webm",
                            "imageinfo": [
                                {
                                    "url": "https://upload.wikimedia.org/Alps_Flyover.webm",
                                    "thumburl": "https://upload.wikimedia.org/thumb/Alps_Flyover.jpg",
                                    "width": 1920,
                                    "height": 1080,
                                    "duration": 6.5,
                                    "mime": "video/webm",
                                    "mediatype": "VIDEO",
                                    "extmetadata": {
                                        "LicenseShortName": {"value": "CC0"},
                                        "Artist": {"value": "John Smith"},
                                    },
                                }
                            ],
                        },
                    }
                }
            }

        provider = WikimediaCommonsProvider(http_fetcher=fake_fetcher)
        all_items = provider.search("alps snow", limit=5)
        self.assertEqual(len(all_items), 2)
        self.assertIn("action=query", captured["url"])
        self.assertIn("generator=search", captured["url"])

        img_cand, vid_cand = all_items
        self.assertEqual(img_cand.provider, "wikimedia_commons")
        self.assertEqual(img_cand.media_type, "image")
        self.assertEqual(img_cand.title, "Alps_Peak.jpg")
        self.assertEqual(img_cand.license, "CC BY-SA 4.0")
        self.assertEqual(img_cand.attribution, "Jane Doe")
        self.assertEqual(img_cand.tags, ["Alps", "Mountains", "Snow"])

        self.assertEqual(vid_cand.media_type, "video")
        self.assertAlmostEqual(vid_cand.duration_s, 6.5)

        only_videos = provider.search("alps snow", media_type="video", limit=5)
        self.assertEqual([c.asset_id for c in only_videos], ["102"])

    def test_unsplash_provider_unconfigured_returns_empty_gracefully(self):
        called = False

        def should_not_call(url, headers):
            nonlocal called
            called = True
            return {}

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UNSPLASH_ACCESS_KEY", None)
            provider = UnsplashProvider(http_fetcher=should_not_call)
            self.assertFalse(provider.is_configured)
            results = provider.search("bamboo forest")
            self.assertEqual(results, [])
            self.assertFalse(called)
            self.assertIsNotNone(provider.last_error)

    def test_unsplash_provider_configured_sends_auth_and_parses_results(self):
        captured = {}

        def fake_fetcher(url, headers):
            captured["url"] = url
            captured["headers"] = headers
            return json.dumps(
                {
                    "results": [
                        {
                            "id": "u-99",
                            "description": "Misty Bamboo Forest",
                            "width": 3000,
                            "height": 2000,
                            "urls": {
                                "regular": "https://images.unsplash.com/photo-99",
                                "small": "https://images.unsplash.com/photo-99-small",
                            },
                            "user": {"name": "Kai Lin"},
                            "tags": [{"title": "bamboo"}, {"title": "forest"}],
                        }
                    ]
                }
            ).encode("utf-8")

        provider = UnsplashProvider(access_key="secret-test-key", http_fetcher=fake_fetcher)
        self.assertTrue(provider.is_configured)
        # Video queries short-circuit to empty list cleanly.
        self.assertEqual(provider.search("bamboo", media_type="video"), [])

        items = provider.search("bamboo", media_type="image", limit=3, orientation="landscape")
        self.assertEqual(len(items), 1)
        self.assertEqual(captured["headers"]["Authorization"], "Client-ID secret-test-key")
        self.assertIn("orientation=landscape", captured["url"])
        self.assertEqual(items[0].asset_id, "u-99")
        self.assertEqual(items[0].tags, ["bamboo", "forest"])
        self.assertEqual(items[0].attribution, "Photo by Kai Lin on Unsplash")

    def test_openverse_provider_parses_cc_images(self):
        def fake_fetcher(url, headers):
            self.assertIn("api.openverse.org/v1/images", url)
            return {
                "results": [
                    {
                        "id": "ov-42",
                        "title": "Old Watermill",
                        "url": "https://openverse.example/watermill.jpg",
                        "thumbnail": "https://openverse.example/watermill_t.jpg",
                        "width": 1600,
                        "height": 900,
                        "license": "by",
                        "license_version": "4.0",
                        "creator": "M. River",
                        "tags": [{"name": "watermill"}, {"name": "river"}],
                    }
                ]
            }

        provider = OpenverseProvider(http_fetcher=fake_fetcher)
        self.assertEqual(provider.search("watermill", media_type="video"), [])
        items = provider.search("watermill", limit=5)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].license, "CC BY 4.0")
        self.assertEqual(items[0].attribution, "M. River")
        self.assertEqual(items[0].tags, ["watermill", "river"])


class TestLocalImageCatalogAndOrchestrator(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.img_dir = self.root / "stills"
        self.out_dir = self.root / "rendered"

        _write_test_image(self.img_dir / "scenic" / "snow_mountain_wide.png", 640, 360)
        (self.img_dir / "scenic" / "snow_mountain_wide.json").write_text(
            json.dumps({
                "title": "Snowy Alpine Ridge",
                "tags": ["winter", "peak", "cinematic"],
                "license": "CC0",
                "attribution": "Local Studio",
            }),
            encoding="utf-8",
        )
        _write_test_image(self.img_dir / "portraits" / "hero_portrait.png", 240, 400)
        _write_test_image(self.img_dir / "scenic" / "small_snow_thumb.png", 120, 80)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_local_catalog_indexes_and_filters_by_query_tags_and_dimensions(self):
        provider = LocalImageCatalogProvider(self.img_dir)
        self.assertEqual(len(provider.catalog), 3)

        # Query matching filename + sidecar tags; higher-res match ranks first.
        snow_hits = provider.search("snow mountain", limit=5)
        self.assertGreaterEqual(len(snow_hits), 1)
        self.assertEqual(snow_hits[0].title, "Snowy Alpine Ridge")
        self.assertEqual(snow_hits[0].width, 640)
        self.assertEqual(snow_hits[0].height, 360)
        self.assertIn("winter", snow_hits[0].tags)

        # Dimension & orientation filters.
        hi_res = provider.search("snow", min_width=400, min_height=200)
        self.assertEqual(len(hi_res), 1)
        portraits = provider.search("", orientation="portrait")
        self.assertEqual(len(portraits), 1)
        self.assertEqual(portraits[0].title, "hero_portrait")
        self.assertEqual(provider.search("snow", media_type="video"), [])

    def test_orchestrator_prefers_video_when_available(self):
        class FakeVideoProvider:
            name = "fake_video"

            def search(self, query, *, media_type=None, limit=10, **kwargs):
                if media_type == "video":
                    return [
                        MediaCandidate(
                            provider=self.name,
                            asset_id="v1",
                            title="Snow Flyover",
                            media_type="video",
                            url="https://example.org/flyover.mp4",
                            width=1280,
                            height=720,
                            duration_s=5.0,
                        )
                    ]
                return []

        local_provider = LocalImageCatalogProvider(self.img_dir)
        orch = ImageToClipFallbackOrchestrator(
            [FakeVideoProvider(), local_provider],
            output_dir=self.out_dir,
        )
        res = orch.fulfill_shot(ShotRequirement(query="snow mountain", duration_s=3.0))
        self.assertEqual(res.status, "video_matched")
        self.assertFalse(res.promoted_from_image)
        self.assertEqual(res.clip_path, "https://example.org/flyover.mp4")
        self.assertIsNone(res.motion_result)

    def test_orchestrator_promotes_local_image_to_ken_burns_clip(self):
        class FailingProvider:
            name = "flaky"

            def search(self, query, *, media_type=None, limit=10, **kwargs):
                raise RuntimeError("simulated outage")

        local_provider = LocalImageCatalogProvider(self.img_dir)
        orch = ImageToClipFallbackOrchestrator(
            [FailingProvider(), local_provider],
            output_dir=self.out_dir,
        )
        contract = ShotContract(
            id=7,
            start_frame=0,
            end_frame=15,
            duration_frames=15,
            duration_seconds=0.5,
            subject="scenery_empty",
            action="static",
            camera_motion="push_in",
            scene_type="snow_mountain",
        )
        res = orch.fulfill_shot(contract)
        self.assertEqual(res.status, "image_promoted")
        self.assertTrue(res.promoted_from_image)
        self.assertIsNotNone(res.clip_path)
        self.assertTrue(Path(res.clip_path).exists())
        self.assertEqual(res.motion_result.resolved_preset, "zoom_in")
        self.assertGreater(len(res.errors), 0)  # Recorded flaky provider error gracefully

        # Verify the synthesized MP4 is actually readable by OpenCV.
        cap = cv2.VideoCapture(res.clip_path)
        self.assertTrue(cap.isOpened())
        count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
        cap.release()
        self.assertEqual(count, 15)

    def test_orchestrator_downloads_remote_image_and_promotes_to_clip(self):
        png_bytes = _encode_png_bytes(320, 180)

        def fake_api_fetcher(url, headers):
            return {
                "results": [
                    {
                        "id": "ov-remote-1",
                        "title": "Bamboo Mist",
                        "url": "https://cdn.example.org/bamboo.png",
                        "thumbnail": "https://cdn.example.org/bamboo_t.png",
                        "width": 320,
                        "height": 180,
                        "license": "cc0",
                        "license_version": "1.0",
                        "creator": "Tester",
                    }
                ]
            }

        def fake_download_fetcher(url, headers):
            self.assertEqual(url, "https://cdn.example.org/bamboo.png")
            return png_bytes

        openverse = OpenverseProvider(http_fetcher=fake_api_fetcher)
        orch = ImageToClipFallbackOrchestrator(
            [openverse],
            output_dir=self.out_dir,
            http_fetcher=fake_download_fetcher,
        )
        res = orch.fulfill_shot(
            {
                "query": "bamboo",
                "duration_s": 0.4,
                "fps": 10.0,
                "width": 160,
                "height": 90,
                "preset": "pan_right",
            }
        )
        self.assertEqual(res.status, "image_promoted")
        self.assertTrue(res.promoted_from_image)
        self.assertTrue(Path(res.clip_path).exists())
        self.assertTrue(Path(res.candidate.local_path).exists())
        self.assertEqual(res.motion_result.frame_count, 4)

    def test_orchestrator_returns_not_found_when_no_candidates_match(self):
        local_provider = LocalImageCatalogProvider(self.img_dir)
        orch = ImageToClipFallbackOrchestrator([local_provider], output_dir=self.out_dir)
        res = orch.fulfill_shot(ShotRequirement(query="underwater_volcano_nonexistent"))
        self.assertEqual(res.status, "not_found")
        self.assertIsNone(res.clip_path)
        self.assertFalse(res.promoted_from_image)

    def test_cli_search_and_fallback_with_local_provider(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = providers_main([
                "search",
                "--query",
                "snow",
                "--provider",
                "local",
                "--local-dir",
                str(self.img_dir),
                "--json",
            ])
        self.assertEqual(code, 0)
        items = json.loads(buf.getvalue())
        self.assertGreaterEqual(len(items), 1)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            code2 = providers_main([
                "fallback",
                "--query",
                "snow mountain",
                "--provider",
                "local",
                "--local-dir",
                str(self.img_dir),
                "--output-dir",
                str(self.out_dir),
                "--duration",
                "0.3",
                "--fps",
                "10",
                "--size",
                "160x90",
                "--json",
            ])
        self.assertEqual(code2, 0)
        payload = json.loads(buf2.getvalue())
        self.assertEqual(payload["status"], "image_promoted")
        self.assertTrue(Path(payload["clip_path"]).exists())


if __name__ == "__main__":
    unittest.main()
