"""Hermetic unit tests for scripts/visual_tagger.py using synthetic media."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts import visual_tagger
from scripts.visual_tagger import (
    FRAMING_CLASSES,
    MOTION_LEVELS,
    analyze_color_palette,
    classify_color_mood,
    classify_framing,
    compute_image_stats,
    compute_motion,
    deduplicate_tags,
    enrich_material_index,
    normalize_tag,
    tag_directory,
    tag_media,
)


def _save_rgb_png(path: str, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(path, bgr)
    if not ok:
        raise RuntimeError(f"Failed to write synthetic image: {path}")


def _make_video_from_frames(path: str, frames_rgb: list[np.ndarray], fps: float = 10.0) -> None:
    """Create a synthetic MP4 video using ffmpeg piped raw RGB24 (hermetic & portable)."""
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        path,
    ]
    raw_bytes = b"".join(f.astype(np.uint8).tobytes() for f in frames_rgb)
    subprocess.run(cmd, input=raw_bytes, check=True)


class TestVisualTagger(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.mkdtemp(prefix="revideo_visual_tagger_test_")

        # 1. Warm vibrant landscape image (320x180)
        warm = np.zeros((180, 320, 3), dtype=np.uint8)
        warm[:, :] = (230, 95, 30)
        cls.warm_img = os.path.join(cls.tmp_dir, "warm_landscape.png")
        _save_rgb_png(cls.warm_img, warm)

        # 2. Cool vibrant portrait image (180x320)
        cool = np.zeros((320, 180, 3), dtype=np.uint8)
        cool[:, :] = (25, 110, 225)
        cls.cool_img = os.path.join(cls.tmp_dir, "cool_portrait.png")
        _save_rgb_png(cls.cool_img, cool)

        # 3. Neutral muted square image (200x200)
        neutral = np.full((200, 200, 3), 128, dtype=np.uint8)
        cls.neutral_img = os.path.join(cls.tmp_dir, "neutral_square.png")
        _save_rgb_png(cls.neutral_img, neutral)

        # 4. Dark low-key image
        dark = np.full((120, 160, 3), 18, dtype=np.uint8)
        cls.dark_img = os.path.join(cls.tmp_dir, "dark_low_key.png")
        _save_rgb_png(cls.dark_img, dark)

        # 5. Bright high-key image
        bright = np.full((120, 160, 3), 240, dtype=np.uint8)
        cls.bright_img = os.path.join(cls.tmp_dir, "bright_high_key.png")
        _save_rgb_png(cls.bright_img, bright)

        # 6. High-contrast sharp checkerboard vs blurred version
        yy, xx = np.indices((160, 160))
        checker_mask = ((yy // 8) + (xx // 8)) % 2 == 0
        checker = np.where(checker_mask[..., None], 250, 10).astype(np.uint8)
        cls.sharp_checker_img = os.path.join(cls.tmp_dir, "sharp_checker.png")
        _save_rgb_png(cls.sharp_checker_img, checker)

        blurred = cv2.GaussianBlur(checker, (15, 15), 5.0)
        cls.blurred_checker_img = os.path.join(cls.tmp_dir, "blurred_checker.png")
        _save_rgb_png(cls.blurred_checker_img, blurred)

        # 7. Split two-color image (75% red, 25% blue) for palette proportion check
        split = np.zeros((100, 100, 3), dtype=np.uint8)
        split[:, :75] = (220, 30, 30)
        split[:, 75:] = (30, 30, 220)
        cls.split_img = os.path.join(cls.tmp_dir, "split_colors.png")
        _save_rgb_png(cls.split_img, split)

        # 8. Closeup-like image: smooth border, highly detailed central subject
        closeup = np.full((180, 240, 3), 210, dtype=np.uint8)
        cy0, cy1 = 45, 135
        cx0, cx1 = 60, 180
        sub_y, sub_x = np.indices((cy1 - cy0, cx1 - cx0))
        detail = (((sub_y // 4) + (sub_x // 4)) % 2 == 0)
        closeup[cy0:cy1, cx0:cx1] = np.where(detail[..., None], (30, 40, 160), (220, 80, 40)).astype(np.uint8)
        cls.closeup_img = os.path.join(cls.tmp_dir, "closeup_subject.png")
        _save_rgb_png(cls.closeup_img, closeup)

        # 9. Static synthetic video (12 identical frames)
        static_frame = np.full((90, 160, 3), (60, 100, 140), dtype=np.uint8)
        cv2.rectangle(static_frame, (50, 25), (110, 65), (220, 180, 50), -1)
        cls.static_video = os.path.join(cls.tmp_dir, "static_clip.mp4")
        _make_video_from_frames(cls.static_video, [static_frame] * 12, fps=10.0)

        # 10. Moving synthetic video (high-contrast moving bars & sliding block)
        moving_frames = []
        for idx in range(12):
            frame = np.full((90, 160, 3), (20, 20, 30), dtype=np.uint8)
            shift = (idx * 14) % 160
            for stripe in range(0, 160, 32):
                x0 = (stripe + shift) % 160
                x1 = min(160, x0 + 16)
                frame[:, x0:x1] = (240, 200, 40)
            bx = (idx * 12) % 120
            cv2.rectangle(frame, (bx, 20), (bx + 36, 70), (230, 40, 40), -1)
            moving_frames.append(frame)
        cls.moving_video = os.path.join(cls.tmp_dir, "moving_clip.mp4")
        _make_video_from_frames(cls.moving_video, moving_frames, fps=10.0)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_tag_normalization_and_deduplication(self) -> None:
        self.assertEqual(normalize_tag("  High-Contrast / Warm! "), "high_contrast_warm")
        self.assertEqual(normalize_tag(""), "")
        deduped = deduplicate_tags(["Warm", "warm", "High-Key", "high_key", "  ", "Blue Sky"])
        self.assertEqual(deduped, ["warm", "high_key", "blue_sky"])

    def test_single_image_tagging_attributes_and_orientations(self) -> None:
        res_land = tag_media(self.warm_img)
        self.assertEqual(res_land["media_type"], "image")
        self.assertEqual(res_land["width"], 320)
        self.assertEqual(res_land["height"], 180)
        self.assertEqual(res_land["duration_s"], 0.0)
        self.assertAlmostEqual(res_land["aspect_ratio"], 320 / 180, places=3)
        self.assertEqual(res_land["orientation"], "landscape")
        self.assertEqual(res_land["motion_level"], "static")
        self.assertEqual(res_land["motion_score"], 0.0)
        self.assertIn(res_land["framing"], FRAMING_CLASSES)
        self.assertIn("landscape", res_land["visual_tags"])
        self.assertIn("static", res_land["visual_tags"])

        res_port = tag_media(self.cool_img)
        self.assertEqual(res_port["orientation"], "portrait")
        self.assertIn("portrait", res_port["visual_tags"])

        res_sq = tag_media(self.neutral_img)
        self.assertEqual(res_sq["orientation"], "square")
        self.assertIn("square", res_sq["visual_tags"])

    def test_sharpness_and_framing_heuristics(self) -> None:
        sharp = tag_media(self.sharp_checker_img)
        blurred = tag_media(self.blurred_checker_img)
        self.assertGreater(sharp["sharpness"], blurred["sharpness"] * 2.0)
        self.assertIn("high_contrast", sharp["color_mood"])

        closeup = tag_media(self.closeup_img)
        self.assertIn(closeup["framing"], ("closeup", "extreme_closeup"))
        self.assertEqual(sharp["framing"], "establishing")

    def test_color_palette_and_temperature_mood_classification(self) -> None:
        warm = tag_media(self.warm_img)
        self.assertIn("warm", warm["color_mood"])
        self.assertIn("vibrant", warm["color_mood"])
        self.assertGreaterEqual(len(warm["color_palette"]), 1)
        top_warm = warm["color_palette"][0]
        self.assertTrue(top_warm["hex"].startswith("#"))
        self.assertEqual(len(top_warm["rgb"]), 3)
        self.assertGreater(top_warm["rgb"][0], top_warm["rgb"][2])

        cool = tag_media(self.cool_img)
        self.assertIn("cool", cool["color_mood"])
        self.assertIn("vibrant", cool["color_mood"])

        neutral = tag_media(self.neutral_img)
        self.assertIn("neutral", neutral["color_mood"])
        self.assertIn("muted", neutral["color_mood"])

        dark = tag_media(self.dark_img)
        self.assertIn("low_key", dark["color_mood"])
        self.assertLess(dark["brightness"], 0.2)
        self.assertIn("dark", dark["visual_tags"])

        bright = tag_media(self.bright_img)
        self.assertIn("high_key", bright["color_mood"])
        self.assertGreater(bright["brightness"], 0.85)
        self.assertIn("bright", bright["visual_tags"])

        split = tag_media(self.split_img, num_colors=2)
        self.assertEqual(len(split["color_palette"]), 2)
        self.assertAlmostEqual(sum(c["proportion"] for c in split["color_palette"]), 1.0, places=2)
        self.assertAlmostEqual(split["color_palette"][0]["proportion"], 0.75, delta=0.06)
        self.assertAlmostEqual(split["color_palette"][1]["proportion"], 0.25, delta=0.06)

    def test_video_motion_detection_static_vs_moving(self) -> None:
        static_res = tag_media(self.static_video, max_frames=8)
        moving_res = tag_media(self.moving_video, max_frames=8)

        self.assertEqual(static_res["media_type"], "video")
        self.assertEqual(moving_res["media_type"], "video")
        self.assertGreater(static_res["duration_s"], 0.5)
        self.assertGreater(moving_res["duration_s"], 0.5)

        self.assertEqual(static_res["motion_level"], "static")
        self.assertLess(static_res["motion_score"], 0.02)
        self.assertIn("static", static_res["visual_tags"])

        self.assertIn(moving_res["motion_level"], ("low", "medium", "high"))
        self.assertNotEqual(moving_res["motion_level"], "static")
        self.assertGreater(moving_res["motion_score"], static_res["motion_score"] + 0.05)
        self.assertIn(f"{moving_res['motion_level']}_motion", moving_res["visual_tags"])

    def test_pluggable_annotator_hooks(self) -> None:
        # 1. Callable returning raw list of tags (with duplicates & mixed formatting)
        def fn_annotator(keyframes, metadata):
            self.assertGreaterEqual(len(keyframes), 1)
            self.assertEqual(metadata["media_type"], "image")
            return ["Golden Hour", "sunset-sky", "golden_hour", "Warm"]

        res_fn = tag_media(self.warm_img, annotator=fn_annotator)
        self.assertIn("golden_hour", res_fn["visual_tags"])
        self.assertIn("sunset_sky", res_fn["visual_tags"])
        self.assertEqual(len(res_fn["visual_tags"]), len(set(res_fn["visual_tags"])))

        # 2. Object implementing .annotate(keyframes, metadata) returning dict with caption + extra
        class DummyVLM:
            def annotate(self, keyframes, metadata):
                return {
                    "tags": ["ocean", "deep blue"],
                    "caption": "A vibrant deep blue frame.",
                    "model": "dummy-vlm-v1",
                }

        res_obj = tag_media(self.cool_img, annotator=DummyVLM())
        self.assertIn("ocean", res_obj["visual_tags"])
        self.assertIn("deep_blue", res_obj["visual_tags"])
        self.assertEqual(res_obj["caption"], "A vibrant deep blue frame.")
        self.assertEqual(res_obj["annotator_metadata"]["model"], "dummy-vlm-v1")

        # 3. Failing annotator degrades gracefully without crashing core tagging
        def broken_annotator(keyframes, metadata):
            raise RuntimeError("offline model unavailable")

        res_err = tag_media(self.warm_img, annotator=broken_annotator)
        self.assertIn("annotator_error", res_err)
        self.assertIn("RuntimeError", res_err["annotator_error"])
        self.assertIn("warm", res_err["visual_tags"])

    def test_batch_directory_tagging(self) -> None:
        batch_dir = os.path.join(self.tmp_dir, "batch_scan")
        nested_dir = os.path.join(batch_dir, "nested")
        os.makedirs(nested_dir, exist_ok=True)

        shutil.copyfile(self.warm_img, os.path.join(batch_dir, "a_warm.png"))
        shutil.copyfile(self.static_video, os.path.join(nested_dir, "b_static.mp4"))
        # Unsupported file should be ignored
        Path(os.path.join(batch_dir, "notes.txt")).write_text("ignore me", encoding="utf-8")

        rec_res = tag_directory(batch_dir, recursive=True)
        self.assertEqual(rec_res["total_files"], 2)
        self.assertEqual(rec_res["succeeded"], 2)
        self.assertEqual(rec_res["failed"], 0)
        paths = [item["path"] for item in rec_res["items"]]
        self.assertEqual(paths, sorted(paths))

        non_rec = tag_directory(batch_dir, recursive=False)
        self.assertEqual(non_rec["total_files"], 1)
        self.assertEqual(non_rec["succeeded"], 1)

    def test_enrich_material_index_non_destructive(self) -> None:
        index_path = os.path.join(self.tmp_dir, "material_index.json")
        enriched_path = os.path.join(self.tmp_dir, "material_index_enriched.json")

        original_doc = {
            "schema_version": 1,
            "assets": [
                {
                    "asset_id": "asset_001",
                    "path": self.moving_video,
                    "source_fingerprint": "sha256_fake_fp_1",
                    "valid": True,
                    "duration_seconds": 1.2,
                    "semantic_segments": [{"start": 0.0, "end": 1.2, "label": "intro"}],
                    "semantic_verified": True,
                    "visual_tags": ["custom_existing_tag"],
                    "features": {
                        "motion_direction": "left_to_right",
                        "motion_intensity": 0.25,
                        "brightness": 0.45,
                        "subject": "hero",
                    },
                },
                {
                    "asset_id": "asset_missing",
                    "path": os.path.join(self.tmp_dir, "does_not_exist.mp4"),
                    "source_fingerprint": "sha256_fake_fp_2",
                    "valid": False,
                    "features": {"brightness": 0.0},
                },
            ],
        }
        Path(index_path).write_text(json.dumps(original_doc, indent=2), encoding="utf-8")

        enriched = enrich_material_index(index_path, output_path=enriched_path)

        # Original file untouched when output_path is separate
        reloaded_orig = json.loads(Path(index_path).read_text(encoding="utf-8"))
        self.assertNotIn("visual_enrichment", reloaded_orig)

        # Enriched file persisted and valid
        reloaded_enriched = json.loads(Path(enriched_path).read_text(encoding="utf-8"))
        self.assertEqual(reloaded_enriched["visual_enrichment"]["enriched"], 1)
        self.assertEqual(reloaded_enriched["visual_enrichment"]["skipped_missing"], 1)
        self.assertEqual(reloaded_enriched["visual_enrichment"]["failed"], 0)

        a0 = reloaded_enriched["assets"][0]
        # Existing fields preserved verbatim
        self.assertEqual(a0["asset_id"], "asset_001")
        self.assertEqual(a0["source_fingerprint"], "sha256_fake_fp_1")
        self.assertEqual(a0["semantic_segments"], [{"start": 0.0, "end": 1.2, "label": "intro"}])
        self.assertTrue(a0["semantic_verified"])
        self.assertEqual(a0["features"]["subject"], "hero")
        self.assertEqual(a0["features"]["motion_direction"], "left_to_right")

        # New visual fields merged cleanly
        self.assertIn("custom_existing_tag", a0["visual_tags"])
        self.assertIn(a0["framing"], FRAMING_CLASSES)
        self.assertIn(a0["motion_level"], MOTION_LEVELS)
        self.assertGreaterEqual(len(a0["color_palette"]), 1)
        self.assertIn("visual_stats", a0)
        self.assertIn("sharpness", a0["visual_stats"])
        self.assertIn("visual_tags", a0["features"])
        self.assertEqual(a0["features"]["framing"], a0["framing"])

        # Missing asset preserved without crash
        a1 = reloaded_enriched["assets"][1]
        self.assertEqual(a1["asset_id"], "asset_missing")
        self.assertNotIn("visual_stats", a1)

    def test_enrich_material_index_initializes_missing_or_null_features(self) -> None:
        index_path = os.path.join(self.tmp_dir, "material_index_no_features.json")
        enriched_path = os.path.join(self.tmp_dir, "material_index_no_features_enriched.json")

        original_doc = {
            "schema_version": 1,
            "assets": [
                {
                    "asset_id": "asset_no_features_key",
                    "path": self.warm_img,
                    "valid": True,
                },
                {
                    "asset_id": "asset_null_features",
                    "path": self.moving_video,
                    "valid": True,
                    "features": None,
                },
                {
                    "asset_id": "asset_non_dict_features",
                    "path": self.cool_img,
                    "valid": True,
                    "features": "invalid_placeholder",
                },
            ],
        }
        Path(index_path).write_text(json.dumps(original_doc, indent=2), encoding="utf-8")

        enriched = enrich_material_index(index_path, output_path=enriched_path)
        self.assertEqual(enriched["visual_enrichment"]["enriched"], 3)
        self.assertEqual(enriched["visual_enrichment"]["failed"], 0)

        reloaded = json.loads(Path(enriched_path).read_text(encoding="utf-8"))
        for asset in reloaded["assets"]:
            self.assertIn("features", asset)
            self.assertIsInstance(asset["features"], dict)
            feats = asset["features"]
            self.assertIsInstance(feats.get("visual_tags"), list)
            self.assertGreater(len(feats["visual_tags"]), 0)
            self.assertEqual(feats["visual_tags"], asset["visual_tags"])
            self.assertIn(feats.get("framing"), FRAMING_CLASSES)
            self.assertEqual(feats["framing"], asset["framing"])
            self.assertIn(feats.get("motion_level"), MOTION_LEVELS)
            self.assertEqual(feats["motion_level"], asset["motion_level"])
            self.assertIn("color_palette", feats)
            self.assertIn("color_mood", feats)
            self.assertIn("sharpness", feats)
            self.assertIn("contrast", feats)
            self.assertIn("orientation", feats)

        # Verify specific attributes on each entry
        self.assertIn("warm", reloaded["assets"][0]["features"]["visual_tags"])
        self.assertNotEqual(reloaded["assets"][1]["features"]["motion_level"], "static")
        self.assertIn("cool", reloaded["assets"][2]["features"]["visual_tags"])

    def test_graceful_fallback_without_opencv(self) -> None:
        with mock.patch.object(visual_tagger, "_HAS_CV2", False), mock.patch.object(visual_tagger, "cv2", None):
            img_res = tag_media(self.warm_img)
            expected_img_backend = "pil" if visual_tagger._HAS_PIL else "ffmpeg"
            self.assertEqual(img_res["backend"], expected_img_backend)
            self.assertEqual(img_res["width"], 320)
            self.assertEqual(img_res["height"], 180)
            self.assertIn("warm", img_res["color_mood"])

            with mock.patch.object(visual_tagger, "_HAS_PIL", False), mock.patch.object(visual_tagger, "Image", None):
                ffmpeg_img_res = tag_media(self.warm_img)
                self.assertEqual(ffmpeg_img_res["backend"], "ffmpeg")
                self.assertEqual(ffmpeg_img_res["width"], 320)
                self.assertEqual(ffmpeg_img_res["height"], 180)
                self.assertIn("warm", ffmpeg_img_res["color_mood"])

            vid_static = tag_media(self.static_video, max_frames=6)
            vid_moving = tag_media(self.moving_video, max_frames=6)
            self.assertEqual(vid_static["backend"], "ffmpeg")
            self.assertEqual(vid_moving["backend"], "ffmpeg")
            self.assertEqual(vid_static["motion_level"], "static")
            self.assertNotEqual(vid_moving["motion_level"], "static")
            self.assertGreater(vid_moving["motion_score"], vid_static["motion_score"])

    def test_cli_execution_single_dir_and_enrich(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "visual_tagger.py"

        # 1. Single file CLI
        single_out = os.path.join(self.tmp_dir, "cli_single.json")
        proc1 = subprocess.run(
            [sys.executable, str(script_path), self.warm_img, "--output", single_out],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        self.assertEqual(proc1.returncode, 0)
        single_doc = json.loads(Path(single_out).read_text(encoding="utf-8"))
        self.assertEqual(single_doc["orientation"], "landscape")
        self.assertIn("warm", single_doc["visual_tags"])

        # 2. Directory CLI
        cli_dir = os.path.join(self.tmp_dir, "cli_dir")
        os.makedirs(cli_dir, exist_ok=True)
        shutil.copyfile(self.cool_img, os.path.join(cli_dir, "cool.png"))
        dir_out = os.path.join(self.tmp_dir, "cli_dir.json")
        proc2 = subprocess.run(
            [sys.executable, str(script_path), cli_dir, "--output", dir_out],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        self.assertEqual(proc2.returncode, 0)
        dir_doc = json.loads(Path(dir_out).read_text(encoding="utf-8"))
        self.assertEqual(dir_doc["total_files"], 1)
        self.assertEqual(dir_doc["succeeded"], 1)

        # 3. --enrich-index CLI
        idx_in = os.path.join(self.tmp_dir, "cli_index.json")
        idx_out = os.path.join(self.tmp_dir, "cli_index_out.json")
        Path(idx_in).write_text(
            json.dumps({"schema_version": 1, "assets": [{"asset_id": "x1", "path": self.cool_img, "features": {}}]}),
            encoding="utf-8",
        )
        proc3 = subprocess.run(
            [sys.executable, str(script_path), "--enrich-index", idx_in, "--output", idx_out],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        self.assertEqual(proc3.returncode, 0)
        idx_doc = json.loads(Path(idx_out).read_text(encoding="utf-8"))
        self.assertEqual(idx_doc["visual_enrichment"]["enriched"], 1)
        self.assertIn("cool", idx_doc["assets"][0]["visual_tags"])

        # 4. Nonexistent input exits non-zero
        proc4 = subprocess.run(
            [sys.executable, str(script_path), os.path.join(self.tmp_dir, "nonexistent.mp4")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertNotEqual(proc4.returncode, 0)


if __name__ == "__main__":
    unittest.main()
