"""Hermetic unit tests for scripts/overlay_replicator.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.overlay_replicator import (
    CV2_AVAILABLE,
    NUMPY_AVAILABLE,
    PIL_AVAILABLE,
    SAFE_ZONES,
    OverlayEvent,
    OverlayStyle,
    OverlayTrack,
    analyze_frame_text_regions,
    ass_color_to_hex,
    build_ffmpeg_overlay_filter,
    clamp_box_to_safe_rect,
    composite_overlays_on_video,
    compute_fade_alpha,
    detect_text_regions,
    export_ass,
    export_srt,
    get_safe_zone,
    hex_to_ass_color,
    infer_aspect_preset,
    parse_ass,
    parse_srt,
    render_overlay_on_frame,
    resolve_placement,
)

if PIL_AVAILABLE:
    from PIL import Image, ImageDraw

if NUMPY_AVAILABLE:
    import numpy as np

if CV2_AVAILABLE:
    import cv2


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "overlay_replicator.py"


def _make_synthetic_text_bar_frame(
    width: int = 320,
    height: int = 180,
    y_norm_range=(0.68, 0.78),
    bg_luma: int = 30,
    fg_luma: int = 240,
):
    """Create a synthetic frame with high-contrast vertical letter-like strokes in a horizontal band."""
    if NUMPY_AVAILABLE:
        frame = np.full((height, width, 3), bg_luma, dtype=np.uint8)
        y0 = int(round(y_norm_range[0] * height))
        y1 = int(round(y_norm_range[1] * height))
        x0 = int(round(0.15 * width))
        x1 = int(round(0.85 * width))
        # Draw alternating vertical strokes resembling glyph stems inside the band
        for x in range(x0, x1, 6):
            frame[y0:y1, x : min(x + 2, x1), :] = fg_luma
        # Add top & bottom horizontal stroke edges
        frame[y0 : min(y0 + 2, y1), x0:x1, :] = fg_luma
        frame[max(y0, y1 - 2) : y1, x0:x1, :] = fg_luma
        return frame

    assert PIL_AVAILABLE
    img = Image.new("RGB", (width, height), (bg_luma, bg_luma, bg_luma))
    draw = ImageDraw.Draw(img)
    y0 = int(round(y_norm_range[0] * height))
    y1 = int(round(y_norm_range[1] * height))
    x0 = int(round(0.15 * width))
    x1 = int(round(0.85 * width))
    for x in range(x0, x1, 6):
        draw.rectangle([x, y0, min(x + 1, x1), y1], fill=(fg_luma, fg_luma, fg_luma))
    return img


class TestOverlayDataModel(unittest.TestCase):
    def test_json_roundtrip(self):
        track = OverlayTrack(
            title="Demo Replicate",
            width=1080,
            height=1920,
            aspect_ratio="9:16",
            metadata={"source": "ref.mp4"},
            events=[
                OverlayEvent(
                    text="CHAPTER 1",
                    start_s=0.0,
                    end_s=2.5,
                    fade_in_s=0.3,
                    fade_out_s=0.4,
                    zone="center",
                    style=OverlayStyle.preset("title_card"),
                    event_id="title_1",
                ),
                OverlayEvent(
                    text="First subtitle line\nSecond line",
                    start_s=2.5,
                    end_s=5.0,
                    fade_in_s=0.2,
                    fade_out_s=0.2,
                    zone="lower_third",
                    style=OverlayStyle.preset("subtitle"),
                    event_id="sub_1",
                ),
                OverlayEvent(
                    text="PRO TIP",
                    start_s=3.0,
                    end_s=4.5,
                    zone="custom",
                    anchor=(0.25, 0.22),
                    style=OverlayStyle.preset("callout"),
                    event_id="call_1",
                ),
            ],
        )

        serialized = track.to_json()
        restored = OverlayTrack.from_json(serialized)

        self.assertEqual(restored.title, "Demo Replicate")
        self.assertEqual(restored.width, 1080)
        self.assertEqual(restored.height, 1920)
        self.assertEqual(restored.aspect_ratio, "9:16")
        self.assertEqual(len(restored.events), 3)
        self.assertEqual(restored.events[0].style.kind, "title_card")
        self.assertEqual(restored.events[1].text, "First subtitle line\nSecond line")
        self.assertEqual(restored.events[2].anchor, (0.25, 0.22))
        self.assertEqual(restored.events[2].style.kind, "callout")

    def test_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            OverlayEvent(text="bad", start_s=5.0, end_s=2.0)
        with self.assertRaises(ValueError):
            OverlayEvent(text="bad", start_s=-1.0, end_s=2.0)
        with self.assertRaises(ValueError):
            OverlayEvent(text="bad", start_s=0.0, end_s=1.0, zone="invalid_zone")
        with self.assertRaises(ValueError):
            OverlayStyle(box_alpha=1.5)
        with self.assertRaises(ValueError):
            OverlayStyle(alignment="justify")
        with self.assertRaises(ValueError):
            OverlayStyle(kind="unknown")
        with self.assertRaises(ValueError):
            OverlayStyle(text_color="not_a_color")

    def test_scale_timing_and_active_events(self):
        track = OverlayTrack(
            events=[
                OverlayEvent(text="A", start_s=1.0, end_s=3.0, fade_in_s=0.2, fade_out_s=0.2),
                OverlayEvent(text="B", start_s=4.0, end_s=6.0),
            ]
        )
        self.assertEqual(len(track.active_events(2.0)), 1)
        self.assertEqual(track.active_events(2.0)[0].text, "A")
        self.assertEqual(len(track.active_events(3.5)), 0)

        scaled = track.scale_timing(scale_factor=2.0, offset_s=0.5)
        self.assertAlmostEqual(scaled.events[0].start_s, 2.5)
        self.assertAlmostEqual(scaled.events[0].end_s, 6.5)
        self.assertAlmostEqual(scaled.events[0].fade_in_s, 0.4)


class TestSafeZoneClamping(unittest.TestCase):
    def test_aspect_preset_inference(self):
        self.assertEqual(infer_aspect_preset(1920, 1080), "16:9")
        self.assertEqual(infer_aspect_preset(1080, 1920), "9:16")
        self.assertEqual(infer_aspect_preset(1080, 1080), "1:1")

    def test_safe_zones_across_16_9_9_16_and_1_1(self):
        sz_16_9 = get_safe_zone("16:9")
        sz_9_16 = get_safe_zone("9:16")
        sz_1_1 = get_safe_zone("1:1")

        # 9:16 social media vertical safe zone must reserve larger top, bottom, and right UI margins
        self.assertGreater(sz_9_16.top, sz_16_9.top)
        self.assertGreater(sz_9_16.bottom, sz_16_9.bottom)
        self.assertGreater(sz_9_16.right, sz_16_9.right)
        self.assertGreater(sz_9_16.bottom, sz_1_1.bottom)

        # Out-of-bounds custom anchors are clamped inside each safe zone
        for ar, (w, h) in [("16:9", (1920, 1080)), ("9:16", (1080, 1920)), ("1:1", (1080, 1080))]:
            safe = SAFE_ZONES[ar]
            ev_oob = OverlayEvent(text="Edge", start_s=0.0, end_s=1.0, zone="custom", anchor=(0.99, 0.99))
            placed = resolve_placement(ev_oob, w, h, aspect_ratio=ar)
            self.assertTrue(placed["was_clamped"])
            cx, cy = placed["anchor"]
            self.assertGreaterEqual(cx, safe.min_x)
            self.assertLessEqual(cx, safe.max_x)
            self.assertGreaterEqual(cy, safe.min_y)
            self.assertLessEqual(cy, safe.max_y)

            # Bottom zone in 9:16 must also be clamped above the 20% social bottom bar
            ev_bottom = OverlayEvent(text="Sub", start_s=0.0, end_s=1.0, zone="bottom")
            placed_b = resolve_placement(ev_bottom, w, h, aspect_ratio=ar)
            self.assertLessEqual(placed_b["anchor"][1], safe.max_y)

            # Pixel box clamping never overflows safe_rect
            sx0, sy0, sx1, sy1 = placed_b["safe_rect"]
            bx0, by0, bx1, by1 = clamp_box_to_safe_rect(
                box_w=400,
                box_h=100,
                anchor_px=placed_b["pixel_anchor"],
                alignment="center",
                zone="bottom",
                safe_rect=placed_b["safe_rect"],
            )
            self.assertGreaterEqual(bx0, sx0)
            self.assertGreaterEqual(by0, sy0)
            self.assertLessEqual(bx1, sx1)
            self.assertLessEqual(by1, sy1)


class TestFadeAlphaCurves(unittest.TestCase):
    def test_standard_fade_in_sustain_fade_out(self):
        # Event from 1.0s to 5.0s, fade_in=1.0s, fade_out=1.0s
        self.assertEqual(compute_fade_alpha(0.5, 1.0, 5.0, 1.0, 1.0), 0.0)
        self.assertAlmostEqual(compute_fade_alpha(1.0, 1.0, 5.0, 1.0, 1.0), 0.0)
        self.assertAlmostEqual(compute_fade_alpha(1.5, 1.0, 5.0, 1.0, 1.0), 0.5)
        self.assertAlmostEqual(compute_fade_alpha(2.0, 1.0, 5.0, 1.0, 1.0), 1.0)
        self.assertAlmostEqual(compute_fade_alpha(3.0, 1.0, 5.0, 1.0, 1.0), 1.0)
        self.assertAlmostEqual(compute_fade_alpha(4.5, 1.0, 5.0, 1.0, 1.0), 0.5)
        self.assertAlmostEqual(compute_fade_alpha(5.0, 1.0, 5.0, 1.0, 1.0), 0.0)
        self.assertEqual(compute_fade_alpha(5.5, 1.0, 5.0, 1.0, 1.0), 0.0)

    def test_zero_fade_and_overlapping_fade(self):
        # Zero fade -> hard step
        self.assertEqual(compute_fade_alpha(2.0, 1.0, 3.0, 0.0, 0.0), 1.0)
        self.assertEqual(compute_fade_alpha(0.99, 1.0, 3.0, 0.0, 0.0), 0.0)
        # Overlapping fade_in + fade_out > duration (duration=1.0, fade_in=0.8, fade_out=0.8)
        mid = compute_fade_alpha(1.5, 1.0, 2.0, 0.8, 0.8)
        self.assertGreater(mid, 0.0)
        self.assertLess(mid, 1.0)
        self.assertAlmostEqual(mid, 0.5 / 0.8, places=5)


class TestSrtAndAssRoundTrip(unittest.TestCase):
    def test_srt_roundtrip(self):
        raw_srt = (
            "\ufeff1\n"
            "00:00:00,500 --> 00:00:02,250\n"
            "Hello world!\n"
            "Second line here.\n\n"
            "2\n"
            "00:00:03,000 --> 00:00:05,750\n"
            "Final cue\n"
        )
        track = parse_srt(raw_srt)
        self.assertEqual(len(track.events), 2)
        self.assertAlmostEqual(track.events[0].start_s, 0.5)
        self.assertAlmostEqual(track.events[0].end_s, 2.25)
        self.assertEqual(track.events[0].text, "Hello world!\nSecond line here.")

        exported = export_srt(track)
        reparsed = parse_srt(exported)
        self.assertEqual(len(reparsed.events), 2)
        self.assertEqual(reparsed.events[0].text, track.events[0].text)
        self.assertAlmostEqual(reparsed.events[1].start_s, 3.0)
        self.assertAlmostEqual(reparsed.events[1].end_s, 5.75)

    def test_ass_color_conversion_roundtrip(self):
        ass_c = hex_to_ass_color("#3366CC", alpha=0.5)
        # Alpha 0.5 -> ass_alpha ~ 128 (0x80), BB=CC, GG=66, RR=33
        self.assertTrue(ass_c.startswith("&H80CC6633"))
        hex_c, alpha = ass_color_to_hex(ass_c)
        self.assertEqual(hex_c, "#3366CC")
        self.assertAlmostEqual(alpha, 0.5, places=2)

    def test_ass_roundtrip_with_fades_margins_and_multiline(self):
        track = OverlayTrack(
            title="ASS Roundtrip",
            width=1080,
            height=1920,
            aspect_ratio="9:16",
            events=[
                OverlayEvent(
                    text="Welcome, viewer!\nLine two",
                    start_s=0.5,
                    end_s=3.25,
                    fade_in_s=0.25,
                    fade_out_s=0.35,
                    zone="lower_third",
                    style=OverlayStyle(
                        font_size_ratio=0.05,
                        text_color="#FFEE00",
                        stroke_color="#112233",
                        stroke_width=3,
                        box_color="#000000",
                        box_alpha=0.6,
                        alignment="center",
                        kind="subtitle",
                    ),
                ),
                OverlayEvent(
                    text="TITLE CARD",
                    start_s=4.0,
                    end_s=6.0,
                    fade_in_s=0.4,
                    fade_out_s=0.4,
                    zone="top",
                    style=OverlayStyle.preset("title_card"),
                ),
            ],
        )

        ass_text = export_ass(track)
        self.assertIn("[Script Info]", ass_text)
        self.assertIn("PlayResX: 1080", ass_text)
        self.assertIn("PlayResY: 1920", ass_text)
        self.assertIn("[V4+ Styles]", ass_text)
        self.assertIn("[Events]", ass_text)
        self.assertIn(r"\fad(250,350)", ass_text)
        self.assertIn(r"\N", ass_text)

        reparsed = parse_ass(ass_text)
        self.assertEqual(reparsed.width, 1080)
        self.assertEqual(reparsed.height, 1920)
        self.assertEqual(len(reparsed.events), 2)

        ev0 = reparsed.events[0]
        self.assertEqual(ev0.text, "Welcome, viewer!\nLine two")
        self.assertAlmostEqual(ev0.start_s, 0.5, places=2)
        self.assertAlmostEqual(ev0.end_s, 3.25, places=2)
        self.assertAlmostEqual(ev0.fade_in_s, 0.25, places=2)
        self.assertAlmostEqual(ev0.fade_out_s, 0.35, places=2)
        self.assertEqual(ev0.zone, "lower_third")
        self.assertEqual(ev0.style.text_color, "#FFEE00")

        ev1 = reparsed.events[1]
        self.assertEqual(ev1.text, "TITLE CARD")
        self.assertEqual(ev1.zone, "top")
        self.assertEqual(ev1.style.kind, "title_card")


class TestOverlayRenderingAndCompositing(unittest.TestCase):
    @unittest.skipUnless(PIL_AVAILABLE, "Pillow not installed in this environment")
    def test_pillow_frame_render_changes_expected_region_and_respects_fade(self):
        base = Image.new("RGB", (640, 360), (20, 40, 80))
        ev = OverlayEvent(
            text="Lower third subtitle with automatic word wrapping for testing",
            start_s=1.0,
            end_s=5.0,
            fade_in_s=1.0,
            fade_out_s=1.0,
            zone="lower_third",
            style=OverlayStyle(
                font_size_ratio=0.06,
                text_color="#FFFFFF",
                stroke_color="#000000",
                stroke_width=2,
                box_color="#000000",
                box_alpha=0.7,
                # Nonexistent font_path forces hermetic Pillow default font fallback
                font_path="/nonexistent/missing_font.ttf",
            ),
        )

        # Before event start -> frame untouched
        before = render_overlay_on_frame(base, ev, t_s=0.2, backend="pillow")
        self.assertEqual(before.tobytes(), base.tobytes())

        # Mid fade-in (alpha=0.5) and full sustain (alpha=1.0)
        mid_fade = render_overlay_on_frame(base, ev, t_s=1.5, backend="pillow")
        full = render_overlay_on_frame(base, ev, t_s=3.0, backend="pillow")

        # Top region (y in [0, 80]) should be untouched
        self.assertEqual(
            base.crop((0, 0, 640, 80)).tobytes(),
            full.crop((0, 0, 640, 80)).tobytes(),
        )

        # Lower-third region (y in [210, 330]) must have significant pixel changes
        lt_base = base.crop((0, 210, 640, 330)).tobytes()
        lt_mid = mid_fade.crop((0, 210, 640, 330)).tobytes()
        lt_full = full.crop((0, 210, 640, 330)).tobytes()

        diff_mid = sum(abs(a - b) for a, b in zip(lt_base, lt_mid))
        diff_full = sum(abs(a - b) for a, b in zip(lt_base, lt_full))

        self.assertGreater(diff_mid, 1000)
        self.assertGreater(diff_full, diff_mid)

    @unittest.skipUnless(CV2_AVAILABLE and NUMPY_AVAILABLE, "OpenCV/NumPy not installed")
    def test_opencv_backend_frame_render_changes_expected_region(self):
        base = np.full((360, 640, 3), (80, 40, 20), dtype=np.uint8)
        ev = OverlayEvent(
            text="TITLE OVERLAY",
            start_s=0.0,
            end_s=2.0,
            zone="top",
            style=OverlayStyle.preset("title_card"),
        )
        rendered = render_overlay_on_frame(base, ev, t_s=1.0, backend="opencv")
        self.assertEqual(rendered.shape, base.shape)
        # Top half changed, bottom half unchanged
        top_diff = int(np.abs(rendered[:140].astype(np.int32) - base[:140].astype(np.int32)).sum())
        bot_diff = int(np.abs(rendered[220:].astype(np.int32) - base[220:].astype(np.int32)).sum())
        self.assertGreater(top_diff, 5000)
        self.assertEqual(bot_diff, 0)

    @unittest.skipUnless(CV2_AVAILABLE and NUMPY_AVAILABLE, "OpenCV/NumPy not installed")
    def test_video_overlay_compositing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_vid = Path(tmpdir) / "in.mp4"
            out_vid = Path(tmpdir) / "out.mp4"

            # Create a 1.5s 10fps solid-color synthetic video (15 frames)
            fps = 10.0
            w, h = 320, 180
            writer = cv2.VideoWriter(str(in_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            base_frame = np.full((h, w, 3), (40, 40, 40), dtype=np.uint8)
            for _ in range(15):
                writer.write(base_frame)
            writer.release()

            track = OverlayTrack(
                width=w,
                height=h,
                events=[
                    OverlayEvent(
                        text="ACTIVE SUBTITLE",
                        start_s=0.5,
                        end_s=1.2,
                        fade_in_s=0.1,
                        fade_out_s=0.1,
                        zone="bottom",
                        style=OverlayStyle(font_size_ratio=0.08, text_color="#FFFFFF", box_color="#000000", box_alpha=0.8),
                    )
                ],
            )
            summary = composite_overlays_on_video(in_vid, out_vid, track)
            self.assertTrue(out_vid.exists())
            self.assertEqual(summary["frames_processed"], 15)

            cap = cv2.VideoCapture(str(out_vid))
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            cap.release()
            self.assertEqual(len(frames), 15)

            # Frame 0 (t=0.0s, inactive) vs Frame 8 (t=0.8s, active) in bottom band
            f0_bot = frames[0][110:, :, :].astype(np.int32)
            f8_bot = frames[8][110:, :, :].astype(np.int32)
            delta = int(np.abs(f8_bot - f0_bot).sum())
            self.assertGreater(delta, 5000)


class TestFfmpegFilterBuilder(unittest.TestCase):
    def test_ass_and_drawtext_filter_generation(self):
        track = OverlayTrack(
            width=1920,
            height=1080,
            events=[
                OverlayEvent(
                    text="Hello: 100% 'quoted'",
                    start_s=1.0,
                    end_s=4.0,
                    fade_in_s=0.3,
                    fade_out_s=0.5,
                    zone="lower_third",
                )
            ],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ass_file = Path(tmpdir) / "burn.ass"
            ass_filter = build_ffmpeg_overlay_filter(track, mode="ass", ass_path=ass_file, write_ass=True)
            self.assertTrue(ass_file.exists())
            self.assertTrue(ass_filter.startswith("ass='"))

        dt_filter = build_ffmpeg_overlay_filter(track, mode="drawtext")
        self.assertIn("drawtext=", dt_filter)
        self.assertIn("between(t,1.000,4.000)", dt_filter)
        self.assertIn("alpha='if(lt(t,1.000+0.300)", dt_filter)
        self.assertIn(r"\:", dt_filter)
        self.assertIn(r"\%", dt_filter)
        self.assertIn("box=1", dt_filter)


class TestTextRegionDetection(unittest.TestCase):
    def test_detects_lower_third_on_dark_background(self):
        frames = [
            _make_synthetic_text_bar_frame(320, 180, y_norm_range=(0.68, 0.78), bg_luma=25, fg_luma=245)
            for _ in range(3)
        ]
        report = detect_text_regions(frames)
        self.assertEqual(report["frames_analyzed"], 3)
        self.assertEqual(report["recommended_zone"], "lower_third")
        self.assertEqual(report["recommended_text_theme"], "light")
        self.assertEqual(report["recommended_style"]["text_color"], "#FFFFFF")
        self.assertTrue(report["zone_scores"]["lower_third"]["has_text_band"])

    def test_detects_top_band_on_bright_background(self):
        frame = _make_synthetic_text_bar_frame(320, 180, y_norm_range=(0.08, 0.18), bg_luma=235, fg_luma=15)
        single = analyze_frame_text_regions(frame)
        self.assertEqual(single["recommended_zone"], "top")
        self.assertEqual(single["recommended_text_theme"], "dark")

        report = detect_text_regions([frame])
        self.assertEqual(report["recommended_zone"], "top")
        self.assertEqual(report["recommended_text_theme"], "dark")
        self.assertEqual(report["recommended_style"]["text_color"], "#111111")

        # Aligning a track to detection report updates zone and colors
        base_track = OverlayTrack(events=[OverlayEvent(text="Hi", start_s=0.0, end_s=1.0, zone="bottom")])
        aligned = base_track.apply_region_detection(report)
        self.assertEqual(aligned.events[0].zone, "top")
        self.assertEqual(aligned.events[0].style.text_color, "#111111")


class TestOverlayReplicatorCLI(unittest.TestCase):
    def test_cli_export_ass_export_srt_detect_regions_and_render(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            track = OverlayTrack(
                width=640,
                height=360,
                events=[
                    OverlayEvent(
                        text="CLI Subtitle Test",
                        start_s=0.5,
                        end_s=2.5,
                        fade_in_s=0.2,
                        fade_out_s=0.2,
                        zone="lower_third",
                    )
                ],
            )
            json_path = track.save_json(tmp / "track.json")
            ass_path = tmp / "out.ass"
            srt_path = tmp / "out.srt"
            img_in = tmp / "ref_frame.png"
            img_out = tmp / "rendered.png"
            det_out = tmp / "regions.json"

            # Save synthetic frame with lower-third bar to disk
            synth = _make_synthetic_text_bar_frame(320, 180, y_norm_range=(0.68, 0.78), bg_luma=25, fg_luma=245)
            if PIL_AVAILABLE and not isinstance(synth, Image.Image):
                Image.fromarray(synth[:, :, ::-1]).save(img_in)
            elif PIL_AVAILABLE:
                synth.save(img_in)
            else:
                cv2.imwrite(str(img_in), synth)

            # 1. export-ass
            res_ass = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "export-ass", "--input", str(json_path), "--output", str(ass_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(res_ass.stdout)["status"], "ok")
            self.assertTrue(ass_path.exists())
            self.assertIn("CLI Subtitle Test", ass_path.read_text(encoding="utf-8"))

            # 2. export-srt (from the generated .ass)
            res_srt = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "export-srt", "--input", str(ass_path), "--output", str(srt_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(res_srt.stdout)["status"], "ok")
            self.assertTrue(srt_path.exists())
            self.assertIn("00:00:00,500 --> 00:00:02,500", srt_path.read_text(encoding="utf-8"))

            # 3. detect-regions
            res_det = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "detect-regions", "--media", str(img_in), "--output", str(det_out)],
                capture_output=True,
                text=True,
                check=True,
            )
            det_data = json.loads(res_det.stdout)
            self.assertEqual(det_data["recommended_zone"], "lower_third")
            self.assertEqual(det_data["recommended_text_theme"], "light")
            self.assertTrue(det_out.exists())

            # 4. render (image)
            res_ren = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "render",
                    "--input",
                    str(img_in),
                    "--overlays",
                    str(json_path),
                    "--output",
                    str(img_out),
                    "--time",
                    "1.5",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(res_ren.stdout)["status"], "ok")
            self.assertTrue(img_out.exists())
            self.assertGreater(img_out.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
