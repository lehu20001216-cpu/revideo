"""Regression tests for shared CI/CD & code health helpers.

Covers:
1. scripts.shot_contract: parse_contracts, preflight_contracts, blend_contract_window_score.
2. scripts.media_probe: parse_fps_fraction, probe_video_stream, has_audio_stream,
   probe_duration, count_video_frames.
3. tools._common: shared path constants and dynamic script loader.
4. tools.check_revideo: check_no_hardcoded_paths scans tests/ as well as scripts/ and tools/.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.media_probe import (
    count_video_frames,
    has_audio_stream,
    parse_fps_fraction,
    probe_duration,
    probe_video_stream,
)
from scripts.shot_contract import (
    WINDOW_BASE_WEIGHT,
    WINDOW_CONTRACT_WEIGHT,
    ShotContract,
    blend_contract_window_score,
    parse_contracts,
    preflight_contracts,
)
from tools import _common as tools_common
from tools import check_revideo


class TestShotContractHelpers(unittest.TestCase):
    def _sample_contract_dict(self):
        return {
            "id": 1,
            "start_frame": 0,
            "end_frame": 30,
            "duration_frames": 30,
            "duration_seconds": 1.0,
        }

    def test_parse_contracts_handles_dicts_and_instances(self):
        raw = [self._sample_contract_dict()]
        parsed = parse_contracts(raw)
        self.assertEqual(len(parsed), 1)
        self.assertIsInstance(parsed[0], ShotContract)
        # Passing already-parsed instances preserves identity
        reparsed = parse_contracts(parsed)
        self.assertIs(reparsed[0], parsed[0])

    def test_preflight_contracts_enforces_required_and_validates(self):
        class _CustomError(RuntimeError):
            pass

        self.assertEqual(preflight_contracts(None, fps=30.0, shots=[], required=False), [])
        with self.assertRaises(_CustomError) as ctx:
            preflight_contracts([], fps=30.0, shots=[], required=True, required_message="MISSING", error_cls=_CustomError)
        self.assertIn("MISSING", str(ctx.exception))

        shots = [{"id": 1, "start": 0, "end": 30}]
        parsed = preflight_contracts([self._sample_contract_dict()], fps=30.0, shots=shots, required=True)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].id, 1)

    def test_blend_contract_window_score_canonical_weights(self):
        self.assertAlmostEqual(WINDOW_BASE_WEIGHT, 0.45)
        self.assertAlmostEqual(WINDOW_CONTRACT_WEIGHT, 0.55)
        self.assertAlmostEqual(blend_contract_window_score(0.8, 0.6), round(0.8 * 0.45 + 0.6 * 0.55, 3))
        self.assertEqual(blend_contract_window_score(0.75, None), 0.75)
        self.assertEqual(blend_contract_window_score(0.75, 0.9, contract_passed=False), 0.75)


class TestMediaProbeHelpers(unittest.TestCase):
    def test_parse_fps_fraction(self):
        self.assertAlmostEqual(parse_fps_fraction("30000/1001"), 30000 / 1001, places=5)
        self.assertAlmostEqual(parse_fps_fraction("25"), 25.0)
        self.assertIsNone(parse_fps_fraction("0/0"))
        self.assertIsNone(parse_fps_fraction("N/A"))
        self.assertEqual(parse_fps_fraction("invalid", default=30.0), 30.0)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_probe_real_media_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=30:d=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(vid),
                ],
                check=True,
            )
            meta = probe_video_stream(vid)
            self.assertEqual(meta["streams"][0]["width"], 64)
            self.assertEqual(meta["streams"][0]["height"], 64)
            self.assertTrue(has_audio_stream(vid))
            dur = probe_duration(vid)
            self.assertIsNotNone(dur)
            self.assertAlmostEqual(dur, 1.0, delta=0.15)
            self.assertEqual(count_video_frames(vid), 30)


class TestToolsCommonAndPathGuardrails(unittest.TestCase):
    def test_tools_common_constants_and_loader(self):
        self.assertTrue(tools_common.REPO_ROOT.is_dir())
        self.assertEqual(tools_common.SCRIPTS_ROOT, tools_common.REPO_ROOT / "scripts")
        self.assertEqual(tools_common.TESTS_ROOT, tools_common.REPO_ROOT / "tests")
        mod = tools_common.load_script_module("media_probe")
        self.assertTrue(hasattr(mod, "probe_json"))

    def test_check_no_hardcoded_paths_scans_tests_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_tests = Path(tmp)
            bad_file = fake_tests / "test_bad_path.py"
            # Build a literal drive-letter path dynamically so this test file itself stays clean.
            drive = "Z"
            bad_file.write_text(f'BAD = "{drive}:/videos/clip.mp4"\n', encoding="utf-8")
            with patch.object(check_revideo, "TESTS_ROOT", fake_tests), \
                 patch.object(check_revideo, "REPO_ROOT", Path(tmp)):
                self.assertFalse(check_revideo.check_no_hardcoded_paths())


if __name__ == "__main__":
    unittest.main()
