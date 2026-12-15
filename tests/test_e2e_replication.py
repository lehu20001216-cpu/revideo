"""test_e2e_replication.py - 全链路确定性、自包含的参考片复刻端到端测试。

覆盖完整管线：
  参考片分析 (analyze.py) -> 素材索引与匹配/组接 (material_index, smart_match, smart_compose)
  -> 审批门禁 (proposed -> approved) -> 渲染成片 (remake.py)
  -> 质量与保真验证 (check.py, scorecard.py)
以及异常降级与边界条件（缺失/损坏输入、未审批阻断、部分匹配缺口检测、评分回退拦截）。
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"

from scripts import check as revideo_check
from scripts import scorecard as revideo_scorecard
from scripts.gap_analyzer import MaterialDeficitError, analyze_material_gaps
from scripts.material_index import build_index
from scripts.shot_contract import ShotContract
from scripts.smart_compose import compose
from scripts.smart_match import propose
from scripts.smart_schema import fingerprint_render_plan
from scripts.smart_workflow import approve, build_proposed_plan
from tests.benchmark_replication import (
    detect_visual_cuts,
    evaluate_cut_fidelity,
    run_replication_benchmark,
    synthesize_replication_fixture,
)


def ffprobe_streams(path: str) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-show_streams", "-show_format", "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


class TestE2EReplicationPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="revideo_e2e_rep_"))
        cls.fixture = synthesize_replication_fixture(
            cls.tmp_dir / "non_identity",
            shots=4,
            frames_per_shot=30,
            fps=30,
            width=320,
            height=180,
            identity_candidates=False,
        )
        cls.identity_fixture = synthesize_replication_fixture(
            cls.tmp_dir / "identity",
            shots=4,
            frames_per_shot=24,
            fps=30,
            width=320,
            height=180,
            identity_candidates=True,
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _run_script(self, script_name: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-X", "utf8", str(SCRIPTS_DIR / script_name), *map(str, args)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_full_reference_replication_pipeline(self):
        """完整参考片复刻链路：analyze -> index -> match/compose -> proposed -> approved -> remake -> check & scorecard。"""
        work = self.tmp_dir / "run_full"
        work.mkdir(parents=True, exist_ok=True)

        # 1. 参考片分析 (analyze.py CLI)
        analysis_dir = work / "analysis"
        res_analyze = self._run_script("analyze.py", self.fixture["ref_mp4"], str(analysis_dir), "--no-inspect")
        self.assertEqual(res_analyze.returncode, 0, f"analyze.py failed: {res_analyze.stderr}\n{res_analyze.stdout}")

        events_path = analysis_dir / "events.json"
        self.assertTrue(events_path.is_file())
        source_events = json.loads(events_path.read_text(encoding="utf-8"))

        self.assertEqual(source_events["frames"], self.fixture["total_frames"])
        self.assertAlmostEqual(source_events["fps"], self.fixture["fps"], places=3)
        self.assertEqual(source_events["size"], self.fixture["size"])
        self.assertGreaterEqual(len(source_events["music"]["drums"]), 2)

        detected_cuts = [s["start"] for s in source_events["shots"][1:]]
        cut_fidelity = evaluate_cut_fidelity(detected_cuts, self.fixture["true_cuts"], tol=1)
        self.assertTrue(cut_fidelity["ok"], f"Reference cut detection mismatch: {cut_fidelity}")

        # 2. 候选素材索引
        index_path = work / "material_index.json"
        index = build_index([self.fixture["clips_dir"]], str(index_path))
        valid_assets = [a for a in index["assets"] if a.get("valid")]
        self.assertEqual(len(valid_assets), 5)

        # 3. 候选匹配 + 全局组接建议
        source_events["mode"] = "reference"
        candidates = propose(source_events, index, top_k=24)
        self.assertEqual(len(candidates["slots"]), self.fixture["shots"])
        for slot in candidates["slots"]:
            self.assertGreaterEqual(len(slot["candidates"]), 1)

        # 同时验证 smart_compose 波束搜索在参考时间轴上可确定性生成多镜组接结果
        composed = compose(source_events, index, beam_width=4, top_k=3)
        self.assertEqual(len(composed["shots"]), self.fixture["shots"])
        self.assertTrue(all(s.get("material") for s in composed["shots"]))

        # 4. 生成 proposed 计划并确认审批门禁处于待审状态
        proposed = build_proposed_plan(source_events, candidates)
        self.assertEqual(proposed["smart_workflow"]["status"], "proposed")

        # 5. 显式人工决策并审批通过
        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(candidates),
            "source_events_sha256": fingerprint_render_plan(source_events),
            "decisions": [
                {
                    "shot_id": slot["shot_id"],
                    "selected_candidate_id": next(
                        (
                            c["candidate_id"]
                            for c in slot["candidates"]
                            if Path(c["path"]).name == f"scene_{i + 1:02d}.mp4"
                        ),
                        slot["candidates"][0]["candidate_id"],
                    ),
                    "confirmed": True,
                }
                for i, slot in enumerate(candidates["slots"])
            ],
        }
        approved = approve(proposed, decisions, candidates, source_events, index)
        self.assertEqual(approved["smart_workflow"]["status"], "approved")

        approved_path = work / "events.approved.json"
        approved_path.write_text(json.dumps(approved, ensure_ascii=False, indent=2), encoding="utf-8")

        # 6. 正式渲染成片 (remake.py CLI)
        out_mp4 = work / "replicated.mp4"
        res_remake = self._run_script("remake.py", str(approved_path), str(out_mp4))
        self.assertEqual(res_remake.returncode, 0, f"remake.py failed: {res_remake.stderr}\n{res_remake.stdout}")
        self.assertTrue(out_mp4.is_file())

        # 7. 验证物理可读性、帧数、FPS、时长与音轨存在性
        cap = cv2.VideoCapture(str(out_mp4))
        self.assertTrue(cap.isOpened())
        ok_read, first_frame = cap.read()
        cap.release()
        self.assertTrue(ok_read)
        self.assertEqual(list(first_frame.shape[:2]), [self.fixture["size"][1], self.fixture["size"][0]])

        meta = ffprobe_streams(str(out_mp4))
        video = next(s for s in meta["streams"] if s["codec_type"] == "video")
        audio = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
        self.assertEqual(int(video["nb_read_frames"]), self.fixture["total_frames"])
        self.assertEqual(video["avg_frame_rate"], f"{self.fixture['fps']}/1")
        self.assertAlmostEqual(float(video["duration"]), self.fixture["duration_sec"], delta=0.05)
        self.assertIsNotNone(audio, "Replicated reference output must preserve audio stream")
        self.assertAlmostEqual(float(audio["duration"]), self.fixture["duration_sec"], delta=0.1)

        # 8. 验证成片视觉切点与参考片切点对齐（±1 帧）
        output_cuts = detect_visual_cuts(str(out_mp4))
        out_cut_fidelity = evaluate_cut_fidelity(output_cuts, self.fixture["true_cuts"], tol=1)
        self.assertTrue(out_cut_fidelity["ok"], f"Output visual cut timing drift: {out_cut_fidelity}")

        # 9. 验证 check.py summary --json 结构化质量汇总
        res_summary = self._run_script(
            "check.py", "summary",
            self.fixture["ref_mp4"], str(out_mp4),
            "--events", str(approved_path),
            "--json",
        )
        self.assertEqual(res_summary.returncode, 0, f"check.py summary failed: {res_summary.stderr}\n{res_summary.stdout}")
        summary_data = json.loads(res_summary.stdout)
        self.assertTrue(summary_data["ok"])
        self.assertTrue(summary_data["timing_ok"])
        self.assertEqual(summary_data["ssim"]["frames_new"], self.fixture["total_frames"])
        self.assertTrue(summary_data["loudness"]["ok"])
        self.assertLessEqual(abs(summary_data["loudness"]["delta_lufs"]), 2.0)
        self.assertTrue(summary_data["events"]["frames_match_events"])

        # 10. 验证 scorecard.py --json 结构化盲审校验
        score_file = work / "scorecard.json"
        score_file.write_text(
            json.dumps({
                "version": "e2e-v1",
                "reviewer": "ci-verifier",
                "scores": {"action": 9.0, "pacing": 9.0, "framing": 8.5, "quality": 8.5, "audio": 9.0},
                "p0": [],
                "p1": ["F30 切点复核通过"],
            }),
            encoding="utf-8",
        )
        res_score = self._run_script("scorecard.py", str(score_file), "--json")
        self.assertEqual(res_score.returncode, 0, res_score.stdout)
        score_data = json.loads(res_score.stdout)
        self.assertTrue(score_data["ok"])
        self.assertAlmostEqual(score_data["total"], 44.0, places=2)

    def test_identity_replication_high_ssim(self):
        """原样素材复刻：全管线渲染后逐帧 SSIM 通过 check.py ssim 严格门禁 (>= 0.90)。"""
        work = self.tmp_dir / "run_identity"
        work.mkdir(parents=True, exist_ok=True)

        analysis_dir = work / "analysis"
        res_analyze = self._run_script("analyze.py", self.identity_fixture["ref_mp4"], str(analysis_dir), "--no-inspect")
        self.assertEqual(res_analyze.returncode, 0, res_analyze.stderr)

        source_events = json.loads((analysis_dir / "events.json").read_text(encoding="utf-8"))
        source_events["mode"] = "reference"
        index = build_index([self.identity_fixture["clips_dir"]], str(work / "index.json"))
        candidates = propose(source_events, index, top_k=24)
        proposed = build_proposed_plan(source_events, candidates)

        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(candidates),
            "source_events_sha256": fingerprint_render_plan(source_events),
            "decisions": [
                {
                    "shot_id": slot["shot_id"],
                    "selected_candidate_id": next(
                        (
                            c["candidate_id"]
                            for c in slot["candidates"]
                            if Path(c["path"]).name == f"scene_{i + 1:02d}.mp4" and abs(c.get("in_sec", 0.0)) < 1e-3
                        ),
                        slot["candidates"][0]["candidate_id"],
                    ),
                    "confirmed": True,
                }
                for i, slot in enumerate(candidates["slots"])
            ],
        }
        approved = approve(proposed, decisions, candidates, source_events, index)
        approved_path = work / "events.approved.json"
        approved_path.write_text(json.dumps(approved, ensure_ascii=False, indent=2), encoding="utf-8")

        out_mp4 = work / "identity_out.mp4"
        res_remake = self._run_script("remake.py", str(approved_path), str(out_mp4))
        self.assertEqual(res_remake.returncode, 0, res_remake.stderr)

        res_ssim = self._run_script("check.py", "ssim", self.identity_fixture["ref_mp4"], str(out_mp4))
        self.assertEqual(res_ssim.returncode, 0, f"SSIM gate failed:\n{res_ssim.stdout}\n{res_ssim.stderr}")
        self.assertIn("PASS", res_ssim.stdout)

        metrics = revideo_check.ssim_metrics(self.identity_fixture["ref_mp4"], str(out_mp4), min_ssim=0.9)
        self.assertTrue(metrics["ok"])
        self.assertGreaterEqual(metrics["median_ssim"], 0.95)
        self.assertGreaterEqual(metrics["min_ssim"], 0.90)

    def test_review_gate_blocks_unapproved_and_tampered_plans(self):
        """未审批 (proposed) 与审批后篡改计划必须被 remake.py 门禁拦截且不产出视频。"""
        work = self.tmp_dir / "run_gate"
        work.mkdir(parents=True, exist_ok=True)

        source_events = {
            "mode": "reference",
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 60,
            "size": [320, 180],
            "ref": self.fixture["ref_mp4"],
            "shots": [
                {"id": 1, "start": 0, "end": 30, "material": None},
                {"id": 2, "start": 30, "end": 60, "material": None},
            ],
        }
        index = build_index([self.fixture["clips_dir"]], str(work / "index.json"))
        candidates = propose(source_events, index, top_k=2)
        proposed = build_proposed_plan(source_events, candidates)

        # 1. proposed 未审批状态被拦截
        proposed_path = work / "events.proposed.json"
        proposed_path.write_text(json.dumps(proposed, ensure_ascii=False, indent=2), encoding="utf-8")
        out_blocked = work / "blocked_proposed.mp4"
        res_prop = self._run_script("remake.py", str(proposed_path), str(out_blocked))
        self.assertNotEqual(res_prop.returncode, 0)
        self.assertIn("SMART_WORKFLOW_NOT_APPROVED", res_prop.stderr + res_prop.stdout)
        self.assertFalse(out_blocked.exists())

        # 2. 审批后篡改素材入点被指纹门禁拦截
        decisions = {
            "schema_version": 1,
            "candidates_sha256": fingerprint_render_plan(candidates),
            "source_events_sha256": fingerprint_render_plan(source_events),
            "decisions": [
                {
                    "shot_id": slot["shot_id"],
                    "selected_candidate_id": slot["candidates"][0]["candidate_id"],
                    "confirmed": True,
                }
                for slot in candidates["slots"]
            ],
        }
        approved = approve(proposed, decisions, candidates, source_events, index)
        approved["shots"][0]["material_in"] = 0.25  # 篡改已批准入点
        tampered_path = work / "events.tampered.json"
        tampered_path.write_text(json.dumps(approved, ensure_ascii=False, indent=2), encoding="utf-8")
        out_tampered = work / "blocked_tampered.mp4"
        res_tamp = self._run_script("remake.py", str(tampered_path), str(out_tampered))
        self.assertNotEqual(res_tamp.returncode, 0)
        self.assertIn("SMART_WORKFLOW_APPROVAL_STALE", res_tamp.stderr + res_tamp.stdout)
        self.assertFalse(out_tampered.exists())

    def test_missing_and_corrupt_inputs_degrade_cleanly(self):
        """缺失与损坏输入在 analyze / material_index / check 中干净失败，不崩溃。"""
        work = self.tmp_dir / "run_corrupt"
        corrupt_dir = work / "corrupt_clips"
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        corrupt_mp4 = corrupt_dir / "corrupt.mp4"
        corrupt_mp4.write_bytes(b"not-a-valid-mp4-stream")
        missing_mp4 = work / "does_not_exist.mp4"

        # 1. analyze.py 对缺失/损坏输入非零退出
        res_missing = self._run_script("analyze.py", str(missing_mp4), str(work / "out_missing"), "--no-inspect")
        self.assertNotEqual(res_missing.returncode, 0)
        res_corrupt = self._run_script("analyze.py", str(corrupt_mp4), str(work / "out_corrupt"), "--no-inspect")
        self.assertNotEqual(res_corrupt.returncode, 0)

        # 2. material_index 标记损坏素材为 valid=False 而不中断建库
        idx = build_index([str(corrupt_dir)], str(work / "corrupt_index.json"))
        self.assertEqual(len(idx["assets"]), 1)
        self.assertFalse(idx["assets"][0]["valid"])

        # 3. check.ssim_metrics / check.loudness_metrics / check.summary 干净返回 ok=False
        ssim_res = revideo_check.ssim_metrics(self.fixture["ref_mp4"], str(corrupt_mp4))
        self.assertFalse(ssim_res["ok"])
        self.assertIsNotNone(ssim_res["error"])

        loud_res = revideo_check.loudness_metrics(self.fixture["ref_mp4"], str(missing_mp4))
        self.assertFalse(loud_res["ok"])

        summary_res = revideo_check.summary(self.fixture["ref_mp4"], str(corrupt_mp4))
        self.assertFalse(summary_res["ok"])

    def test_partial_match_gap_detection_and_scorecard_regression(self):
        """部分匹配场景下契约缺口检测正确阻断并生成补录单；评分低于基线被 scorecard --json 拦截。"""
        work = self.tmp_dir / "run_partial_gap"
        work.mkdir(parents=True, exist_ok=True)

        index = build_index([self.fixture["clips_dir"]], str(work / "index.json"))
        # 为全部素材标注已审核语义：第 1 段匹配第 1 镜，其余素材为不匹配的普通空镜，确保第 2 镜明确判定为 GAP/BLOCKED
        for asset in index["assets"]:
            is_match = Path(asset["path"]).name == "scene_01.mp4"
            sem = (
                {
                    "subject": "hero",
                    "action": "sword_draw",
                    "camera_motion": "static",
                    "dominant_scene": "dojo",
                    "scene_tags": ["dojo"],
                }
                if is_match
                else {
                    "subject": "scenery_empty",
                    "action": "none",
                    "camera_motion": "static",
                    "dominant_scene": "forest",
                    "scene_tags": ["forest"],
                }
            )
            asset["semantic_scope"] = "full_asset"
            asset["semantic_verified"] = True
            asset["features"].update(sem)
            asset["semantic_segments"] = [{
                "start": 0.0,
                "end": asset["duration_seconds"],
                "verified": True,
                "features": dict(sem),
            }]

        contracts = [
            ShotContract(
                id=1, start_frame=0, end_frame=30, duration_frames=30, duration_seconds=1.0,
                subject="hero", action="sword_draw", camera_motion="static", scene_type="dojo",
            ),
            ShotContract(
                id=2, start_frame=30, end_frame=60, duration_frames=30, duration_seconds=1.0,
                subject="hero", action="dragon_leap", camera_motion="pan_right", scene_type="cliff",
            ),
        ]

        gap_report = analyze_material_gaps(contracts, index, threshold=0.60)
        self.assertEqual(gap_report["status"], "BLOCKED")
        self.assertEqual(gap_report["matched_count"], 1)
        self.assertEqual(gap_report["gap_count"], 1)

        timeline = {
            "mode": "reference",
            "fps": 30.0,
            "fps_str": "30/1",
            "frames": 60,
            "shots": [
                {"id": 1, "start": 0, "end": 30},
                {"id": 2, "start": 30, "end": 60},
            ],
            "contracts": contracts,
        }
        task_sheet = work / "capture_task_sheet.md"
        with self.assertRaises(MaterialDeficitError):
            compose(timeline, index, allow_forced_fill=False, task_sheet_out=str(task_sheet))
        self.assertTrue(task_sheet.is_file())
        self.assertIn("dragon_leap", task_sheet.read_text(encoding="utf-8"))

        # Scorecard 基线对比与回退拦截
        baseline_file = work / "baseline_score.json"
        regressed_file = work / "regressed_score.json"
        baseline_file.write_text(json.dumps({
            "version": "v1", "reviewer": "qa",
            "scores": {"action": 9, "pacing": 9, "framing": 8, "quality": 8, "audio": 8},
            "p0": [], "p1": [],
        }), encoding="utf-8")
        regressed_file.write_text(json.dumps({
            "version": "v2", "reviewer": "qa",
            "scores": {"action": 6, "pacing": 7, "framing": 7, "quality": 7, "audio": 8},
            "p0": ["F45 动作错位"], "p1": [],
        }), encoding="utf-8")

        res_reg = self._run_script("scorecard.py", str(regressed_file), "--baseline", str(baseline_file), "--json")
        self.assertEqual(res_reg.returncode, 1)
        reg_json = json.loads(res_reg.stdout)
        self.assertFalse(reg_json["ok"])
        self.assertLess(reg_json["delta"], 0)
        self.assertEqual(reg_json["p0_count"], 1)

    def test_replication_benchmark_smoke(self):
        """验证轻量级端到端复刻基准可独立运行并通过全部不变量。"""
        report = run_replication_benchmark(
            shots=3,
            frames_per_shot=24,
            fps=30,
            width=160,
            height=90,
            identity_candidates=True,
        )
        self.assertTrue(report["ok"], f"Benchmark failed: {json.dumps(report, ensure_ascii=False)}")
        self.assertEqual(report["analysis"]["detected_shots"], 3)
        self.assertGreaterEqual(report["quality"]["ssim"]["median_ssim"], 0.95)
        self.assertTrue(report["scorecard"]["ok"])
        self.assertGreater(report["timings"]["total_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
