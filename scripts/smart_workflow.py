"""smart_workflow.py - 智能工作流 CLI、三模式素材编排、状态审批与决策管理 (M3)"""

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.asset_sourcing import AssetProvider, AssetSourcer, build_default_providers
from scripts.gap_analyzer import (
    MaterialDeficitError,
    analyze_reference_coverage,
    evaluate_contract_match,
    generate_capture_task_sheet,
)
from scripts.material_index import (
    CURRENT_SCHEMA_VERSION,
    build_index,
    enrich_index_with_visual_tags,
    load_index,
)
from scripts.semantic_retrieval import DEFAULT_ALLOWED_LICENSES
from scripts.shot_contract import evaluate_match_cut_transition, preflight_contracts
from scripts.smart_compose import compose
from scripts.smart_match import enumerate_windows, propose

from scripts.smart_schema import (
    fingerprint_render_plan,
    validate_decisions,
    validate_source_events,
)

try:
    from scripts.color_grade import DEFAULT_COLOR_GRADE_STRENGTH
except Exception:
    DEFAULT_COLOR_GRADE_STRENGTH = 0.6

ASSET_MODES = ("local", "hybrid", "sourced")


def _write_json_atomic(path: Path, payload: Any) -> None:
    """以同目录临时文件 + os.replace 方式原子写入 JSON，异常时清理临时文件。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_proposed_plan(events: Dict[str, Any], candidates: Dict[str, Any]) -> Dict[str, Any]:
    """将候选表中的最高分素材注入，生成待审核事件表 events.proposed.json。"""
    proposed = copy.deepcopy(events)
    slots_map = {s["shot_id"]: s.get("candidates", []) for s in candidates.get("slots", [])}
    for s in proposed.get("shots", []):
        cands = slots_map.get(s.get("id"), [])
        if cands:
            top1 = cands[0]
            s["material"] = top1.get("path")
            s["material_in"] = top1.get("in_sec")
            s["selection"] = {
                "candidate_id": top1.get("candidate_id"),
                "score": top1.get("score")
            }

    proposed["smart_workflow"] = {
        "schema_version": 1,
        "status": "proposed",
        "source_events_sha256": fingerprint_render_plan(events),
        "approval_sha256": None
    }
    return proposed


def approve(
    proposed_events: Dict[str, Any],
    decisions: Dict[str, Any],
    candidates: Dict[str, Any],
    source_events: Dict[str, Any],
    index: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """对已完成审查的方案打上审批签名，输出 events.approved.json。
    必须传入 decisions、candidates、source_events，逐镜核对决策有效性，杜绝未经人工审核放行。
    """
    if decisions is None:
        raise ValueError("SMART_WORKFLOW_DECISIONS_REQUIRED: decisions cannot be None")
    if candidates is None:
        raise ValueError("SMART_WORKFLOW_CANDIDATES_REQUIRED: candidates cannot be None")
    if source_events is None:
        raise ValueError("SMART_WORKFLOW_SOURCE_EVENTS_REQUIRED: source_events cannot be None")

    # 复刻模式下，严格核对源事件表与批准方案的切点与帧参数，禁止切点漂移
    sw = proposed_events.get("smart_workflow") or {}
    mode = sw.get("mode") or proposed_events.get("mode", "reference")
    if mode == "reference":
        for attr in ("fps", "fps_str", "frames"):
            if proposed_events.get(attr) != source_events.get(attr):
                raise ValueError(f"SMART_WORKFLOW_REFERENCE_TIMELINE_ALTERED: {attr} changed")

        p_shots = proposed_events.get("shots", [])
        s_shots = source_events.get("shots", [])
        if len(p_shots) != len(s_shots):
            raise ValueError("SMART_WORKFLOW_REFERENCE_TIMELINE_ALTERED: shot count mismatch")
        for ps, ss in zip(p_shots, s_shots):
            if ps.get("id") != ss.get("id") or ps.get("start") != ss.get("start") or ps.get("end") != ss.get("end"):
                raise ValueError(f"SMART_WORKFLOW_REFERENCE_TIMELINE_ALTERED: shot boundary changed for shot {ps.get('id')}")

    # 严格校验人工决策契约
    validate_decisions(decisions, candidates, source_events, index)

    # 校验每个镜头的实际素材与决策一致
    dec_map = {d["shot_id"]: d for d in decisions.get("decisions", [])}
    slot_cands_map = {
        s["shot_id"]: {c["candidate_id"]: c for c in s.get("candidates", [])}
        for s in candidates.get("slots", [])
    }

    approved = copy.deepcopy(proposed_events)
    # 显式指定但为空的契约属于无效智能计划，不得被当作旧手工计划。
    if (
        ("contracts" in proposed_events and not proposed_events["contracts"])
        or ("contracts" in source_events and not source_events["contracts"])
    ):
        raise MaterialDeficitError("CONTRACTS_REQUIRED: 审批计划包含空契约")
    if (proposed_events.get("contract_required") or source_events.get("contract_required")) and not (
        proposed_events.get("contracts") or source_events.get("contracts")
    ):
        raise MaterialDeficitError("CONTRACTS_REQUIRED: 智能审批缺少镜头契约")
    raw_contracts = proposed_events.get("contracts") or source_events.get("contracts")
    contracts_by_id = {}
    if raw_contracts:
        from fractions import Fraction
        fps = float(Fraction(str(proposed_events.get("fps_str") or proposed_events.get("fps") or 30)))
        parsed = preflight_contracts(
            raw_contracts,
            fps=fps,
            shots=approved["shots"],
            required=True,
            required_message="CONTRACTS_REQUIRED: 智能审批缺少镜头契约",
            error_cls=MaterialDeficitError,
        )
        contracts_by_id = {c.id: c for c in parsed}
        if index is None or not isinstance(index.get("assets"), list):
            raise MaterialDeficitError("CONTRACT_INDEX_REQUIRED: 审批含镜头契约的方案必须提供最新素材索引")
        asset_by_path = {
            asset.get("path"): asset
            for asset in index["assets"]
            if isinstance(asset, dict) and asset.get("valid") is True
        }
    contract_audit = []
    previous_selected_window = None
    for shot in approved.get("shots", []):
        sid = shot.get("id")
        dec = dec_map[sid]
        chosen_cand_id = dec["selected_candidate_id"]
        cand_meta = slot_cands_map[sid][chosen_cand_id]

        # 审批时重新按素材索引计算窗口准入，不信任候选表里的旧分数。
        if contracts_by_id:
            c = contracts_by_id[sid]
            asset = asset_by_path.get(cand_meta.get("path"))
            if asset is None:
                raise MaterialDeficitError(f"CONTRACT_ASSET_MISSING: 镜头 #{sid} 选中素材不在有效索引内")
            duration = c.duration_seconds
            windows = enumerate_windows(asset, duration)
            selected = next(
                (w for w in windows
                 if abs(w.get("in_sec", -999) - float(cand_meta.get("in_sec", -999))) < 0.002),
                None
            )
            if selected is None:
                raise MaterialDeficitError(f"CONTRACT_WINDOW_MISSING: 镜头 #{sid} 的候选时间窗口不存在")
            assessment = evaluate_contract_match(
                selected, c, require_window_evidence=True
            )
            transition = evaluate_match_cut_transition(previous_selected_window, selected, c)
            override = dec_map[sid].get("force_contract_override") is True
            reason = str(dec_map[sid].get("override_reason") or "").strip()
            requires_override = (
                assessment["status"] != "PASS"
                or transition["status"] != "PASS"
            )
            if requires_override and not (override and reason):
                raise MaterialDeficitError(
                    f"CONTRACT_NOT_VERIFIED: 镜头 #{sid} 语义状态 {assessment['status']}、"
                    f"Match Cut 状态 {transition['status']}；"
                    "人工强剪需要该镜头的 force_contract_override=true 和 override_reason"
                )
            contract_audit.append({
                "shot_id": sid,
                "path": selected.get("path"),
                "in_sec": selected.get("in_sec"),
                "status": "FORCED" if requires_override else "PASS",
                "semantic_status": assessment["status"],
                "transition_status": transition["status"],
                "reason": reason if requires_override else assessment["reason"],
            })
            previous_selected_window = selected
        # 确保镜头素材路径与入点已应用所选决策
        shot["material"] = cand_meta.get("path")
        shot["material_in"] = cand_meta.get("in_sec")
        shot["selection"] = {
            "candidate_id": chosen_cand_id,
            "score": cand_meta.get("score"),
            "confirmed": True
        }

    if contracts_by_id:
        approved["contracts"] = [contracts_by_id[s["id"]].to_dict() for s in approved["shots"]]
        approved["contract_audit"] = {
            "status": "FORCED" if any(x["status"] == "FORCED" for x in contract_audit) else "PASSED",
            "shots": contract_audit,
        }
    fp = fingerprint_render_plan(approved)
    src_fp = fingerprint_render_plan(source_events)
    approved["smart_workflow"] = {
        "schema_version": 1,
        "status": "approved",
        "source_events_sha256": src_fp,
        "approval_sha256": fp
    }
    return approved


def _serialize_gap_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """将 gap 报告中的 ShotContract 实例转换为可 JSON 序列化的字典副本。"""
    def _clean_item(item: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(item)
        if hasattr(out.get("contract"), "to_dict"):
            out["contract"] = out["contract"].to_dict()
        return out

    cleaned = dict(report)
    for key in ("gaps", "review_required", "matched_shots"):
        if isinstance(cleaned.get(key), list):
            cleaned[key] = [_clean_item(i) for i in cleaned[key]]
    return cleaned


def _has_usable_windows_for_all_shots(events: Dict[str, Any], index: Dict[str, Any]) -> bool:
    """检查当前素材索引是否至少为每个镜头提供一个可用时间窗口。"""
    valid_assets = [
        a for a in (index.get("assets") or [])
        if isinstance(a, dict) and a.get("valid") is True
    ]
    if not valid_assets:
        return False
    from fractions import Fraction
    raw_fps = events.get("fps_str") or events.get("fps") or 30.0
    try:
        fps = float(Fraction(str(raw_fps)))
        if fps <= 0:
            fps = 30.0
    except Exception:
        fps = 30.0
    for shot in events.get("shots", []):
        dur_sec = max(0.0, (shot.get("end", 30) - shot.get("start", 0)) / fps)
        if not any(enumerate_windows(asset, dur_sec) for asset in valid_assets):
            return False
    return True


def _build_asset_lookup(index: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for asset in index.get("assets") or []:
        if not isinstance(asset, dict):
            continue
        raw_p = asset.get("path")
        if not raw_p:
            continue
        lookup[str(raw_p)] = asset
        try:
            lookup[str(Path(str(raw_p)).resolve())] = asset
        except Exception:
            pass
    return lookup


def collect_attributions(
    proposed: Dict[str, Any],
    index: Dict[str, Any],
    sourcing_report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """收集时间轴中所有外源/自动检索素材的归属与署名清单（Policy 1B）。"""
    asset_lookup = _build_asset_lookup(index)
    result_by_path: Dict[str, Dict[str, Any]] = {}
    if isinstance(sourcing_report, dict):
        for item in sourcing_report.get("results") or []:
            if not isinstance(item, dict):
                continue
            lp = item.get("local_path")
            if lp:
                result_by_path[str(lp)] = item
                try:
                    result_by_path[str(Path(str(lp)).resolve())] = item
                except Exception:
                    pass

    attributions: List[Dict[str, Any]] = []
    for shot in proposed.get("shots", []):
        mat = shot.get("material")
        if not mat:
            continue
        mat_str = str(mat)
        asset = asset_lookup.get(mat_str)
        if asset is None:
            try:
                asset = asset_lookup.get(str(Path(mat_str).resolve()))
            except Exception:
                asset = None
        src_item = result_by_path.get(mat_str)
        if src_item is None:
            try:
                src_item = result_by_path.get(str(Path(mat_str).resolve()))
            except Exception:
                src_item = None

        sourcing = (asset.get("sourcing") if isinstance(asset, dict) else None) or {}
        is_sourced = bool(
            (isinstance(asset, dict) and asset.get("source_origin") == "sourced")
            or sourcing
            or src_item
        )
        if not is_sourced:
            continue

        cand = (src_item.get("candidate") if isinstance(src_item, dict) else None) or {}
        cand_meta = cand.get("metadata") if isinstance(cand.get("metadata"), dict) else {}
        provider = str(sourcing.get("provider") or cand.get("provider") or (src_item or {}).get("provider") or "unknown")
        title = str(sourcing.get("title") or cand.get("title") or Path(mat_str).stem)
        lic = str(sourcing.get("license") or cand.get("license") or "unknown")
        attribution = str(sourcing.get("attribution") or cand.get("attribution") or provider)
        source_url = str(
            sourcing.get("source_url")
            or cand_meta.get("pexels_url")
            or cand_meta.get("page_url")
            or cand_meta.get("source_url")
            or cand.get("preview_url")
            or cand.get("download_url")
            or ""
        )
        attributions.append({
            "shot_id": shot.get("id"),
            "provider": provider,
            "title": title,
            "license": lic,
            "attribution": attribution,
            "source_url": source_url,
            "asset_id": asset.get("asset_id") if isinstance(asset, dict) else None,
            "material": mat_str,
            "promoted_from_image": bool(sourcing.get("promoted_from_image") or shot.get("promoted_from_image")),
        })
    return attributions


def render_attributions_markdown(attributions: Sequence[Dict[str, Any]]) -> str:
    """将外源素材归属清单渲染为可读的 Markdown 文档（attributions.md）。"""
    lines = [
        "# Asset Attributions",
        "",
    ]
    if not attributions:
        lines.append("No external sourced assets were used in this timeline.")
        lines.append("")
        return "\n".join(lines)

    lines.extend([
        "| Shot | Provider | Title | License | Attribution | Source URL |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for item in attributions:
        def _cell(val: Any) -> str:
            return str(val or "").replace("|", "\\|").replace("\n", " ").strip()

        lines.append(
            f"| {_cell(item.get('shot_id'))} "
            f"| {_cell(item.get('provider'))} "
            f"| {_cell(item.get('title'))} "
            f"| {_cell(item.get('license'))} "
            f"| {_cell(item.get('attribution'))} "
            f"| {_cell(item.get('source_url'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def _tag_promoted_image_shots(
    proposed: Dict[str, Any],
    index: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """为由静图 Ken Burns 动效降级生成的镜头打上显式 promoted_from_image 标记（Policy 2A）。"""
    asset_lookup = _build_asset_lookup(index)
    promoted_shots: List[Dict[str, Any]] = []
    for shot in proposed.get("shots", []):
        mat = shot.get("material")
        if not mat:
            continue
        asset = asset_lookup.get(str(mat))
        if asset is None:
            try:
                asset = asset_lookup.get(str(Path(str(mat)).resolve()))
            except Exception:
                asset = None
        sourcing = (asset.get("sourcing") if isinstance(asset, dict) else None) or {}
        if sourcing.get("promoted_from_image") is True:
            motion_meta = {
                "source_image_path": sourcing.get("source_image_path"),
                "motion_preset": sourcing.get("motion_preset", "auto"),
                "provider": sourcing.get("provider"),
            }
            shot["promoted_from_image"] = True
            shot["image_motion"] = motion_meta
            promoted_shots.append({
                "shot_id": shot.get("id"),
                "material": str(mat),
                **motion_meta,
            })
    return promoted_shots


def _collect_degraded_warnings(
    proposed: Dict[str, Any],
    final_gaps: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """根据最终缺口分析与实际选中素材，构建 degraded_shots 与 contract_warnings（Policy 4B）。"""
    shot_by_id = {s.get("id"): s for s in proposed.get("shots", []) if isinstance(s, dict)}
    degraded_shots: List[Dict[str, Any]] = []
    contract_warnings: List[Dict[str, Any]] = []

    def _record(item: Dict[str, Any], gap_status: str) -> None:
        sid = item.get("shot_id")
        shot = shot_by_id.get(sid) or {}
        missing_reqs: List[str] = []
        for field_name in ("mismatches", "missing"):
            vals = item.get(field_name)
            if isinstance(vals, list):
                for v in vals:
                    vs = str(v).strip()
                    if vs and vs not in missing_reqs:
                        missing_reqs.append(vs)
        reason = str(item.get("reason") or "contract_threshold_not_met")
        sel = shot.get("selection") if isinstance(shot.get("selection"), dict) else {}
        score_val = sel.get("score")
        if score_val is None:
            score_val = item.get("best_score")
        selected_asset = shot.get("material") or item.get("best_candidate")

        degraded_entry = {
            "shot_id": sid,
            "status": gap_status,
            "reason": reason,
            "missing_requirements": missing_reqs,
            "selected_asset": selected_asset,
            "score": score_val,
        }
        warning_entry = {
            "shot_id": sid,
            "severity": "warning",
            "code": "CONTRACT_DEGRADED",
            "message": f"Shot {sid}: {reason}",
            "reason": reason,
            "missing_requirements": missing_reqs,
            "selected_asset": selected_asset,
            "score": score_val,
        }
        degraded_shots.append(degraded_entry)
        contract_warnings.append(warning_entry)
        if isinstance(shot, dict) and shot:
            shot["degraded"] = True
            shot["contract_warning"] = warning_entry

    for g in final_gaps.get("gaps") or []:
        if isinstance(g, dict):
            _record(g, "GAP")
    for r in final_gaps.get("review_required") or []:
        if isinstance(r, dict):
            _record(r, "REVIEW_REQUIRED")

    return degraded_shots, contract_warnings


def run_smart_workflow(
    events: Dict[str, Any],
    asset_mode: str = "hybrid",
    media_roots: Optional[Sequence[str]] = None,
    index: Optional[Dict[str, Any]] = None,
    index_path: Optional[str] = None,
    download_dir: Optional[str] = None,
    providers: Optional[Sequence[AssetProvider]] = None,
    provider_names: Optional[Sequence[str]] = None,
    catalog_dir: Optional[str] = None,
    catalog_manifest: Optional[str] = None,
    offline: bool = False,
    min_match_score: float = 0.55,
    contract_threshold: float = 0.60,
    auto_verify_sourced: bool = False,
    use_compose: bool = False,
    top_k: int = 3,
    beam_width: int = 8,
    preset: str = "default",
    allow_forced_fill: bool = False,
    allow_degraded: bool = True,
    task_sheet_out: Optional[str] = None,
    sourcing_plan_out: Optional[str] = None,
    auto_tag: bool = False,
    extra_providers: Optional[Sequence[str]] = None,
    image_catalog_dir: Optional[str] = None,
    image_providers: Optional[Sequence[Any]] = None,
    allow_image_fallback: bool = True,
    allowed_licenses: Optional[Sequence[str]] = DEFAULT_ALLOWED_LICENSES,
    smart_reframe: bool = False,
    color_grade: Optional[Any] = None,
    color_grade_strength: float = DEFAULT_COLOR_GRADE_STRENGTH,
    overlays: Optional[Any] = None,
    review_report_out: Optional[str] = None,
    contact_sheet_out: Optional[str] = None,
    attributions_out: Optional[str] = None,
) -> Dict[str, Any]:
    """端到端智能复刻工作流编排，统一支持三种素材模式：
    - local: 仅使用本地素材池，不触发自动检索；
    - hybrid: 先匹配本地素材，仅对缺口镜头自动检索/下载并回写索引；
    - sourced: 无需本地素材池，按参考片需求自动检索/下载全部所需镜头并索引组接。

    所有模式均严格保留 proposed -> approve 审批门禁，绝不自动放行渲染。
    """
    mode = str(asset_mode or "hybrid").strip().lower()
    if mode not in ASSET_MODES:
        raise ValueError(f"Unsupported asset_mode '{asset_mode}', expected one of {ASSET_MODES}")

    validate_source_events(events)

    # 1. 初始化素材索引
    effective_index_path: Optional[str] = index_path
    built_fresh_index = False
    if mode == "sourced":
        current_index: Dict[str, Any] = {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "assets": [],
        }
    elif index is not None:
        current_index = copy.deepcopy(index)
    elif media_roots:
        roots = [str(r) for r in media_roots if r]
        effective_index_path = index_path or str(Path(download_dir or ".") / "material_index.json")
        current_index = build_index(roots, effective_index_path, events=events, auto_tag=auto_tag)
        built_fresh_index = True
    elif index_path and Path(index_path).is_file():
        current_index = load_index(index_path)
    else:
        current_index = {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "assets": [],
        }

    if auto_tag and not built_fresh_index and current_index.get("assets"):
        needs_enrich = any(
            isinstance(a, dict) and (not a.get("visual_tags") or not a.get("color_mood"))
            for a in current_index.get("assets", [])
        )
        if needs_enrich:
            current_index = enrich_index_with_visual_tags(
                current_index,
                index_path=effective_index_path,
            )

    # 2. 初始覆盖率与缺口分析
    initial_gaps = analyze_reference_coverage(
        events,
        current_index,
        contract_threshold=contract_threshold,
        min_match_score=min_match_score,
        preset=preset,
    )

    # 3. 缺口驱动自动素材获取（hybrid / sourced）
    sourcing_report: Optional[Dict[str, Any]] = None
    if mode in ("hybrid", "sourced") and initial_gaps.get("gap_count", 0) > 0:
        active_providers = (
            list(providers)
            if providers is not None
            else build_default_providers(
                provider_names=provider_names,
                catalog_dir=catalog_dir,
                catalog_manifest=catalog_manifest,
                offline=offline,
                extra_providers=extra_providers,
                image_catalog_dir=image_catalog_dir,
            )
        )
        effective_image_fallback = bool(allow_image_fallback)
        effective_allowed_licenses = (
            list(DEFAULT_ALLOWED_LICENSES)
            if allowed_licenses is None
            else (list(allowed_licenses) if allowed_licenses else None)
        )
        sourcer = AssetSourcer(
            providers=active_providers,
            download_dir=download_dir,
            offline=offline,
            auto_verify_sourced=auto_verify_sourced,
            image_providers=image_providers,
            allow_image_fallback=effective_image_fallback,
            allowed_licenses=effective_allowed_licenses,
        )
        current_index, sourcing_report = sourcer.source_for_gaps(
            initial_gaps,
            events,
            current_index,
            index_path=effective_index_path,
            sourcing_plan_out=sourcing_plan_out,
        )
        if auto_tag and sourcing_report.get("sourced_count", 0) > 0:
            current_index = enrich_index_with_visual_tags(
                current_index,
                index_path=effective_index_path,
            )

    # 4. 获取后复查覆盖率
    final_gaps = (
        analyze_reference_coverage(
            events,
            current_index,
            contract_threshold=contract_threshold,
            min_match_score=min_match_score,
            preset=preset,
        )
        if sourcing_report is not None
        else initial_gaps
    )

    # 5. 若仍有缺口或待复核：
    #    - 严格契约模式（allow_degraded=False 且未授权 allow_forced_fill）或素材池无可用窗口时，优雅阻断并产出补录单；
    #    - 默认降级组装模式（Policy 4B，allow_degraded=True 且每镜存在可用候选窗口）时，继续组装 proposed 并显式记录警告。
    is_degraded_assembly = False
    if final_gaps["status"] != "PASSED":
        can_degrade = (bool(allow_degraded) or bool(allow_forced_fill)) and _has_usable_windows_for_all_shots(
            events, current_index
        )
        if not can_degrade:
            sheet_path: Optional[str] = None
            if task_sheet_out and final_gaps.get("mode") == "contract":
                generate_capture_task_sheet(final_gaps, Path(task_sheet_out))
                sheet_path = str(task_sheet_out)
            status_label = "review_required" if final_gaps["status"] == "REVIEW_REQUIRED" else "blocked"
            return {
                "status": status_label,
                "asset_mode": mode,
                "index": current_index,
                "initial_gaps": _serialize_gap_report(initial_gaps),
                "sourcing_report": sourcing_report,
                "final_gaps": _serialize_gap_report(final_gaps),
                "task_sheet_path": sheet_path,
                "candidates": None,
                "proposed": None,
                "degraded": False,
                "degraded_shots": [],
                "contract_warnings": [],
                "promoted_shots": [],
                "attributions": [],
            }
        is_degraded_assembly = True

    # 6. 生成候选推荐 / 波束搜索组接方案（状态始终为 proposed，绝不自动放行）
    if use_compose:
        proposed = compose(
            events,
            current_index,
            beam_width=beam_width,
            top_k=top_k,
            preset=preset,
            allow_forced_fill=allow_forced_fill,
            task_sheet_out=task_sheet_out,
            allow_degraded=is_degraded_assembly,
        )
        candidates = {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "slots": [
                {
                    "shot_id": s["id"],
                    "candidates": s.get("candidates", []),
                }
                for s in proposed.get("shots", [])
            ],
        }
        proposed["smart_workflow"] = {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "status": "proposed",
            "mode": events.get("mode", "reference"),
            "asset_mode": mode,
            "source_events_sha256": fingerprint_render_plan(events),
            "approval_sha256": None,
        }
    else:
        candidates = propose(
            events,
            current_index,
            top_k=top_k,
            contract_threshold=contract_threshold,
            allow_degraded=is_degraded_assembly,
        )
        proposed = build_proposed_plan(events, candidates)
        proposed["smart_workflow"]["mode"] = events.get("mode", "reference")
        proposed["smart_workflow"]["asset_mode"] = mode

    # Policy 2A: 标记由静图 Ken Burns 动效降级生成的镜头
    promoted_shots = _tag_promoted_image_shots(proposed, current_index)

    # Policy 4B: 若为降级组装，显式记录 degraded_shots 与 contract_warnings
    degraded_shots: List[Dict[str, Any]] = []
    contract_warnings: List[Dict[str, Any]] = []
    if is_degraded_assembly:
        degraded_shots, contract_warnings = _collect_degraded_warnings(proposed, final_gaps)
        proposed["degraded_shots"] = degraded_shots
        proposed["contract_warnings"] = contract_warnings
        proposed["smart_workflow"]["degraded"] = True

    # Policy 1B: 自动收集外源素材归属清单并写入 proposed
    attributions = collect_attributions(proposed, current_index, sourcing_report=sourcing_report)
    if attributions:
        proposed["attributions"] = attributions

    # 仅在显式配置时写入可选后期管线配置，默认保持原计划结构 100% 不变
    if smart_reframe:
        if isinstance(smart_reframe, dict):
            proposed["reframe"] = dict(smart_reframe)
        else:
            proposed["reframe"] = {"enabled": True}
    if color_grade:
        if isinstance(color_grade, dict):
            cg_cfg = dict(color_grade)
            cg_cfg.setdefault("strength", float(color_grade_strength))
            proposed["color_grade"] = cg_cfg
        elif isinstance(color_grade, str):
            proposed["color_grade"] = {
                "enabled": True,
                "reference": color_grade,
                "strength": float(color_grade_strength),
            }
        else:
            proposed["color_grade"] = {
                "enabled": True,
                "strength": float(color_grade_strength),
            }
    if overlays:
        if isinstance(overlays, dict):
            proposed["overlays"] = dict(overlays)
        elif isinstance(overlays, str):
            proposed["overlays"] = {"enabled": True, "track": overlays}

    result_payload: Dict[str, Any] = {
        "status": "ready",
        "asset_mode": mode,
        "index": current_index,
        "initial_gaps": _serialize_gap_report(initial_gaps),
        "sourcing_report": sourcing_report,
        "final_gaps": _serialize_gap_report(final_gaps),
        "candidates": candidates,
        "proposed": proposed,
        "degraded": bool(degraded_shots),
        "degraded_shots": degraded_shots,
        "contract_warnings": contract_warnings,
        "promoted_shots": promoted_shots,
        "attributions": attributions,
    }

    if attributions_out:
        attr_path = Path(attributions_out)
        attr_path.parent.mkdir(parents=True, exist_ok=True)
        attr_path.write_text(render_attributions_markdown(attributions), encoding="utf-8")
        result_payload["attributions_path"] = str(attr_path)

    if review_report_out or contact_sheet_out:
        try:
            from scripts.visual_review import generate_contact_sheet, generate_html_review_report
        except ImportError:
            from visual_review import generate_contact_sheet, generate_html_review_report  # type: ignore[no-redef]
        if review_report_out:
            report_path = generate_html_review_report(proposed, review_report_out)
            result_payload["review_report_path"] = report_path
        if contact_sheet_out:
            sheet_path = generate_contact_sheet(proposed, contact_sheet_out)
            result_payload["contact_sheet_path"] = sheet_path

    return result_payload


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="revideo 智能工作流：支持 local / hybrid / sourced 三模式素材匹配与自动补缺。"
    )
    parser.add_argument("--events", required=True, help="参考片事件表 events.json 路径")
    parser.add_argument(
        "--asset-mode",
        choices=ASSET_MODES,
        default="hybrid",
        help="素材获取模式：local（仅本地）、hybrid（本地优先+缺口自动检索）、sourced（完全自动检索）",
    )
    parser.add_argument(
        "--media-root",
        action="append",
        default=[],
        help="本地素材目录（可重复指定多个；sourced 模式下可省略）",
    )
    parser.add_argument("--index", help="已有或目标素材索引 index.json 路径")
    parser.add_argument("--download-dir", help="自动获取素材的本地保存目录")
    parser.add_argument(
        "--provider",
        action="append",
        default=[],
        help="启用的素材提供者（如 pexels、pixabay、local_catalog，可重复指定）",
    )
    parser.add_argument("--catalog-dir", help="离线本地素材库目录（用于 local_catalog 提供者）")
    parser.add_argument("--catalog-manifest", help="离线素材清单 JSON（用于 local_catalog 提供者）")
    parser.add_argument("--offline", action="store_true", help="强制离线模式（不访问外部 API，缺口输出采购/补录计划）")
    parser.add_argument("--min-match-score", type=float, default=0.55, help="无契约模式下的本地最低匹配分阈值")
    parser.add_argument("--contract-threshold", type=float, default=0.60, help="契约模式下的语义匹配阈值")
    parser.add_argument("--auto-verify-sourced", action="store_true", help="将自动获取的素材标记为已核验以通过契约门禁")
    parser.add_argument("--compose", action="store_true", help="使用波束搜索全局组接（compose）替代逐镜推荐（propose）")
    parser.add_argument("--top-k", type=int, default=3, help="每镜保留候选数量")
    parser.add_argument("--beam-width", type=int, default=8, help="波束搜索宽度（启用 --compose 时有效）")
    parser.add_argument("--preset", default="default", help="打分预设（default / travelogue）")
    parser.add_argument("--allow-forced-fill", action="store_true", help="显式授权在存在缺口时降级强行填充")
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        dest="allow_degraded",
        default=True,
        help="契约未完全达标但存在可用候选时，默认允许带显式警告的降级组装（Policy 4B，默认启用）",
    )
    parser.add_argument(
        "--strict-contracts",
        action="store_false",
        dest="allow_degraded",
        help="启用严格契约阻断模式（任一镜头未达契约阈值即阻断并输出补录单）",
    )
    parser.add_argument(
        "--allowed-licenses",
        action="append",
        default=[],
        help="外源素材允许的许可证列表（逗号分隔或重复指定，默认 CC0,CC-BY）",
    )
    parser.add_argument("--auto-tag", action="store_true", help="使用 visual_tagger 为素材自动补充 visual_tags/framing/motion_level/color_mood")
    parser.add_argument(
        "--extra-providers",
        action="append",
        default=[],
        help="启用的扩展素材提供者（如 wikimedia、unsplash、openverse、local_image_catalog，可重复或逗号分隔）",
    )
    parser.add_argument("--image-catalog-dir", help="本地静图目录（配合静图 Ken Burns 动效降级自动合成镜头）")
    parser.add_argument(
        "--image-fallback",
        "--allow-image-fallback",
        action="store_true",
        dest="allow_image_fallback",
        default=True,
        help="视频提供者无匹配时启用静图 Ken Burns 动效降级（Policy 2A，默认启用）",
    )
    parser.add_argument(
        "--no-image-fallback",
        action="store_false",
        dest="allow_image_fallback",
        help="禁用静图 Ken Burns 动效降级",
    )
    parser.add_argument("--smart-reframe", action="store_true", help="在方案中启用跨比例智能重构图（smart_reframe）")
    parser.add_argument("--color-grade", action="store_true", help="在方案中启用自动调色风格匹配（color_grade）")
    parser.add_argument("--reference-color", help="调色参考视频/图片、色彩配置 JSON 或 .cube LUT 路径（自动启用 --color-grade）")
    parser.add_argument(
        "--color-grade-strength",
        type=float,
        default=DEFAULT_COLOR_GRADE_STRENGTH,
        help="自动调色强度 [0.0, 1.0]（Policy 3B，默认 0.6）",
    )
    parser.add_argument("--overlays", "--overlay-track", dest="overlays", help="字幕/花字覆盖轨路径（.srt / .ass / .json）")
    parser.add_argument("--review-report", help="生成并排视觉审片 HTML 报告路径（visual_review）")
    parser.add_argument("--contact-sheet", help="生成并排视觉审片 PNG 联系表路径（visual_review）")
    parser.add_argument("--out-dir", required=True, help="输出目录（写入 proposed/candidates/report 等产物）")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    events_path = Path(args.events)
    events = json.loads(events_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = args.index or str(out_dir / "material_index.json")
    download_dir = args.download_dir or str(out_dir / "sourced_assets")
    task_sheet_out = str(out_dir / "capture_task_sheet.md")
    sourcing_plan_out = str(out_dir / "sourcing_plan.json")
    attributions_out = str(out_dir / "attributions.md")

    parsed_licenses: Optional[List[str]] = None
    if args.allowed_licenses:
        parsed_licenses = []
        for item in args.allowed_licenses:
            for part in str(item or "").split(","):
                tok = part.strip()
                if tok and tok not in parsed_licenses:
                    parsed_licenses.append(tok)

    color_grade_opt: Optional[Any] = None
    if args.reference_color:
        color_grade_opt = {
            "enabled": True,
            "reference": args.reference_color,
            "strength": args.color_grade_strength,
        }
    elif args.color_grade:
        color_grade_opt = {
            "enabled": True,
            "strength": args.color_grade_strength,
        }

    result = run_smart_workflow(
        events=events,
        asset_mode=args.asset_mode,
        media_roots=args.media_root or None,
        index_path=index_path,
        download_dir=download_dir,
        provider_names=args.provider or None,
        catalog_dir=args.catalog_dir,
        catalog_manifest=args.catalog_manifest,
        offline=args.offline,
        min_match_score=args.min_match_score,
        contract_threshold=args.contract_threshold,
        auto_verify_sourced=args.auto_verify_sourced,
        use_compose=args.compose,
        top_k=args.top_k,
        beam_width=args.beam_width,
        preset=args.preset,
        allow_forced_fill=args.allow_forced_fill,
        allow_degraded=args.allow_degraded,
        task_sheet_out=task_sheet_out,
        sourcing_plan_out=sourcing_plan_out,
        auto_tag=args.auto_tag,
        extra_providers=args.extra_providers or None,
        image_catalog_dir=args.image_catalog_dir,
        allow_image_fallback=args.allow_image_fallback,
        allowed_licenses=parsed_licenses if parsed_licenses else DEFAULT_ALLOWED_LICENSES,
        smart_reframe=args.smart_reframe,
        color_grade=color_grade_opt,
        color_grade_strength=args.color_grade_strength,
        overlays=args.overlays,
        review_report_out=args.review_report,
        contact_sheet_out=args.contact_sheet,
        attributions_out=attributions_out,
    )

    if result.get("candidates") is not None:
        _write_json_atomic(out_dir / "candidates.json", result["candidates"])
    if result.get("proposed") is not None:
        _write_json_atomic(out_dir / "events.proposed.json", result["proposed"])

    summary = {
        "status": result["status"],
        "asset_mode": result["asset_mode"],
        "initial_gaps": result["initial_gaps"],
        "sourcing_report": result["sourcing_report"],
        "final_gaps": result["final_gaps"],
        "degraded": result.get("degraded", False),
        "degraded_shots": result.get("degraded_shots", []),
        "contract_warnings": result.get("contract_warnings", []),
        "promoted_shots": result.get("promoted_shots", []),
        "attributions": result.get("attributions", []),
        "attributions_path": result.get("attributions_path"),
    }
    _write_json_atomic(out_dir / "workflow_report.json", summary)
    print(json.dumps({
        "status": result["status"],
        "asset_mode": result["asset_mode"],
        "matched_count": result["final_gaps"]["matched_count"],
        "gap_count": result["final_gaps"]["gap_count"],
        "out_dir": str(out_dir),
    }, ensure_ascii=False))
    return 0 if result["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
