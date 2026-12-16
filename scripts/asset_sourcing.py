"""asset_sourcing.py - 需求驱动的自动化素材检索、下载适配与离线降级管线"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from scripts.material_index import (
    classify_orientation,
    compute_aspect_ratio,
    discover_assets,
    index_single_asset,
    merge_assets_into_index,
    probe_asset,
)


_TOKEN_TO_QUERY = {
    "player_character": "person",
    "npc": "person",
    "scenery_empty": "landscape scenery no people",
    "environment": "environment scenery",
    "close_up": "close up",
    "medium_shot": "medium shot",
    "full_shot": "full body",
    "long_shot": "wide shot",
    "pan_right": "panning",
    "pan_left": "panning",
    "push_in": "zoom in",
    "pull_out": "zoom out",
    "sheathing_sword": "sword martial arts",
    "pose_drinking": "drinking cup",
    "walking_right": "walking",
    "snow_mountain": "snow mountain",
    "sea_cloud": "sea of clouds mountain",
    "bamboo_forest": "bamboo forest",
    "watermill": "watermill village",
    "scenic": "scenic landscape",
}

_STOP_TOKENS = {"", "any", "unknown", "none", "static", "default", "scenic_neutral"}


def _sanitize_filename(value: str, default: str = "asset") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._-")
    return cleaned[:80] if cleaned else default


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


def _split_tokens(value: Any) -> List[str]:
    if isinstance(value, str) and value.strip():
        return [t.strip().lower() for t in re.split(r"[,;/\s]+", value.strip()) if t.strip()]
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip().lower())
        return out
    return []


@dataclass
class AssetRequirement:
    shot_id: Any
    duration_seconds: float
    min_duration_seconds: float
    orientation: str = "any"
    aspect_ratio: Optional[float] = None
    min_width: Optional[int] = None
    min_height: Optional[int] = None
    subject: str = "any"
    action: str = "any"
    scene_type: str = "any"
    camera_motion: str = "any"
    framing: str = "any"
    motion_type: str = "any"
    visual_tags: List[str] = field(default_factory=list)
    role: str = "ambient"
    notes: str = ""
    gap_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchQuery:
    shot_id: Any
    keywords: List[str]
    query_text: str
    orientation: str = "any"
    min_duration: float = 1.0
    max_duration: Optional[float] = None
    media_type: str = "video"
    tags: List[str] = field(default_factory=list)
    requirement: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SourcedAssetCandidate:
    provider: str
    provider_asset_id: str
    title: str
    download_url: str
    duration_seconds: float
    width: Optional[int] = None
    height: Optional[int] = None
    orientation: str = "unknown"
    fps: Optional[float] = None
    preview_url: str = ""
    tags: List[str] = field(default_factory=list)
    license: str = "unknown"
    attribution: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SourcedAssetResult:
    shot_id: Any
    status: str  # sourced | offline_fallback | no_results | error
    query: Dict[str, Any]
    provider: Optional[str] = None
    local_path: Optional[str] = None
    asset_entry: Optional[Dict[str, Any]] = None
    candidate: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    fallback_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # 避免在摘要报告中冗余展开大量采样帧
        if isinstance(data.get("asset_entry"), dict):
            data["asset_entry"] = {
                k: v for k, v in data["asset_entry"].items() if k != "sampled_frames"
            }
        return data


def build_shot_requirement(
    shot: Optional[Dict[str, Any]],
    contract: Any = None,
    events: Optional[Dict[str, Any]] = None,
    gap_reason: str = "",
) -> AssetRequirement:
    """从参考片镜头条目、叙事契约与全局视频规格构建结构化素材需求。"""
    shot_dict = shot if isinstance(shot, dict) else {}
    c_dict = (
        contract.to_dict() if hasattr(contract, "to_dict")
        else (contract if isinstance(contract, dict) else {})
    )
    events_dict = events if isinstance(events, dict) else {}

    raw_fps = events_dict.get("fps_str") or events_dict.get("fps") or 30.0
    try:
        fps = float(Fraction(str(raw_fps)))
        if fps <= 0:
            fps = 30.0
    except Exception:
        fps = 30.0

    shot_id = c_dict.get("id", shot_dict.get("id", 0))
    if c_dict.get("duration_seconds"):
        dur_sec = float(c_dict["duration_seconds"])
    else:
        start = int(shot_dict.get("start", 0))
        end = int(shot_dict.get("end", 30))
        dur_sec = max(0.1, round((end - start) / fps, 4))

    ref_size = events_dict.get("size")
    ref_w = int(ref_size[0]) if isinstance(ref_size, (list, tuple)) and len(ref_size) >= 2 and ref_size[0] else None
    ref_h = int(ref_size[1]) if isinstance(ref_size, (list, tuple)) and len(ref_size) >= 2 and ref_size[1] else None

    visual_style = c_dict.get("visual_style") if isinstance(c_dict.get("visual_style"), dict) else {}
    orientation = (
        shot_dict.get("target_orientation")
        or shot_dict.get("orientation")
        or visual_style.get("orientation")
        or classify_orientation(ref_w, ref_h)
    )
    if not orientation or orientation == "unknown":
        orientation = "any"

    aspect_ratio = (
        shot_dict.get("target_aspect_ratio")
        or visual_style.get("aspect_ratio")
        or compute_aspect_ratio(ref_w, ref_h)
    )

    subject = str(c_dict.get("subject") or shot_dict.get("subject") or "any")
    action = str(c_dict.get("action") or shot_dict.get("action") or "any")
    scene_type = str(
        c_dict.get("scene_type")
        or shot_dict.get("target_scene")
        or shot_dict.get("scene")
        or "any"
    )
    camera_motion = str(
        c_dict.get("camera_motion")
        or shot_dict.get("camera_motion")
        or shot_dict.get("target_direction")
        or "any"
    )
    framing = str(c_dict.get("framing") or shot_dict.get("framing") or "any")
    target_energy = float(shot_dict.get("target_energy", 0.5))
    motion_type = "dynamic" if target_energy > 0.6 else ("calm" if target_energy < 0.35 else "moderate")

    raw_tags: List[str] = []
    for source_tags in (
        shot_dict.get("visual_tags"),
        shot_dict.get("scene_tags"),
        visual_style.get("tags"),
    ):
        raw_tags.extend(_split_tokens(source_tags))
    dedup_tags = list(dict.fromkeys(t for t in raw_tags if t not in _STOP_TOKENS))

    return AssetRequirement(
        shot_id=shot_id,
        duration_seconds=round(dur_sec, 4),
        min_duration_seconds=round(dur_sec, 4),
        orientation=str(orientation).lower(),
        aspect_ratio=aspect_ratio,
        min_width=ref_w,
        min_height=ref_h,
        subject=subject,
        action=action,
        scene_type=scene_type,
        camera_motion=camera_motion,
        framing=framing,
        motion_type=motion_type,
        visual_tags=dedup_tags,
        role=str(c_dict.get("narrative_role") or shot_dict.get("role") or "ambient"),
        notes=str(c_dict.get("notes") or shot_dict.get("notes") or ""),
        gap_reason=gap_reason,
    )


def build_search_query(requirement: AssetRequirement) -> SearchQuery:
    """将结构化镜头需求转化为可供外部或本地目录检索的标准化 SearchQuery。"""
    keywords: List[str] = []

    def _add_term(raw: str) -> None:
        norm = str(raw or "").strip().lower()
        if norm in _STOP_TOKENS:
            return
        mapped = _TOKEN_TO_QUERY.get(norm, norm.replace("_", " "))
        for part in mapped.split():
            if part not in keywords:
                keywords.append(part)

    _add_term(requirement.scene_type)
    _add_term(requirement.action)
    _add_term(requirement.subject)
    for tag in requirement.visual_tags:
        _add_term(tag)
    if requirement.framing not in _STOP_TOKENS:
        _add_term(requirement.framing)
    if requirement.camera_motion not in _STOP_TOKENS:
        _add_term(requirement.camera_motion)

    if not keywords:
        if requirement.role == "highlight" or requirement.motion_type == "dynamic":
            keywords = ["cinematic", "action", "dynamic"]
        else:
            keywords = ["cinematic", "scenic", "ambient"]

    query_text = " ".join(keywords[:8])
    tags = list(dict.fromkeys(
        [t for t in [requirement.scene_type, requirement.subject, requirement.action] if t.lower() not in _STOP_TOKENS]
        + list(requirement.visual_tags)
    ))

    return SearchQuery(
        shot_id=requirement.shot_id,
        keywords=keywords,
        query_text=query_text,
        orientation=requirement.orientation,
        min_duration=requirement.min_duration_seconds,
        max_duration=round(max(requirement.duration_seconds * 12.0, 30.0), 2),
        media_type="video",
        tags=tags,
        requirement=requirement.to_dict(),
    )


def score_sourced_candidate(requirement: AssetRequirement, candidate: SourcedAssetCandidate) -> float:
    """根据时长、画面方向、分辨率与关键词/标签重合度对检索候选进行综合打分。"""
    if candidate.duration_seconds + 1e-6 < requirement.duration_seconds:
        return 0.0

    # 1. 时长充裕度（避免过短，也避免超长素材）
    dur_ratio = candidate.duration_seconds / max(requirement.duration_seconds, 0.1)
    if (1.0 - 1e-6) <= dur_ratio <= 8.0:
        dur_score = 1.0
    elif dur_ratio <= 20.0:
        dur_score = 0.85
    else:
        dur_score = 0.70

    # 2. 方向与宽高比匹配
    cand_orient = candidate.orientation
    if cand_orient in ("", "unknown") and candidate.width and candidate.height:
        cand_orient = classify_orientation(candidate.width, candidate.height)
    if requirement.orientation in ("any", "unknown") or cand_orient in ("", "unknown"):
        orient_score = 0.85
    elif requirement.orientation == cand_orient:
        orient_score = 1.0
    elif "square" in (requirement.orientation, cand_orient):
        orient_score = 0.60
    else:
        orient_score = 0.15

    # 3. 关键词 / 标签重合度
    req_tokens = set()
    for field_val in (
        requirement.scene_type,
        requirement.subject,
        requirement.action,
        requirement.camera_motion,
        requirement.framing,
    ):
        norm = str(field_val or "").strip().lower()
        if norm not in _STOP_TOKENS:
            req_tokens.add(norm)
            req_tokens.update(norm.replace("_", " ").split())
            if norm in _TOKEN_TO_QUERY:
                req_tokens.update(_TOKEN_TO_QUERY[norm].split())
    for t in requirement.visual_tags:
        req_tokens.add(t.lower())
        req_tokens.update(t.lower().replace("_", " ").split())

    cand_tokens = set()
    for t in candidate.tags:
        cand_tokens.add(t.lower())
        cand_tokens.update(t.lower().replace("_", " ").split())
    cand_tokens.update(re.findall(r"[a-z0-9_]+", (candidate.title or "").lower()))
    meta = candidate.metadata if isinstance(candidate.metadata, dict) else {}
    for k in ("scene", "dominant_scene", "subject", "action", "camera_motion", "framing"):
        val = meta.get(k)
        if isinstance(val, str) and val.strip():
            cand_tokens.add(val.strip().lower())
            cand_tokens.update(val.strip().lower().replace("_", " ").split())

    if req_tokens:
        overlap = len(req_tokens & cand_tokens) / float(len(req_tokens))
        tag_score = round(0.25 + 0.75 * overlap, 3)
    else:
        tag_score = 0.80

    # 4. 分辨率达标度
    res_score = 0.85
    if candidate.width and candidate.height:
        if requirement.min_width and requirement.min_height:
            if candidate.width >= requirement.min_width and candidate.height >= requirement.min_height:
                res_score = 1.0
            else:
                res_score = 0.65
        elif min(candidate.width, candidate.height) >= 720:
            res_score = 1.0

    return round(
        tag_score * 0.40 + orient_score * 0.30 + dur_score * 0.20 + res_score * 0.10,
        3,
    )


class AssetProvider(ABC):
    """素材检索与下载提供者抽象基类。"""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """检查当前提供者是否已就绪（如 API Key、目录或索引可用）。"""

    @abstractmethod
    def search(self, query: SearchQuery, limit: int = 5) -> List[SourcedAssetCandidate]:
        """根据结构化查询检索候选视频素材。"""

    @abstractmethod
    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        """将候选素材下载或复制到目标目录并返回本地绝对路径。"""


def _download_http_file(
    url: str,
    dest_path: Path,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> Path:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported download URL scheme: {parsed.scheme}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "revideo-asset-sourcer/1.0"})
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        os.replace(tmp_path, dest_path)
        return dest_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class PexelsVideoProvider(AssetProvider):
    """Pexels Videos API 适配器（通过环境变量 PEXELS_API_KEY 启用）。"""

    name = "pexels"
    API_URL = "https://api.pexels.com/videos/search"

    def __init__(self, api_key: Optional[str] = None, timeout: float = 15.0):
        self.api_key = (api_key if api_key is not None else os.environ.get("PEXELS_API_KEY", "")).strip()
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": self.api_key,
            "User-Agent": "revideo-asset-sourcer/1.0",
        }

    def search(self, query: SearchQuery, limit: int = 5) -> List[SourcedAssetCandidate]:
        if not self.is_available():
            return []
        params: Dict[str, Any] = {
            "query": query.query_text,
            "per_page": max(1, min(limit, 20)),
        }
        if query.orientation in ("landscape", "portrait", "square"):
            params["orientation"] = query.orientation
        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        candidates: List[SourcedAssetCandidate] = []
        for item in payload.get("videos", []):
            duration = float(item.get("duration") or 0.0)
            if duration + 1e-6 < query.min_duration:
                continue
            video_files = [
                vf for vf in item.get("video_files", [])
                if vf.get("link") and str(vf.get("file_type", "")).startswith("video/")
            ]
            if not video_files:
                continue
            # 优先选择 HD mp4，避免过小预览流或超大 4K 原始文件
            video_files.sort(
                key=lambda vf: (
                    1 if str(vf.get("file_type")) == "video/mp4" else 0,
                    -abs(int(vf.get("width") or 0) - 1280),
                ),
                reverse=True,
            )
            chosen = video_files[0]
            w = chosen.get("width") or item.get("width")
            h = chosen.get("height") or item.get("height")
            user_name = (item.get("user") or {}).get("name", "")
            candidates.append(SourcedAssetCandidate(
                provider=self.name,
                provider_asset_id=str(item.get("id")),
                title=str(item.get("url") or f"pexels_{item.get('id')}"),
                download_url=str(chosen["link"]),
                preview_url=str(item.get("image") or ""),
                duration_seconds=duration,
                width=int(w) if w else None,
                height=int(h) if h else None,
                orientation=classify_orientation(w, h),
                fps=float(chosen["fps"]) if chosen.get("fps") else None,
                tags=list(query.keywords),
                license="Pexels License",
                attribution=f"Pexels / {user_name}" if user_name else "Pexels",
                metadata={"pexels_url": item.get("url")},
            ))
        return candidates[:limit]

    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        fname = f"pexels_{_sanitize_filename(candidate.provider_asset_id)}.mp4"
        dest_path = Path(dest_dir) / fname
        return _download_http_file(candidate.download_url, dest_path, timeout=self.timeout * 2)


class PixabayVideoProvider(AssetProvider):
    """Pixabay Videos API 适配器（通过环境变量 PIXABAY_API_KEY 启用）。"""

    name = "pixabay"
    API_URL = "https://pixabay.com/api/videos/"

    def __init__(self, api_key: Optional[str] = None, timeout: float = 15.0):
        self.api_key = (api_key if api_key is not None else os.environ.get("PIXABAY_API_KEY", "")).strip()
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.api_key)

    def search(self, query: SearchQuery, limit: int = 5) -> List[SourcedAssetCandidate]:
        if not self.is_available():
            return []
        params = {
            "key": self.api_key,
            "q": query.query_text,
            "per_page": max(3, min(limit, 20)),
        }
        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "revideo-asset-sourcer/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        candidates: List[SourcedAssetCandidate] = []
        for item in payload.get("hits", []):
            duration = float(item.get("duration") or 0.0)
            if duration + 1e-6 < query.min_duration:
                continue
            videos_map = item.get("videos") or {}
            chosen = None
            for tier in ("medium", "large", "small", "tiny"):
                v = videos_map.get(tier)
                if isinstance(v, dict) and v.get("url"):
                    chosen = v
                    break
            if not chosen:
                continue
            w = chosen.get("width")
            h = chosen.get("height")
            tags = _split_tokens(item.get("tags", ""))
            user_name = item.get("user", "")
            candidates.append(SourcedAssetCandidate(
                provider=self.name,
                provider_asset_id=str(item.get("id")),
                title=str(item.get("tags") or f"pixabay_{item.get('id')}"),
                download_url=str(chosen["url"]),
                preview_url=str(item.get("pageURL") or ""),
                duration_seconds=duration,
                width=int(w) if w else None,
                height=int(h) if h else None,
                orientation=classify_orientation(w, h),
                tags=tags,
                license="Pixabay Content License",
                attribution=f"Pixabay / {user_name}" if user_name else "Pixabay",
                metadata={"page_url": item.get("pageURL")},
            ))
        return candidates[:limit]

    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        fname = f"pixabay_{_sanitize_filename(candidate.provider_asset_id)}.mp4"
        dest_path = Path(dest_dir) / fname
        return _download_http_file(candidate.download_url, dest_path, timeout=self.timeout * 2)


class LocalCatalogProvider(AssetProvider):
    """本地/共享素材目录或 JSON 清单检索适配器（支持完全离线检索与确定性测试）。"""

    name = "local_catalog"

    def __init__(
        self,
        catalog_dir: Optional[str] = None,
        catalog_manifest: Optional[str] = None,
    ):
        self.catalog_dir = str(Path(catalog_dir).resolve()) if catalog_dir else None
        self.catalog_manifest = str(Path(catalog_manifest).resolve()) if catalog_manifest else None

    def is_available(self) -> bool:
        if self.catalog_manifest and Path(self.catalog_manifest).is_file():
            return True
        if self.catalog_dir and Path(self.catalog_dir).is_dir():
            return True
        return False

    def _load_entries(self) -> List[SourcedAssetCandidate]:
        entries: List[SourcedAssetCandidate] = []
        if self.catalog_manifest and Path(self.catalog_manifest).is_file():
            raw = json.loads(Path(self.catalog_manifest).read_text(encoding="utf-8"))
            items = raw.get("assets", raw) if isinstance(raw, dict) else raw
            base_dir = Path(self.catalog_manifest).parent
            for idx, item in enumerate(items if isinstance(items, list) else []):
                if not isinstance(item, dict) or not item.get("path"):
                    continue
                p = Path(item["path"])
                if not p.is_absolute():
                    p = (base_dir / p).resolve()
                if not p.is_file():
                    continue
                w = item.get("width")
                h = item.get("height")
                dur = item.get("duration_seconds")
                if dur is None or w is None or h is None:
                    probed = probe_asset(str(p))
                    if not probed.get("valid"):
                        continue
                    dur = dur if dur is not None else probed.get("duration_seconds", 0.0)
                    w = w if w is not None else probed.get("width")
                    h = h if h is not None else probed.get("height")
                tags = _split_tokens(item.get("tags")) + _split_tokens(item.get("scene_tags"))
                entries.append(SourcedAssetCandidate(
                    provider=self.name,
                    provider_asset_id=str(item.get("id") or f"cat_{idx}_{p.stem}"),
                    title=str(item.get("title") or p.stem),
                    download_url=str(p),
                    duration_seconds=float(dur or 0.0),
                    width=int(w) if w else None,
                    height=int(h) if h else None,
                    orientation=classify_orientation(w, h),
                    tags=list(dict.fromkeys(tags)),
                    license=str(item.get("license") or "local_catalog"),
                    attribution=str(item.get("attribution") or "local_catalog"),
                    metadata={
                        k: item[k] for k in ("scene", "dominant_scene", "subject", "action", "camera_motion", "framing")
                        if k in item
                    },
                ))
        elif self.catalog_dir and Path(self.catalog_dir).is_dir():
            for p_str in discover_assets(self.catalog_dir):
                probed = probe_asset(p_str)
                if not probed.get("valid"):
                    continue
                p = Path(p_str)
                stem_tokens = [t for t in re.split(r"[_\-\s]+", p.stem.lower()) if t]
                w = probed.get("width")
                h = probed.get("height")
                entries.append(SourcedAssetCandidate(
                    provider=self.name,
                    provider_asset_id=f"dir_{_sanitize_filename(p.stem)}",
                    title=p.stem,
                    download_url=p_str,
                    duration_seconds=float(probed.get("duration_seconds", 0.0)),
                    width=int(w) if w else None,
                    height=int(h) if h else None,
                    orientation=classify_orientation(w, h),
                    tags=stem_tokens,
                    license="local_catalog",
                    attribution="local_catalog",
                ))
        return entries

    def search(self, query: SearchQuery, limit: int = 5) -> List[SourcedAssetCandidate]:
        if not self.is_available():
            return []
        req_dict = query.requirement or {}
        req = AssetRequirement(
            shot_id=query.shot_id,
            duration_seconds=float(req_dict.get("duration_seconds", query.min_duration)),
            min_duration_seconds=float(req_dict.get("min_duration_seconds", query.min_duration)),
            orientation=query.orientation,
            aspect_ratio=req_dict.get("aspect_ratio"),
            min_width=req_dict.get("min_width"),
            min_height=req_dict.get("min_height"),
            subject=str(req_dict.get("subject", "any")),
            action=str(req_dict.get("action", "any")),
            scene_type=str(req_dict.get("scene_type", "any")),
            camera_motion=str(req_dict.get("camera_motion", "any")),
            framing=str(req_dict.get("framing", "any")),
            visual_tags=list(req_dict.get("visual_tags") or query.tags),
        )
        scored: List[SourcedAssetCandidate] = []
        for cand in self._load_entries():
            if cand.duration_seconds + 1e-6 < req.duration_seconds:
                continue
            cand.score = score_sourced_candidate(req, cand)
            scored.append(cand)
        scored.sort(key=lambda c: (-c.score, c.provider_asset_id))
        return scored[:limit]

    def download(self, candidate: SourcedAssetCandidate, dest_dir: Path) -> Path:
        src = Path(candidate.download_url)
        if not src.is_file():
            raise FileNotFoundError(f"Catalog asset not found: {src}")
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        suffix = src.suffix or ".mp4"
        fname = f"catalog_{_sanitize_filename(candidate.provider_asset_id)}{suffix}"
        dest_path = dest_dir / fname
        if src.resolve() != dest_path.resolve():
            shutil.copy2(src, dest_path)
        return dest_path


def build_default_providers(
    provider_names: Optional[Sequence[str]] = None,
    catalog_dir: Optional[str] = None,
    catalog_manifest: Optional[str] = None,
    offline: bool = False,
) -> List[AssetProvider]:
    """按配置构建有序素材提供者链（离线模式下仅保留本地目录提供者）。"""
    providers: List[AssetProvider] = []
    names = [n.strip().lower() for n in (provider_names or []) if n and n.strip()]

    if catalog_dir or catalog_manifest or "local_catalog" in names:
        local_provider = LocalCatalogProvider(
            catalog_dir=catalog_dir,
            catalog_manifest=catalog_manifest,
        )
        if local_provider.is_available():
            providers.append(local_provider)

    if offline:
        return providers

    remote_order = [n for n in names if n in ("pexels", "pixabay")] if names else ["pexels", "pixabay"]
    for name in remote_order:
        if name == "pexels":
            providers.append(PexelsVideoProvider())
        elif name == "pixabay":
            providers.append(PixabayVideoProvider())
    return providers


class AssetSourcer:
    """自动化需求驱动素材获取编排器，支持多提供者降级、离线回退与无缝回写本地索引。"""

    def __init__(
        self,
        providers: Optional[Sequence[AssetProvider]] = None,
        download_dir: Optional[str] = None,
        offline: bool = False,
        auto_verify_sourced: bool = False,
    ):
        self.providers: List[AssetProvider] = list(providers) if providers is not None else build_default_providers(offline=offline)
        self.download_dir = Path(download_dir) if download_dir else Path("sourced_assets")
        self.offline = bool(offline)
        self.auto_verify_sourced = bool(auto_verify_sourced)

    def _active_providers(self) -> List[AssetProvider]:
        active: List[AssetProvider] = []
        for p in self.providers:
            if self.offline and not isinstance(p, LocalCatalogProvider):
                continue
            if p.is_available():
                active.append(p)
        return active

    def _build_semantic_annotations(
        self,
        req: AssetRequirement,
        cand: SourcedAssetCandidate,
        duration_seconds: float,
    ) -> Dict[str, Any]:
        meta = cand.metadata if isinstance(cand.metadata, dict) else {}
        features: Dict[str, Any] = {}

        scene = meta.get("dominant_scene") or meta.get("scene") or (req.scene_type if req.scene_type not in _STOP_TOKENS else None)
        if scene:
            features["dominant_scene"] = scene
            features["scene_tags"] = list(dict.fromkeys([scene] + list(cand.tags) + list(req.visual_tags)))
        elif cand.tags or req.visual_tags:
            features["scene_tags"] = list(dict.fromkeys(list(cand.tags) + list(req.visual_tags)))

        if cand.tags or req.visual_tags:
            features["visual_tags"] = list(dict.fromkeys(list(cand.tags) + list(req.visual_tags)))

        subject = meta.get("subject") or (req.subject if req.subject not in _STOP_TOKENS else None)
        if subject:
            features["subject"] = subject

        action = meta.get("action") or (req.action if req.action not in _STOP_TOKENS else None)
        if action:
            features["action"] = action

        camera_motion = meta.get("camera_motion") or (req.camera_motion if req.camera_motion not in _STOP_TOKENS else None)
        if camera_motion:
            features["camera_motion"] = camera_motion

        framing = meta.get("framing") or (req.framing if req.framing not in _STOP_TOKENS else None)
        if framing:
            features["framing"] = framing

        seg_dur = max(float(duration_seconds or 0.0), req.duration_seconds)
        annotations: Dict[str, Any] = {
            "features": features,
            "semantic_scope": "full_asset" if self.auto_verify_sourced else "auto_sourced",
            "semantic_verified": self.auto_verify_sourced,
        }
        if features:
            annotations["semantic_segments"] = [{
                "start": 0.0,
                "end": round(seg_dur, 4),
                "confidence": cand.score,
                "source": "auto_sourced",
                "verified": self.auto_verify_sourced,
                "features": dict(features),
            }]
        return annotations

    def source_for_gaps(
        self,
        gap_report: Dict[str, Any],
        events: Dict[str, Any],
        index: Dict[str, Any],
        index_path: Optional[str] = None,
        max_candidates_per_shot: int = 5,
        sourcing_plan_out: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """针对缺口分析报告中的缺失镜头检索并下载素材，自动索引并合并回素材库。

        返回 (updated_index, sourcing_report)。
        """
        gaps = list(gap_report.get("gaps", []))
        if not gaps:
            return index, {
                "status": "no_gaps",
                "requested_count": 0,
                "sourced_count": 0,
                "unresolved_count": 0,
                "offline": self.offline,
                "active_providers": [p.name for p in self._active_providers()],
                "results": [],
                "manual_sourcing_plan": [],
            }

        active_providers = self._active_providers()
        shot_by_id = {
            s.get("id"): s for s in events.get("shots", [])
            if isinstance(s, dict)
        }

        results: List[SourcedAssetResult] = []
        manual_plan: List[Dict[str, Any]] = []
        newly_indexed_assets: List[Dict[str, Any]] = []
        used_candidate_keys = set()

        for gap in gaps:
            sid = gap.get("shot_id")
            shot = gap.get("shot") or shot_by_id.get(sid)
            contract = gap.get("contract")
            req = build_shot_requirement(
                shot=shot,
                contract=contract,
                events=events,
                gap_reason=str(gap.get("reason") or ""),
            )
            query = build_search_query(req)

            if not active_providers:
                reason = (
                    "offline_mode_no_local_catalog"
                    if self.offline
                    else "no_configured_providers_or_api_keys"
                )
                results.append(SourcedAssetResult(
                    shot_id=sid,
                    status="offline_fallback",
                    query=query.to_dict(),
                    fallback_reason=reason,
                ))
                manual_plan.append({
                    "shot_id": sid,
                    "reason": reason,
                    "requirement": req.to_dict(),
                    "suggested_query": query.to_dict(),
                })
                continue

            best_pair: Optional[Tuple[AssetProvider, SourcedAssetCandidate, float]] = None
            provider_errors: List[str] = []

            for provider in active_providers:
                try:
                    cands = provider.search(query, limit=max_candidates_per_shot)
                except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                    provider_errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
                    continue

                for cand in cands:
                    sc = score_sourced_candidate(req, cand)
                    if sc <= 0.0:
                        continue
                    cand.score = sc
                    cand_key = (provider.name, cand.provider_asset_id)
                    # 优先为不同镜头选择不同素材，避免波束搜索因相邻重复门禁无法组接
                    diversity_adj = sc - (0.35 if cand_key in used_candidate_keys else 0.0)
                    if best_pair is None or diversity_adj > best_pair[2]:
                        best_pair = (provider, cand, diversity_adj)

            if best_pair is None:
                status = "offline_fallback" if provider_errors else "no_results"
                fallback_reason = "; ".join(provider_errors) if provider_errors else "no_matching_candidates"
                results.append(SourcedAssetResult(
                    shot_id=sid,
                    status=status,
                    query=query.to_dict(),
                    error="; ".join(provider_errors) if provider_errors else None,
                    fallback_reason=fallback_reason,
                ))
                manual_plan.append({
                    "shot_id": sid,
                    "reason": fallback_reason,
                    "requirement": req.to_dict(),
                    "suggested_query": query.to_dict(),
                })
                continue

            provider, chosen_cand, _ = best_pair
            try:
                local_path = provider.download(chosen_cand, self.download_dir)
                sourcing_meta = {
                    "provider": provider.name,
                    "provider_asset_id": chosen_cand.provider_asset_id,
                    "query": query.query_text,
                    "target_shot_id": sid,
                    "license": chosen_cand.license,
                    "attribution": chosen_cand.attribution,
                    "candidate_score": chosen_cand.score,
                }
                probed_dur = chosen_cand.duration_seconds
                semantic_ann = self._build_semantic_annotations(req, chosen_cand, probed_dur)
                asset_entry = index_single_asset(
                    str(local_path),
                    source_origin="sourced",
                    sourcing_meta=sourcing_meta,
                    semantic_annotations=semantic_ann,
                )
                if not asset_entry.get("valid"):
                    raise RuntimeError(f"Downloaded asset failed probe: {asset_entry.get('quality_flags')}")
                used_candidate_keys.add((provider.name, chosen_cand.provider_asset_id))
                newly_indexed_assets.append(asset_entry)
                results.append(SourcedAssetResult(
                    shot_id=sid,
                    status="sourced",
                    query=query.to_dict(),
                    provider=provider.name,
                    local_path=str(local_path),
                    asset_entry=asset_entry,
                    candidate=chosen_cand.to_dict(),
                ))
            except Exception as exc:
                err_msg = f"{provider.name} download/index failed: {type(exc).__name__}: {exc}"
                results.append(SourcedAssetResult(
                    shot_id=sid,
                    status="error",
                    query=query.to_dict(),
                    provider=provider.name,
                    candidate=chosen_cand.to_dict(),
                    error=err_msg,
                    fallback_reason=err_msg,
                ))
                manual_plan.append({
                    "shot_id": sid,
                    "reason": err_msg,
                    "requirement": req.to_dict(),
                    "suggested_query": query.to_dict(),
                })

        updated_index = (
            merge_assets_into_index(index, newly_indexed_assets, index_path=index_path)
            if newly_indexed_assets
            else index
        )

        sourced_count = sum(1 for r in results if r.status == "sourced")
        unresolved_count = len(results) - sourced_count
        if sourced_count == len(results):
            overall_status = "sourced_all"
        elif sourced_count > 0:
            overall_status = "partial"
        elif any(r.status == "offline_fallback" for r in results):
            overall_status = "offline_fallback"
        else:
            overall_status = "unresolved"

        report: Dict[str, Any] = {
            "status": overall_status,
            "requested_count": len(gaps),
            "sourced_count": sourced_count,
            "unresolved_count": unresolved_count,
            "offline": self.offline,
            "active_providers": [p.name for p in active_providers],
            "results": [r.to_dict() for r in results],
            "manual_sourcing_plan": manual_plan,
        }

        if sourcing_plan_out and manual_plan:
            plan_path = Path(sourcing_plan_out)
            _write_json_atomic(plan_path, report)
            report["sourcing_plan_path"] = str(plan_path)

        return updated_index, report
