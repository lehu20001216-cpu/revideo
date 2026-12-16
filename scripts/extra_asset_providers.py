"""extra_asset_providers.py - Additional open/local asset source providers & image-to-clip fallback.

Implements a clean, duck-typed ``AssetProvider`` interface compatible with
``revideo``'s asset sourcing and shot contract design:
- ``MediaCandidate``: shared structured media candidate dataclass.
- ``WikimediaCommonsProvider``: Wikimedia Commons API adapter (open-licensed images & videos).
- ``UnsplashProvider``: Unsplash Search API adapter (requires ``UNSPLASH_ACCESS_KEY``).
- ``OpenverseProvider``: Openverse public API adapter (CC-licensed images/media).
- ``LocalImageCatalogProvider``: local still-image directory indexer & search adapter.
- ``ImageToClipFallbackOrchestrator``: searches video candidates first and automatically
  promotes matching still images into Ken Burns motion clips via ``scripts/image_motion.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import cv2

try:
    from scripts.image_motion import (
        EASING_CURVES,
        MOTION_PRESETS,
        MotionClipResult,
        parse_size,
        render_ken_burns_clip,
    )
except ImportError:
    from image_motion import (  # type: ignore[no-redef]
        EASING_CURVES,
        MOTION_PRESETS,
        MotionClipResult,
        parse_size,
        render_ken_burns_clip,
    )

DEFAULT_USER_AGENT = "revideo-extra-asset-providers/1.0 (https://github.com/lehu20001216-cpu/revideo)"
DEFAULT_TIMEOUT_S = 15.0
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})

# Type alias for injectable HTTP fetchers used in hermetic tests.
# A fetcher accepts (url, headers) and returns raw bytes, a JSON string, or a parsed dict.
HttpFetcher = Callable[[str, Optional[Dict[str, str]]], Union[bytes, str, Dict[str, Any]]]


@dataclass
class MediaCandidate:
    """Common structured candidate returned by all asset providers."""

    provider: str
    asset_id: str
    title: str
    media_type: str  # "video" or "image"
    url: str
    preview_url: str = ""
    width: int = 0
    height: int = 0
    duration_s: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    license: str = ""
    attribution: str = ""
    local_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MediaCandidate":
        return cls(
            provider=str(data["provider"]),
            asset_id=str(data["asset_id"]),
            title=str(data.get("title", "")),
            media_type=str(data.get("media_type", "image")),
            url=str(data.get("url", "")),
            preview_url=str(data.get("preview_url", "")),
            width=int(data.get("width", 0) or 0),
            height=int(data.get("height", 0) or 0),
            duration_s=(
                float(data["duration_s"])
                if data.get("duration_s") is not None
                else None
            ),
            tags=[str(t) for t in (data.get("tags") or [])],
            license=str(data.get("license", "")),
            attribution=str(data.get("attribution", "")),
            local_path=str(data["local_path"]) if data.get("local_path") else None,
        )


@runtime_checkable
class AssetProvider(Protocol):
    """Duck-typed protocol compatible with revideo asset sourcing providers."""

    name: str

    def search(
        self,
        query: str,
        *,
        media_type: Optional[str] = None,
        limit: int = 10,
        **kwargs: Any,
    ) -> List[MediaCandidate]:
        ...


def default_http_fetch(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> bytes:
    """Fetch raw bytes from ``url`` using Python stdlib ``urllib``."""
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _fetch_json(
    fetcher: HttpFetcher,
    url: str,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    raw = fetcher(url, headers)
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        text = raw
    else:
        raise TypeError(f"Unsupported fetcher response type: {type(raw).__name__}")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from provider API")
    return parsed


def _strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _tokenize(text: str) -> List[str]:
    return [tok for tok in re.split(r"[^a-zA-Z0-9\u4e00-\u9fff]+", text.lower()) if tok]


class WikimediaCommonsProvider:
    """Adapter for the Wikimedia Commons MediaWiki API (open-licensed images/videos)."""

    name = "wikimedia_commons"
    API_URL = "https://commons.wikimedia.org/w/api.php"

    def __init__(
        self,
        *,
        http_fetcher: Optional[HttpFetcher] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        thumb_width: int = 640,
    ) -> None:
        self._fetcher: HttpFetcher = http_fetcher or default_http_fetch
        self._user_agent = user_agent
        self._thumb_width = int(thumb_width)
        self.last_error: Optional[str] = None

    def search(
        self,
        query: str,
        *,
        media_type: Optional[str] = None,
        limit: int = 10,
        **kwargs: Any,
    ) -> List[MediaCandidate]:
        self.last_error = None
        if not query or not query.strip() or limit <= 0:
            return []

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query.strip(),
            "gsrnamespace": "6",  # File: namespace
            "gsrlimit": str(min(int(limit), 50)),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|mediatype|extmetadata",
            "iiurlwidth": str(self._thumb_width),
            "format": "json",
        }
        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"
        headers = {"User-Agent": self._user_agent, "Accept": "application/json"}

        try:
            payload = _fetch_json(self._fetcher, url, headers)
        except Exception as exc:
            self.last_error = f"wikimedia_request_failed: {exc}"
            return []

        pages_obj = (payload.get("query") or {}).get("pages")
        if not pages_obj:
            return []
        pages = list(pages_obj.values()) if isinstance(pages_obj, dict) else list(pages_obj)
        pages.sort(key=lambda p: (int(p.get("index", 0) or 0), int(p.get("pageid", 0) or 0)))

        results: List[MediaCandidate] = []
        for page in pages:
            if not isinstance(page, dict):
                continue
            info_list = page.get("imageinfo") or []
            if not info_list or not isinstance(info_list[0], dict):
                continue
            info = info_list[0]
            mime = str(info.get("mime") or "").lower()
            mtype_raw = str(info.get("mediatype") or "").upper()
            if mime.startswith("video/") or mtype_raw == "VIDEO":
                detected_type = "video"
            elif mime.startswith("image/") or mtype_raw in {"BITMAP", "DRAWING"}:
                detected_type = "image"
            else:
                continue

            if media_type and detected_type != media_type:
                continue

            file_url = str(info.get("url") or "")
            if not file_url:
                continue

            ext = info.get("extmetadata") or {}
            license_val = _strip_html(str((ext.get("LicenseShortName") or {}).get("value") or ""))
            artist_val = _strip_html(str((ext.get("Artist") or {}).get("value") or ""))
            categories_raw = str((ext.get("Categories") or {}).get("value") or "")
            tags = [c.strip() for c in categories_raw.split("|") if c.strip()]

            raw_title = str(page.get("title") or "")
            clean_title = raw_title[5:] if raw_title.startswith("File:") else raw_title
            duration_raw = info.get("duration")
            duration_s = float(duration_raw) if duration_raw not in (None, "", 0) else None

            results.append(
                MediaCandidate(
                    provider=self.name,
                    asset_id=str(page.get("pageid") or clean_title),
                    title=clean_title,
                    media_type=detected_type,
                    url=file_url,
                    preview_url=str(info.get("thumburl") or file_url),
                    width=int(info.get("width") or 0),
                    height=int(info.get("height") or 0),
                    duration_s=duration_s,
                    tags=tags,
                    license=license_val,
                    attribution=artist_val,
                )
            )
            if len(results) >= limit:
                break
        return results


class UnsplashProvider:
    """Adapter for the Unsplash Search API (requires ``UNSPLASH_ACCESS_KEY`` or ``access_key``)."""

    name = "unsplash"
    API_URL = "https://api.unsplash.com/search/photos"

    def __init__(
        self,
        *,
        access_key: Optional[str] = None,
        http_fetcher: Optional[HttpFetcher] = None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self._access_key = (
            access_key
            if access_key is not None
            else os.environ.get("UNSPLASH_ACCESS_KEY", "")
        ).strip()
        self._fetcher: HttpFetcher = http_fetcher or default_http_fetch
        self._user_agent = user_agent
        self.last_error: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        return bool(self._access_key)

    def search(
        self,
        query: str,
        *,
        media_type: Optional[str] = None,
        limit: int = 10,
        orientation: Optional[str] = None,
        **kwargs: Any,
    ) -> List[MediaCandidate]:
        self.last_error = None
        if media_type and media_type != "image":
            return []
        if not self.is_configured:
            self.last_error = "unconfigured: UNSPLASH_ACCESS_KEY is not set"
            return []
        if not query or not query.strip() or limit <= 0:
            return []

        params: Dict[str, str] = {
            "query": query.strip(),
            "per_page": str(min(int(limit), 30)),
        }
        if orientation in {"landscape", "portrait", "squarish"}:
            params["orientation"] = orientation

        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"
        headers = {
            "Authorization": f"Client-ID {self._access_key}",
            "Accept-Version": "v1",
            "User-Agent": self._user_agent,
        }
        try:
            payload = _fetch_json(self._fetcher, url, headers)
        except Exception as exc:
            self.last_error = f"unsplash_request_failed: {exc}"
            return []

        items = payload.get("results") or []
        results: List[MediaCandidate] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            urls = item.get("urls") or {}
            main_url = str(urls.get("regular") or urls.get("full") or urls.get("raw") or "")
            if not main_url:
                continue
            preview_url = str(urls.get("small") or urls.get("thumb") or main_url)
            user = item.get("user") or {}
            author = str(user.get("name") or user.get("username") or "").strip()
            attribution = f"Photo by {author} on Unsplash" if author else "Unsplash"
            raw_tags = item.get("tags") or []
            tags = [
                str(t.get("title") if isinstance(t, dict) else t).strip()
                for t in raw_tags
                if (isinstance(t, dict) and t.get("title")) or (isinstance(t, str) and t.strip())
            ]
            title = str(
                item.get("description")
                or item.get("alt_description")
                or f"Unsplash {item.get('id', '')}"
            ).strip()

            results.append(
                MediaCandidate(
                    provider=self.name,
                    asset_id=str(item.get("id") or ""),
                    title=title,
                    media_type="image",
                    url=main_url,
                    preview_url=preview_url,
                    width=int(item.get("width") or 0),
                    height=int(item.get("height") or 0),
                    duration_s=None,
                    tags=tags,
                    license="Unsplash License",
                    attribution=attribution,
                )
            )
            if len(results) >= limit:
                break
        return results


class OpenverseProvider:
    """Adapter for the Openverse public API (CC-licensed images/media)."""

    name = "openverse"
    API_URL = "https://api.openverse.org/v1/images/"

    def __init__(
        self,
        *,
        http_fetcher: Optional[HttpFetcher] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        license_filter: Optional[str] = None,
    ) -> None:
        self._fetcher: HttpFetcher = http_fetcher or default_http_fetch
        self._user_agent = user_agent
        self._license_filter = license_filter
        self.last_error: Optional[str] = None

    def search(
        self,
        query: str,
        *,
        media_type: Optional[str] = None,
        limit: int = 10,
        **kwargs: Any,
    ) -> List[MediaCandidate]:
        self.last_error = None
        if media_type and media_type != "image":
            return []
        if not query or not query.strip() or limit <= 0:
            return []

        params: Dict[str, str] = {
            "q": query.strip(),
            "page_size": str(min(int(limit), 50)),
        }
        if self._license_filter:
            params["license"] = self._license_filter

        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"
        headers = {"User-Agent": self._user_agent, "Accept": "application/json"}
        try:
            payload = _fetch_json(self._fetcher, url, headers)
        except Exception as exc:
            self.last_error = f"openverse_request_failed: {exc}"
            return []

        items = payload.get("results") or []
        results: List[MediaCandidate] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            main_url = str(item.get("url") or "")
            if not main_url:
                continue
            raw_tags = item.get("tags") or []
            tags = [
                str(t.get("name") if isinstance(t, dict) else t).strip()
                for t in raw_tags
                if (isinstance(t, dict) and t.get("name")) or (isinstance(t, str) and t.strip())
            ]
            lic = str(item.get("license") or "").strip().upper()
            lic_ver = str(item.get("license_version") or "").strip()
            license_str = f"CC {lic} {lic_ver}".strip() if lic else ""
            attribution = str(
                item.get("attribution")
                or item.get("creator")
                or ""
            ).strip()

            results.append(
                MediaCandidate(
                    provider=self.name,
                    asset_id=str(item.get("id") or ""),
                    title=str(item.get("title") or "").strip(),
                    media_type="image",
                    url=main_url,
                    preview_url=str(item.get("thumbnail") or main_url),
                    width=int(item.get("width") or 0),
                    height=int(item.get("height") or 0),
                    duration_s=None,
                    tags=tags,
                    license=license_str,
                    attribution=attribution,
                )
            )
            if len(results) >= limit:
                break
        return results


def _probe_image_dimensions(path: Path) -> Tuple[int, int]:
    """Read image ``(width, height)`` using OpenCV."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return (0, 0)
    h, w = img.shape[:2]
    return (int(w), int(h))


class LocalImageCatalogProvider:
    """Indexes and searches local still-image directories by filename, tags, and dimensions."""

    name = "local_image_catalog"

    def __init__(
        self,
        roots: Union[str, Path, Sequence[Union[str, Path]]],
        *,
        extensions: Sequence[str] = tuple(sorted(SUPPORTED_IMAGE_EXTENSIONS)),
    ) -> None:
        if isinstance(roots, (str, Path)):
            self._roots = [Path(roots)]
        else:
            self._roots = [Path(r) for r in roots]
        self._extensions = frozenset(ext.lower() for ext in extensions)
        self._catalog: Optional[List[MediaCandidate]] = None

    def _load_sidecar_metadata(self, image_path: Path) -> Dict[str, Any]:
        sidecar = image_path.with_suffix(".json")
        if sidecar.is_file() and not sidecar.is_symlink():
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                return {}
        return {}

    def build_catalog(self) -> List[MediaCandidate]:
        """Scan configured directories deterministically and index valid still images."""
        candidates: List[MediaCandidate] = []
        seen_paths: set[str] = set()

        for root in self._roots:
            resolved_root = root.resolve()
            if not resolved_root.exists() or not resolved_root.is_dir():
                continue
            for path in sorted(resolved_root.rglob("*")):
                if not path.is_file() or path.is_symlink():
                    continue
                if path.suffix.lower() not in self._extensions:
                    continue
                norm_path = str(path.resolve())
                if norm_path in seen_paths:
                    continue
                seen_paths.add(norm_path)

                width, height = _probe_image_dimensions(path)
                if width <= 0 or height <= 0:
                    continue

                sidecar = self._load_sidecar_metadata(path)
                rel_parts = path.relative_to(resolved_root).parts
                derived_tags: List[str] = []
                for part in rel_parts[:-1]:
                    derived_tags.extend(_tokenize(part))
                derived_tags.extend(_tokenize(path.stem))
                sidecar_tags = [
                    str(t).strip().lower()
                    for t in (sidecar.get("tags") or [])
                    if isinstance(t, str) and t.strip()
                ]
                # Preserve order while deduplicating.
                all_tags = list(dict.fromkeys(derived_tags + sidecar_tags))

                asset_id = hashlib.sha256(norm_path.encode("utf-8")).hexdigest()[:16]
                title = str(sidecar.get("title") or path.stem).strip()
                candidates.append(
                    MediaCandidate(
                        provider=self.name,
                        asset_id=asset_id,
                        title=title,
                        media_type="image",
                        url=path.resolve().as_uri(),
                        preview_url=path.resolve().as_uri(),
                        width=width,
                        height=height,
                        duration_s=None,
                        tags=all_tags,
                        license=str(sidecar.get("license") or "local"),
                        attribution=str(sidecar.get("attribution") or ""),
                        local_path=norm_path,
                    )
                )

        self._catalog = candidates
        return list(candidates)

    @property
    def catalog(self) -> List[MediaCandidate]:
        if self._catalog is None:
            return self.build_catalog()
        return list(self._catalog)

    def search(
        self,
        query: str,
        *,
        media_type: Optional[str] = None,
        limit: int = 10,
        min_width: int = 0,
        min_height: int = 0,
        orientation: Optional[str] = None,
        required_tags: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> List[MediaCandidate]:
        if media_type and media_type != "image":
            return []
        if limit <= 0:
            return []

        query_tokens = _tokenize(query or "")
        req_tags = {t.strip().lower() for t in (required_tags or []) if t and t.strip()}
        scored: List[Tuple[float, int, str, MediaCandidate]] = []

        for cand in self.catalog:
            if cand.width < min_width or cand.height < min_height:
                continue
            if orientation == "landscape" and cand.width <= cand.height:
                continue
            if orientation == "portrait" and cand.height <= cand.width:
                continue
            if orientation == "square" and cand.width != cand.height:
                continue

            tag_set = {t.lower() for t in cand.tags}
            if req_tags and not req_tags.issubset(tag_set):
                continue

            title_lower = cand.title.lower()
            path_lower = (cand.local_path or "").lower()
            if query_tokens:
                hits = 0.0
                for tok in query_tokens:
                    if tok in tag_set:
                        hits += 2.0
                    elif tok in title_lower:
                        hits += 1.5
                    elif tok in path_lower:
                        hits += 1.0
                if hits <= 0.0:
                    continue
                score = hits / float(len(query_tokens))
            else:
                score = 1.0

            pixels = cand.width * cand.height
            scored.append((score, pixels, cand.local_path or cand.asset_id, cand))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in scored[:limit]]


@dataclass
class ShotRequirement:
    """Normalized shot requirement used by :class:`ImageToClipFallbackOrchestrator`."""

    query: str
    duration_s: float = 3.0
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    preset: str = "auto"
    easing: str = "ease_in_out"
    zoom_factor: float = 1.15
    shot_id: Optional[int] = None
    min_width: int = 0
    min_height: int = 0
    tags: List[str] = field(default_factory=list)


@dataclass
class FallbackClipResult:
    """Outcome returned by :class:`ImageToClipFallbackOrchestrator`."""

    status: str  # "video_matched", "image_promoted", or "not_found"
    candidate: Optional[MediaCandidate] = None
    clip_path: Optional[str] = None
    promoted_from_image: bool = False
    motion_result: Optional[MotionClipResult] = None
    searched_providers: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "candidate": self.candidate.to_dict() if self.candidate else None,
            "clip_path": self.clip_path,
            "promoted_from_image": self.promoted_from_image,
            "motion_result": self.motion_result.to_dict() if self.motion_result else None,
            "searched_providers": list(self.searched_providers),
            "errors": list(self.errors),
        }


_CAMERA_MOTION_TO_PRESET = {
    "push_in": "zoom_in",
    "zoom_in": "zoom_in",
    "pull_out": "zoom_out",
    "zoom_out": "zoom_out",
    "pan_left": "pan_left",
    "pan_right": "pan_right",
    "pan_up": "pan_up",
    "pan_down": "pan_down",
    "zoom_in_pan_right": "zoom_in_pan_right",
    "zoom_out_pan_left": "zoom_out_pan_left",
}


def _normalize_shot_requirement(shot: Any) -> ShotRequirement:
    """Adapt a ``ShotRequirement``, ``ShotContract``, or dict into a ``ShotRequirement``."""
    if isinstance(shot, ShotRequirement):
        return shot

    if isinstance(shot, dict):
        data = shot
    elif hasattr(shot, "to_dict") and callable(shot.to_dict):
        data = shot.to_dict()
    else:
        raise TypeError(f"Unsupported shot requirement type: {type(shot).__name__}")

    query = str(data.get("query") or "").strip()
    if not query:
        parts = [
            str(data.get(k) or "").replace("_", " ").strip()
            for k in ("scene_type", "subject", "action", "notes")
            if data.get(k) and str(data.get(k)).lower() not in {"any", "static", "none", "unknown"}
        ]
        query = " ".join(p for p in parts if p).strip() or "scenic"

    duration_s = float(data.get("duration_s") or data.get("duration_seconds") or 3.0)
    width = int(data.get("width") or 1280)
    height = int(data.get("height") or 720)
    fps = float(data.get("fps") or 30.0)
    raw_preset = str(data.get("preset") or "").strip().lower()
    if raw_preset in MOTION_PRESETS:
        preset = raw_preset
    else:
        cam = str(data.get("camera_motion") or "").strip().lower()
        preset = _CAMERA_MOTION_TO_PRESET.get(cam, "auto")

    easing = str(data.get("easing") or "ease_in_out").strip().lower()
    if easing not in EASING_CURVES:
        easing = "ease_in_out"
    zoom_factor = float(data.get("zoom_factor") or 1.15)
    shot_id = data.get("shot_id") if data.get("shot_id") is not None else data.get("id")
    tags = [str(t) for t in (data.get("tags") or [])]

    return ShotRequirement(
        query=query,
        duration_s=duration_s,
        width=width,
        height=height,
        fps=fps,
        preset=preset,
        easing=easing,
        zoom_factor=zoom_factor,
        shot_id=int(shot_id) if shot_id is not None else None,
        min_width=int(data.get("min_width") or 0),
        min_height=int(data.get("min_height") or 0),
        tags=tags,
    )


class ImageToClipFallbackOrchestrator:
    """Searches providers for video footage and promotes still images to Ken Burns clips on fallback."""

    def __init__(
        self,
        providers: Sequence[AssetProvider],
        *,
        output_dir: Union[str, Path],
        http_fetcher: Optional[HttpFetcher] = None,
        motion_backend: str = "python",
    ) -> None:
        self._providers = list(providers)
        self._output_dir = Path(output_dir)
        self._fetcher: HttpFetcher = http_fetcher or default_http_fetch
        self._motion_backend = motion_backend

    def _safe_search(
        self,
        provider: AssetProvider,
        query: str,
        *,
        media_type: str,
        limit: int,
        errors: List[str],
    ) -> List[MediaCandidate]:
        try:
            return list(provider.search(query, media_type=media_type, limit=limit))
        except Exception as exc:
            errors.append(f"{getattr(provider, 'name', type(provider).__name__)}: {exc}")
            return []

    def _download_image(self, candidate: MediaCandidate) -> Path:
        if candidate.local_path and Path(candidate.local_path).is_file():
            return Path(candidate.local_path)

        raw = self._fetcher(candidate.url, {"User-Agent": DEFAULT_USER_AGENT})
        if not isinstance(raw, bytes):
            raise TypeError(
                f"Expected raw image bytes when downloading {candidate.url}, got {type(raw).__name__}"
            )
        parsed = urllib.parse.urlparse(candidate.url)
        ext = Path(parsed.path).suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            ext = ".png"
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{candidate.provider}_{candidate.asset_id}")[:64]
        dest_dir = self._output_dir / "downloaded_images"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{safe_id}{ext}"
        dest.write_bytes(raw)
        return dest

    def _select_best_image(
        self,
        candidates: List[MediaCandidate],
        req: ShotRequirement,
        exclude_keys: Optional[Sequence[Tuple[str, str]]] = None,
        allowed_licenses: Optional[Sequence[str]] = None,
    ) -> Optional[MediaCandidate]:
        valid = [
            c
            for c in candidates
            if c.media_type == "image"
            and (c.width == 0 or c.width >= req.min_width)
            and (c.height == 0 or c.height >= req.min_height)
        ]
        if allowed_licenses:
            try:
                from scripts.semantic_retrieval import (
                    _is_local_with_implicit_license,
                    _license_matches,
                )
            except ImportError:
                from semantic_retrieval import (  # type: ignore[no-redef]
                    _is_local_with_implicit_license,
                    _license_matches,
                )
            valid = [
                c
                for c in valid
                if _is_local_with_implicit_license(c) or _license_matches(c.license, allowed_licenses)
            ]
        if not valid:
            return None
        if exclude_keys:
            excluded = set(exclude_keys)
            unused = [c for c in valid if (c.provider, c.asset_id) not in excluded]
            if unused:
                valid = unused
        target_aspect = float(req.width) / float(req.height)

        def rank_key(item: Tuple[int, MediaCandidate]) -> Tuple[float, int, int]:
            idx, cand = item
            pixels = cand.width * cand.height
            if cand.width > 0 and cand.height > 0:
                aspect = float(cand.width) / float(cand.height)
                aspect_penalty = abs(aspect - target_aspect)
            else:
                aspect_penalty = 1.0
            # Prefer closer aspect ratio, higher resolution, then earlier provider order.
            return (round(aspect_penalty, 2), -pixels, idx)

        ranked = sorted(enumerate(valid), key=rank_key)
        return ranked[0][1]

    def fulfill_shot(
        self,
        shot: Any,
        *,
        prefer_video: bool = True,
        limit_per_provider: int = 5,
        exclude_candidate_keys: Optional[Sequence[Tuple[str, str]]] = None,
        allowed_licenses: Optional[Sequence[str]] = None,
    ) -> FallbackClipResult:
        """Fulfill a shot requirement from providers, promoting still images when video is unavailable."""
        req = _normalize_shot_requirement(shot)
        searched = [getattr(p, "name", type(p).__name__) for p in self._providers]
        errors: List[str] = []

        # 1. Try video candidates first.
        if prefer_video:
            for provider in self._providers:
                videos = self._safe_search(
                    provider,
                    req.query,
                    media_type="video",
                    limit=limit_per_provider,
                    errors=errors,
                )
                for cand in videos:
                    if cand.media_type != "video":
                        continue
                    if cand.duration_s is not None and cand.duration_s + 1e-6 < req.duration_s:
                        continue
                    if req.min_width and cand.width and cand.width < req.min_width:
                        continue
                    if req.min_height and cand.height and cand.height < req.min_height:
                        continue
                    return FallbackClipResult(
                        status="video_matched",
                        candidate=cand,
                        clip_path=cand.local_path or cand.url,
                        promoted_from_image=False,
                        motion_result=None,
                        searched_providers=searched,
                        errors=errors,
                    )

        # 2. Fallback to still images and promote best match into a Ken Burns motion clip.
        image_candidates: List[MediaCandidate] = []
        for provider in self._providers:
            image_candidates.extend(
                self._safe_search(
                    provider,
                    req.query,
                    media_type="image",
                    limit=limit_per_provider,
                    errors=errors,
                )
            )

        best_image = self._select_best_image(
            image_candidates,
            req,
            exclude_keys=exclude_candidate_keys,
            allowed_licenses=allowed_licenses,
        )
        if best_image is None:
            return FallbackClipResult(
                status="not_found",
                searched_providers=searched,
                errors=errors,
            )

        try:
            local_img_path = self._download_image(best_image)
        except Exception as exc:
            errors.append(f"download_failed({best_image.provider}:{best_image.asset_id}): {exc}")
            return FallbackClipResult(
                status="not_found",
                candidate=best_image,
                searched_providers=searched,
                errors=errors,
            )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        shot_tag = f"shot_{req.shot_id}_" if req.shot_id is not None else ""
        safe_asset = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{best_image.provider}_{best_image.asset_id}")[:48]
        out_mp4 = self._output_dir / f"{shot_tag}{safe_asset}_kenburns.mp4"

        motion_res = render_ken_burns_clip(
            local_img_path,
            out_mp4,
            duration_s=req.duration_s,
            fps=req.fps,
            width=req.width,
            height=req.height,
            preset=req.preset,
            easing=req.easing,
            zoom_factor=req.zoom_factor,
            backend=self._motion_backend,
        )
        promoted_candidate = MediaCandidate(
            **{**best_image.to_dict(), "local_path": str(local_img_path)}
        )
        return FallbackClipResult(
            status="image_promoted",
            candidate=promoted_candidate,
            clip_path=str(out_mp4),
            promoted_from_image=True,
            motion_result=motion_res,
            searched_providers=searched,
            errors=errors,
        )


def _build_providers_from_args(args: argparse.Namespace) -> List[AssetProvider]:
    providers: List[AssetProvider] = []
    selected = args.provider
    if selected in ("local", "all"):
        if args.local_dir:
            providers.append(LocalImageCatalogProvider(args.local_dir))
    if selected in ("wikimedia", "all"):
        providers.append(WikimediaCommonsProvider())
    if selected in ("openverse", "all"):
        providers.append(OpenverseProvider())
    if selected in ("unsplash", "all"):
        providers.append(UnsplashProvider())
    return providers


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search extra open/local asset providers or run image-to-Ken-Burns fallback."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    search_p = sub.add_parser("search", help="Search configured asset providers.")
    search_p.add_argument("--query", "-q", required=True, help="Search query string.")
    search_p.add_argument(
        "--provider",
        choices=("local", "wikimedia", "openverse", "unsplash", "all"),
        default="local",
        help="Provider to query (default: local).",
    )
    search_p.add_argument(
        "--local-dir",
        action="append",
        default=[],
        help="Local still-image directory (repeatable).",
    )
    search_p.add_argument(
        "--media-type",
        choices=("image", "video"),
        default=None,
        help="Optional media type filter.",
    )
    search_p.add_argument("--limit", type=int, default=10, help="Max results per provider.")
    search_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    fb_p = sub.add_parser("fallback", help="Fulfill a shot and promote matching still images to MP4.")
    fb_p.add_argument("--query", "-q", required=True, help="Shot search query.")
    fb_p.add_argument(
        "--provider",
        choices=("local", "wikimedia", "openverse", "unsplash", "all"),
        default="local",
        help="Provider(s) to search (default: local).",
    )
    fb_p.add_argument(
        "--local-dir",
        action="append",
        default=[],
        help="Local still-image directory (repeatable).",
    )
    fb_p.add_argument("--output-dir", required=True, help="Directory for synthesized motion clips.")
    fb_p.add_argument("--duration", type=float, default=3.0, help="Target clip duration in seconds.")
    fb_p.add_argument("--fps", type=float, default=30.0, help="Target clip FPS.")
    fb_p.add_argument("--size", default="1280x720", help="Target output size WIDTHxHEIGHT.")
    fb_p.add_argument("--preset", choices=MOTION_PRESETS, default="auto", help="Ken Burns preset.")
    fb_p.add_argument("--easing", choices=EASING_CURVES, default="ease_in_out", help="Easing curve.")
    fb_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    providers = _build_providers_from_args(args)

    if args.command == "search":
        all_candidates: List[MediaCandidate] = []
        for provider in providers:
            all_candidates.extend(
                provider.search(args.query, media_type=args.media_type, limit=args.limit)
            )
        if args.json:
            print(json.dumps([c.to_dict() for c in all_candidates], ensure_ascii=False, indent=2))
        else:
            for c in all_candidates:
                print(f"[{c.provider}] ({c.media_type}) {c.title} {c.width}x{c.height} -> {c.local_path or c.url}")
        return 0

    width, height = parse_size(args.size)
    orchestrator = ImageToClipFallbackOrchestrator(providers, output_dir=args.output_dir)
    result = orchestrator.fulfill_shot(
        ShotRequirement(
            query=args.query,
            duration_s=args.duration,
            width=width,
            height=height,
            fps=args.fps,
            preset=args.preset,
            easing=args.easing,
        )
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"status={result.status} clip={result.clip_path or ''}")
    return 0 if result.status != "not_found" else 1


if __name__ == "__main__":
    sys.exit(main())
