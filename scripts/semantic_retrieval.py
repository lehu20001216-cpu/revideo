"""semantic_retrieval.py - Strict Payload Hard-Filtering & Hybrid Semantic Vector Retrieval.

Provides:
1. `filter_candidates_by_payload(...)`: deterministic hard-filter rejecting candidates
   that violate minimum duration, orientation (when strict), minimum resolution (when
   strict), or allowed license list (e.g. ["CC0"] vs ["CC0", "CC-BY"]).
2. `HybridSemanticRetriever`: offline, zero-heavy-dependency vector retriever combining
   normalized word tokens, prefix stems, character 3/4-grams, and a broad visual/film
   concept ontology with cosine similarity — plus an optional pluggable `OpenCLIP`
   backend (`backend="auto"|"hybrid"|"openclip"`) that transparently uses `open_clip`
   + `torch` when available and deterministically falls back to `hybrid` offline.
3. `rank_candidates_hybrid(...)`: end-to-end payload filtering + hybrid semantic
   scoring & ranking with structured breakdown metadata (`semantic_score`,
   `payload_passed`, `backend`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from scripts.material_index import classify_orientation
except ImportError:
    try:
        from material_index import classify_orientation
    except ImportError:
        def classify_orientation(width: Optional[int], height: Optional[int]) -> str:
            if not width or not height or width <= 0 or height <= 0:
                return "unknown"
            ratio = float(width) / float(height)
            if ratio >= 1.15:
                return "landscape"
            if ratio <= 0.87:
                return "portrait"
            return "square"


_STOP_WORDS = frozenset({
    "", "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by",
    "from", "and", "or", "is", "are", "be", "as", "it", "this", "that",
    "any", "unknown", "none", "default", "static", "scenic_neutral",
})

# Broad visual / film concept ontology mapping semantic clusters to member terms & phrases.
_CONCEPT_ONTOLOGY: Dict[str, Tuple[str, ...]] = {
    "alpine_mountain": (
        "mountain", "mountains", "peak", "peaks", "alpine", "summit", "ridge",
        "snow", "snowy", "glacier", "cliff", "highland", "valley", "alps", "himalaya",
        "snow_mountain", "mountainous", "rocky", "crag", "tundra",
    ),
    "ocean_coast": (
        "ocean", "sea", "beach", "coast", "coastal", "wave", "waves", "surf",
        "shore", "shoreline", "tide", "marine", "seascape", "bay", "harbor",
        "island", "reef", "sand", "tropical", "waterfront",
    ),
    "forest_nature": (
        "forest", "woods", "woodland", "tree", "trees", "bamboo", "bamboo_forest",
        "jungle", "rainforest", "foliage", "canopy", "leaves", "leaf", "pine",
        "meadow", "grass", "botanical", "greenery", "wilderness", "park", "garden",
    ),
    "desert_arid": (
        "desert", "dune", "dunes", "sand", "arid", "canyon", "mesa", "oasis",
        "sahara", "barren", "red_rock", "badlands", "savanna", "steppe",
    ),
    "sky_atmosphere": (
        "sky", "cloud", "clouds", "sea_cloud", "sunset", "sunrise", "golden_hour",
        "twilight", "dusk", "dawn", "horizon", "fog", "mist", "misty", "haze",
        "overcast", "sunbeam", "sunlight", "sun", "moon", "stars", "starry",
        "night_sky", "aurora", "milky_way", "cosmos", "celestial",
    ),
    "water_weather": (
        "river", "stream", "creek", "waterfall", "cascade", "lake", "pond",
        "water", "rain", "rainy", "storm", "stormy", "thunder", "lightning",
        "puddle", "droplet", "splash", "reflection", "wet", "drizzle",
    ),
    "urban_cityscape": (
        "city", "urban", "skyline", "downtown", "street", "streets", "metropolis",
        "building", "buildings", "skyscraper", "traffic", "road", "avenue",
        "crosswalk", "alley", "bridge", "architecture", "concrete", "plaza",
        "subway", "station", "cityscape", "rooftop", "intersection",
    ),
    "neon_cyberpunk_night": (
        "neon", "cyberpunk", "nightlife", "night", "nocturnal", "glow", "glowing",
        "fluorescent", "signage", "billboard", "synthwave", "futuristic", "sci_fi",
        "scifi", "hologram", "laser", "electric", "midnight", "club", "blade",
    ),
    "traditional_village": (
        "village", "rural", "countryside", "cottage", "cabin", "farm", "barn",
        "watermill", "mill", "temple", "shrine", "pagoda", "ancient", "historic",
        "traditional", "heritage", "castle", "ruins", "courtyard", "lantern",
    ),
    "person_portrait": (
        "person", "people", "human", "portrait", "face", "woman", "man", "girl",
        "boy", "child", "model", "actor", "crowd", "silhouette", "figure",
        "player_character", "npc", "character", "protagonist", "subject", "eyes",
        "smile", "expression", "headshot",
    ),
    "action_motion": (
        "action", "dynamic", "running", "run", "runner", "sprint", "jogging",
        "walking", "walk", "walking_right", "jumping", "jump", "leap", "dancing",
        "dance", "dancer", "fighting", "combat", "martial", "martial_arts",
        "sword", "sheathing_sword", "warrior", "athlete", "sport", "sports",
        "parkour", "chase", "fast", "energetic", "movement", "motion",
    ),
    "camera_aerial": (
        "aerial", "drone", "overhead", "top_down", "topdown", "birds_eye",
        "flyover", "elevation", "helicopter", "high_altitude", "establishing",
        "panorama", "panoramic", "vista", "landscape", "scenic", "scenery",
        "scenery_empty", "environment", "wide", "wide_shot", "long_shot",
    ),
    "camera_movement": (
        "pan", "panning", "pan_right", "pan_left", "tilt", "dolly", "tracking",
        "orbit", "push_in", "pull_out", "zoom", "zoom_in", "zoom_out",
        "handheld", "steadicam", "gimbal", "pov", "first_person", "timelapse",
        "hyperlapse", "slow_motion", "slomo", "cinematic", "film", "filmic",
    ),
    "framing_closeup": (
        "close_up", "closeup", "macro", "detail", "detailed", "texture",
        "intimate", "tight", "medium_shot", "full_shot", "full_body", "bokeh",
        "shallow_dof", "depth_of_field", "focus",
    ),
    "vehicles_transport": (
        "car", "cars", "automobile", "vehicle", "highway", "freeway", "driving",
        "drive", "motorcycle", "bike", "bicycle", "cycling", "train", "railway",
        "airplane", "plane", "flight", "aviation", "boat", "ship", "yacht",
        "sailing", "ferry", "rocket", "spacecraft",
    ),
    "tech_workspace": (
        "technology", "tech", "computer", "laptop", "screen", "monitor", "code",
        "coding", "programming", "developer", "keyboard", "typing", "office",
        "workspace", "desk", "working", "work", "studio", "server", "data",
        "robot", "robotics", "ai", "circuit", "digital", "interface", "hud",
    ),
    "food_lifestyle": (
        "food", "cuisine", "dish", "meal", "cooking", "chef", "kitchen",
        "restaurant", "cafe", "coffee", "espresso", "latte", "tea", "cup",
        "drink", "drinking", "pose_drinking", "barista", "bakery", "fruit",
        "dinner", "breakfast", "table", "lifestyle", "cozy", "warm",
    ),
    "mood_lighting": (
        "moody", "dramatic", "dark", "noir", "shadow", "shadows", "bright",
        "vibrant", "colorful", "pastel", "minimalist", "minimal", "clean",
        "vintage", "retro", "analog", "grain", "warm", "golden", "cool",
        "cold", "blue", "teal", "orange", "amber", "calm", "peaceful", "serene",
        "ambient", "ethereal", "dreamy",
    ),
    "animals_wildlife": (
        "animal", "animals", "wildlife", "bird", "birds", "eagle", "hawk",
        "dog", "cat", "horse", "wolf", "lion", "tiger", "deer", "fish",
        "whale", "dolphin", "butterfly", "insect", "pet", "fauna",
    ),
}

# Build reverse lookup: token -> list of concept cluster names
_TOKEN_TO_CONCEPTS: Dict[str, List[str]] = {}
for _cluster, _terms in _CONCEPT_ONTOLOGY.items():
    for _term in _terms:
        _TOKEN_TO_CONCEPTS.setdefault(_term, []).append(_cluster)
        for _part in _term.split("_"):
            if len(_part) >= 3:
                _TOKEN_TO_CONCEPTS.setdefault(_part, []).append(_cluster)


DEFAULT_ALLOWED_LICENSES: Tuple[str, ...] = ("CC0", "CC-BY")

_LOCAL_PROVIDER_NAMES = frozenset({"local", "local_catalog", "local_image_catalog"})
_IMPLICIT_LOCAL_LICENSES = frozenset({"", "local", "local_catalog", "local_image_catalog"})


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_license_token(raw: Any) -> str:
    """Normalize a license string into a canonical lowercase identifier."""
    s = str(raw or "").strip().lower()
    if not s:
        return "unknown"
    s = re.sub(r"[_/]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Canonicalize common Creative Commons / public domain / free stock variants
    if s in (
        "public domain",
        "public-domain",
        "pd",
        "pdm",
        "cc0",
        "cc0 1.0",
        "cc0-1.0",
        "cc-0",
        "cc 0",
        "cc-zero",
        "cc zero",
        "zero",
        "cc0 1.0 universal",
        "pexels",
        "pexels license",
        "pixabay",
        "pixabay license",
        "pixabay content license",
        "unsplash",
        "unsplash license",
    ):
        return "cc0"
    # Match CC-BY (and Openverse short 'by' / 'by-4.0') variants without conflating
    # CC-BY with CC-BY-NC / CC-BY-SA / CC-BY-ND
    cc_m = re.match(
        r"^(?:cc[\s\-]*)?by(?:[\s\-]*(sa|nc|nd|nc[\s\-]*sa|nc[\s\-]*nd))?(?:[\s\-]*\d+(?:\.\d+)?)?$",
        s,
    )
    if cc_m:
        suffix = cc_m.group(1)
        if suffix:
            norm_suf = re.sub(r"[\s\-]+", "-", suffix)
            return f"cc-by-{norm_suf}"
        return "cc-by"
    return s


def _is_local_with_implicit_license(candidate: Any) -> bool:
    """Return True if candidate is a local asset without an explicit external license."""
    source_origin = str(_get_field(candidate, "source_origin", "") or "").strip().lower()
    provider = str(_get_field(candidate, "provider", "") or "").strip().lower()
    is_local = source_origin == "local" or provider in _LOCAL_PROVIDER_NAMES
    if not is_local:
        return False
    raw_lic = str(_get_field(candidate, "license", "") or "").strip().lower()
    return raw_lic in _IMPLICIT_LOCAL_LICENSES or raw_lic == "unknown"


def _license_matches(candidate_license: Any, allowed_licenses: Sequence[str]) -> bool:
    cand_norm = _normalize_license_token(candidate_license)
    allowed_norms = {_normalize_license_token(lic) for lic in allowed_licenses if str(lic or "").strip()}
    if not allowed_norms:
        return True
    if cand_norm in allowed_norms:
        return True
    # Also allow exact raw case-insensitive match for custom vendor license names
    cand_raw = str(candidate_license or "").strip().lower()
    allowed_raws = {str(lic or "").strip().lower() for lic in allowed_licenses if str(lic or "").strip()}
    return cand_raw in allowed_raws


def check_candidate_payload(
    requirement: Any,
    candidate: Any,
    *,
    allowed_licenses: Optional[Sequence[str]] = None,
    strict_orientation: bool = True,
    strict_resolution: bool = False,
) -> Tuple[bool, List[str]]:
    """Evaluate deterministic hard payload constraints on a single candidate.

    Returns ``(passed, rejection_reasons)``.
    """
    reasons: List[str] = []

    # 1. Minimum duration
    req_min_dur = _get_field(requirement, "min_duration_seconds")
    if req_min_dur is None:
        req_min_dur = _get_field(requirement, "duration_seconds", 0.0)
    req_min_dur = float(req_min_dur or 0.0)
    cand_dur = float(_get_field(candidate, "duration_seconds", 0.0) or 0.0)
    if cand_dur + 1e-6 < req_min_dur:
        reasons.append(f"duration:{cand_dur:.3f}<{req_min_dur:.3f}")

    # 2. Orientation (when strict)
    req_orient = str(_get_field(requirement, "orientation", "any") or "any").strip().lower()
    cand_orient = str(_get_field(candidate, "orientation", "unknown") or "unknown").strip().lower()
    cand_w = _get_field(candidate, "width")
    cand_h = _get_field(candidate, "height")
    if cand_orient in ("", "unknown") and cand_w and cand_h:
        cand_orient = classify_orientation(int(cand_w), int(cand_h))
    if strict_orientation and req_orient not in ("", "any", "unknown"):
        if cand_orient != req_orient:
            reasons.append(f"orientation:{cand_orient}!={req_orient}")

    # 3. Minimum resolution (when strict)
    if strict_resolution:
        min_w = _get_field(requirement, "min_width")
        min_h = _get_field(requirement, "min_height")
        if min_w is not None and (cand_w is None or int(cand_w) < int(min_w)):
            reasons.append(f"min_width:{cand_w}<{min_w}")
        if min_h is not None and (cand_h is None or int(cand_h) < int(min_h)):
            reasons.append(f"min_height:{cand_h}<{min_h}")

    # 4. License allow-list
    eff_licenses = allowed_licenses
    if eff_licenses is None:
        eff_licenses = _get_field(requirement, "allowed_licenses")
    if eff_licenses and not _is_local_with_implicit_license(candidate):
        cand_lic = _get_field(candidate, "license", "unknown")
        if not _license_matches(cand_lic, eff_licenses):
            reasons.append(f"license:{cand_lic} not in {list(eff_licenses)}")

    return (len(reasons) == 0), reasons


def filter_candidates_by_payload(
    requirement: Any,
    candidates: Sequence[Any],
    *,
    allowed_licenses: Optional[Sequence[str]] = None,
    strict_orientation: bool = True,
    strict_resolution: bool = False,
) -> List[Any]:
    """Deterministically hard-filter candidates by duration, orientation, resolution, and license."""
    passed: List[Any] = []
    for cand in candidates:
        ok, _ = check_candidate_payload(
            requirement,
            cand,
            allowed_licenses=allowed_licenses,
            strict_orientation=strict_orientation,
            strict_resolution=strict_resolution,
        )
        if ok:
            passed.append(cand)
    return passed


def _simple_stem(token: str) -> str:
    """Lightweight deterministic English prefix stemmer without external NLP deps."""
    if len(token) <= 3:
        return token
    for suffix in ("ation", "ition", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "est", "ful", "ous", "ive", "able", "ible", "ed", "es", "er", "ly", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if suffix == "ies":
                stem += "y"
            return stem
    return token


def _tokenize_text(text: str) -> List[str]:
    low = str(text or "").lower()
    # Extract ASCII words and CJK characters
    ascii_tokens = re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", low)
    out: List[str] = []
    for tok in ascii_tokens:
        if tok not in _STOP_WORDS:
            out.append(tok)
        if "_" in tok:
            for part in tok.split("_"):
                if part and part not in _STOP_WORDS:
                    out.append(part)
    # CJK single chars & bigrams
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", low)
    for run in cjk_runs:
        for ch in run:
            out.append(ch)
        for i in range(len(run) - 1):
            out.append(run[i : i + 2])
    return out


class HybridSemanticRetriever:
    """Offline hybrid semantic vector retriever with optional OpenCLIP pluggable backend.

    Combines:
      - Normalized word tokens (weight 1.0)
      - Prefix stems (weight 0.85)
      - Character 3-grams and 4-grams (weight 0.35)
      - Visual/film concept ontology clusters (weight 1.35)
    using L2-normalized sparse cosine similarity.

    When ``backend="auto"`` or ``"openclip"`` and both ``open_clip`` and ``torch`` are
    installed and loadable, transparently encodes text via OpenCLIP; otherwise falls
    back deterministically to ``"hybrid"``.
    """

    def __init__(
        self,
        backend: str = "auto",
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
    ) -> None:
        req_backend = str(backend or "auto").strip().lower()
        if req_backend not in ("auto", "hybrid", "openclip"):
            raise ValueError(f"Unsupported retriever backend: {backend!r} (expected 'auto', 'hybrid', or 'openclip')")
        self.requested_backend = req_backend
        self.model_name = model_name
        self.pretrained = pretrained
        self._clip_model = None
        self._clip_tokenizer = None
        self._torch = None
        self.active_backend = "hybrid"

        if req_backend in ("auto", "openclip"):
            self._try_init_openclip()

    def _try_init_openclip(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            import open_clip  # type: ignore[import-not-found]

            model, _, _ = open_clip.create_model_and_transforms(self.model_name, pretrained=self.pretrained)
            model.eval()
            tokenizer = open_clip.get_tokenizer(self.model_name)
            self._torch = torch
            self._clip_model = model
            self._clip_tokenizer = tokenizer
            self.active_backend = "openclip"
        except Exception:
            self._torch = None
            self._clip_model = None
            self._clip_tokenizer = None
            self.active_backend = "hybrid"

    def _encode_hybrid_sparse(self, text: str) -> Dict[str, float]:
        tokens = _tokenize_text(text)
        if not tokens:
            return {}
        vec: Counter = Counter()
        seen_concepts: Counter = Counter()

        for tok in tokens:
            vec[f"w:{tok}"] += 1.0
            stem = _simple_stem(tok)
            if stem != tok:
                vec[f"s:{stem}"] += 0.85
            if len(tok) >= 5 and tok.isascii():
                vec[f"p4:{tok[:4]}"] += 0.45
                vec[f"p5:{tok[:5]}"] += 0.55

            # Character 3-grams and 4-grams for morphological & OOV robustness
            if tok.isascii() and len(tok) >= 3:
                padded = f"^{tok}$"
                for n in (3, 4):
                    if len(padded) >= n:
                        for i in range(len(padded) - n + 1):
                            vec[f"g{n}:{padded[i : i + n]}"] += 0.30

            # Concept ontology lookup on token and stem
            for key in (tok, stem):
                for cluster in _TOKEN_TO_CONCEPTS.get(key, ()):
                    seen_concepts[cluster] += 1

        # Also check multi-word phrases in ontology
        low = str(text or "").lower().replace("-", " ").replace("_", " ")
        for cluster, terms in _CONCEPT_ONTOLOGY.items():
            for term in terms:
                if "_" in term:
                    phrase = term.replace("_", " ")
                    if phrase in low:
                        seen_concepts[cluster] += 1

        for cluster, cnt in seen_concepts.items():
            # Sublinear concept weighting so repeated terms don't dominate
            vec[f"c:{cluster}"] += 1.35 * (1.0 + math.log1p(cnt))

        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm <= 1e-12:
            return {}
        return {k: v / norm for k, v in vec.items()}

    def encode_text(self, text: str) -> Any:
        if self.active_backend == "openclip" and self._clip_model is not None and self._torch is not None:
            with self._torch.no_grad():
                toks = self._clip_tokenizer([str(text or "")])
                feats = self._clip_model.encode_text(toks)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                return feats[0].cpu().numpy()
        return self._encode_hybrid_sparse(text)

    def similarity(self, query_text: str, doc_text: str) -> float:
        q_vec = self.encode_text(query_text)
        d_vec = self.encode_text(doc_text)
        if self.active_backend == "openclip":
            dot = float((q_vec * d_vec).sum())
            return float(max(0.0, min(1.0, (dot + 1.0) * 0.5)))
        if not q_vec or not d_vec:
            return 0.0
        if len(q_vec) > len(d_vec):
            q_vec, d_vec = d_vec, q_vec
        dot = sum(val * d_vec.get(k, 0.0) for k, val in q_vec.items())
        return float(max(0.0, min(1.0, dot)))

    def score_candidates(self, query_text: str, candidate_texts: Sequence[str]) -> List[float]:
        if not candidate_texts:
            return []
        q_vec = self.encode_text(query_text)
        if self.active_backend == "openclip":
            scores: List[float] = []
            for dt in candidate_texts:
                d_vec = self.encode_text(dt)
                dot = float((q_vec * d_vec).sum())
                scores.append(float(max(0.0, min(1.0, (dot + 1.0) * 0.5))))
            return scores
        if not q_vec:
            return [0.0] * len(candidate_texts)
        scores = []
        for dt in candidate_texts:
            d_vec = self._encode_hybrid_sparse(dt)
            if not d_vec:
                scores.append(0.0)
                continue
            small, big = (q_vec, d_vec) if len(q_vec) <= len(d_vec) else (d_vec, q_vec)
            dot = sum(val * big.get(k, 0.0) for k, val in small.items())
            scores.append(float(max(0.0, min(1.0, dot))))
        return scores


_DEFAULT_RETRIEVER: Optional[HybridSemanticRetriever] = None


def get_default_retriever() -> HybridSemanticRetriever:
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = HybridSemanticRetriever(backend="auto")
    return _DEFAULT_RETRIEVER


def build_requirement_text(requirement: Any) -> str:
    """Build a rich semantic query string from an AssetRequirement or dict."""
    parts: List[str] = []
    for key in ("scene_type", "subject", "action", "camera_motion", "framing", "role", "notes"):
        val = str(_get_field(requirement, key, "") or "").strip()
        if val and val.lower() not in _STOP_WORDS:
            parts.append(val)
    tags = _get_field(requirement, "visual_tags") or []
    if isinstance(tags, str):
        parts.append(tags)
    else:
        for t in tags:
            ts = str(t or "").strip()
            if ts and ts.lower() not in _STOP_WORDS:
                parts.append(ts)
    return " ".join(parts)


def build_candidate_text(candidate: Any) -> str:
    """Build a rich searchable document string from a SourcedAssetCandidate or dict."""
    parts: List[str] = []
    title = str(_get_field(candidate, "title", "") or "").strip()
    if title:
        parts.append(title)
    tags = _get_field(candidate, "tags") or []
    if isinstance(tags, str):
        parts.append(tags)
    else:
        for t in tags:
            ts = str(t or "").strip()
            if ts:
                parts.append(ts)
    meta = _get_field(candidate, "metadata")
    if isinstance(meta, dict):
        for k in ("scene", "dominant_scene", "subject", "action", "camera_motion", "framing", "description"):
            v = meta.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
    return " ".join(parts)


def rank_candidates_hybrid(
    requirement: Any,
    candidates: Sequence[Any],
    *,
    allowed_licenses: Optional[Sequence[str]] = None,
    strict_orientation: bool = False,
    strict_resolution: bool = False,
    retriever: Optional[HybridSemanticRetriever] = None,
) -> List[Dict[str, Any]]:
    """Hard-filter candidates by payload constraints, then score & rank with HybridSemanticRetriever.

    Returns a descending-sorted list of dicts, each containing:
      - ``candidate``: the original candidate object (with ``score`` and ``metadata`` updated if mutable)
      - ``score``: combined [0.0, 1.0] ranking score
      - ``semantic_score``: hybrid vector cosine similarity in [0.0, 1.0]
      - ``payload_passed``: ``True`` (all violating candidates are excluded)
      - ``backend``: active retriever backend (``"hybrid"`` or ``"openclip"``)
    """
    ret = retriever if retriever is not None else get_default_retriever()
    filtered = filter_candidates_by_payload(
        requirement,
        candidates,
        allowed_licenses=allowed_licenses,
        strict_orientation=strict_orientation,
        strict_resolution=strict_resolution,
    )
    if not filtered:
        return []

    req_text = build_requirement_text(requirement)
    cand_texts = [build_candidate_text(c) for c in filtered]
    sem_scores = ret.score_candidates(req_text, cand_texts)

    req_dur = float(_get_field(requirement, "duration_seconds", 0.0) or _get_field(requirement, "min_duration_seconds", 0.0) or 0.1)
    req_orient = str(_get_field(requirement, "orientation", "any") or "any").strip().lower()
    min_w = _get_field(requirement, "min_width")
    min_h = _get_field(requirement, "min_height")

    ranked: List[Dict[str, Any]] = []
    for idx, (cand, sem) in enumerate(zip(filtered, sem_scores)):
        cand_dur = float(_get_field(cand, "duration_seconds", 0.0) or 0.0)
        dur_ratio = cand_dur / max(req_dur, 0.1)
        if (1.0 - 1e-6) <= dur_ratio <= 8.0:
            dur_score = 1.0
        elif dur_ratio <= 20.0:
            dur_score = 0.85
        else:
            dur_score = 0.70

        cand_w = _get_field(cand, "width")
        cand_h = _get_field(cand, "height")
        cand_orient = str(_get_field(cand, "orientation", "unknown") or "unknown").strip().lower()
        if cand_orient in ("", "unknown") and cand_w and cand_h:
            cand_orient = classify_orientation(int(cand_w), int(cand_h))

        if req_orient in ("", "any", "unknown") or cand_orient in ("", "unknown"):
            orient_score = 0.85
        elif req_orient == cand_orient:
            orient_score = 1.0
        elif "square" in (req_orient, cand_orient):
            orient_score = 0.60
        else:
            orient_score = 0.15

        res_score = 0.85
        if cand_w and cand_h:
            if min_w and min_h:
                res_score = 1.0 if (int(cand_w) >= int(min_w) and int(cand_h) >= int(min_h)) else 0.65
            elif min(int(cand_w), int(cand_h)) >= 720:
                res_score = 1.0

        sem_norm = round(float(sem), 4)
        semantic_component = 0.15 + 0.85 * sem_norm if req_text.strip() else 0.80
        final_score = round(
            semantic_component * 0.45 + orient_score * 0.25 + dur_score * 0.20 + res_score * 0.10,
            4,
        )

        # Update candidate in-place if it is a dataclass/object with score & metadata
        if not isinstance(cand, dict):
            if hasattr(cand, "score"):
                cand.score = final_score
            if hasattr(cand, "metadata") and isinstance(cand.metadata, dict):
                cand.metadata["semantic_score"] = sem_norm
                cand.metadata["payload_passed"] = True
                cand.metadata["backend"] = ret.active_backend

        ranked.append({
            "candidate": cand,
            "score": final_score,
            "semantic_score": sem_norm,
            "payload_passed": True,
            "backend": ret.active_backend,
            "_idx": idx,
        })

    ranked.sort(
        key=lambda item: (
            -item["score"],
            -item["semantic_score"],
            str(_get_field(item["candidate"], "provider_asset_id", "")),
            item["_idx"],
        )
    )
    for item in ranked:
        item.pop("_idx", None)
    return ranked
