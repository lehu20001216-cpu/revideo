# revideo
Reference-video remake toolkit: analyze a reference cut, build an event table, match local footage or automatically source missing assets by shot requirement, then review/accept and render.
- `SKILL.md`, `references/`, `agents/`: agent skill instructions
- `scripts/`: tools (`analyze`, `material_index`, `gap_analyzer`, `asset_sourcing`, `smart_match`, `smart_compose`, `smart_workflow`, `remake`, `check`, `strips`, `scorecard`...)

## Asset Matching & Sourcing Modes (`scripts/smart_workflow.py`)
`revideo` supports three asset modes while preserving the explicit `proposed` -> `approved` review gate:
- `local`: match strictly against existing local footage (`--media-root` / `--index`); never calls external providers.
- `hybrid` (default): match local assets first, detect per-shot gaps (duration, orientation/aspect ratio, scene/subject/action/visual tags, or low match score), automatically search & source fills only for missing shots, and merge them back into the local material index.
- `sourced`: replicate a reference video with no local media pool by deriving structured queries for every shot, sourcing distinct assets, indexing them, and running matching/composition.

Providers & offline fallback:
- Built-in adapters: `pexels` (`PEXELS_API_KEY`), `pixabay` (`PIXABAY_API_KEY`), and `local_catalog` (`--catalog-dir` or `--catalog-manifest`).
- Extra providers & image-to-Ken-Burns fallback (`scripts/extra_asset_providers.py` + `scripts/image_motion.py`): `--extra-providers` (`wikimedia`, `unsplash`, `openverse`, `local_image_catalog`), `--image-catalog-dir <dir>`, and `--image-fallback` to synthesize Ken Burns clips when video providers find no match.
- When `--offline` is set or no API keys/providers are available, `smart_workflow.py` degrades gracefully without crashing and writes an actionable `sourcing_plan.json` (and `capture_task_sheet.md` in contract mode).

Optional Pipeline Stages (`scripts/smart_workflow.py` & `scripts/remake.py`, all off by default):
- **Auto Visual Tagging** (`--auto-tag`): enriches newly indexed/sourced assets with `visual_tags`, `framing`, `motion_level`, and `color_mood` via `scripts/visual_tagger.py`.
- **Smart Reframe** (`--smart-reframe` or plan `reframe` config): saliency-aware cross-aspect-ratio reframing via `scripts/smart_reframe.py` when source and target aspect ratios differ.
- **Auto Color Grading** (`--color-grade`, `--reference-color <video|profile.json|lut.cube>`, `--color-grade-strength`, or plan `color_grade` config): matches output color to a reference or `.cube` LUT via `scripts/color_grade.py`.
- **Overlay / Subtitle Replication** (`--overlays` / `--overlay-track <file.srt|ass|json>`, or plan `overlays` config): composites timed subtitles/title cards onto the rendered video via `scripts/overlay_replicator.py` while preserving audio.
- **Visual Review & Single-Shot Swap** (`--review-report <review.html>`, `--contact-sheet <sheet.png>`): generates side-by-side HTML/PNG review artifacts via `scripts/visual_review.py`; plans swapped via `visual_review.py` reset to `proposed` and remain blocked by `remake.py` until explicitly re-approved.

Example:
```bash
python -X utf8 scripts/smart_workflow.py \
  --events events.json \
  --asset-mode hybrid \
  --media-root ./clips \
  --compose \
  --out-dir ./work
```

Verification:
```bash
python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
python -X utf8 tools/check_revideo.py --fast
```


