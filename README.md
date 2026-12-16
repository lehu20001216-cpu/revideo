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
- When `--offline` is set or no API keys/providers are available, `smart_workflow.py` degrades gracefully without crashing and writes an actionable `sourcing_plan.json` (and `capture_task_sheet.md` in contract mode).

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


