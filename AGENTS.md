# AGENTS.md — `revideo` Repository Guide

## Overview
`revideo` is a deterministic, contract-gated video replication and autonomous-creation pipeline built on Python and FFmpeg/FFprobe.

## Directory Layout
- `scripts/`: Core pipeline modules (analysis, indexing, semantic retrieval, shot contracts, gap analysis, matching, beam-search composition, single-pass/multi-stage FFmpeg rendering, smart reframing, color grading, overlay replication, visual review, audio sync, and objective verification).
  - `scripts/shot_contract.py`: Narrative `ShotContract` schema, validation, shared contract preflight (`parse_contracts`, `preflight_contracts`), and canonical window score blending (`blend_contract_window_score`).
  - `scripts/media_probe.py`: Canonical `ffprobe` wrappers (`probe_json`, `probe_streams_and_format`, `probe_video_stream`, `has_audio_stream`, `probe_duration`, `count_video_frames`, `parse_fps_fraction`).
- `tools/`: Gate scripts and integration probes (`check_revideo.py`, `test_revideo.py`, `test_revideo_media.py`, `test_revideo_reference.py`, and shared loader/constants in `_common.py`).
- `tests/`: Hermetic `unittest` suites covering contracts, matching, composition, rendering, security, performance, and production hardening.
- `references/`, `docs/`: Workflow contracts and reference documentation.

## Dependencies & Environment
- Python 3.11+ (`requirements.txt` for runtime/test deps; `requirements-dev.txt` adds `ruff`).
- System binaries: `ffmpeg` and `ffprobe` on `PATH`.
- Optional ML/audio extras (gracefully degraded offline): `faster-whisper`, `librosa`, `scenedetect`, `open_clip`, `torch`.

## Verification Commands
Run all checks from repository root before pushing:
```bash
# 1. Lint
ruff check .

# 2. Bytecode compile all Python sources
python3 -m py_compile $(find scripts tools tests -name '*.py' | sort)

# 3. Unit test suite
python3 -m unittest discover -s tests -v

# 4. Tools gate (static hardcoded-path check + reference review + media tests + full regression probes)
python3 -B -X utf8 tools/check_revideo.py
# Or fast subset + explicit regression probe script:
python3 -B -X utf8 tools/check_revideo.py --fast
python3 -B -X utf8 tools/test_revideo.py
```

## Contract-Safety & Code Health Invariants
- **No silent contract bypass**: When `contracts` are provided (or `contract_required` is set), plans must pass `validate_contracts(...)` and gap/window compliance checks unless explicitly authorized with `allow_forced_fill`.
- **No hardcoded host paths**: `tools/check_revideo.py:check_no_hardcoded_paths()` blocks hardcoded drive-letter paths across `scripts/`, `tools/`, and `tests/`.
- **Exact CFR & A/V integrity**: Rendered outputs must preserve exact frame counts, constant frame rate, monotonic packet DTS, and bounded A/V duration drift.
- **Zero-escape HTML**: All user/media-derived values rendered into storyboard or preview HTML must be escaped with `html.escape(..., quote=True)`.
- **Preserve public module wrappers**: Tests import and monkeypatch module-level helpers (e.g. `material_index.probe_asset`, `remake.probe`); keep them as thin delegates to `scripts/media_probe.py`.
