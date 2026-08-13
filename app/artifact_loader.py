"""Relative-path artifact loading with friendly validation errors."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.recommendation_engine_v3 import load_guideline_registry, load_project_support
from src.risk_engine_v3 import load_risk_bundles


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "course_release_v1" / "locked_models"
GUIDELINE_PATH = REPO_ROOT / "config" / "guideline_registry_v3.json"
SUPPORT_PATH = REPO_ROOT / "course_release_v1" / "locked_artifacts" / "selected_model_permutation_stability.csv"
INPUT_MAPPING_PATH = REPO_ROOT / "config" / "user_input_mapping_v1.json"


class ArtifactError(RuntimeError):
    """Raised when a locked local artifact is unavailable or malformed."""


@lru_cache(maxsize=1)
def load_locked_artifacts() -> dict[str, Any]:
    missing = [str(p.relative_to(REPO_ROOT)) for p in (MODEL_DIR, GUIDELINE_PATH, SUPPORT_PATH, INPUT_MAPPING_PATH) if not p.exists()]
    if missing:
        raise ArtifactError("Required local artifact(s) missing: " + ", ".join(missing))
    try:
        mapping = json.loads(INPUT_MAPPING_PATH.read_text(encoding="utf-8"))
        return {
            "bundles": load_risk_bundles(MODEL_DIR),
            "guidelines": load_guideline_registry(GUIDELINE_PATH),
            "project_support": load_project_support(SUPPORT_PATH),
            "input_mapping": mapping,
        }
    except Exception as exc:  # user-facing boundary; preserve original cause
        raise ArtifactError(f"Locked artifacts could not be loaded: {exc}") from exc
