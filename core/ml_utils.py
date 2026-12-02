"""Pickle-compatible subset copied from the MIT-licensed publication runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import joblib


@dataclass
class ModelBundle:
    """
    Container for a trained model pipeline and its metadata.
    """
    pipeline: Any
    feature_cols: List[str]
    target_spec: Dict[str, Any]
    domain: str
    run_id: str
    fold_col: str
    id_col: str
    elements_col: str
    group_col: str
    params: Optional[Dict[str, Any]] = None
    task: str = "classification"
    threshold: Optional[float] = None
    notes: Optional[Dict[str, Any]] = None

def load_bundle(path: str) -> ModelBundle:
    return joblib.load(path)
