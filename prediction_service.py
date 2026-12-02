"""Verified LightGBM inference for the Streamlit formula form.

NLO_MODELS_DIR selects trusted local files in a flat model directory or the
original <root>/<PROJECT>/models layout. When set, missing files never trigger
network access. Otherwise fixed release assets are downloaded atomically into
NLO_MODEL_CACHE_DIR (default: a dedicated directory under the system temp dir).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import tempfile
import threading
from urllib.request import Request, urlopen
import warnings

from predict_ncs import DATASETS, DOMAINS, magpie_features, model_run_id


MAX_FORMULA_LENGTH = 200
RELEASE_URL = (
    "https://github.com/krzysiekweiss/nlo-ml-shg-reproducibility/"
    "releases/download/paper-v2-models-v1"
)


class ModelUnavailableError(RuntimeError):
    """The selected verified model or its inference environment is unavailable."""


@dataclass(frozen=True)
class _ModelAsset:
    run_id: str
    project: str
    domain: str
    size: int
    sha256: str

    @property
    def filename(self) -> str:
        return f"model_{self.run_id}.pkl"


# Digests identify the exact six published PAPER_V2 LightGBM bundles.
_ASSETS = {
    "PAPER_V2__COD_CANON_V2__final__lgbm__magpie__N__20261013_070522": (
        27869712, "3a0b74d5445b8e2ed70ac7c75fe9a81922bf0c9bc427b1dda0cb40dd4a331adf"
    ),
    "PAPER_V2__COD_CANON_V2__final__lgbm__magpie__O__20261013_071337": (
        3784129, "b889d803cf7b5c67e29172074190a7cefc1e82952cdb875c777f271af894a3e8"
    ),
    "PAPER_V2__COD_CANON_V2__final__lgbm__magpie__M__20261013_080842": (
        26321713, "b21d461c58596ce11f0b384104b8919378bd4fe7669a0b1d9b01f6eee3dee43d"
    ),
    "PAPER_V2__MP_ALL__final__lgbm__magpie__N__20261013_082040": (
        18221756, "7bd742dc5a750e60fd1f33ff23254a684af97fde64f375ffbb135c3e546e6507"
    ),
    "PAPER_V2__MP_ALL__final__lgbm__magpie__O__20261013_082059": (
        1504760, "ae174e829d02d4e9a49e1087757e13d0eb3ad76b44b5684f04ee991c687e7256"
    ),
    "PAPER_V2__MP_ALL__final__lgbm__magpie__M__20261013_082111": (
        1630057, "cead8fde11c8715e2349a05d8d4698f77ff483f83d86a2977fb4384933faafd6"
    ),
}
_MODEL_LOCKS = {run_id: threading.RLock() for run_id in _ASSETS}


def _validate_input(formula: str, dataset: str, domain: str) -> str:
    if not isinstance(formula, str):
        raise ValueError("Enter a chemical formula.")
    formula = formula.strip()
    if not formula or len(formula) > MAX_FORMULA_LENGTH:
        raise ValueError(f"Enter a formula of 1–{MAX_FORMULA_LENGTH} characters.")
    if any(ord(character) < 32 or ord(character) == 127 for character in formula):
        raise ValueError("Enter the formula on one line without control characters.")
    if not isinstance(dataset, str) or dataset not in DATASETS:
        raise ValueError("Select mp or cod as the training database.")
    if not isinstance(domain, str) or domain not in DOMAINS:
        raise ValueError("Select inorganic, organic or metal-organic as the domain.")
    return formula


def _asset(dataset: str, domain: str) -> _ModelAsset:
    try:
        run_id = model_run_id(dataset, domain, "lgbm")
        size, digest = _ASSETS[run_id]
        return _ModelAsset(run_id, DATASETS[dataset], DOMAINS[domain], size, digest)
    except (OSError, KeyError, StopIteration, ValueError) as exc:
        raise ModelUnavailableError("The selected model configuration is unavailable.") from exc


@lru_cache(maxsize=12)
def _file_digest(path: str, size: int, modified_ns: int) -> str:
    """Cache a verified file fingerprint until its size or timestamp changes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, asset: _ModelAsset) -> bool:
    try:
        stat = path.stat()
        return (
            path.is_file()
            and stat.st_size == asset.size
            and _file_digest(str(path.resolve()), stat.st_size, stat.st_mtime_ns) == asset.sha256
        )
    except OSError:
        return False


def _download(asset: _ModelAsset, destination: Path) -> None:
    """Publish only a complete size- and SHA-256-verified release asset."""
    temporary = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = Request(
            f"{RELEASE_URL}/{asset.filename}",
            headers={"User-Agent": "nlo-ml-shg-demo/1.0"},
        )
        digest = hashlib.sha256()
        received = 0
        with urlopen(request, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=f".{asset.filename}.", suffix=".part", delete=False
            ) as output:
                temporary = Path(output.name)
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if received > asset.size:
                        raise ModelUnavailableError("The model download failed its integrity check. Try again.")
                    digest.update(chunk)
                    output.write(chunk)
        if received != asset.size or digest.hexdigest() != asset.sha256:
            raise ModelUnavailableError("The model download failed its integrity check. Try again.")
        # Unique temporary files and atomic replacement also prevent partial reads
        # if separate server processes share the same model cache directory.
        os.replace(temporary, destination)
    except ModelUnavailableError:
        raise
    except (OSError, TimeoutError) as exc:
        raise ModelUnavailableError("The selected model could not be downloaded. Try again shortly.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _model_path(asset: _ModelAsset) -> Path:
    override = os.environ.get("NLO_MODELS_DIR")
    if override:
        root = Path(override).expanduser()
        for candidate in (root / asset.filename, root / asset.project / "models" / asset.filename):
            if candidate.is_file():
                if not _matches(candidate, asset):
                    raise ModelUnavailableError("The local model failed its integrity check.")
                return candidate.resolve()
        raise ModelUnavailableError("The selected model is missing from the configured local model directory.")

    cache = Path(os.environ.get("NLO_MODEL_CACHE_DIR") or (Path(tempfile.gettempdir()) / "nlo-ml-shg-demo" / "models"))
    destination = cache.expanduser() / asset.filename
    if not _matches(destination, asset):
        _download(asset, destination)
    return destination.resolve()


@lru_cache(maxsize=6)
def _load_resource(path: str, asset: _ModelAsset, modified_ns: int):
    """Reuse a read-only fitted bundle; never fit or modify its pipeline."""
    from core.ml_utils import load_bundle
    from sklearn.exceptions import InconsistentVersionWarning

    if not _matches(Path(path), asset):
        raise ModelUnavailableError("The selected model failed its integrity check.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = load_bundle(path)
    if (
        bundle.run_id != asset.run_id
        or bundle.domain != asset.domain
        or bundle.task != "classification"
        or getattr(bundle.target_spec, "mapping", None) != {"C": 0, "N": 1}
        or len(bundle.feature_cols) != 132
    ):
        raise ModelUnavailableError("The selected model metadata do not match the published run.")
    return bundle


def predict(formula: str, dataset: str, domain: str) -> dict:
    """Return the unchanged PAPER_V2 LightGBM prediction for a chemical formula.

    dataset is 'mp' or 'cod'; domain is 'inorganic', 'organic' or
    'metal-organic'. Formula errors raise ValueError. Download, integrity,
    dependency and model errors raise ModelUnavailableError.
    """
    formula = _validate_input(formula, dataset, domain)
    asset = _asset(dataset, domain)
    try:
        features = magpie_features(formula)
    except ValueError:
        raise
    except Exception as exc:
        raise ModelUnavailableError("The inference environment could not prepare the formula.") from exc

    # Same-model requests share a load and use the fitted pipeline serially.
    # Different models can be downloaded and used independently.
    with _MODEL_LOCKS[asset.run_id]:
        try:
            path = _model_path(asset)
            bundle = _load_resource(str(path), asset, path.stat().st_mtime_ns)
            if len(bundle.feature_cols) != len(features.columns) or set(bundle.feature_cols) != set(features):
                raise ModelUnavailableError("The descriptor schema does not match the fitted model.")
            positive_class = list(bundle.pipeline.classes_).index(1)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
                    category=UserWarning,
                    module=r"sklearn\.utils\.validation",
                )
                score = float(bundle.pipeline.predict_proba(features[bundle.feature_cols])[0, positive_class])
            threshold = bundle.threshold if bundle.threshold is not None else 0.5
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ModelUnavailableError("The model returned an invalid prediction.")
        except ModelUnavailableError:
            raise
        except Exception as exc:
            raise ModelUnavailableError("The selected model could not be used. Try again shortly.") from exc
    return {
        "formula": formula,
        "dataset": dataset,
        "domain": domain,
        "model": "lgbm",
        "run_id": asset.run_id,
        "ncs_score": score,
        "ncs_probability_percent": round(100 * score, 2),
        "predicted_class": "NCS" if score >= threshold else "CS",
        "threshold": threshold,
    }
