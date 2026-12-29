#!/usr/bin/env python3
"""
Analyze robust radiotherapy plan metrics from a MATLAB `.mat` file.

README / Usage
==============
This script is designed for fair plan-quality comparison against literature
tables similar to "Table 10". It computes target-based metrics from:

1. Nominal dose
2. Robustness-evaluation scenario doses

Metrics reported
----------------
- Target D98 nominal (Gy)
- Target D98 worst-case (Gy)
- E[Target D98] (Gy)
- Target HI nominal
- Target HI worst-case
- E[Target HI]
- Target CI nominal
- Target CI worst-case
- E[Target CI]
- Target MSE nominal
- Target MSE worst-case
- E[Target MSE]

Important definitions implemented exactly as requested
------------------------------------------------------
- D98 = 2nd percentile of target dose
- D95 = 5th percentile of target dose
- D5  = 95th percentile of target dose
- HI  = D5 - D95
- CI  = (V_TV95 ^ 2) / (V_P95 * V_TV), i.e. Paddick conformity index
- MSE = mean((d_n - prescription)^2) inside target

Normalization
-------------
Default normalization is:
    normalize_mode = "nominal_D95"

This means:
- compute D95 on nominal target before normalization
- scale = prescription / D95_nominal_before_norm
- apply the same scale to nominal and all robust scenarios

Supported normalization modes:
- "nominal_D95"     : recommended default
- "per_scenario_D95": each scenario normalized independently
- "none"            : no normalization

Examples
--------
1. Run on a real MAT file with defaults from the config section:
    python analyze_metrics.py

2. Override MAT file and output directory:
    python analyze_metrics.py \
        --mat-file data/Case01/your_result.mat \
        --output-dir outputs/Case01/metrics

3. Generate and analyze a synthetic example (useful for sanity check):
    python analyze_metrics.py --example --plot-dvh

Outputs
-------
- Console summary table
- metrics_summary.csv
- metrics_summary.json
- scenario_metrics.csv
- optional target DVH figure: dvh_target.png

Notes
-----
- The script first prints top-level MAT keys and attempts field auto-detection.
- If auto-detection fails, it falls back to manual config keys below.
- If body/external/patient mask is unavailable, CI uses the full finite dose grid
  as a fallback denominator domain and emits a clear warning.
- If voxel spacing is unavailable, voxel counts are used as volumes and a warning
  is emitted. For CI ratios, constant voxel volume cancels out, but the warning is
  still useful for auditability.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import scipy.io as sio

try:
    import h5py
except ImportError:  # pragma: no cover - optional dependency
    h5py = None


# ============================================================================
# Default config area: edit these first if auto-detection misses your fields.
# ============================================================================
MAT_FILE = os.environ.get(
    "HEST_ANALYSIS_MAT_FILE",
    str(Path(__file__).resolve().parent / "data" / "Case01" / "optimized_results_fast_adaptive.mat"),
)
TARGET_MASK_KEY = "idx_CTV"
BODY_MASK_KEY = "OAR_indices.Body"
NOMINAL_DOSE_KEY = "d_actual"
SCENARIO_DOSE_KEY = "dose_scenarios"
OAR_CONTAINER_KEY = "OAR_indices"
OAR_WHITELIST = ["Brain_Stem", "Optic_Nerve_L", "Optic_Nerve_R","Optic_Chiasm"]
PRESCRIPTION_KEY = "prescription"
VOXEL_SPACING_KEY = "voxel_spacing"
# Force prescription override when not None. Set to None to use the MAT-file value.
PRESCRIPTION_DOSE_GY: float | None = 54.0
NORMALIZE_MODE = "nominal_D95"
INCLUDE_NOMINAL_IN_EXPECTATION = True
OUTPUT_DIR: str | None = None
FALLBACK_OUTPUT_DIR = "metrics_output"

# Helpful optional hints / behavior switches.
TARGET_NAME_HINT = "CTV"
ALLOW_NOMINAL_ONLY_FALLBACK = True
SAVE_EXAMPLE_MAT = False


DOSE_KEYWORDS = ("dose", "dose3d", "dose_nominal", "nominal_dose", "d_actual")
SCENARIO_KEYWORDS = ("scenario", "scenarios", "robust", "eval", "evaluation", "worst", "perturb")
# The optimization and evaluation target in this study is strictly the CTV;
# other target types are not considered as automatic candidates.
TARGET_KEYWORDS = ("target", "ctv", "roi")
BODY_KEYWORDS = ("body", "external", "patient", "outline", "skin")
PRESCRIPTION_KEYWORDS = ("prescription", "prescribed", "rx", "dose_rx", "d_pres", "target_dose")
SPACING_KEYWORDS = ("voxel_spacing", "spacing", "resolution", "voxelsize", "voxel_size", "grid_spacing")


class DataExtractionError(RuntimeError):
    """Raised when the script cannot reliably identify required data."""


@dataclass
class ScriptConfig:
    mat_file: str
    output_dir: str | None
    target_mask_key: str
    body_mask_key: str
    nominal_dose_key: str
    scenario_dose_key: str
    oar_container_key: str
    oar_whitelist: list[str] | None
    prescription_key: str
    voxel_spacing_key: str
    prescription_dose_gy: float | None
    normalize_mode: str
    include_nominal_in_expectation: bool
    target_name_hint: str
    allow_nominal_only_fallback: bool
    plot_dvh: bool
    example: bool
    save_example_mat: bool


@dataclass
class ScenarioMetrics:
    scenario_name: str
    is_nominal: bool
    D98: float
    D95: float
    D5: float
    HI: float
    CI: float
    MSE: float
    normalization_scale: float


@dataclass
class OARScenarioMetrics:
    scenario_name: str
    oar_name: str
    is_nominal: bool
    Dmax: float
    Dmean: float
    D2: float
    normalization_scale: float


@dataclass
class NormalizationInfo:
    mode: str
    nominal_d95_before: float
    nominal_d95_after: float
    nominal_scale: float
    scenario_scales: dict[str, float]


def append_warning(warnings_list: list[str], message: str) -> None:
    """Append warning once and print it immediately."""
    if message not in warnings_list:
        warnings_list.append(message)
        print(f"[WARNING] {message}")


def is_target_like_name(name: str, target_name_hint: str = TARGET_NAME_HINT) -> bool:
    """Heuristic filter for target-like structure names."""
    name_norm = normalize_path_name(name)
    if target_name_hint and target_name_hint.lower() in name_norm:
        return True
    return any(keyword in name_norm for keyword in TARGET_KEYWORDS)


def is_body_like_name(name: str) -> bool:
    """Heuristic filter for body/external/outline structures."""
    name_norm = normalize_path_name(name)
    bodyish_keywords = set(BODY_KEYWORDS) | {"outline", "wholebody", "whole_body"}
    return any(keyword in name_norm for keyword in bodyish_keywords)


def normalize_structure_name(name: str) -> str:
    """Normalize structure names for case-insensitive whitelist matching."""
    return "".join(ch for ch in normalize_path_name(name) if ch.isalnum())


def parse_oar_whitelist(value: Any) -> list[str] | None:
    """
    Parse OAR whitelist config/CLI input.

    Returns:
    - None: no whitelist, keep all OARs
    - list[str]: keep only named OARs
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return None
        if text.lower() in {"all", "none", "*"}:
            return None
        return [item.strip() for item in text.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return items or None
    return [str(value).strip()] if str(value).strip() else None


def detect_case_name_from_mat_path(mat_file: str) -> str | None:
    """
    Detect an anonymous case name such as `Case01` from the input MAT file path.

    The search prefers path components and falls back to a regex search on the
    normalized full path string.
    """
    candidate_pattern = re.compile(r"^((?:Brain_)?Case\d{2})$")
    embedded_pattern = re.compile(r"((?:Brain_)?Case\d{2})")

    for part in reversed(Path(mat_file).parts):
        clean_part = Path(part).stem
        exact_match = candidate_pattern.match(clean_part)
        if exact_match:
            return exact_match.group(1)
        embedded_match = embedded_pattern.search(clean_part)
        if embedded_match:
            return embedded_match.group(1)

    normalized = str(Path(mat_file))
    embedded_match = embedded_pattern.search(normalized)
    if embedded_match:
        return embedded_match.group(1)
    return None


def resolve_output_dir(mat_file: str, requested_output_dir: str | None, example: bool = False) -> str:
    """
    Resolve the effective output directory.

    Priority:
    1. Explicit `--output-dir`
    2. Auto-derived sibling directory next to the input case directory,
       e.g. `outputs/Case01_output`
    3. Fallback default directory
    """
    if requested_output_dir is not None and str(requested_output_dir).strip():
        return str(requested_output_dir).strip()

    if not example:
        case_name = detect_case_name_from_mat_path(mat_file)
        if case_name:
            mat_path = Path(mat_file)
            for parent in [mat_path.parent, *mat_path.parents]:
                if parent.name == case_name:
                    return str(parent.with_name(f"{case_name}_output"))
            return str(mat_path.parent / f"{case_name}_output")

    return FALLBACK_OUTPUT_DIR


def is_numeric_scalar(value: Any) -> bool:
    """Return True when value can be interpreted as a scalar float."""
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return True
    if isinstance(value, np.ndarray) and value.size == 1:
        try:
            val = float(np.asarray(value).reshape(-1)[0])
        except (TypeError, ValueError):
            return False
        return np.isfinite(val)
    return False


def scalar_from_value(value: Any) -> float:
    """Convert a scalar-like object to float."""
    if isinstance(value, np.ndarray):
        value = np.asarray(value).reshape(-1)[0]
    return float(value)


def is_numeric_array(value: Any) -> bool:
    """Return True when value is a numeric numpy array."""
    return isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number)


def normalize_path_name(path: str) -> str:
    """Normalize path text for heuristic matching."""
    return path.lower().replace(" ", "_")


def maybe_decode_hdf5_string(arr: np.ndarray) -> Any:
    """Decode common MATLAB char/string storage patterns when possible."""
    if arr.dtype.kind in {"U", "S"}:
        if arr.ndim == 0:
            return str(arr.tolist())
        return "".join(np.asarray(arr).astype(str).ravel().tolist()).strip()
    if arr.dtype.kind in {"u", "i"} and arr.ndim in (1, 2) and arr.size > 0:
        flat = arr.ravel().tolist()
        if all(0 <= int(v) < 256 for v in flat):
            text = "".join(chr(int(v)) for v in flat).strip("\x00").strip()
            if text:
                return text
    return None


def matlab_obj_to_python(obj: Any) -> Any:
    """Recursively convert scipy/matlab loaded objects to Python containers."""
    mat_struct_type = getattr(sio.matlab, "mat_struct", None)
    if mat_struct_type is not None and isinstance(obj, mat_struct_type):
        return {name: matlab_obj_to_python(getattr(obj, name)) for name in obj._fieldnames}

    if isinstance(obj, np.ndarray):
        if obj.dtype.names:
            if obj.size == 1:
                item = obj.reshape(-1)[0]
                return {name: matlab_obj_to_python(item[name]) for name in obj.dtype.names}
            converted = []
            for item in obj.flat:
                converted.append({name: matlab_obj_to_python(item[name]) for name in obj.dtype.names})
            return converted
        if obj.dtype == object:
            if obj.size == 1:
                return matlab_obj_to_python(obj.reshape(-1)[0])
            return [matlab_obj_to_python(item) for item in obj.flat]
        return np.asarray(obj)

    if isinstance(obj, np.void) and obj.dtype.names:
        return {name: matlab_obj_to_python(obj[name]) for name in obj.dtype.names}

    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="ignore")

    return obj


def hdf5_obj_to_python(obj: Any, root: Any) -> Any:
    """Best-effort recursive loader for MATLAB v7.3 files via h5py."""
    if h5py is None:
        raise DataExtractionError("h5py is not installed, cannot load MATLAB v7.3 file.")

    if isinstance(obj, h5py.Dataset):
        ref_dtype = h5py.check_dtype(ref=obj.dtype)
        if ref_dtype is not None:
            refs = np.array(obj)
            values = []
            for ref in refs.flat:
                if not ref:
                    values.append(None)
                else:
                    values.append(hdf5_obj_to_python(root[ref], root))
            if refs.shape == ():
                return values[0]
            return values

        arr = np.array(obj)
        decoded = maybe_decode_hdf5_string(arr)
        if decoded is not None and not is_numeric_array(np.asarray(arr)):
            return decoded
        return np.squeeze(arr)

    if isinstance(obj, h5py.Group):
        result: dict[str, Any] = {}
        for key in obj.keys():
            if key == "#refs#":
                continue
            result[key] = hdf5_obj_to_python(obj[key], root)
        return result

    return obj


def load_mat_file(mat_file: str) -> dict[str, Any]:
    """
    Load a `.mat` file using scipy.io.loadmat for classic MAT files, or mat73/h5py
    for MATLAB v7.3 files.
    """
    if not os.path.exists(mat_file):
        raise FileNotFoundError(f"MAT file not found: {mat_file}")

    is_hdf5 = bool(h5py is not None and h5py.is_hdf5(mat_file))
    if is_hdf5:
        try:
            import mat73  # type: ignore

            print("[INFO] Loading MATLAB v7.3 file with mat73...")
            data = mat73.loadmat(mat_file)
            return {k: v for k, v in data.items() if not str(k).startswith("__")}
        except ImportError:
            print("[INFO] mat73 not available, falling back to h5py...")
        except Exception as exc:
            print(f"[INFO] mat73 loading failed ({type(exc).__name__}: {exc}); falling back to h5py...")

        if h5py is None:
            raise DataExtractionError(
                "This appears to be a MATLAB v7.3 file, but neither mat73 nor h5py is available."
            )

        with h5py.File(mat_file, "r") as handle:
            return hdf5_obj_to_python(handle, handle)

    print("[INFO] Loading classic MATLAB file with scipy.io.loadmat...")
    data = sio.loadmat(mat_file, squeeze_me=True, struct_as_record=False)
    cleaned = {k: v for k, v in data.items() if not str(k).startswith("__")}
    return {k: matlab_obj_to_python(v) for k, v in cleaned.items()}


def create_example_dataset(save_mat_path: str | None = None) -> dict[str, Any]:
    """
    Create a minimal synthetic dataset that can run through the full workflow.

    The dose model is intentionally simple but sufficient for testing:
    - 3D nominal dose
    - multiple robust scenarios
    - target mask
    - body mask
    - prescription
    - voxel spacing
    """
    rng = np.random.default_rng(7)
    shape = (40, 40, 24)
    prescription = 60   # ~60 Gy total in 2.22 Gy fractions
    voxel_spacing = np.array([2.5, 2.5, 2.5], dtype=float)

    x = np.linspace(-1.0, 1.0, shape[0])
    y = np.linspace(-1.0, 1.0, shape[1])
    z = np.linspace(-1.0, 1.0, shape[2])
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")

    body_mask = (xx**2 + yy**2 + (zz * 1.2) ** 2) <= 0.95**2
    target_mask = (xx**2 + yy**2 + zz**2) <= 0.30**2

    radial = np.sqrt(xx**2 + yy**2 + zz**2)
    nominal = prescription * np.exp(-(radial / 0.48) ** 2)
    nominal += 4.0 * np.exp(-(radial / 0.18) ** 2)
    nominal += rng.normal(0.0, 0.35, size=shape)
    nominal[~body_mask] = 0.0

    scenarios: dict[str, np.ndarray] = {}
    for idx in range(8):
        scenario = nominal.copy()
        shift = 0.7 * np.sin((idx + 1) * np.pi / 9.0)
        underdose_shell = 1.0 - 0.03 * (idx + 1) * np.exp(-(radial / 0.22) ** 2)
        hotspot = 1.0 + 0.01 * idx * np.exp(-(radial / 0.11) ** 2)
        scenario = scenario * underdose_shell * hotspot + shift
        scenario += rng.normal(0.0, 0.45 + 0.03 * idx, size=shape)
        scenario[~body_mask] = 0.0
        scenarios[f"scenario_{idx + 1:02d}"] = scenario

    example = {
        "dose_nominal": nominal.astype(np.float64),
        "dose_scenarios": scenarios,
        "ctv_mask": target_mask.astype(np.uint8),
        "body_mask": body_mask.astype(np.uint8),
        "prescription": np.array(prescription, dtype=np.float64),
        "voxel_spacing": voxel_spacing.astype(np.float64),
    }

    if save_mat_path is not None:
        scenario_array = np.stack([scenarios[k] for k in sorted(scenarios)], axis=-1)
        sio.savemat(
            save_mat_path,
            {
                "dose_nominal": example["dose_nominal"],
                "dose_scenarios": scenario_array,
                "ctv_mask": example["ctv_mask"],
                "body_mask": example["body_mask"],
                "prescription": example["prescription"],
                "voxel_spacing": example["voxel_spacing"],
            },
        )
        print(f"[INFO] Synthetic example MAT saved to: {save_mat_path}")

    return example


def describe_value(value: Any) -> str:
    """Create a concise human-readable description of an object."""
    if isinstance(value, np.ndarray):
        return f"ndarray shape={value.shape}, dtype={value.dtype}"
    if isinstance(value, dict):
        return f"dict keys={list(value.keys())[:8]}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__} len={len(value)}"
    return f"{type(value).__name__}: {repr(value)[:80]}"


def inspect_mat_keys(data: Mapping[str, Any]) -> list[str]:
    """
    Print top-level keys and lightweight object descriptions.

    Returns
    -------
    list[str]
        Top-level keys for reuse in error messages.
    """
    top_keys = list(data.keys())
    print("\n=== Field Inspection: top-level keys ===")
    if not top_keys:
        print("(no top-level keys found)")
    for key in top_keys:
        print(f"- {key}: {describe_value(data[key])}")
    print("=== End Inspection ===\n")
    return top_keys


def iter_nodes(obj: Any, prefix: str = "", depth: int = 0, max_depth: int = 5) -> Iterator[tuple[str, Any]]:
    """Yield (path, value) pairs recursively for dict/list structures."""
    if depth > max_depth:
        return

    yield (prefix or "<root>", obj)

    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from iter_nodes(value, child, depth + 1, max_depth=max_depth)
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj[:64]):
            child = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            yield from iter_nodes(value, child, depth + 1, max_depth=max_depth)


def split_path_tokens(path: str) -> list[str]:
    """Split dotted/bracketed path into tokens for resolve_path."""
    tokens: list[str] = []
    parts = path.split(".")
    for part in parts:
        if not part:
            continue
        items = re.findall(r"[^\[\]]+|\[\d+\]", part)
        tokens.extend(items)
    return tokens


def resolve_path(data: Any, path: str) -> Any:
    """
    Resolve a simple dotted path such as `foo.bar[0].baz`.

    This is mainly used for manual fallback keys.
    """
    if path in ("", "<root>"):
        return data

    current = data
    for token in split_path_tokens(path):
        if token.startswith("[") and token.endswith("]"):
            index = int(token[1:-1])
            if not isinstance(current, (list, tuple)):
                raise KeyError(f"Path token {token} expects a list/tuple, got {type(current).__name__}")
            current = current[index]
            continue

        if isinstance(current, dict):
            current = current[token]
        else:
            raise KeyError(f"Path token {token} expects a dict, got {type(current).__name__}")
    return current


def is_binary_like_array(arr: np.ndarray) -> bool:
    """Check whether an array behaves like a binary mask."""
    if arr.size == 0:
        return False
    if arr.dtype == bool:
        return True
    if not np.issubdtype(arr.dtype, np.number):
        return False
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return False
    uniques = np.unique(finite)
    if uniques.size <= 2 and np.all(np.isin(uniques, [0, 1])):
        return True
    return bool(np.all(np.isin(finite, [0, 1])))


def candidate_score_contains(path: str, keywords: Sequence[str]) -> int:
    """Count keyword hits in a normalized path."""
    path_norm = normalize_path_name(path)
    return sum(1 for key in keywords if key in path_norm)


def validate_dose_array(dose: np.ndarray, name: str) -> np.ndarray:
    """
    Convert candidate dose to float ndarray and validate dimensionality.

    Supported dose layouts:
    - 3D dose grid: shape [X, Y, Z]
    - 1D flattened full-grid dose vector: shape [V]
    """
    if not isinstance(dose, np.ndarray):
        raise DataExtractionError(f"{name} is not a numpy array: {type(dose).__name__}")
    if dose.ndim not in (1, 3):
        raise DataExtractionError(f"{name} must be a 1D or 3D dose array, got shape {dose.shape}")
    if not np.issubdtype(dose.dtype, np.number):
        raise DataExtractionError(f"{name} must be numeric, got dtype {dose.dtype}")
    dose = np.asarray(dose, dtype=float)
    if not np.any(np.isfinite(dose)):
        raise DataExtractionError(f"{name} contains no finite values.")
    return dose


def find_best_match(
    data: Mapping[str, Any],
    scorer: Any,
    manual_key: str | None,
    field_label: str,
) -> tuple[str, Any]:
    """
    Return best auto-detected field; if none found, try manual path fallback.
    """
    best_path: str | None = None
    best_value: Any = None
    best_score = -math.inf

    for path, value in iter_nodes(data):
        score = scorer(path, value)
        if score > best_score:
            best_score = score
            best_path = path
            best_value = value

    if best_path is not None and best_score > 0:
        print(f"[INFO] Auto-detected {field_label}: {best_path}")
        return best_path, best_value

    if manual_key:
        try:
            manual_value = resolve_path(data, manual_key)
            print(f"[INFO] Manual fallback for {field_label}: {manual_key}")
            return manual_key, manual_value
        except Exception as exc:
            raise DataExtractionError(
                f"Failed to auto-detect {field_label}, and manual key `{manual_key}` also failed "
                f"({type(exc).__name__}: {exc})."
            ) from exc

    raise DataExtractionError(
        f"Failed to auto-detect {field_label}. Please set the corresponding config key manually."
    )


def extract_nominal_dose(data: Mapping[str, Any], manual_key: str | None) -> tuple[np.ndarray, str]:
    """Extract nominal dose array (3D grid or 1D full-grid vector)."""

    def scorer(path: str, value: Any) -> float:
        if not is_numeric_array(value) or value.ndim not in (1, 3):
            return -math.inf
        score = 40.0
        score += 12 * candidate_score_contains(path, DOSE_KEYWORDS)
        if "nominal" in normalize_path_name(path):
            score += 30
        if "actual" in normalize_path_name(path):
            score += 10
        if value.ndim == 1:
            score += 15
            if normalize_path_name(path).endswith("d_actual"):
                score += 15
        if candidate_score_contains(path, SCENARIO_KEYWORDS):
            score -= 35
        if is_binary_like_array(value):
            score -= 60
        return score

    path, value = find_best_match(data, scorer, manual_key, "nominal dose")
    return validate_dose_array(np.asarray(value), f"nominal dose `{path}`"), path


def split_4d_scenarios(arr: np.ndarray, nominal_shape: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Split a 4D array into named 3D scenarios."""
    if arr.ndim != 4:
        raise DataExtractionError(f"Scenario array must be 4D, got shape {arr.shape}")

    if tuple(arr.shape[:3]) == nominal_shape:
        return {f"scenario_{i + 1:03d}": np.asarray(arr[..., i], dtype=float) for i in range(arr.shape[3])}
    if tuple(arr.shape[1:]) == nominal_shape:
        return {f"scenario_{i + 1:03d}": np.asarray(arr[i, ...], dtype=float) for i in range(arr.shape[0])}

    raise DataExtractionError(
        f"Cannot parse scenario 4D array with shape {arr.shape}; it does not match nominal shape {nominal_shape} "
        "in either [X,Y,Z,S] or [S,X,Y,Z] form."
    )


def split_2d_scenarios(arr: np.ndarray, nominal_length: int) -> dict[str, np.ndarray]:
    """
    Split a 2D scenario matrix into named 1D scenarios.

    Supported forms:
    - [V, S]
    - [S, V]
    where V is the flattened full dose-grid length.
    """
    if arr.ndim != 2:
        raise DataExtractionError(f"Scenario matrix must be 2D, got shape {arr.shape}")

    if arr.shape[0] == nominal_length:
        return {f"scenario_{i + 1:03d}": np.asarray(arr[:, i], dtype=float) for i in range(arr.shape[1])}
    if arr.shape[1] == nominal_length:
        return {f"scenario_{i + 1:03d}": np.asarray(arr[i, :], dtype=float) for i in range(arr.shape[0])}

    raise DataExtractionError(
        f"Cannot parse scenario matrix with shape {arr.shape}; it does not match nominal vector length "
        f"{nominal_length} in either [V,S] or [S,V] form."
    )


def coerce_scenario_container_to_dict(
    value: Any,
    nominal_shape: tuple[int, ...],
    field_name: str,
) -> dict[str, np.ndarray]:
    """
    Convert scenario container into {scenario_name: dose} dict.

    Supported forms:
    - 4D ndarray for 3D nominal dose
    - 2D ndarray for 1D nominal dose
    - list / tuple of dose arrays
    - dict of named dose arrays
    """
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
        if len(nominal_shape) == 3 and value.ndim == 4:
            return split_4d_scenarios(np.asarray(value, dtype=float), nominal_shape)
        if len(nominal_shape) == 1 and value.ndim == 2:
            return split_2d_scenarios(np.asarray(value, dtype=float), nominal_shape[0])
        raise DataExtractionError(
            f"{field_name} is numeric but not a supported scenario container for nominal shape {nominal_shape}. "
            f"Expected 4D array (3D nominal) or 2D matrix (1D nominal), got shape {value.shape}."
        )

    if isinstance(value, dict):
        scenario_dict: dict[str, np.ndarray] = {}
        for key, item in value.items():
            if not isinstance(item, np.ndarray) or item.ndim != len(nominal_shape):
                continue
            scenario_dict[str(key)] = validate_dose_array(np.asarray(item), f"scenario `{key}`")
        if scenario_dict:
            return scenario_dict
        raise DataExtractionError(
            f"{field_name} is a dict, but it does not contain any numeric dose arrays matching nominal rank "
            f"{len(nominal_shape)}."
        )

    if isinstance(value, (list, tuple)):
        scenario_dict = {}
        for idx, item in enumerate(value):
            if isinstance(item, np.ndarray) and item.ndim == len(nominal_shape):
                scenario_dict[f"scenario_{idx + 1:03d}"] = validate_dose_array(
                    np.asarray(item),
                    f"scenario index {idx}",
                )
        if scenario_dict:
            return scenario_dict
        raise DataExtractionError(
            f"{field_name} is a list/tuple, but it does not contain any numeric dose arrays matching nominal rank "
            f"{len(nominal_shape)}."
        )

    raise DataExtractionError(
        f"Unsupported scenario container type for {field_name}: {type(value).__name__}"
    )


def extract_scenario_doses(
    data: Mapping[str, Any],
    nominal_shape: tuple[int, ...],
    manual_key: str | None,
) -> tuple[dict[str, np.ndarray], str]:
    """Extract robust evaluation scenario doses."""

    def scorer(path: str, value: Any) -> float:
        score = -math.inf
        path_norm = normalize_path_name(path)
        scenario_hits = candidate_score_contains(path, SCENARIO_KEYWORDS)
        dose_hits = candidate_score_contains(path, DOSE_KEYWORDS)

        if scenario_hits == 0 and dose_hits == 0:
            return -math.inf

        if (
            isinstance(value, np.ndarray)
            and np.issubdtype(value.dtype, np.number)
            and (
                (len(nominal_shape) == 3 and value.ndim == 4)
                or (len(nominal_shape) == 1 and value.ndim == 2)
            )
        ):
            score = 50.0
            if dose_hits:
                score += 10
            if scenario_hits:
                score += 25
            if "nominal" in path_norm:
                score -= 40
            return score

        if isinstance(value, dict):
            three_d_count = sum(
                isinstance(item, np.ndarray)
                and np.issubdtype(item.dtype, np.number)
                and item.ndim == len(nominal_shape)
                for item in value.values()
            )
            if three_d_count > 0:
                score = 42.0 + three_d_count
                if dose_hits:
                    score += 8
                if scenario_hits:
                    score += 18
                return score

        if isinstance(value, (list, tuple)):
            three_d_count = sum(
                isinstance(item, np.ndarray) and np.issubdtype(item.dtype, np.number) and item.ndim == len(nominal_shape)
                for item in value
            )
            if three_d_count > 0:
                score = 40.0 + three_d_count
                if dose_hits:
                    score += 8
                if scenario_hits:
                    score += 18
                return score

        return score

    path, value = find_best_match(data, scorer, manual_key, "scenario doses")
    scenario_dict = coerce_scenario_container_to_dict(value, nominal_shape, f"scenario doses `{path}`")
    for name, dose in scenario_dict.items():
        if dose.shape != nominal_shape:
            raise DataExtractionError(
                f"Scenario `{name}` has shape {dose.shape}, but nominal dose has shape {nominal_shape}."
            )
    return dict(sorted(scenario_dict.items())), path


def convert_indices_to_mask(indices: np.ndarray, shape: tuple[int, int, int], field_name: str) -> np.ndarray:
    """
    Convert linear voxel indices to a 3D boolean mask.

    Important:
    MATLAB linear indices are column-major (Fortran order), so the mask must be
    populated using order='F' to preserve voxel correspondence.
    """
    flat = np.asarray(indices).reshape(-1)
    if flat.size == 0:
        raise DataExtractionError(f"{field_name} index array is empty; cannot form a mask.")
    if not np.issubdtype(flat.dtype, np.integer):
        if np.allclose(flat, np.round(flat), atol=1e-6):
            flat = np.round(flat).astype(int)
        else:
            raise DataExtractionError(f"{field_name} index array is not integer-like.")

    flat = flat.astype(int)
    max_valid = int(np.prod(shape))
    min_index = int(np.min(flat))
    max_index = int(np.max(flat))
    if min_index >= 1 and max_index <= max_valid:
        flat = flat - 1
    elif min_index < 0 or max_index >= max_valid:
        raise DataExtractionError(
            f"{field_name} index range [{min_index}, {max_index}] is incompatible with dose grid size {shape}."
        )

    mask_flat = np.zeros(max_valid, dtype=bool)
    mask_flat[flat] = True
    return mask_flat.reshape(shape, order="F")


def coerce_mask_value(
    value: Any,
    expected_shape: tuple[int, ...],
    field_name: str,
    role: str,
    warnings_list: list[str],
) -> np.ndarray:
    """Convert a candidate mask value to a validated boolean 3D mask."""
    if not isinstance(value, np.ndarray):
        raise DataExtractionError(f"{field_name} is not a numpy array: {type(value).__name__}")

    arr = np.asarray(value)
    if arr.ndim == len(expected_shape) and arr.shape == expected_shape:
        if arr.shape != expected_shape:
            raise DataExtractionError(
                f"{field_name} shape mismatch: mask shape {arr.shape} != dose shape {expected_shape}."
            )
        if not np.issubdtype(arr.dtype, np.number) and arr.dtype != bool:
            raise DataExtractionError(f"{field_name} must be numeric/bool, got dtype {arr.dtype}.")
        if not is_binary_like_array(arr):
            append_warning(
                warnings_list,
                f"{field_name} is not strictly binary; converting nonzero voxels to True for {role} mask.",
            )
        mask = np.asarray(arr != 0, dtype=bool)
    elif arr.ndim in (1, 2):
        mask = convert_indices_to_mask(arr, expected_shape, field_name)
    else:
        raise DataExtractionError(
            f"{field_name} must be a 3D mask or 1D/2D index array, got shape {arr.shape}."
        )

    if mask.shape != expected_shape:
        raise DataExtractionError(
            f"{field_name} produced shape {mask.shape}, expected {expected_shape}."
        )
    if not np.any(mask):
        raise DataExtractionError(f"{field_name} is empty after boolean conversion.")
    return mask


def extract_mask(
    data: Mapping[str, Any],
    manual_key: str | None,
    expected_shape: tuple[int, ...],
    role: str,
    warnings_list: list[str],
    target_name_hint: str = TARGET_NAME_HINT,
) -> tuple[np.ndarray | None, str | None]:
    """
    Extract a target or body mask.

    Supports:
    - 3D binary-like arrays
    - 1D/2D linear voxel index arrays
    """
    role_keywords = TARGET_KEYWORDS if role == "target" else BODY_KEYWORDS

    # The analysis prefers the explicitly configured idx_CTV mask, so that
    # another target mask is not selected automatically because of a higher
    # shape or naming score.
    if role == "target" and manual_key:
        try:
            manual_value = resolve_path(data, manual_key)
        except Exception:
            # When the configured key is absent, only auto-detect masks whose
            # name explicitly contains "CTV".
            manual_value = None
        if manual_value is not None:
            print(f"[INFO] Using configured CTV mask: {manual_key}")
            return (
                coerce_mask_value(
                    manual_value,
                    expected_shape,
                    f"CTV mask `{manual_key}`",
                    role,
                    warnings_list,
                ),
                manual_key,
            )

    def scorer(path: str, value: Any) -> float:
        path_norm = normalize_path_name(path)
        score = -math.inf
        expected_ndim = len(expected_shape)

        if role == "target" and "ctv" not in path_norm:
            return -math.inf

        if isinstance(value, np.ndarray):
            arr = np.asarray(value)
            if arr.ndim == expected_ndim and arr.shape == expected_shape:
                score = 35.0
                if is_binary_like_array(arr):
                    score += 25
                if "mask" in path_norm:
                    score += 18
                if candidate_score_contains(path, role_keywords):
                    score += 24
                if role == "target" and target_name_hint and target_name_hint.lower() in path_norm:
                    score += 12
                if role == "body" and candidate_score_contains(path, TARGET_KEYWORDS):
                    score -= 20
                return score

            if arr.ndim in (1, 2):
                flat = arr.reshape(-1)
                if np.issubdtype(flat.dtype, np.number):
                    score = 20.0
                    if "idx" in path_norm or "index" in path_norm or "indices" in path_norm:
                        score += 15
                    if candidate_score_contains(path, role_keywords):
                        score += 20
                    if role == "target" and target_name_hint and target_name_hint.lower() in path_norm:
                        score += 10
                    return score

        return score

    try:
        path, value = find_best_match(data, scorer, manual_key, f"{role} mask")
        return coerce_mask_value(value, expected_shape, f"{role} mask `{path}`", role, warnings_list), path
    except DataExtractionError:
        if role == "body":
            append_warning(
                warnings_list,
                "Body/external/patient mask not found. CI will use the full finite dose grid as fallback.",
            )
            return None, None
        raise


def extract_oar_masks(
    data: Mapping[str, Any],
    manual_key: str | None,
    expected_shape: tuple[int, ...],
    warnings_list: list[str],
    target_name_hint: str = TARGET_NAME_HINT,
    oar_whitelist: Sequence[str] | None = None,
) -> tuple[dict[str, np.ndarray], str | None]:
    """
    Extract OAR masks from a container such as `OAR_indices`.

    Supported container styles:
    - dict of {name: 1D/2D indices or mask}
    - fallback top-level `idx_*` fields when a dedicated OAR container is absent
    """

    def scorer(path: str, value: Any) -> float:
        if not isinstance(value, dict):
            return -math.inf
        valid_count = 0
        for item in value.values():
            if isinstance(item, np.ndarray):
                arr = np.asarray(item)
                if arr.ndim == len(expected_shape) and arr.shape == expected_shape:
                    valid_count += 1
                elif arr.ndim in (1, 2) and np.issubdtype(arr.dtype, np.number):
                    valid_count += 1
        if valid_count == 0:
            return -math.inf

        score = 10.0 + valid_count
        path_norm = normalize_path_name(path)
        if "oar" in path_norm:
            score += 30
        if "indices" in path_norm:
            score += 8
        return score

    container_path: str | None = None
    container_value: Any = None

    try:
        container_path, container_value = find_best_match(data, scorer, manual_key, "OAR container")
    except DataExtractionError:
        container_path = None
        container_value = None

    oar_masks: dict[str, np.ndarray] = {}

    if isinstance(container_value, dict):
        for name, raw_value in container_value.items():
            if is_body_like_name(name) or is_target_like_name(name, target_name_hint):
                continue
            if not isinstance(raw_value, np.ndarray):
                continue
            try:
                mask = coerce_mask_value(
                    raw_value,
                    expected_shape,
                    f"OAR `{name}`",
                    role="body",
                    warnings_list=warnings_list,
                )
            except DataExtractionError as exc:
                append_warning(warnings_list, f"Skipping OAR `{name}` because it could not be parsed ({exc}).")
                continue
            oar_masks[str(name)] = mask

    if not oar_masks:
        for key, value in data.items():
            if not str(key).startswith("idx_"):
                continue
            name = str(key).replace("idx_", "", 1)
            if is_body_like_name(name) or is_target_like_name(name, target_name_hint):
                continue
            if not isinstance(value, np.ndarray):
                continue
            try:
                mask = coerce_mask_value(
                    value,
                    expected_shape,
                    f"OAR `{key}`",
                    role="body",
                    warnings_list=warnings_list,
                )
            except DataExtractionError:
                continue
            oar_masks[name] = mask
        if oar_masks:
            container_path = "<top-level idx_* fallback>"

    if oar_whitelist:
        whitelist_lookup = {normalize_structure_name(name): name for name in oar_whitelist}
        filtered_oar_masks = {
            name: mask for name, mask in oar_masks.items()
            if normalize_structure_name(name) in whitelist_lookup
        }
        missing = [
            original_name for normalized_name, original_name in whitelist_lookup.items()
            if normalized_name not in {normalize_structure_name(name) for name in oar_masks}
        ]
        if missing:
            append_warning(
                warnings_list,
                f"Some OAR whitelist entries were not found and will be skipped: {', '.join(missing)}",
            )
        oar_masks = filtered_oar_masks

    if not oar_masks:
        append_warning(
            warnings_list,
            "No OAR masks were found after filtering. OAR Dmax/Dmean/D2 summaries will be skipped.",
        )
        return {}, container_path

    print(f"[INFO] Extracted {len(oar_masks)} OAR masks.")
    return dict(sorted(oar_masks.items())), container_path


def extract_prescription(
    data: Mapping[str, Any],
    manual_key: str | None,
    manual_value: float | None,
) -> tuple[float, str]:
    """Extract prescription dose in Gy, with optional forced override."""

    if manual_value is not None:
        if manual_value <= 0:
            raise DataExtractionError(f"Configured PRESCRIPTION_DOSE_GY must be positive, got {manual_value}")
        print(f"[INFO] Using forced prescription override: {float(manual_value):.6f} Gy")
        return float(manual_value), "PRESCRIPTION_DOSE_GY (forced override)"

    def scorer(path: str, value: Any) -> float:
        if not is_numeric_scalar(value):
            return -math.inf
        keyword_hits = candidate_score_contains(path, PRESCRIPTION_KEYWORDS)
        if keyword_hits == 0:
            return -math.inf
        score = 10.0
        score += 18 * keyword_hits
        if "d95" in normalize_path_name(path):
            score -= 10
        scalar = scalar_from_value(value)
        if 0.0 < scalar < 500.0:
            score += 5
        return score

    try:
        path, value = find_best_match(data, scorer, manual_key, "prescription dose")
        prescription = scalar_from_value(value)
        if prescription <= 0:
            raise DataExtractionError(f"Prescription extracted from `{path}` is non-positive: {prescription}")
        return prescription, path
    except DataExtractionError:
        raise DataExtractionError(
            "Failed to detect prescription dose. Please set PRESCRIPTION_KEY or PRESCRIPTION_DOSE_GY."
        )


def spacing_from_value(value: Any) -> tuple[float, float, float] | None:
    """Extract voxel spacing from array/list/dict representations."""
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size == 3 and np.all(np.isfinite(arr)) and np.all(arr > 0):
            return float(arr[0]), float(arr[1]), float(arr[2])

    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            arr = np.asarray(value, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return None
        if arr.size == 3 and np.all(np.isfinite(arr)) and np.all(arr > 0):
            return float(arr[0]), float(arr[1]), float(arr[2])

    if isinstance(value, dict):
        lowered = {str(k).lower(): v for k, v in value.items()}
        if {"x", "y", "z"}.issubset(lowered):
            try:
                xyz = np.array(
                    [
                        scalar_from_value(lowered["x"]),
                        scalar_from_value(lowered["y"]),
                        scalar_from_value(lowered["z"]),
                    ],
                    dtype=float,
                )
            except Exception:
                xyz = np.array([])
            if xyz.size == 3 and np.all(np.isfinite(xyz)) and np.all(xyz > 0):
                return float(xyz[0]), float(xyz[1]), float(xyz[2])
    return None


def extract_voxel_spacing(
    data: Mapping[str, Any],
    manual_key: str | None,
    warnings_list: list[str],
) -> tuple[tuple[float, float, float] | None, str | None]:
    """Extract voxel spacing if available; otherwise return None with warning."""

    def scorer(path: str, value: Any) -> float:
        spacing = spacing_from_value(value)
        if spacing is None:
            return -math.inf
        keyword_hits = candidate_score_contains(path, SPACING_KEYWORDS)
        if keyword_hits == 0:
            return -math.inf
        score = 15.0 + 14 * keyword_hits
        return score

    try:
        path, value = find_best_match(data, scorer, manual_key, "voxel spacing")
        spacing = spacing_from_value(value)
        if spacing is None:
            raise DataExtractionError(f"Found voxel spacing candidate `{path}`, but could not parse it.")
        return spacing, path
    except DataExtractionError:
        append_warning(
            warnings_list,
            "Voxel spacing not found. Volume calculations will use voxel counts instead of physical volume.",
        )
        return None, None


def percentile_dose(target_doses: np.ndarray, coverage_percent: float) -> float:
    """
    Return Dxx for target dose values.

    Definition:
    - D98 = dose received by at least 98% of target volume = 2nd percentile
    - D95 = dose received by at least 95% of target volume = 5th percentile
    - D5  = dose received by at least 5%  of target volume = 95th percentile

    Therefore:
        percentile = 100 - coverage_percent
    """
    if target_doses.size == 0:
        raise DataExtractionError("Target mask is empty; cannot compute percentile dose.")
    if not np.all(np.isfinite(target_doses)):
        raise DataExtractionError("Target dose values contain NaN or inf.")

    percentile = 100.0 - float(coverage_percent)
    if percentile < 0.0 or percentile > 100.0:
        raise ValueError(f"coverage_percent must be in [0, 100], got {coverage_percent}")
    return float(np.percentile(target_doses, percentile))


def compute_Dxx_metrics(target_doses: np.ndarray) -> dict[str, float]:
    """Compute D98, D95, D5 from target voxels."""
    return {
        "D98": percentile_dose(target_doses, 98.0),
        "D95": percentile_dose(target_doses, 95.0),
        "D5": percentile_dose(target_doses, 5.0),
    }


def compute_HI(d5: float, d95: float) -> float:
    """Homogeneity index: HI = D5 - D95."""
    return float(d5 - d95)


def compute_CI(
    dose: np.ndarray,
    target_mask: np.ndarray,
    prescription: float,
    body_mask: np.ndarray | None,
    voxel_spacing: tuple[float, float, float] | None,
    warnings_list: list[str],
) -> float:
    """
    Compute Paddick conformity index:

        CI = (V_TV95 ^ 2) / (V_P95 * V_TV)

    where:
    - V_TV95 = target voxels with dose >= 0.95 * prescription
    - V_P95  = patient/body voxels with dose >= 0.95 * prescription
    - V_TV   = total target volume
    """
    threshold = 0.95 * prescription
    if body_mask is None:
        append_warning(
            warnings_list,
            "CI fallback strategy in use: V_P95 is computed over the full finite dose grid.",
        )
        patient_mask = np.isfinite(dose)
    else:
        patient_mask = np.asarray(body_mask, dtype=bool)

    voxel_volume = 1.0 if voxel_spacing is None else float(np.prod(np.asarray(voxel_spacing, dtype=float)))

    target_mask = np.asarray(target_mask, dtype=bool)
    if dose.shape != target_mask.shape:
        raise DataExtractionError(
            f"Dose/mask shape mismatch in CI computation: dose {dose.shape}, target mask {target_mask.shape}"
        )
    if body_mask is not None and patient_mask.shape != dose.shape:
        raise DataExtractionError(
            f"Body mask shape mismatch in CI computation: body mask {patient_mask.shape}, dose {dose.shape}"
        )

    v_tv95 = float(np.count_nonzero(target_mask & (dose >= threshold))) * voxel_volume
    v_p95 = float(np.count_nonzero(patient_mask & (dose >= threshold))) * voxel_volume
    v_tv = float(np.count_nonzero(target_mask)) * voxel_volume

    if v_tv <= 0.0:
        raise DataExtractionError("Target volume is zero during CI computation.")
    if v_p95 <= 0.0:
        return 0.0
    return float((v_tv95**2) / (v_p95 * v_tv))


def compute_MSE(target_doses: np.ndarray, prescription: float) -> float:
    """Mean squared error within target relative to prescription dose."""
    if target_doses.size == 0:
        raise DataExtractionError("Target mask is empty; cannot compute MSE.")
    if not np.all(np.isfinite(target_doses)):
        raise DataExtractionError("Target dose values contain NaN or inf.")
    return float(np.mean((target_doses - prescription) ** 2))


def compute_OAR_metrics(oar_doses: np.ndarray) -> dict[str, float]:
    """
    Compute common OAR dose metrics.

    Definitions:
    - Dmax  = max dose in the OAR
    - Dmean = mean dose in the OAR
    - D2    = near-maximum dose to the hottest 2% volume = 98th percentile
    """
    if oar_doses.size == 0:
        raise DataExtractionError("OAR mask is empty; cannot compute OAR metrics.")
    if not np.all(np.isfinite(oar_doses)):
        raise DataExtractionError("OAR dose values contain NaN or inf.")
    return {
        "Dmax": float(np.max(oar_doses)),
        "Dmean": float(np.mean(oar_doses)),
        "D2": float(np.percentile(oar_doses, 98.0)),
    }


def normalize_dose(
    nominal_dose: np.ndarray,
    scenario_doses: Mapping[str, np.ndarray],
    target_mask: np.ndarray,
    prescription: float,
    normalize_mode: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], NormalizationInfo]:
    """
    Normalize dose arrays according to the requested strategy.

    Modes
    -----
    - nominal_D95:
        scale = prescription / D95(nominal_before)
        same scale applied to nominal + all scenarios

    - per_scenario_D95:
        each scenario gets its own scale using its own target D95

    - none:
        scale = 1.0
    """
    valid_modes = {"nominal_D95", "per_scenario_D95", "none"}
    if normalize_mode not in valid_modes:
        raise ValueError(f"normalize_mode must be one of {sorted(valid_modes)}, got {normalize_mode}")

    target_mask = np.asarray(target_mask, dtype=bool)
    nominal_target = nominal_dose[target_mask]
    nominal_d95_before = percentile_dose(nominal_target, 95.0)

    if normalize_mode == "none":
        nominal_scale = 1.0
        normalized_nominal = nominal_dose.copy()
        normalized_scenarios = {name: dose.copy() for name, dose in scenario_doses.items()}
        scenario_scales = {name: 1.0 for name in scenario_doses}
    elif normalize_mode == "nominal_D95":
        if nominal_d95_before == 0.0:
            raise DataExtractionError("Nominal D95 is zero before normalization; cannot normalize.")
        nominal_scale = float(prescription / nominal_d95_before)
        normalized_nominal = nominal_dose * nominal_scale
        normalized_scenarios = {name: dose * nominal_scale for name, dose in scenario_doses.items()}
        scenario_scales = {name: nominal_scale for name in scenario_doses}
    else:  # per_scenario_D95
        if nominal_d95_before == 0.0:
            raise DataExtractionError("Nominal D95 is zero before normalization; cannot normalize nominal dose.")
        nominal_scale = float(prescription / nominal_d95_before)
        normalized_nominal = nominal_dose * nominal_scale
        normalized_scenarios = {}
        scenario_scales = {}
        for name, dose in scenario_doses.items():
            scenario_d95 = percentile_dose(dose[target_mask], 95.0)
            if scenario_d95 == 0.0:
                raise DataExtractionError(
                    f"Scenario `{name}` has D95=0 before normalization; cannot use per_scenario_D95 mode."
                )
            scale = float(prescription / scenario_d95)
            normalized_scenarios[name] = dose * scale
            scenario_scales[name] = scale

    nominal_d95_after = percentile_dose(normalized_nominal[target_mask], 95.0)
    info = NormalizationInfo(
        mode=normalize_mode,
        nominal_d95_before=float(nominal_d95_before),
        nominal_d95_after=float(nominal_d95_after),
        nominal_scale=float(nominal_scale),
        scenario_scales=scenario_scales,
    )
    return normalized_nominal, normalized_scenarios, info


def compute_metrics_for_one_scenario(
    dose: np.ndarray,
    target_mask: np.ndarray,
    body_mask: np.ndarray | None,
    prescription: float,
    voxel_spacing: tuple[float, float, float] | None,
    scenario_name: str,
    normalization_scale: float,
    is_nominal: bool,
    warnings_list: list[str],
) -> ScenarioMetrics:
    """Compute all target metrics for one dose scenario."""
    dose = validate_dose_array(dose, f"dose `{scenario_name}`")
    target_mask = np.asarray(target_mask, dtype=bool)

    if dose.shape != target_mask.shape:
        raise DataExtractionError(
            f"Dose/mask shape mismatch for scenario `{scenario_name}`: dose {dose.shape}, mask {target_mask.shape}"
        )
    if body_mask is not None and body_mask.shape != dose.shape:
        raise DataExtractionError(
            f"Body mask shape mismatch for scenario `{scenario_name}`: body {body_mask.shape}, dose {dose.shape}"
        )

    target_doses = dose[target_mask]
    if target_doses.size == 0:
        raise DataExtractionError(f"Target mask is empty for scenario `{scenario_name}`.")
    if not np.all(np.isfinite(target_doses)):
        raise DataExtractionError(f"Target dose contains NaN/inf for scenario `{scenario_name}`.")

    dxx = compute_Dxx_metrics(target_doses)
    hi = compute_HI(dxx["D5"], dxx["D95"])
    ci = compute_CI(dose, target_mask, prescription, body_mask, voxel_spacing, warnings_list)
    mse = compute_MSE(target_doses, prescription)

    return ScenarioMetrics(
        scenario_name=scenario_name,
        is_nominal=is_nominal,
        D98=float(dxx["D98"]),
        D95=float(dxx["D95"]),
        D5=float(dxx["D5"]),
        HI=float(hi),
        CI=float(ci),
        MSE=float(mse),
        normalization_scale=float(normalization_scale),
    )


def compute_oar_metrics_for_one_scenario(
    dose: np.ndarray,
    oar_masks: Mapping[str, np.ndarray],
    scenario_name: str,
    normalization_scale: float,
    is_nominal: bool,
) -> dict[str, OARScenarioMetrics]:
    """Compute Dmax/Dmean/D2 for all available OARs in one scenario."""
    dose = validate_dose_array(dose, f"dose `{scenario_name}`")
    results: dict[str, OARScenarioMetrics] = {}

    for oar_name, mask in oar_masks.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != dose.shape:
            raise DataExtractionError(
                f"OAR mask shape mismatch for `{oar_name}` in scenario `{scenario_name}`: "
                f"mask {mask.shape}, dose {dose.shape}"
            )
        oar_doses = dose[mask]
        metrics = compute_OAR_metrics(oar_doses)
        results[oar_name] = OARScenarioMetrics(
            scenario_name=scenario_name,
            oar_name=oar_name,
            is_nominal=is_nominal,
            Dmax=metrics["Dmax"],
            Dmean=metrics["Dmean"],
            D2=metrics["D2"],
            normalization_scale=float(normalization_scale),
        )

    return results


def summarize_nominal_worst_expected(
    nominal_metrics: ScenarioMetrics,
    scenario_metrics: Sequence[ScenarioMetrics],
    include_nominal_in_expectation: bool,
    prescription: float,
) -> tuple[list[dict[str, float | str]], dict[str, str]]:
    """
    Create the Table-10-style two-column summary.

    Worst-case selection rules over nominal plus all perturbation scenarios:
    - D98: min(D98), i.e. poorest target coverage
    - D95: min(D95), i.e. poorest target coverage
    - D5 : max(D5), i.e. hottest near-maximum target dose
    - HI : max(HI)
    - CI : min(CI)
    - MSE: max(MSE)

    Each metric may come from a different scenario.
    """
    perturbation_metrics = [item for item in scenario_metrics if not item.is_nominal]
    robust_pool = [nominal_metrics] + perturbation_metrics
    expectation_pool = list(perturbation_metrics)
    if include_nominal_in_expectation or not expectation_pool:
        expectation_pool = [nominal_metrics] + expectation_pool

    worst_d98 = min(robust_pool, key=lambda item: item.D98)
    worst_d95 = min(robust_pool, key=lambda item: item.D95)
    worst_d5 = max(robust_pool, key=lambda item: item.D5)
    worst_hi = max(robust_pool, key=lambda item: item.HI)
    worst_ci = min(robust_pool, key=lambda item: item.CI)
    worst_mse = max(robust_pool, key=lambda item: item.MSE)

    def mean_attr(items: Sequence[ScenarioMetrics], attr: str) -> float:
        return float(np.mean([getattr(item, attr) for item in items]))

    summary_rows = [
        {"Metric": "Target D98 nominal (Gy)", "Value": nominal_metrics.D98},
        {"Metric": "Target D98 worst-case (Gy)", "Value": worst_d98.D98},
        {"Metric": "E[Target D98] (Gy)", "Value": mean_attr(expectation_pool, "D98")},
        {"Metric": "Target D95 nominal (Gy)", "Value": nominal_metrics.D95},
        {"Metric": "Target D95 worst-case (Gy)", "Value": worst_d95.D95},
        {"Metric": "E[Target D95] (Gy)", "Value": mean_attr(expectation_pool, "D95")},
        {"Metric": "Target D5 nominal (Gy)", "Value": nominal_metrics.D5},
        {"Metric": "Target D5 worst-case (Gy)", "Value": worst_d5.D5},
        {"Metric": "E[Target D5] (Gy)", "Value": mean_attr(expectation_pool, "D5")},
        {"Metric": "Target HI nominal", "Value": nominal_metrics.HI},
        {"Metric": "Target HI worst-case", "Value": worst_hi.HI},
        {"Metric": "E[Target HI]", "Value": mean_attr(expectation_pool, "HI")},
        {"Metric": "Target CI nominal", "Value": nominal_metrics.CI},
        {"Metric": "Target CI worst-case", "Value": worst_ci.CI},
        {"Metric": "E[Target CI]", "Value": mean_attr(expectation_pool, "CI")},
        {"Metric": "Target MSE nominal", "Value": nominal_metrics.MSE},
        {"Metric": "Target MSE worst-case", "Value": worst_mse.MSE},
        {"Metric": "E[Target MSE]", "Value": mean_attr(expectation_pool, "MSE")},
    ]

    worst_case_names = {
        "D98": worst_d98.scenario_name,
        "D95": worst_d95.scenario_name,
        "D5": worst_d5.scenario_name,
        "HI": worst_hi.scenario_name,
        "CI": worst_ci.scenario_name,
        "MSE": worst_mse.scenario_name,
    }
    return summary_rows, worst_case_names


def summarize_oar_nominal_worst(
    nominal_oar_metrics: Mapping[str, OARScenarioMetrics],
    scenario_oar_metrics: Sequence[OARScenarioMetrics],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """
    Summarize OAR nominal, worst-case, and worst-case change.

    Worst-case rule for all OAR metrics here is monotonic overdose:
    - Dmax worst-case = max(Dmax)
    - Dmean worst-case = max(Dmean)
    - D2 worst-case = max(D2)
    """
    if not nominal_oar_metrics:
        return [], {}

    metrics_by_oar: dict[str, list[OARScenarioMetrics]] = {name: [] for name in nominal_oar_metrics}
    for item in scenario_oar_metrics:
        if not item.is_nominal and item.oar_name in metrics_by_oar:
            metrics_by_oar[item.oar_name].append(item)

    summary_rows: list[dict[str, Any]] = []
    worst_case_names: dict[str, dict[str, str]] = {}

    for oar_name in sorted(nominal_oar_metrics):
        nominal = nominal_oar_metrics[oar_name]
        robust_pool = [nominal] + metrics_by_oar.get(oar_name, [])

        worst_dmax = max(robust_pool, key=lambda item: item.Dmax)
        worst_dmean = max(robust_pool, key=lambda item: item.Dmean)
        worst_d2 = max(robust_pool, key=lambda item: item.D2)

        summary_rows.extend(
            [
                {
                    "OAR": oar_name,
                    "Metric": "Dmax (Gy)",
                    "Nominal": nominal.Dmax,
                    "Worst-case": worst_dmax.Dmax,
                    "Worst-case change": worst_dmax.Dmax - nominal.Dmax,
                    "Worst-case scenario": worst_dmax.scenario_name,
                },
                {
                    "OAR": oar_name,
                    "Metric": "Dmean (Gy)",
                    "Nominal": nominal.Dmean,
                    "Worst-case": worst_dmean.Dmean,
                    "Worst-case change": worst_dmean.Dmean - nominal.Dmean,
                    "Worst-case scenario": worst_dmean.scenario_name,
                },
                {
                    "OAR": oar_name,
                    "Metric": "D2 (Gy)",
                    "Nominal": nominal.D2,
                    "Worst-case": worst_d2.D2,
                    "Worst-case change": worst_d2.D2 - nominal.D2,
                    "Worst-case scenario": worst_d2.scenario_name,
                },
            ]
        )

        worst_case_names[oar_name] = {
            "Dmax": worst_dmax.scenario_name,
            "Dmean": worst_dmean.scenario_name,
            "D2": worst_d2.scenario_name,
        }

    return summary_rows, worst_case_names


def print_table(rows: Sequence[Mapping[str, Any]], headers: Sequence[str]) -> None:
    """Pretty-print a simple ASCII table."""
    if not rows:
        print("(no rows)")
        return

    widths = {header: len(header) for header in headers}
    for row in rows:
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                text = f"{value:.6f}"
            else:
                text = str(value)
            widths[header] = max(widths[header], len(text))

    header_line = " | ".join(header.ljust(widths[header]) for header in headers)
    sep_line = "-+-".join("-" * widths[header] for header in headers)
    print(header_line)
    print(sep_line)
    for row in rows:
        cells = []
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                text = f"{value:.6f}"
            else:
                text = str(value)
            cells.append(text.ljust(widths[header]))
        print(" | ".join(cells))


def scenario_metrics_to_rows(metrics: Sequence[ScenarioMetrics]) -> list[dict[str, Any]]:
    """Convert dataclass metrics into CSV-friendly dict rows."""
    rows = []
    for item in metrics:
        rows.append(
            {
                "scenario_name": item.scenario_name,
                "is_nominal": item.is_nominal,
                "D98": item.D98,
                "D95": item.D95,
                "D5": item.D5,
                "HI": item.HI,
                "CI": item.CI,
                "MSE": item.MSE,
                "normalization_scale": item.normalization_scale,
            }
        )
    return rows


def oar_scenario_metrics_to_rows(metrics: Sequence[OARScenarioMetrics]) -> list[dict[str, Any]]:
    """Convert per-scenario OAR dataclasses into CSV-friendly dict rows."""
    rows = []
    for item in metrics:
        rows.append(
            {
                "scenario_name": item.scenario_name,
                "oar_name": item.oar_name,
                "is_nominal": item.is_nominal,
                "Dmax": item.Dmax,
                "Dmean": item.Dmean,
                "D2": item.D2,
                "normalization_scale": item.normalization_scale,
            }
        )
    return rows


def save_csv(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    """Write rows to CSV."""
    if not rows:
        raise ValueError(f"Cannot save empty CSV: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_dvh(
    nominal_dose: np.ndarray,
    scenario_doses: Mapping[str, np.ndarray],
    target_mask: np.ndarray,
    prescription: float,
    output_path: Path,
) -> None:
    """
    Optional target DVH plot for nominal + all scenarios.

    The y-axis is target volume percentage receiving at least dose x.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        print(f"[WARNING] matplotlib not installed, skipping DVH plot ({exc}).")
        return

    target_mask = np.asarray(target_mask, dtype=bool)
    all_doses = [nominal_dose[target_mask]] + [dose[target_mask] for dose in scenario_doses.values()]
    max_dose = max(float(np.max(vals)) for vals in all_doses if vals.size > 0)
    grid = np.linspace(0.0, max(max_dose, prescription * 1.2), 400)

    def dvh_curve(dose_values: np.ndarray) -> np.ndarray:
        return np.array([100.0 * np.mean(dose_values >= threshold) for threshold in grid], dtype=float)

    plt.figure(figsize=(8, 6))
    plt.plot(grid, dvh_curve(nominal_dose[target_mask]), linewidth=2.5, label="nominal")
    for name, dose in scenario_doses.items():
        plt.plot(grid, dvh_curve(dose[target_mask]), linewidth=1.0, alpha=0.55, label=name)
    plt.axvline(prescription, color="black", linestyle="--", linewidth=1.3, label="prescription")
    plt.xlabel("Dose (Gy)")
    plt.ylabel("Target volume >= dose (%)")
    plt.title("Target DVH: nominal + all scenarios")
    plt.grid(True, alpha=0.3)
    if len(scenario_doses) <= 12:
        plt.legend(fontsize=8)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[INFO] DVH plot saved to: {output_path}")


def save_results(
    summary_rows: Sequence[Mapping[str, Any]],
    scenario_rows: Sequence[Mapping[str, Any]],
    oar_summary_rows: Sequence[Mapping[str, Any]],
    oar_scenario_rows: Sequence[Mapping[str, Any]],
    output_dir: str,
    metadata: Mapping[str, Any],
) -> None:
    """Save summary CSV/JSON and scenario details CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_csv(summary_rows, out_dir / "metrics_summary.csv")
    save_csv(scenario_rows, out_dir / "scenario_metrics.csv")
    if oar_summary_rows:
        save_csv(oar_summary_rows, out_dir / "oar_metrics_summary.csv")
    if oar_scenario_rows:
        save_csv(oar_scenario_rows, out_dir / "oar_scenario_metrics.csv")

    payload = {
        "summary_table": list(summary_rows),
        "scenario_metrics": list(scenario_rows),
        "oar_summary_table": list(oar_summary_rows),
        "oar_scenario_metrics": list(oar_scenario_rows),
        "metadata": metadata,
    }
    with (out_dir / "metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"[INFO] Saved: {out_dir / 'metrics_summary.csv'}")
    print(f"[INFO] Saved: {out_dir / 'metrics_summary.json'}")
    print(f"[INFO] Saved: {out_dir / 'scenario_metrics.csv'}")
    if oar_summary_rows:
        print(f"[INFO] Saved: {out_dir / 'oar_metrics_summary.csv'}")
    if oar_scenario_rows:
        print(f"[INFO] Saved: {out_dir / 'oar_scenario_metrics.csv'}")


def packed_columns_to_rows(container: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert MAT-friendly packed columns back into row dicts."""
    if not isinstance(container, Mapping) or not container:
        return []

    def column_length(value: Any) -> int:
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return 1
            return int(value.size)
        if isinstance(value, list):
            return len(value)
        return 1

    def value_at(value: Any, idx: int, total_rows: int) -> Any:
        if isinstance(value, np.ndarray):
            flat = value.reshape(-1)
            item = flat[0] if flat.size == 1 else flat[idx]
        elif isinstance(value, list):
            item = value[0] if len(value) == 1 and total_rows == 1 else value[idx]
        else:
            item = value

        if isinstance(item, np.generic):
            return item.item()
        return item

    n_rows = max(column_length(value) for value in container.values())
    rows: list[dict[str, Any]] = []
    for idx in range(n_rows):
        row = {}
        for key, value in container.items():
            row[key] = value_at(value, idx, n_rows)
        rows.append(row)
    return rows


def scenario_metrics_from_rows(rows: Sequence[Mapping[str, Any]]) -> list[ScenarioMetrics]:
    """Rebuild ScenarioMetrics dataclasses from packed row dicts."""
    metrics: list[ScenarioMetrics] = []
    for row in rows:
        metrics.append(
            ScenarioMetrics(
                scenario_name=str(row["scenario_name"]),
                is_nominal=bool(row["is_nominal"]),
                D98=float(row["D98"]),
                D95=float(row["D95"]),
                D5=float(row["D5"]),
                HI=float(row["HI"]),
                CI=float(row["CI"]),
                MSE=float(row["MSE"]),
                normalization_scale=float(row["normalization_scale"]),
            )
        )
    return metrics


def oar_metrics_from_rows(rows: Sequence[Mapping[str, Any]]) -> list[OARScenarioMetrics]:
    """Rebuild OARScenarioMetrics dataclasses from packed row dicts."""
    metrics: list[OARScenarioMetrics] = []
    for row in rows:
        metrics.append(
            OARScenarioMetrics(
                scenario_name=str(row["scenario_name"]),
                oar_name=str(row["oar_name"]),
                is_nominal=bool(row["is_nominal"]),
                Dmax=float(row["Dmax"]),
                Dmean=float(row["Dmean"]),
                D2=float(row["D2"]),
                normalization_scale=float(row["normalization_scale"]),
            )
        )
    return metrics


def try_use_precomputed_analysis_metrics(
    data: Mapping[str, Any],
    config: ScriptConfig,
    resolved_output_dir: str,
    top_keys: Sequence[str],
    warnings_list: list[str],
) -> bool:
    """
    If the MAT already contains precomputed analysis rows, use them directly.

    This is intended for low-memory workflows where robust full-dose vectors are
    not saved, but per-scenario target/OAR metrics are saved at optimization time.
    """
    mode_to_target_key = {
        "nominal_D95": "analysis_target_metrics_nominal_D95",
        "none": "analysis_target_metrics_none",
    }
    mode_to_oar_key = {
        "nominal_D95": "analysis_oar_metrics_nominal_D95",
        "none": "analysis_oar_metrics_none",
    }

    target_key = mode_to_target_key.get(config.normalize_mode)
    oar_key = mode_to_oar_key.get(config.normalize_mode)
    if target_key is None or oar_key is None:
        return False
    if target_key not in data:
        return False

    saved_analysis_prescription = None
    analysis_config = data.get("analysis_metrics_config")
    if isinstance(analysis_config, Mapping):
        saved_value = analysis_config.get("prescription")
        if is_numeric_scalar(saved_value):
            saved_analysis_prescription = scalar_from_value(saved_value)

    if config.prescription_dose_gy is not None:
        forced_prescription = float(config.prescription_dose_gy)
        if saved_analysis_prescription is None:
            print(
                "[INFO] Skipping precomputed analysis metrics because a forced prescription override is set, "
                "but the saved analysis prescription is unavailable."
            )
            return False
        if not math.isclose(saved_analysis_prescription, forced_prescription, rel_tol=0.0, abs_tol=1e-9):
            print(
                "[INFO] Skipping precomputed analysis metrics because they were saved with "
                f"prescription={saved_analysis_prescription:.6f} Gy, but the current forced override is "
                f"{forced_prescription:.6f} Gy."
            )
            return False

    print("[INFO] Using precomputed analysis metrics from the MAT file.")

    target_rows = packed_columns_to_rows(data[target_key])
    if not target_rows:
        return False

    oar_rows = packed_columns_to_rows(data[oar_key]) if oar_key in data else []

    all_target_metrics = scenario_metrics_from_rows(target_rows)
    nominal_metrics = next((item for item in all_target_metrics if item.is_nominal), None)
    if nominal_metrics is None:
        raise DataExtractionError("Precomputed analysis metrics are missing the nominal target row.")
    scenario_metrics = [item for item in all_target_metrics if not item.is_nominal]

    all_oar_metrics = oar_metrics_from_rows(oar_rows)
    nominal_oar_metrics = {item.oar_name: item for item in all_oar_metrics if item.is_nominal}
    scenario_oar_metrics = [item for item in all_oar_metrics if not item.is_nominal]

    prescription, prescription_path = extract_prescription(
        data,
        config.prescription_key,
        config.prescription_dose_gy,
    )
    voxel_spacing, spacing_path = extract_voxel_spacing(
        data,
        config.voxel_spacing_key,
        warnings_list,
    )

    summary_rows, worst_case_names = summarize_nominal_worst_expected(
        nominal_metrics=nominal_metrics,
        scenario_metrics=scenario_metrics,
        include_nominal_in_expectation=config.include_nominal_in_expectation,
        prescription=prescription,
    )
    oar_summary_rows, oar_worst_case_names = summarize_oar_nominal_worst(
        nominal_oar_metrics=nominal_oar_metrics,
        scenario_oar_metrics=scenario_oar_metrics,
    )

    print("=== Detection Summary ===")
    print("Nominal dose field      : precomputed-analysis")
    print("Scenario dose field     : precomputed-analysis")
    print("Target mask field       : precomputed-analysis")
    print("Body mask field         : precomputed-analysis")
    print("OAR container field     : precomputed-analysis")
    print(
        f"OAR whitelist           : "
        f"{', '.join(config.oar_whitelist) if config.oar_whitelist else 'all detected OARs'}"
    )
    print(f"OAR count               : {len(nominal_oar_metrics)}")
    print(f"Output directory        : {resolved_output_dir}")
    print(f"Prescription field      : {prescription_path}")
    print(f"Voxel spacing field     : {spacing_path if spacing_path is not None else 'None (voxel-count fallback)'}")
    print(f"Top-level keys          : {list(top_keys)}")
    print()

    print("=== Worst-case Scenarios ===")
    for metric_name, scenario_name in worst_case_names.items():
        print(f"{metric_name:<4}: {scenario_name}")
    print()

    print("=== Table 10-style Summary ===")
    print_table(summary_rows, headers=["Metric", "Value"])
    print()

    print("=== Per-scenario Metrics ===")
    print_table(
        target_rows,
        headers=["scenario_name", "is_nominal", "D98", "D95", "D5", "HI", "CI", "MSE", "normalization_scale"],
    )
    print()

    if oar_summary_rows:
        print("=== OAR Summary ===")
        print_table(
            oar_summary_rows,
            headers=["OAR", "Metric", "Nominal", "Worst-case", "Worst-case change", "Worst-case scenario"],
        )
        print()

    if oar_rows:
        print("=== OAR Per-scenario Metrics ===")
        print_table(
            oar_rows,
            headers=["scenario_name", "oar_name", "is_nominal", "Dmax", "Dmean", "D2", "normalization_scale"],
        )
        print()

    normalization_key = f"analysis_normalization_{config.normalize_mode}" if config.normalize_mode != "none" else None
    metadata = {
        "config": asdict(config),
        "detected_fields": {
            "nominal_dose": "precomputed-analysis",
            "scenario_doses": "precomputed-analysis",
            "target_mask": "precomputed-analysis",
            "body_mask": "precomputed-analysis",
            "oar_container": "precomputed-analysis",
            "prescription": prescription_path,
            "voxel_spacing": spacing_path,
        },
        "normalization": data.get(normalization_key, {}) if normalization_key else {"mode": "none"},
        "worst_case_scenarios": worst_case_names,
        "oar_worst_case_scenarios": oar_worst_case_names,
        "prescription_gy": prescription,
        "voxel_spacing": voxel_spacing,
        "resolved_output_dir": resolved_output_dir,
        "warnings": warnings_list,
        "precomputed_analysis_source": True,
    }

    save_results(
        summary_rows=summary_rows,
        scenario_rows=target_rows,
        oar_summary_rows=oar_summary_rows,
        oar_scenario_rows=oar_rows,
        output_dir=resolved_output_dir,
        metadata=metadata,
    )
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    """Create command-line interface."""
    parser = argparse.ArgumentParser(description="Analyze nominal/robust plan metrics from a MATLAB .mat file.")
    parser.add_argument("--mat-file", default=MAT_FILE, help="Path to input .mat file.")
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=(
            "Directory for CSV/JSON outputs. If omitted, auto-derived next to the input case directory, "
            "for example outputs/Case01_output."
        ),
    )
    parser.add_argument("--target-mask-key", default=TARGET_MASK_KEY, help="Manual fallback key/path for target mask.")
    parser.add_argument("--body-mask-key", default=BODY_MASK_KEY, help="Manual fallback key/path for body mask.")
    parser.add_argument(
        "--nominal-dose-key",
        default=NOMINAL_DOSE_KEY,
        help="Manual fallback key/path for nominal dose.",
    )
    parser.add_argument(
        "--scenario-dose-key",
        default=SCENARIO_DOSE_KEY,
        help="Manual fallback key/path for scenario doses.",
    )
    parser.add_argument(
        "--oar-container-key",
        default=OAR_CONTAINER_KEY,
        help="Manual fallback key/path for OAR mask container, e.g. OAR_indices.",
    )
    parser.add_argument(
        "--oar-whitelist",
        default=",".join(OAR_WHITELIST),
        help="Comma-separated OAR whitelist. Use `all` to keep every detected OAR.",
    )
    parser.add_argument(
        "--prescription-key",
        default=PRESCRIPTION_KEY,
        help="Manual fallback key/path for prescription dose when no override is set.",
    )
    parser.add_argument(
        "--voxel-spacing-key",
        default=VOXEL_SPACING_KEY,
        help="Manual fallback key/path for voxel spacing.",
    )
    parser.add_argument(
        "--prescription-dose-gy",
        type=float,
        default=PRESCRIPTION_DOSE_GY,
        help="Force prescription override in Gy. When set, this takes precedence over any MAT-file prescription field.",
    )
    parser.add_argument(
        "--normalize-mode",
        default=NORMALIZE_MODE,
        choices=["nominal_D95", "per_scenario_D95", "none"],
        help="Dose normalization mode.",
    )
    parser.add_argument(
        "--target-name-hint",
        default=TARGET_NAME_HINT,
        help="Target name hint used in auto-detection, e.g. CTV.",
    )
    parser.add_argument(
        "--include-nominal-in-expectation",
        dest="include_nominal_in_expectation",
        action="store_true",
        default=INCLUDE_NOMINAL_IN_EXPECTATION,
        help="Include nominal plan in expectation E[.] (default: True).",
    )
    parser.add_argument(
        "--exclude-nominal-in-expectation",
        dest="include_nominal_in_expectation",
        action="store_false",
        help="Exclude nominal plan from expectation E[.].",
    )
    parser.add_argument(
        "--allow-nominal-only-fallback",
        action="store_true",
        default=ALLOW_NOMINAL_ONLY_FALLBACK,
        help="If scenario doses are missing, allow nominal-only fallback instead of raising an error.",
    )
    parser.add_argument("--plot-dvh", action="store_true", help="Save an optional target DVH plot.")
    parser.add_argument("--example", action="store_true", help="Run on a synthetic example dataset instead of MAT_FILE.")
    parser.add_argument(
        "--save-example-mat",
        action="store_true",
        default=SAVE_EXAMPLE_MAT,
        help="When using --example, also save the generated example as a .mat file.",
    )
    return parser


def build_config_from_args(args: argparse.Namespace) -> ScriptConfig:
    """Convert argparse namespace to dataclass config."""
    return ScriptConfig(
        mat_file=args.mat_file,
        output_dir=args.output_dir,
        target_mask_key=args.target_mask_key,
        body_mask_key=args.body_mask_key,
        nominal_dose_key=args.nominal_dose_key,
        scenario_dose_key=args.scenario_dose_key,
        oar_container_key=args.oar_container_key,
        oar_whitelist=parse_oar_whitelist(args.oar_whitelist),
        prescription_key=args.prescription_key,
        voxel_spacing_key=args.voxel_spacing_key,
        prescription_dose_gy=args.prescription_dose_gy,
        normalize_mode=args.normalize_mode,
        include_nominal_in_expectation=args.include_nominal_in_expectation,
        target_name_hint=args.target_name_hint,
        allow_nominal_only_fallback=args.allow_nominal_only_fallback,
        plot_dvh=args.plot_dvh,
        example=args.example,
        save_example_mat=args.save_example_mat,
    )


def main() -> None:
    """Main program entry."""
    parser = build_arg_parser()
    args = parser.parse_args()
    config = build_config_from_args(args)
    resolved_output_dir = resolve_output_dir(config.mat_file, config.output_dir, config.example)
    warnings_list: list[str] = []

    try:
        if config.example:
            example_path = None
            if config.save_example_mat:
                example_path = str(Path(resolved_output_dir) / "synthetic_example.mat")
            data = create_example_dataset(save_mat_path=example_path)
            print("[INFO] Running with synthetic example dataset.")
        else:
            data = load_mat_file(config.mat_file)

        top_keys = inspect_mat_keys(data)

        if try_use_precomputed_analysis_metrics(
            data=data,
            config=config,
            resolved_output_dir=resolved_output_dir,
            top_keys=top_keys,
            warnings_list=warnings_list,
        ):
            if warnings_list:
                print("=== Warnings ===")
                for item in warnings_list:
                    print(f"- {item}")
            return

        nominal_dose, nominal_path = extract_nominal_dose(data, config.nominal_dose_key)
        target_mask, target_path = extract_mask(
            data,
            config.target_mask_key,
            nominal_dose.shape,
            role="target",
            warnings_list=warnings_list,
            target_name_hint=config.target_name_hint,
        )
        if target_mask is None:
            raise DataExtractionError("Target mask extraction unexpectedly returned None.")

        try:
            scenario_doses, scenario_path = extract_scenario_doses(data, nominal_dose.shape, config.scenario_dose_key)
        except DataExtractionError as exc:
            if not config.allow_nominal_only_fallback:
                raise DataExtractionError(
                    f"{exc}\nPlease set SCENARIO_DOSE_KEY / --scenario-dose-key to your robust evaluation field."
                ) from exc
            append_warning(
                warnings_list,
                "Scenario doses not found. Falling back to nominal-only analysis because "
                "--allow-nominal-only-fallback is enabled.",
            )
            scenario_doses = {}
            scenario_path = None

        body_mask, body_path = extract_mask(
            data,
            config.body_mask_key,
            nominal_dose.shape,
            role="body",
            warnings_list=warnings_list,
            target_name_hint=config.target_name_hint,
        )
        oar_masks, oar_container_path = extract_oar_masks(
            data,
            config.oar_container_key,
            nominal_dose.shape,
            warnings_list=warnings_list,
            target_name_hint=config.target_name_hint,
            oar_whitelist=config.oar_whitelist,
        )

        prescription, prescription_path = extract_prescription(
            data,
            config.prescription_key,
            config.prescription_dose_gy,
        )
        voxel_spacing, spacing_path = extract_voxel_spacing(
            data,
            config.voxel_spacing_key,
            warnings_list,
        )

        normalized_nominal, normalized_scenarios, normalization_info = normalize_dose(
            nominal_dose=nominal_dose,
            scenario_doses=scenario_doses,
            target_mask=target_mask,
            prescription=prescription,
            normalize_mode=config.normalize_mode,
        )

        nominal_metrics = compute_metrics_for_one_scenario(
            dose=normalized_nominal,
            target_mask=target_mask,
            body_mask=body_mask,
            prescription=prescription,
            voxel_spacing=voxel_spacing,
            scenario_name="nominal",
            normalization_scale=normalization_info.nominal_scale,
            is_nominal=True,
            warnings_list=warnings_list,
        )
        nominal_oar_metrics = compute_oar_metrics_for_one_scenario(
            dose=normalized_nominal,
            oar_masks=oar_masks,
            scenario_name="nominal",
            normalization_scale=normalization_info.nominal_scale,
            is_nominal=True,
        )

        scenario_metrics: list[ScenarioMetrics] = []
        scenario_oar_metrics: list[OARScenarioMetrics] = []
        for name, dose in normalized_scenarios.items():
            scenario_metrics.append(
                compute_metrics_for_one_scenario(
                    dose=dose,
                    target_mask=target_mask,
                    body_mask=body_mask,
                    prescription=prescription,
                    voxel_spacing=voxel_spacing,
                    scenario_name=name,
                    normalization_scale=normalization_info.scenario_scales[name],
                    is_nominal=False,
                    warnings_list=warnings_list,
                )
            )
            scenario_oar_metrics.extend(
                compute_oar_metrics_for_one_scenario(
                    dose=dose,
                    oar_masks=oar_masks,
                    scenario_name=name,
                    normalization_scale=normalization_info.scenario_scales[name],
                    is_nominal=False,
                ).values()
            )

        summary_rows, worst_case_names = summarize_nominal_worst_expected(
            nominal_metrics=nominal_metrics,
            scenario_metrics=scenario_metrics,
            include_nominal_in_expectation=config.include_nominal_in_expectation,
            prescription=prescription,
        )
        oar_summary_rows, oar_worst_case_names = summarize_oar_nominal_worst(
            nominal_oar_metrics=nominal_oar_metrics,
            scenario_oar_metrics=scenario_oar_metrics,
        )

        print("=== Detection Summary ===")
        print(f"Nominal dose field      : {nominal_path}")
        print(f"Scenario dose field     : {scenario_path}")
        print(f"Target mask field       : {target_path}")
        print(f"Body mask field         : {body_path if body_path is not None else 'None (CI fallback)'}")
        print(f"OAR container field     : {oar_container_path if oar_container_path is not None else 'None'}")
        print(
            f"OAR whitelist           : "
            f"{', '.join(config.oar_whitelist) if config.oar_whitelist else 'all detected OARs'}"
        )
        print(f"OAR count               : {len(oar_masks)}")
        print(f"Output directory        : {resolved_output_dir}")
        print(f"Prescription field      : {prescription_path}")
        print(f"Voxel spacing field     : {spacing_path if spacing_path is not None else 'None (voxel-count fallback)'}")
        print(f"Top-level keys          : {top_keys}")
        print()

        print("=== Normalization ===")
        print(f"Mode                    : {normalization_info.mode}")
        print(f"Nominal D95 before norm : {normalization_info.nominal_d95_before:.6f} Gy")
        print(f"Nominal D95 after norm  : {normalization_info.nominal_d95_after:.6f} Gy")
        print(f"Nominal scale           : {normalization_info.nominal_scale:.12f}")
        print(f"Include nominal in E[]  : {config.include_nominal_in_expectation}")
        print()

        print("=== Worst-case Scenarios ===")
        for metric_name, scenario_name in worst_case_names.items():
            print(f"{metric_name:<4}: {scenario_name}")
        print()

        print("=== Table 10-style Summary ===")
        print_table(summary_rows, headers=["Metric", "Value"])
        print()

        all_metrics_rows = scenario_metrics_to_rows([nominal_metrics] + scenario_metrics)
        print("=== Per-scenario Metrics ===")
        print_table(
            all_metrics_rows,
            headers=["scenario_name", "is_nominal", "D98", "D95", "D5", "HI", "CI", "MSE", "normalization_scale"],
        )
        print()

        all_oar_metrics_rows = oar_scenario_metrics_to_rows(
            list(nominal_oar_metrics.values()) + scenario_oar_metrics
        )
        if oar_summary_rows:
            print("=== OAR Summary ===")
            print_table(
                oar_summary_rows,
                headers=["OAR", "Metric", "Nominal", "Worst-case", "Worst-case change", "Worst-case scenario"],
            )
            print()

        if all_oar_metrics_rows:
            print("=== OAR Per-scenario Metrics ===")
            print_table(
                all_oar_metrics_rows,
                headers=["scenario_name", "oar_name", "is_nominal", "Dmax", "Dmean", "D2", "normalization_scale"],
            )
            print()

        metadata = {
            "config": asdict(config),
            "detected_fields": {
                "nominal_dose": nominal_path,
                "scenario_doses": scenario_path,
                "target_mask": target_path,
                "body_mask": body_path,
                "oar_container": oar_container_path,
                "prescription": prescription_path,
                "voxel_spacing": spacing_path,
            },
            "normalization": asdict(normalization_info),
            "worst_case_scenarios": worst_case_names,
            "oar_worst_case_scenarios": oar_worst_case_names,
            "prescription_gy": prescription,
            "voxel_spacing": voxel_spacing,
            "resolved_output_dir": resolved_output_dir,
            "warnings": warnings_list,
        }

        save_results(
            summary_rows=summary_rows,
            scenario_rows=all_metrics_rows,
            oar_summary_rows=oar_summary_rows,
            oar_scenario_rows=all_oar_metrics_rows,
            output_dir=resolved_output_dir,
            metadata=metadata,
        )

        if config.plot_dvh:
            plot_dvh(
                nominal_dose=normalized_nominal,
                scenario_doses=normalized_scenarios,
                target_mask=target_mask,
                prescription=prescription,
                output_path=Path(resolved_output_dir) / "dvh_target.png",
            )

        if warnings_list:
            print("=== Warnings ===")
            for item in warnings_list:
                print(f"- {item}")

    except Exception as exc:
        print("\n[ERROR] Analysis failed.")
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        print("\nTroubleshooting hints:")
        print("- First inspect the printed top-level keys.")
        print("- Then set any missing manual config fields near the top of this script:")
        print(f"  NOMINAL_DOSE_KEY = '{NOMINAL_DOSE_KEY}'")
        print(f"  SCENARIO_DOSE_KEY = '{SCENARIO_DOSE_KEY}'")
        print(f"  TARGET_MASK_KEY = '{TARGET_MASK_KEY}'")
        print(f"  BODY_MASK_KEY = '{BODY_MASK_KEY}'")
        print(f"  OAR_CONTAINER_KEY = '{OAR_CONTAINER_KEY}'")
        print(f"  OAR_WHITELIST = {OAR_WHITELIST}")
        print(f"  PRESCRIPTION_KEY = '{PRESCRIPTION_KEY}'")
        print(f"  VOXEL_SPACING_KEY = '{VOXEL_SPACING_KEY}'")
        print(f"  PRESCRIPTION_DOSE_GY = {PRESCRIPTION_DOSE_GY}")
        raise


if __name__ == "__main__":
    main()
