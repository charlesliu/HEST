from __future__ import annotations

"""
Main entry for the proton arc optimization (HEST).

Implements the dose-fidelity, multi-layer sparsity, and switching-time
regularization pipeline described in the HEST study.
"""

import numpy as np
import h5py
import sys
import os
import gc
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'matplotlib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.sparse import csc_matrix
from dose_fidelity import (
    DoseFidelity,
    build_expected_robust_dose_fidelity,
)
from visualization_plots import Visualizer
from dynamic_direction_time_regularization import DynamicDirectionTimeRegularizer
from adaptive_fista_stage3_mu_projection import AdaptiveFISTAOptimizer
from result_exporter import ResultEvaluationMixin
from delivery_model import DeliveryModelMixin


SCRIPT_DIR = Path(__file__).resolve().parent
MAT_DATA_DIR = Path(
    os.environ.get('HEST_MAT_DATA_DIR', SCRIPT_DIR / 'data' / 'mat_data')
).expanduser()
MACHINE_BDL_PATH = SCRIPT_DIR / 'data' / 'mat_data' / 'bdl_protons_per_mu.txt'
RUN_OUTPUT_ROOT = SCRIPT_DIR / 'HEST_results'
# Compatibility alias; checkpoints and outputs of the current workflow live in RUN_OUTPUT_ROOT.
ORIGINAL_RESULT_ROOT = RUN_OUTPUT_ROOT

# Numerical results are saved by default; convergence figures can be enabled
# temporarily when diagnosing the optimization process.
SAVE_CONVERGENCE_FIGURES = False
SAVE_FINAL_LOSS_HISTORY_FIGURE = False

# Only anonymized case identifiers are used; both "Case01" and "Brain_Case01"
# forms are supported.
# CASE_IDS = [
#     'Case01',
#     'Case02',
#     'Case03',
#     'Case04',
#     'Case05',
#     'Case06',
#     'Case07',
#     'Case08',
#     'Case09',
#     'Case10',
#     'Case11',
#     'Case12',
# ]
CASE_IDS = [
    'Case01'
]

ROBUST_SCENARIO_FILENAMES = [
    'Dij_setup_z_down.mat',
    'Dij_setup_z_up.mat',
    'Dij_setup_y_down.mat',
    'Dij_setup_y_up.mat',
    'Dij_setup_x_down.mat',
    'Dij_setup_x_up.mat',
    'Dij_range_down.mat',
    'Dij_range_up.mat',
]

OAR_CONSTRAINT_TEMPLATES = [
    (('BrainStem', 'Brain_Stem'), {'d_max': 54.0, 'lambda_max': 1500.0, 'p_max': 2.0}),
    (('OpticNerve_L', 'Optic_Nerve_L'), {'d_max': 54.0, 'lambda_max': 700.0, 'p_max': 2.0}),
    (('OpticNerve_R', 'Optic_Nerve_R'), {'d_max': 54.0, 'lambda_max': 700.0, 'p_max': 2.0}),
    (('OpticChiasma', 'Optic_Chiasma','OpticChiasm','Optic_Chiasm'), {'d_max': 54.0, 'lambda_max': 1500.0, 'p_max': 2.0}),
]


def _dose_stats(values: np.ndarray) -> dict:
    vals = np.asarray(values, dtype=float).ravel()
    if vals.size == 0:
        return {'mean': np.nan, 'max': np.nan, 'min': np.nan, 'D95': np.nan, 'D98': np.nan, 'D1cc': np.nan}
    return {
        'mean': float(np.mean(vals)),
        'max': float(np.max(vals)),
        'min': float(np.min(vals)),
        'D95': float(np.percentile(vals, 5)),
        'D98': float(np.percentile(vals, 2)),
        'D1cc': float(np.percentile(vals, 99)),
    }


LOSS_COMPONENT_LABELS = {
    'dose': 'Dose fidelity',
    'sparse': 'Sparse penalty',
    'time': 'Time penalty',
    'total': 'Total loss',
}

LOSS_COMPONENT_COLORS = {
    'dose': '#D55E00',
    'sparse': '#0072B2',
    'time': '#009E73',
    'total': '#111111',
}

LOSS_COMPONENT_STYLES = {
    'dose': '-',
    'sparse': '-',
    'time': '-',
    'total': '--',
}


def _as_loss_array(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel().copy()
    if arr.size == 0:
        return arr
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _loss_components(dose_losses, sparse_losses, time_losses) -> dict[str, np.ndarray]:
    dose = _as_loss_array(dose_losses)
    sparse = _as_loss_array(sparse_losses)
    time = _as_loss_array(time_losses)
    n = min(dose.size, sparse.size, time.size)
    dose = dose[:n]
    sparse = sparse[:n]
    time = time[:n]
    total = dose + sparse + time
    return {
        'dose': dose,
        'sparse': sparse,
        'time': time,
        'total': total,
    }


def _split_phase12_loss_histories(
    dose_losses,
    sparse_losses,
    time_losses,
    phase1_iters: int,
    phase12_final_iter: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str]:
    phase12 = _loss_components(dose_losses, sparse_losses, time_losses)
    n = len(phase12['total'])
    phase1_iters = max(int(phase1_iters), 0)
    split_idx = min(phase1_iters, n)
    split_note = f"split at configured phase1_iters={phase1_iters}"

    if phase12_final_iter is not None:
        expected_phase2_only_len = max(int(phase12_final_iter) - phase1_iters, 0)
        if expected_phase2_only_len > 0 and n == expected_phase2_only_len:
            split_idx = 0
            split_note = (
                "phase12 history appears to contain Phase 2 only "
                f"(len={n}, final_iter={phase12_final_iter}, phase1_iters={phase1_iters})"
            )

    phase1 = {name: values[:split_idx] for name, values in phase12.items()}
    phase2 = {name: values[split_idx:] for name, values in phase12.items()}
    return phase1, phase2, split_note


def _symlog_linthresh(component_sets: list[dict[str, np.ndarray]]) -> float:
    values = []
    for components in component_sets:
        for arr in components.values():
            finite = np.asarray(arr, dtype=float)
            finite = np.abs(finite[np.isfinite(finite)])
            if finite.size:
                values.append(finite)
    if not values:
        return 1.0
    positive = np.concatenate(values)
    positive = positive[positive > 0.0]
    if positive.size == 0:
        return 1.0
    return max(float(np.nanmin(positive)) * 0.5, 1e-12)


def _style_loss_axis(ax, title: str, linthresh: float) -> None:
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Weighted loss value')
    ax.set_yscale('symlog', linthresh=linthresh)
    ax.grid(True, which='major', alpha=0.28, linewidth=0.8)
    ax.grid(True, which='minor', alpha=0.12, linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _plot_phase_convergence(
    components: dict[str, np.ndarray],
    title: str,
    save_path: str | Path,
) -> None:
    save_path = Path(save_path)
    n = len(components['total'])
    fig, ax = plt.subplots(figsize=(8.2, 5.0))

    if n == 0:
        ax.text(0.5, 0.5, 'No history recorded for this phase', ha='center', va='center', fontsize=12)
        ax.set_axis_off()
    else:
        x = np.arange(1, n + 1)
        linthresh = _symlog_linthresh([components])
        for key in ('dose', 'sparse', 'time', 'total'):
            ax.plot(
                x,
                components[key],
                linestyle=LOSS_COMPONENT_STYLES[key],
                color=LOSS_COMPONENT_COLORS[key],
                linewidth=2.0 if key != 'total' else 2.6,
                label=LOSS_COMPONENT_LABELS[key],
            )
        _style_loss_axis(ax, title, linthresh)
        ax.legend(frameon=False, loc='best')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _plot_three_stage_convergence(
    phase_components: dict[str, dict[str, np.ndarray]],
    save_path: str | Path,
) -> None:
    save_path = Path(save_path)
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    linthresh = _symlog_linthresh(list(phase_components.values()))
    label_added = {key: False for key in LOSS_COMPONENT_LABELS}
    offset = 0
    total_n = sum(len(components['total']) for components in phase_components.values())

    if total_n == 0:
        ax.text(0.5, 0.5, 'No loss history recorded', ha='center', va='center', fontsize=12)
        ax.set_axis_off()
    else:
        for phase_name, components in phase_components.items():
            n = len(components['total'])
            if n == 0:
                continue
            x = np.arange(offset + 1, offset + n + 1)
            for key in ('dose', 'sparse', 'time', 'total'):
                ax.plot(
                    x,
                    components[key],
                    linestyle=LOSS_COMPONENT_STYLES[key],
                    color=LOSS_COMPONENT_COLORS[key],
                    linewidth=2.0 if key != 'total' else 2.6,
                    label=None if label_added[key] else LOSS_COMPONENT_LABELS[key],
                )
                label_added[key] = True

            mid_x = offset + (n + 1) / 2.0
            ax.text(
                mid_x,
                1.015,
                phase_name.upper(),
                transform=ax.get_xaxis_transform(),
                ha='center',
                va='bottom',
                fontsize=10,
                color='#333333',
            )
            offset += n
            if offset < total_n:
                ax.axvline(offset + 0.5, color='#666666', linestyle=':', linewidth=1.2, alpha=0.8)

        _style_loss_axis(ax, 'Three-stage convergence', linthresh)
        ax.legend(frameon=False, loc='best')
        ax.set_xlim(1, total_n)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _save_loss_history_by_phase(
    phase_components: dict[str, dict[str, np.ndarray]],
    output_dir: str | Path,
    metadata: dict | None = None,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    npz_path = output_dir / 'loss_history_by_phase.npz'
    csv_path = output_dir / 'loss_history_by_phase.csv'

    payload = {}
    for phase_name, components in phase_components.items():
        for key, values in components.items():
            payload[f'{phase_name}_{key}'] = np.asarray(values, dtype=float)
    if metadata:
        for key, value in metadata.items():
            payload[f'meta_{key}'] = np.asarray([value])
    np.savez(npz_path, **payload)

    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('phase,iteration,dose_loss,sparse_loss,time_loss,total_loss\n')
        for phase_name, components in phase_components.items():
            n = len(components['total'])
            for idx in range(n):
                f.write(
                    f"{phase_name},{idx + 1},"
                    f"{components['dose'][idx]:.16e},"
                    f"{components['sparse'][idx]:.16e},"
                    f"{components['time'][idx]:.16e},"
                    f"{components['total'][idx]:.16e}\n"
                )

    return {'npz': npz_path, 'csv': csv_path}


def save_stage_convergence_figures(
    phase12_dose_losses,
    phase12_sparse_losses,
    phase12_time_losses,
    phase3_dose_losses,
    phase3_sparse_losses,
    phase3_time_losses,
    phase1_iters: int,
    output_dir: str | Path,
    phase12_final_iter: int | None = None,
    save_figures: bool = False,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    phase1, phase2, split_note = _split_phase12_loss_histories(
        phase12_dose_losses,
        phase12_sparse_losses,
        phase12_time_losses,
        phase1_iters=phase1_iters,
        phase12_final_iter=phase12_final_iter,
    )
    phase3 = _loss_components(phase3_dose_losses, phase3_sparse_losses, phase3_time_losses)
    phase_components = {
        'phase1': phase1,
        'phase2': phase2,
        'phase3': phase3,
    }

    metadata = {
        'configured_phase1_iters': int(phase1_iters),
        'phase12_final_iter': -1 if phase12_final_iter is None else int(phase12_final_iter),
        'phase1_history_len': len(phase1['total']),
        'phase2_history_len': len(phase2['total']),
        'phase3_history_len': len(phase3['total']),
    }
    history_paths = _save_loss_history_by_phase(phase_components, output_dir, metadata=metadata)

    figure_paths = {}
    if save_figures:
        figure_paths = {
            'phase1': output_dir / 'convergence_phase1.png',
            'phase2': output_dir / 'convergence_phase2.png',
            'phase3': output_dir / 'convergence_phase3.png',
            'all': output_dir / 'convergence_three_stage.png',
        }
        _plot_phase_convergence(phase1, 'Stage 1: dose-prioritized initialization', figure_paths['phase1'])
        _plot_phase_convergence(phase2, 'Stage 2: sparsity- and time-regularized layer selection', figure_paths['phase2'])
        _plot_phase_convergence(phase3, 'Stage 3: robust dose recovery', figure_paths['phase3'])
        _plot_three_stage_convergence(phase_components, figure_paths['all'])

    print("\nStage-wise convergence history saved")
    print(f"  phase12 split: {split_note}")
    print(
        "  history lengths: "
        f"phase1={len(phase1['total'])}, "
        f"phase2={len(phase2['total'])}, "
        f"phase3={len(phase3['total'])}"
    )
    print(f"  history npz: {history_paths['npz']}")
    print(f"  history csv: {history_paths['csv']}")
    if save_figures:
        for key in ('phase1', 'phase2', 'phase3', 'all'):
            print(f"  {key}: {figure_paths[key]}")

    paths = {}
    paths.update(history_paths)
    paths.update(figure_paths)
    return paths


def finalize_plan_after_mu_truncation(
    optimizer,
    w_full_course: np.ndarray,
    prescription_dose: float,
    threshold_mu: float = 0.02,
    output_path: str | Path | None = None,
) -> dict:
    """Create the paper-defined deliverable plan and audit all final scenarios."""
    w_full = np.asarray(w_full_course, dtype=float).ravel()
    frac_mu = optimizer._weights_to_fraction_mu(w_full)
    threshold_mu = float(threshold_mu)
    keep_mask = (w_full > 0.0) & (frac_mu >= threshold_mu)
    remove_mask = (w_full > 0.0) & (~keep_mask)
    w_trunc = w_full.copy()
    w_trunc[remove_mask] = 0.0

    dose_engine = optimizer.ensure_nominal_full_available()

    # A downward D95 normalization can turn an initially retained spot into a
    # sub-threshold spot.  Close the threshold/normalization loop so dose and
    # delivery metrics are computed from the same final deliverable support.
    threshold_normalization_passes = 0
    post_normalization_removed_spots = 0
    while True:
        threshold_normalization_passes += 1
        dose_trunc = dose_engine.compute_dose_full(w_trunc)
        d95_truncated = float(np.percentile(dose_trunc[optimizer.target_indices], 5))
        if not np.isfinite(d95_truncated) or d95_truncated <= 0.0:
            raise RuntimeError(
                'Cannot normalize the truncated plan: nominal CTV D95 is non-positive.'
            )

        normalization_scale = float(prescription_dose) / d95_truncated
        w_final = w_trunc * normalization_scale
        fraction_mu_final = optimizer._weights_to_fraction_mu(w_final)
        final_below_threshold = (w_final > 0.0) & (fraction_mu_final < threshold_mu)
        if not np.any(final_below_threshold):
            break

        w_trunc[final_below_threshold] = 0.0
        post_normalization_removed_spots += int(np.count_nonzero(final_below_threshold))

    keep_mask = w_trunc > 0.0
    remove_mask = (w_full > 0.0) & (~keep_mask)

    # Recalculate nominal and every perturbation scenario after the final
    # thresholded support has been established, before normalization.
    truncated_scenario_stats = {'nominal': _dose_stats(dose_trunc[optimizer.target_indices])}
    if getattr(optimizer, 'robust_mode', False) and hasattr(
        optimizer.dose_fidelity, 'get_scenario_names'
    ):
        for scenario_name in optimizer.dose_fidelity.get_scenario_names():
            if str(scenario_name).lower() == 'nominal':
                continue
            scenario_dose = np.asarray(
                optimizer.dose_fidelity.compute_dose_for_scenario(w_trunc, scenario_name),
                dtype=float,
            ).ravel()
            truncated_scenario_stats[str(scenario_name)] = _dose_stats(
                scenario_dose[optimizer.target_indices]
            )

    dose_final = dose_engine.compute_dose_full(w_final)
    target_final = _dose_stats(dose_final[optimizer.target_indices])
    oar_final = {}
    for cfg in optimizer.oar_configs:
        name = cfg.get('name')
        indices = np.asarray(cfg.get('indices', []), dtype=np.int64).ravel()
        if name is not None and indices.size:
            oar_final[name] = _dose_stats(dose_final[indices])

    scenario_stats = {'nominal': target_final}
    if getattr(optimizer, 'robust_mode', False) and hasattr(
        optimizer.dose_fidelity, 'get_scenario_names'
    ):
        for scenario_name in optimizer.dose_fidelity.get_scenario_names():
            if str(scenario_name).lower() == 'nominal':
                continue
            scenario_dose = np.asarray(
                optimizer.dose_fidelity.compute_dose_for_scenario(w_final, scenario_name),
                dtype=float,
            ).ravel()
            scenario_stats[str(scenario_name)] = _dose_stats(
                scenario_dose[optimizer.target_indices]
            )

    summary = {
        'threshold_mu_per_fraction': float(threshold_mu),
        'num_fractions': int(optimizer.num_fractions),
        'nonzero_spots_before': int(np.count_nonzero(w_full)),
        'kept_spots_after_threshold': int(np.sum(keep_mask)),
        'removed_nonzero_spots': int(np.sum(remove_mask)),
        'total_fraction_mu_before': float(np.sum(frac_mu[w_full > 0.0])),
        'total_fraction_mu_after': float(np.sum(fraction_mu_final[w_final > 0.0])),
        'removed_fraction_mu_sum': float(np.sum(frac_mu[remove_mask])),
        'normalization_scale': normalization_scale,
        'threshold_normalization_passes': int(threshold_normalization_passes),
        'post_normalization_removed_spots': int(post_normalization_removed_spots),
        'scenario_target_stats_truncated': truncated_scenario_stats,
        'target_final': target_final,
        'oar_final': oar_final,
        'scenario_target_stats': scenario_stats,
    }

    print("\n" + "=" * 60)
    print("Final paper-defined plan: 0.02 MU truncation and CTV D95 normalization")
    print("=" * 60)
    print(f"  Per-fraction MU threshold: {threshold_mu:g}")
    print(f"  Kept spots: {summary['kept_spots_after_threshold']}")
    print(f"  Removed spots: {summary['removed_nonzero_spots']}")
    print(
        f"  Threshold-normalization passes: {summary['threshold_normalization_passes']} "
        f"(additional spots removed: {summary['post_normalization_removed_spots']})"
    )
    print(f"  Normalization scale: {normalization_scale:.8f}")
    print(
        f"  Fraction MU: {summary['total_fraction_mu_before']:.4f} -> "
        f"{summary['total_fraction_mu_after']:.4f} "
        f"(Δ={summary['total_fraction_mu_after'] - summary['total_fraction_mu_before']:+.4f})"
    )
    print(f"  Final nominal CTV D95: {target_final['D95']:.3f} Gy")
    print(
        f"  Recomputed scenarios: {len(truncated_scenario_stats)} before normalization, "
        f"{len(scenario_stats)} after normalization"
    )

    if output_path is not None:
        sio.savemat(output_path, {
            'threshold_mu_per_fraction': summary['threshold_mu_per_fraction'],
            'num_fractions': summary['num_fractions'],
            'keep_mask': keep_mask,
            'removed_mask': remove_mask,
            'w_full_course_truncated': w_trunc,
            'w_full_course_final': w_final,
            'w_per_fraction_final': w_final / optimizer.num_fractions,
            'fraction_mu_final': fraction_mu_final,
            'dose_nominal_final_full_course': dose_final,
            'normalization_scale': normalization_scale,
            'scenario_target_stats_truncated': truncated_scenario_stats,
            'target_final': target_final,
            'oar_final': oar_final,
            'scenario_target_stats': scenario_stats,
            'nonzero_spots_before': summary['nonzero_spots_before'],
            'kept_spots_after_threshold': summary['kept_spots_after_threshold'],
            'removed_nonzero_spots': summary['removed_nonzero_spots'],
            'total_fraction_mu_before': summary['total_fraction_mu_before'],
            'total_fraction_mu_after': summary['total_fraction_mu_after'],
            'removed_fraction_mu_sum': summary['removed_fraction_mu_sum'],
            'threshold_normalization_passes': summary['threshold_normalization_passes'],
            'post_normalization_removed_spots': summary['post_normalization_removed_spots'],
        })
        print(f"  Final-plan audit saved: {output_path}")
    return {
        **summary,
        'w_full_course_final': w_final,
        'w_per_fraction_final': w_final / optimizer.num_fractions,
        'dose_nominal_final_full_course': dose_final,
    }


def normalize_structure_name_for_lookup(name: str) -> str:
    """
    Normalize structure names for tolerant matching.

    This allows names like `BrainStem` / `Brain_Stem` and
    `OpticNerve_L` / `Optic_Nerve_L` to be treated as equivalent.
    """
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def resolve_structure_name(requested_name: str, available_names) -> tuple[str | None, str | None]:
    """
    Resolve a requested structure name against available names.

    Returns:
        (matched_name, reason)
        - exact match: reason = "exact"
        - normalized alias match: reason = "normalized"
        - no unique match: (None, None)
    """
    if requested_name in available_names:
        return requested_name, "exact"

    requested_norm = normalize_structure_name_for_lookup(requested_name)
    candidates = [
        name for name in available_names
        if normalize_structure_name_for_lookup(name) == requested_norm
    ]

    if len(candidates) == 1:
        return candidates[0], "normalized"

    return None, None


def normalize_case_id(case_id: str) -> str:
    """Return the anonymous short case id, e.g. Brain_Case01 -> Case01."""
    case = str(case_id).strip()
    if case.startswith('Brain_'):
        case = case[len('Brain_'):]
    return case


def case_label(case_id: str) -> str:
    """Return the canonical anonymous label, e.g. Case01 -> Brain_Case01."""
    return f"Brain_{normalize_case_id(case_id)}"


def nominal_mat_path_for_case(case_id: str) -> Path:
    short_id = normalize_case_id(case_id)
    return MAT_DATA_DIR / f"Dij_data_72angles_Brain_{short_id}_MC_158.mat"


def robust_dir_for_case(case_id: str) -> Path:
    short_id = normalize_case_id(case_id)
    pattern = f"Robust_Data_*_Brain{short_id}_MC_158*"
    candidates = sorted(path for path in MAT_DATA_DIR.glob(pattern) if path.is_dir())
    exact_suffix = f"Brain{short_id}_MC_158"
    exact = [path for path in candidates if path.name.endswith(exact_suffix)]
    if len(exact) == 1:
        return exact[0]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"robust Dij directory for case {case_label(case_id)} not found: {MAT_DATA_DIR / pattern}")
    raise RuntimeError(
        f"multiple robust Dij directories matched for case {case_label(case_id)}; specify one manually: "
        + ", ".join(str(path) for path in candidates)
    )


def robust_mat_paths_for_case(case_id: str) -> list[str]:
    robust_dir = robust_dir_for_case(case_id)
    paths = [robust_dir / name for name in ROBUST_SCENARIO_FILENAMES]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing robust Dij files for case {case_label(case_id)}: "
            + ", ".join(str(path) for path in missing)
        )
    return [str(path) for path in paths]


def available_structure_names(mat_path: str | Path) -> list[str]:
    names = []
    with h5py.File(mat_path, 'r') as f:
        for key in f.keys():
            if key.startswith('idx_'):
                names.append(key.replace('idx_', ''))
    return names


def oar_constraints_for_case(mat_path: str | Path) -> list[dict]:
    """Resolve BrainStem/Brain_Stem style aliases from the actual nominal MAT file."""
    available_names = available_structure_names(mat_path)
    constraints = []
    missing_aliases = []
    for aliases, values in OAR_CONSTRAINT_TEMPLATES:
        matched_name = None
        for alias in aliases:
            candidate, _ = resolve_structure_name(alias, available_names)
            if candidate is not None:
                matched_name = candidate
                break
        if matched_name is None:
            missing_aliases.append(aliases)
            continue
        item = {'name': matched_name}
        item.update(values)
        constraints.append(item)

    if missing_aliases:
        missing_text = "; ".join("/".join(aliases) for aliases in missing_aliases)
        raise ValueError(
            f"Required OAR structures are missing from {mat_path}: {missing_text}. "
            "Refusing to run with incomplete OAR constraints."
        )

    return constraints


def output_dir_for_case(case_id: str) -> Path:
    return RUN_OUTPUT_ROOT / f"Brain_{normalize_case_id(case_id)}"


def phase1_checkpoint_path_for_case(case_id: str) -> Path:
    label = case_label(case_id)
    return output_dir_for_case(case_id) / f"phase1_checkpoint_{label}_MC_158.npz"


def phase2_checkpoint_path_for_case(case_id: str) -> Path:
    label = case_label(case_id)
    return output_dir_for_case(case_id) / f"phase2_checkpoint_{label}_MC_158.npz"


class Logger(object):
    """
    Terminal output recorder: mirrors console output to a file as well.
    """
    def __init__(self, filename='optimization_log.txt'):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() # ensure real-time write

    def flush(self):
        self.terminal.flush()
        self.log.flush()


class ProtonArcOptimizer(AdaptiveFISTAOptimizer, ResultEvaluationMixin, DeliveryModelMixin):
    """Main proton arc optimizer class (HEST)."""

    def __init__(self, mat_file_path: str, target_name='CTV', target_dose=54.0):
        """
        Initialize the optimizer (generic version).

        Parameters
        ----------
        mat_file_path: path to the .mat file
        target_name: variable-name suffix of the target (default 'CTV',
            corresponding to 'idx_CTV' in the file)
        target_dose: generic fallback prescription dose (default 54.0 Gy);
            the study entry passes the prescription explicitly
        """
        self.mat_file_path = mat_file_path
        print(f"Loading data: {mat_file_path}")
        
        self.dij = None
        self.target_indices = None
        self.target_name = target_name
        self.oar_indices = {}
        self.num_fractions = 1
        self.target_dose = target_dose  # target prescription dose
        self.voxel_size_mm = [3.0, 3.0, 3.0]  # default voxel size (mm), read from doseGrid
        self.num_particles_per_mu = 1e6  # matRad default
        self.machine_nominal_energies = None
        self.machine_protons_per_mu = None
        self.machine_protons_per_mu_per_spot = None

        # Result history
        self.dose_loss_history = []
        self.info_loss_history = []
        self.time_loss_history = []

        with h5py.File(mat_file_path, 'r') as f:
            print("  Loading data with h5py...")
            
            # === 1. Dynamically scan all structure indices (idx_*) ===
            all_keys = list(f.keys())
            
            print("  Scanning anatomical structures...")
            for key in all_keys:
                # Process only variables starting with idx_
                if key.startswith('idx_'):
                    structure_name = key.replace('idx_', '')  # strip prefix, e.g. CTV or BrainStem

                    # Read data and handle the MATLAB format
                    raw_data = f[key][()]
                    if raw_data.ndim == 2:
                        indices = raw_data.T.flatten().astype(int) - 1
                    else:
                        indices = raw_data.flatten().astype(int) - 1
                    
                    if len(indices) == 0:
                        continue
                        
                    # Update the global maximum index (used to determine matrix rows)
                    # max_index_found = max(max_index_found, np.max(indices))
                    
                    # Categorize: target or OAR?
                    if structure_name == target_name:
                        self.target_indices = indices
                        print(f"    Target found ({structure_name}): {len(indices)} voxels")
                    else:
                        self.oar_indices[structure_name] = indices
                        print(f"    OAR found  ({structure_name}): {len(indices)} voxels")

            if self.target_indices is None:
                raise ValueError(f"target index idx_{target_name} not found in the file")

            # === 2. Read and build the sparse matrix ===
            if 'dij' in f:
                print("  Reading dose matrix...")
                dij_group = f['dij']
                data = dij_group['data'][()]
                ir = dij_group['ir'][()]
                jc = dij_group['jc'][()]
                
                # Number of rows
                if 'dij_structure' in f and 'doseGrid' in f['dij_structure']:
                    num_vox = f['dij_structure']['doseGrid']['numOfVoxels'][()]
                    n_rows = int(np.array(num_vox).ravel()[0])   # no warning here
                else:
                    n_rows = int(np.max(ir)) + 1

                n_cols = len(jc) - 1
                
                # === [Change] convert to CSR format ===
                print(f"  Original CSC matrix dimensions: [{n_rows} x {n_cols}]")
                print("  Converting to CSR format to speed up computation (core acceleration)...")

                # Build CSC first (the data read by h5py is in CSC structure)
                csc_mat = csc_matrix((data, ir, jc), shape=(n_rows, n_cols))

                # Convert to CSR immediately and assign to self.dij
                self.dij = csc_mat.tocsr()

                print(f"  Conversion complete. CSR format is now used.")

                # === Read the dose-grid voxel resolution ===
                if 'doseGrid' in f['dij_structure']:
                    dg = f['dij_structure']['doseGrid']
                    if 'resolution' in dg:
                        res_grp = dg['resolution']
                        if isinstance(res_grp, h5py.Group):
                            rx = float(np.array(res_grp['x'][()]).ravel()[0])
                            ry = float(np.array(res_grp['y'][()]).ravel()[0])
                            rz = float(np.array(res_grp['z'][()]).ravel()[0])
                            self.voxel_size_mm = [rx, ry, rz]
                        else:
                            vals = np.array(res_grp[()]).ravel()
                            if len(vals) >= 3:
                                self.voxel_size_mm = [float(vals[0]), float(vals[1]), float(vals[2])]
                        print(f"  Dose-grid voxel resolution: {self.voxel_size_mm[0]:.1f} x {self.voxel_size_mm[1]:.1f} x {self.voxel_size_mm[2]:.1f} mm")

                # === Read numParticlesPerMU (key parameter for the matRad MU conversion) ===
                if 'dij_structure' in f and 'numParticlesPerMU' in f['dij_structure']:
                    try:
                        nppm_raw = np.array(f['dij_structure']['numParticlesPerMU'][()]).ravel().astype(float)
                        if nppm_raw.size == n_cols:
                            self.num_particles_per_mu = nppm_raw
                            print(f"  numParticlesPerMU vector read: {nppm_raw.size} spots")
                        elif nppm_raw.size == 1:
                            self.num_particles_per_mu = float(nppm_raw[0])
                            print(f"  numParticlesPerMU scalar read: {self.num_particles_per_mu:.1f}")
                        else:
                            self.num_particles_per_mu = 1e6
                            print(f"  [Warning] abnormal numParticlesPerMU length ({nppm_raw.size} != {n_cols}), falling back to default 1e6")
                    except Exception as e:
                        self.num_particles_per_mu = 1e6
                        print(f"  [Warning] failed to read numParticlesPerMU, falling back to default 1e6. Error: {e}")
                else:
                    self.num_particles_per_mu = 1e6
                    print("  [Info] numParticlesPerMU not found; using matRad default 1e6")
            else:
                raise ValueError("dij data not found")

            # === 3. Read spot energies and verification info (unchanged) ===
            if 'spot_energies' in f:
                spot_data = f['spot_energies'][()]
                self.spot_energies = spot_data.flatten() if spot_data.ndim == 1 else spot_data.T.flatten()
            else:
                self.spot_energies = None

            if 'verification_data' in f:
                ver = f['verification_data']
                if 'spot_beam_info' in ver:
                    sbi = ver['spot_beam_info'][()]
                    self.spot_beam_info = sbi.flatten().astype(int) if sbi.ndim == 1 else sbi.T.flatten().astype(int)
                else: self.spot_beam_info = None
                
                if 'spot_energy_layer' in ver:
                    sel = ver['spot_energy_layer'][()]
                    self.spot_energy_layer = sel.flatten().astype(int) if sel.ndim == 1 else sel.T.flatten().astype(int)
                else: self.spot_energy_layer = None
            else:
                self.spot_beam_info = None
                self.spot_energy_layer = None

            try:
                # Try to read the numOfFractions field under the pln structure
                if 'pln' in f and isinstance(f['pln'], h5py.Group):
                    pln_group = f['pln']
                    if 'numOfFractions' in pln_group:
                        ref = pln_group['numOfFractions'][()]
                        
                        if isinstance(ref, h5py.Reference):
                            self.num_fractions = int(np.array(f[ref][()]).item())
                        else:
                            self.num_fractions = int(np.array(ref).item())
                        
                        if self.num_fractions <= 0:
                            self.num_fractions = 30 # use the default value

                        print(f"  Number of fractions read: {self.num_fractions}")

                    else:
                        self.num_fractions = 30
                        print(f"  [Warning] numOfFractions field not found in pln; using default {self.num_fractions}")
                else:
                    self.num_fractions = 30
                    print(f"  [Warning] pln structure not found at file root; using default {self.num_fractions}")
            except Exception as e:
                self.num_fractions = 30
                print(f"  [Error] failed to read numOfFractions; using default {self.num_fractions}. Error: {e}")
            # ----------------------------------------------------------
            # ==========================================================
            # Read gantry angles (handling HDF5 object references)
            self.gantry_angles = None
            
            if 'stf' in f:
                try:
                    stf_group = f['stf']
                    if 'gantryAngle' in stf_group:
                        # 1. Read the dataset containing references
                        # ref_data holds a collection of h5py.h5r.Reference objects
                        ref_data = stf_group['gantryAngle'][()]

                        # 2. Prepare a list to store the resolved real values
                        angles_list = []

                        # 3. Traverse each reference to fetch the real data
                        # flatten() ensures the 2-D reference array is flattened for 1-D traversal
                        for ref in ref_data.flatten():
                            # Key step: f[ref] uses the reference to look up the
                            # corresponding dataset in the file (f); [()] reads it out
                            val_data = f[ref][()]

                            # The read value may still be a 2-D array [[150]]; flatten and take the first
                            val = float(np.array(val_data).flatten()[0])
                            angles_list.append(val)

                        # Convert to a numpy array
                        self.gantry_angles = np.array(angles_list)

                        print(f"  Gantry angles resolved from stf references: {len(self.gantry_angles)}")
                        print(f"  Angle preview: {self.gantry_angles[:5]} ...")
                    else:
                        print("  [Warning] stf found, but it has no gantryAngle field")
                except Exception as e:
                    print(f"  [Error] failed to read stf.gantryAngle: {e}")



            # Final check
            if self.gantry_angles is None:
                print("  [Warning] gantry angles could not be read; the ordering will assume uniformly spaced angles.")
            # >>> Note: this marks the end of the with h5py.File block <<<

        # First compute the basic beam information
        self.num_beams = int(np.max(self.spot_beam_info)) if self.spot_beam_info is not None else 0

        # === [Important fix] unified energy-layer ID assignment ===
        self._fix_energy_layer_ids()

        # Aggregate beam statistics (energy-layer IDs are now unified)
        self._compute_beam_energy_statistics()

        # Initialize helper classes
        self.V, self.S_global = self.dij.shape
        self.dose_fidelity = DoseFidelity(self.dij)
        self.target_config = None
        self.oar_configs = []

        # === [Energy-layer range restriction] member variables ===
        self.energy_min_allowed = None
        self.energy_max_allowed = None
        self.allowed_energy_layer_mask = None        # layer summary: shape=[num_layers], True=allowed
        self.forbidden_energy_spot_mask = None       # global spot frozen mask: shape=[S_global], True=forbidden
        self.allowed_energy_spot_mask = None          # global spot allow mask: ~forbidden

        # Robust mode state
        self.robust_mode = False
        self.robust_scenario_paths = []
        self.robust_scenario_metadata = []
        self.robust_summary = None
        self.nominal_full_dose_fidelity = None

        # Initialize the information-theoretic sparsity module
        self.info_sparsity = None
        if self.spot_beam_info is not None and self.spot_energy_layer is not None:
            try:
                from information_sparsity import InformationSparsity

                # Count the energy layers per beam
                num_energy_layers_per_beam = []
                for b in range(1, self.num_beams + 1):
                    beam_mask = (self.spot_beam_info == b)
                    beam_energy_layers = self.spot_energy_layer[beam_mask]
                    num_layers = len(np.unique(beam_energy_layers))
                    num_energy_layers_per_beam.append(num_layers)

                self.info_sparsity = InformationSparsity(
                    dij=None,
                    spot_beam_info=self.spot_beam_info,
                    spot_energy_layer=self.spot_energy_layer,
                    num_beams=self.num_beams,
                    num_energy_layers_per_beam=np.array(num_energy_layers_per_beam)
                )
                print("Information-theoretic sparsity module initialized")
                print("[Memory] information sparsity initialized in lightweight mode (no full dij)")
            except Exception as e:
                print(f"Information-theoretic sparsity initialization failed: {e}")
                self.info_sparsity = None

        # 3. Initialize the dynamic-direction time regularizer (document §4)
        self.time_regularizer = None
        self.paper_mode = True
        self.gamma_binary_current = 0.0
        self.gamma_binary_max = 0.0
        self.lr_u = 0.0
        self.physical_mu_active_threshold = 0.02  # physical activity threshold on the per-fraction MU basis
        if self.spot_energies is not None and self.beam_stats is not None:
            self.time_regularizer = DynamicDirectionTimeRegularizer(
                spot_beam_info=self.spot_beam_info,
                spot_energy_layer=self.spot_energy_layer,
                spot_energies=self.spot_energies,
                num_beams=self.num_beams,
                beam_stats=self.beam_stats,
                gantry_angles=self.gantry_angles,
                alpha_sigmoid=65.0,
                epsilon_active=0.20,
                beta_softplus=10.0,
                omega_gantry=6.0,
                gamma=0.0,
            )
            self._sync_time_regularizer_delivery_model()
            print("Dynamic-direction time regularizer initialized")
        else:
            self.time_regularizer = None
        # Unified statistics/activity threshold (based on raw weights w)
        self.spot_active_threshold = 1e-6
        self.layer_abs_threshold = 1e-4
        self.layer_rel_threshold = 1e-3

        print("=== Initialization complete ===\n")


    # ================================================================
    # [Energy-layer range restriction] generate the invalid-spot mask by layer
    # ================================================================

    def setup_optimization_config(
        self, 
        d_pres: float, 
        target_constraints: dict,
        oar_constraints: list,
        lambda_dose: float = 1e-5,
        lambda_info: float = 1.0,
        lambda_layer: float = 100.0,   # layer sparsity weight (new scheme)
        lambda_cp: float = 1.0,         # control-point sparsity weight (new scheme)
        lambda_spot: float = 0.005,     # spot sparsity weight (new scheme)
        lambda_group_lasso: float = 0.0,  # Group Lasso layer sparsity weight
        lambda_time: float = 0.0,       # time weight (new scheme)
        lambda_sparse: float = 1.0,     # backward compatibility
        lambda_cpsparse: float = 1.0,   # backward compatibility
        lambda_spot_sparse: float = 0.0, # backward compatibility
        lambda_intra: float = 1.0,      # intra-beam cost weight
        lambda_inter: float = 0.0,      # inter-beam cost weight
        gamma_time: float = 0.0,
        gamma_binary_max: float = 0.0,  # maximum binarization penalty weight (document §4.4)
        lr_u: float = 1e-3,             # direction-field u learning rate
    ):
        """
        Set optimization parameters (generic version).

        Parameters
        ----------
        d_pres: prescription dose
        target_constraints: target constraint dictionary
                            e.g. {'d_max': 59.4, 'lambda_min': 1500, 'lambda_max': 1500}
        oar_constraints: OAR constraint list
                         e.g. [
                            {'name': 'BrainStem', 'd_max': 54, 'lambda_max': 1500},
                            {'name': 'OpticNerve_L', 'd_max': 54, 'lambda_max': 700}
                         ]
        """
        # 1. Set the target configuration
        self.target_config = {
            'indices': self.target_indices,
            'd_pres': d_pres,
            'p_min': 2.0,
            'p_max': 2.0
        }
        # Merge the target constraints passed by the user
        self.target_config.update(target_constraints)

        # 2. Set the OAR configuration
        self.oar_configs = []
        for constraint in oar_constraints:
            requested_name = constraint['name']
            matched_name, match_reason = resolve_structure_name(requested_name, self.oar_indices)
            
            # Check whether this OAR exists in the data
            if matched_name is None:
                print(f"Warning: OAR '{requested_name}' listed in the configuration was not found in the .mat file; skipping.")
                continue

            if match_reason == 'normalized' and matched_name != requested_name:
                print(
                    f"OAR name auto-matched: '{requested_name}' in the configuration "
                    f"will use '{matched_name}' from the .mat file."
                )

            # Build the configuration dictionary
            config = constraint.copy()
            config['name'] = matched_name
            config['requested_name'] = requested_name
            config['indices'] = self.oar_indices[matched_name] # fill indices automatically

            # Set default p values
            if 'p_max' not in config: config['p_max'] = 2.0
            if 'p_mean' not in config: config['p_mean'] = 2.0

            if 'd_max' in config and 'lambda_max' not in config:
                config['lambda_max'] = 5000.0
            if 'd_mean' in config and 'lambda_mean' not in config:
                config['lambda_mean'] = 2000.0
            
            self.oar_configs.append(config)

        all_idx = [self.target_config['indices']] + [cfg['indices'] for cfg in self.oar_configs]
        union_idx = np.unique(np.concatenate(all_idx)).astype(np.int64)
        self.dose_fidelity.restrict_to_voxels(union_idx, V_global=self.V)
        self._release_nominal_full_after_roi_restrict()
            
        # Save regularization weights (new scheme)
        self.lambda_dose = lambda_dose
        self.lambda_info = lambda_info
        self.lambda_layer = lambda_layer      # layer sparsity weight
        self.lambda_cp = lambda_cp            # control-point sparsity weight
        self.lambda_spot = lambda_spot        # spot sparsity weight
        self.lambda_time = lambda_time        # time weight
        self.lambda_group_lasso = lambda_group_lasso  # Group Lasso layer sparsity weight

        # Backward-compatible weights
        self.lambda_sparse = lambda_sparse
        self.lambda_cpsparse = lambda_cpsparse
        self.lambda_spot_sparse = lambda_spot_sparse
        self.lambda_intra = lambda_intra
        self.lambda_inter = lambda_inter
        self.gamma_time = float(gamma_time)
        self.gamma_binary_max = float(gamma_binary_max)
        self.gamma_binary_current = 0.0
        self.lr_u = float(lr_u)

        # Internal effective weights (do not overwrite the user-configured baseline weights)
        self.lambda_info_eff = float(self.lambda_info)
        self.lambda_time_eff = float(self.lambda_time)

        if self.time_regularizer is not None:
            self.time_regularizer.update_gamma(self.gamma_time)
        
        print(f"Configuration updated: 1 target, {len(self.oar_configs)} OAR(s)")

        if lambda_sparse > 0 or lambda_cpsparse > 0 :
            print("\nRegularization weights:")
            print(f"  λ_dose   = {lambda_dose}")
            print(f"  λ_info   = {lambda_info}")
            print(f"  λ_layer  = {lambda_layer} (Layer Sparsity)")
            print(f"  λ_cp     = {lambda_cp} (Beam Sparsity)")
            print(f"  λ_spot   = {lambda_spot} (Spot Sparsity)")
            print(f"  λ_gl     = {lambda_group_lasso} (Group Lasso Layer)")
            print(f"  λ_time   = {lambda_time} (Time Regularization)")
            print(f"  λ_intra  = {lambda_intra} (intra-beam weight)")
            print(f"  λ_inter  = {lambda_inter} (inter-beam weight)")
            print(f"  γ_time   = {self.gamma_time} (time budget parameter)")
            print(f"  γ_binary = {gamma_binary_max} (maximum binarization penalty)")
            print(f"  lr_u     = {lr_u} (direction-field learning rate)")
        # === Print the current optimization configuration ===
        print(f"\n=== Optimization configuration ===")
        print(f"  Target prescription dose: {self.target_config['d_pres']} Gy")

        # Read from the dictionary safely to avoid NameError
        if 'd_max' in self.target_config:
            print(f"  Target maximum dose: {self.target_config['d_max']} Gy")
        if 'hotspot_max' in self.target_config:
            hotspot_alpha_pct = 100.0 * float(self.target_config.get('hotspot_alpha', 0.01))
            print(
                f"  Target hotspot tail: hottest {hotspot_alpha_pct:.1f}% mean <= "
                f"{self.target_config['hotspot_max']} Gy"
            )
            
        
        print(f"\n  Configured OARs ({len(self.oar_configs)}):")
        for oar in self.oar_configs:
            name = oar.get('name', 'unknown')
            requested_name = oar.get('requested_name', name)
            limits = []
            if 'd_max' in oar: limits.append(f"Dmax={oar['d_max']}")
            if 'd_mean' in oar: limits.append(f"Dmean={oar['d_mean']}")
            if requested_name != name:
                print(f"    - {name} (from '{requested_name}'): {', '.join(limits)}")
            else:
                print(f"    - {name}: {', '.join(limits)}")
        
    
    def setup_expected_robust_optimization(self, robust_mat_paths, scenario_weights=None):
        """
        Build the expected robust dose fidelity (1 nominal + N robust).
        Constraint: per-scenario full -> restrict -> release full.
        """
        if self.target_config is None:
            raise RuntimeError("Call setup_optimization_config() first to establish the union restriction")

        if not hasattr(self.dose_fidelity, 'union_indices') or self.dose_fidelity.union_indices is None:
            raise RuntimeError("The current dose_fidelity has not been restricted to the union, so robust cannot be built")

        robust_paths = list(robust_mat_paths or [])
        if len(robust_paths) == 0:
            raise ValueError("robust_mat_paths cannot be empty (at least 1 robust scenario is required)")

        if len(robust_paths) != 8:
            print(f"Warning: {len(robust_paths)} robust scenarios, not the expected 8 (continuing with the provided count)")

        union_idx = self.dose_fidelity.union_indices

        robust_df = build_expected_robust_dose_fidelity(
            nominal_mat_path=self.mat_file_path,
            robust_mat_paths=robust_paths,
            union_indices=union_idx,
            V_global=self.V,
            scenario_weights=scenario_weights,
            release_full_after_restrict=True,
            expected_s_global=self.S_global,
            expected_spot_beam_info=self.spot_beam_info,
            expected_spot_energy_layer=self.spot_energy_layer,
        )

        self.dose_fidelity = robust_df
        self.robust_mode = True
        self.robust_scenario_paths = robust_paths
        self._record_robust_scenario_metadata(robust_paths, robust_df)
        self.nominal_full_dose_fidelity = None

        self._release_nominal_full_after_robust_setup()

        print("Expected robust dose fidelity enabled")
        print(f"   Total scenarios: {len(robust_df.get_scenario_names())} (nominal + robust)")

def _run_case_in_current_dir(case_id: str):
    # Prescription and runtime switches are centralized here; the data root is
    # determined by HEST_MAT_DATA_DIR or data/mat_data inside the project.
    D_PRES = 54
    NUM_FRACTIONS = 27
    RELATIVE_ITERATE_TOL = 5e-7
    ENABLE_EXPECTED_ROBUST = True
    CASE_LABEL = case_label(case_id)
    NOMINAL_MAT_PATH = str(nominal_mat_path_for_case(case_id))
    TARGET_NAME = 'CTV'
    ROBUST_MAT_PATHS = (
        robust_mat_paths_for_case(case_id)
        if ENABLE_EXPECTED_ROBUST
        else []
    )
    ROBUST_SCENARIO_WEIGHTS = None
    OUTPUT_DIR = Path.cwd()

    if not Path(NOMINAL_MAT_PATH).exists():
        raise FileNotFoundError(f"Nominal MAT not found: {NOMINAL_MAT_PATH}")

    ENERGY_MIN_ALLOWED = 70.19
    ENERGY_MAX_ALLOWED = 226.09

    base_oar_constraints = oar_constraints_for_case(NOMINAL_MAT_PATH)

    target_constraints = {
        'd_max': D_PRES * 1.10,
        'lambda_min': 1500.0,
        'lambda_max': 1500.0,
        'p_max': 2.0,
    }

    setup_regularization_weights = {
        'lambda_dose': 90000.0,
        'lambda_info': 1.0,
        'lambda_layer': 2000.0,
        'lambda_cp': 0.0,
        'lambda_spot': 0.0,
        'lambda_group_lasso': 0.0,
        'lambda_time': 0.0,
        'lambda_intra': 10.0,
        'lambda_inter': 1.5,
        'gamma_binary_max': 0.0,
        'lr_u': 0.0,
    }

    multi_phase_config = {
        'phase1_iters': 250,
        'phase1_min_iter': 150,
        'phase2_max_iter': 450,
        'phase2_min_iter': 250,
        'time_update_interval': 30,
        'phase1_checkpoint': {
            'path': str(phase1_checkpoint_path_for_case(case_id)),
            'save': True,
            'reuse': True,
        },
        'phase2_checkpoint': {
            'path': str(phase2_checkpoint_path_for_case(case_id)),
            'save': True,
            # Reuse a compatible Phase 2 checkpoint when present; otherwise
            # fall back to Phase 1 reuse or a complete Phase 1/2 run.
            'reuse': True,
        },
        'phase1': {
            'lambda_dose': 90000.0,
            'lambda_info': 1.0,
            'lambda_layer': 1.0,
            'lambda_cp': 0.0,
            'lambda_spot': 0.0,
            'lambda_gl': 0.0,
            'lambda_time': 0.0,
        },
        'phase2': {
            'lambda_dose': 85000.0,
            'lambda_info': 1.0,
            'lambda_layer': 25000.0,
            'lambda_cp': 50000.0,
            'lambda_spot': 20.0,
            'lambda_gl': 0.0005,
            'lambda_time': 10.0,
            'target_layers_per_beam': 3,
            'beam_layer_beta': 0.2,
            'support_check_interval': 2,
            'proxy_trigger_start_layers': 75,
            'proxy_trigger_step_layers': 1,
            'hard_stop_layers': 55,
            'candidate_keep_topk': 0,
            'proxy_score_tolerance': 0.005,
            'proxy_d95_floor': 53.8,
            'target_dmax_violation_max': 0.03,
            'oar_violation_max': 0.0,
            'prefer_lower_elst': True,
        },
        'phase3': {
            'lambda_dose': 85000.0,
            'lambda_info': 0.0,
            'lambda_cp': 0.0,
            'lambda_spot': 0.0,
            'lambda_layer': 0.0,
            'lambda_group_lasso': 0.0,
            'lambda_time': 0.0,
            'max_iter': 400,
            'min_iter': 80,
            'step_init': 5e-5,
        }
    }
    phase12_max_iter = (
        multi_phase_config['phase1_iters'] + multi_phase_config['phase2_max_iter']
    )

    sys.stdout = Logger('optimization_result_stage3_mu_projection.txt')
    print("HEST Stage 3 in-loop minimum-MU projection enabled")
    print(f"Current case: {CASE_LABEL}")
    print(f"Output directory: {Path.cwd()}")
    print(f"Nominal Dij: {NOMINAL_MAT_PATH}")
    print(f"Robust optimization: {'ENABLED' if ENABLE_EXPECTED_ROBUST else 'DISABLED'}")
    print(f"Robust Dij dir: {Path(ROBUST_MAT_PATHS[0]).parent if ROBUST_MAT_PATHS else 'N/A'}")
    print(f"OAR constraints: {[item['name'] for item in base_oar_constraints]}")

    optimizer = ProtonArcOptimizer(
        NOMINAL_MAT_PATH,
        target_name=TARGET_NAME,
        target_dose=D_PRES,
    )
    # Dij is a linear physical-dose influence matrix. Use the fractionation
    # prescribed by the paper instead of the source MAT plan metadata.
    optimizer.num_fractions = NUM_FRACTIONS
    print(f"Paper fractionation override: {D_PRES} Gy in {optimizer.num_fractions} fractions")

    optimizer.set_allowed_energy_layer_range(
        ENERGY_MIN_ALLOWED,
        ENERGY_MAX_ALLOWED
    )

    optimizer.load_machine_bdl_protons_mu(MACHINE_BDL_PATH)
    optimizer.build_machine_protons_per_mu_per_spot()

    optimizer.setup_optimization_config(
        d_pres=D_PRES,
        target_constraints=target_constraints,
        oar_constraints=base_oar_constraints,
        **setup_regularization_weights,
    )

    w_init = np.ones(optimizer.S_global) * 0.1

    print("\n" + "="*60)
    print("Three-stage optimization - dose-first + adaptive sparsification")
    print("="*60)
    print(f"  Target: D95 >= {D_PRES:.1f} Gy")
    print(f"  Phase 1: iter 1-{multi_phase_config['phase1_iters']} (dose-first + weak sparsity)")
    print(f"  Phase 2: iter {multi_phase_config['phase1_iters'] + 1}-{phase12_max_iter} (support-candidate sparsification)")
    print("="*60)

    res_opt = optimizer.optimize_fista(
        w_init=w_init,
        lambda_l1=0.0,
        max_iter=phase12_max_iter,
        min_iter=multi_phase_config['phase2_min_iter'],
        step_init=1e-4,
        bt_eta=1.5,
        tol=RELATIVE_ITERATE_TOL,
        verbose=True,
        adaptive_enabled=False,
        target_d95_ratio=1.0,
        d_pres=D_PRES,
        use_fixed_step=False,
        phase_config=multi_phase_config,
        energy_forbidden_mask=optimizer.forbidden_energy_spot_mask,
        enable_expected_robust=False,
    )

    phase12_dose_loss_history = list(optimizer.dose_loss_history)
    phase12_info_loss_history = list(optimizer.info_loss_history)
    phase12_time_loss_history = list(optimizer.time_loss_history)

    w_current = res_opt['w_opt']
    selected_proxy_d95 = res_opt.get('phase2_selected_proxy_d95')
    selected_proxy_d95_text = f"{selected_proxy_d95:.2f} Gy" if selected_proxy_d95 is not None else "N/A"
    selected_proxy_target_dmax = res_opt.get('phase2_selected_proxy_target_dmax')
    selected_proxy_target_dmax_violation = res_opt.get(
        'phase2_selected_proxy_target_dmax_violation'
    )
    if selected_proxy_target_dmax is not None and selected_proxy_target_dmax_violation is not None:
        selected_proxy_target_dmax_text = (
            f"{selected_proxy_target_dmax:.2f} Gy (+{selected_proxy_target_dmax_violation:.4f})"
        )
    else:
        selected_proxy_target_dmax_text = "N/A"
    selected_candidate_score = res_opt.get('phase2_selected_candidate_score')
    selected_candidate_score_text = (
        f"{selected_candidate_score:.3f}" if selected_candidate_score is not None else "N/A"
    )
    print(f"\nFirst two stages complete; new Phase2 candidate selection logic used")
    print(f"  Iterations = {res_opt['nit']}")
    print(f"  Selected iteration = {res_opt.get('phase2_selected_iter')}")
    print(f"  Selected kept layers = {res_opt.get('phase2_selected_kept_layers')}")
    print(f"  Selected proxy D95 = {selected_proxy_d95_text}")
    print(f"  Selected proxy CTV Dmax = {selected_proxy_target_dmax_text}")
    print(f"  Selected proxy score = {selected_candidate_score_text}")
    print(f"  Phase2 candidate count = {res_opt.get('phase2_candidate_count')}")
    if res_opt.get('phase2_hard_stop_triggered', False):
        print(
            f"  Phase2 hard-stop: iter={res_opt.get('phase2_hard_stop_iter')}, "
            f"kept_layers={res_opt.get('phase2_hard_stop_layers')}"
        )

    # Evaluate the optimization result
    dose_results = optimizer.evaluate_dose_distribution(w_current)
    current_d95 = dose_results['results']['Target']['D95']
    print(f"  Current D95: {current_d95:.2f} Gy (target: {D_PRES:.2f} Gy)")


    # ============================================================
    # Phase 3: dose compensation (freeze by energy-layer support;
    # only compensate spots within kept layers)
    # ============================================================
    p3_cfg = multi_phase_config.get('phase3', {})
    fixed_zero_mask, kept_layer_count, frozen_layer_count = optimizer.build_layer_support_fixed_zero_mask(
        w_current,
    )
    kept_spots = int(np.sum(~fixed_zero_mask))
    frozen_spots = int(np.sum(fixed_zero_mask))
    avg_spots_per_kept_layer = kept_spots / max(kept_layer_count, 1)
    print("\nPhase 3 dose compensation (frozen Phase 2 sparsified energy layers)")
    print(f"  Kept energy layers = {kept_layer_count}")
    print(f"  Frozen energy layers = {frozen_layer_count}")
    print(f"  Kept spots = {kept_spots}")
    print(f"  Frozen spots = {frozen_spots}")
    print(f"  Average spots per kept layer = {avg_spots_per_kept_layer:.2f}")

    optimizer.lambda_dose = p3_cfg.get('lambda_dose', 110000.0)
    optimizer.lambda_info = p3_cfg.get('lambda_info', 0.0)
    optimizer.lambda_layer = p3_cfg.get('lambda_layer', 500.0)
    optimizer.lambda_cp = p3_cfg.get('lambda_cp', 0.0)
    optimizer.lambda_spot = p3_cfg.get('lambda_spot', 0.0)
    optimizer.lambda_group_lasso = p3_cfg.get('lambda_group_lasso', 0.0)
    optimizer.lambda_time = p3_cfg.get('lambda_time', 0.0)

    res_phase3 = optimizer.optimize_fista(
        w_init=w_current,
        lambda_l1=0.0,
        max_iter=p3_cfg.get('max_iter', 400),
        min_iter=p3_cfg.get('min_iter', 80),
        step_init=p3_cfg.get('step_init', 5e-5),
        bt_eta=1.5,
        tol=RELATIVE_ITERATE_TOL,
        verbose=True,
        adaptive_enabled=False,
        target_d95_ratio=1.0,
        d_pres=D_PRES,
        use_fixed_step=False,
        phase_config=None,
        fixed_zero_mask=fixed_zero_mask,
        energy_forbidden_mask=optimizer.forbidden_energy_spot_mask,
        enable_expected_robust=ENABLE_EXPECTED_ROBUST,
        reduce_active_spots_for_robust=ENABLE_EXPECTED_ROBUST,
        robust_mat_paths=ROBUST_MAT_PATHS,
        scenario_weights=ROBUST_SCENARIO_WEIGHTS,
        minimum_mu_projection=True,
        minimum_mu_per_fraction=optimizer.physical_mu_active_threshold,
    )

    phase3_dose_loss_history = list(optimizer.dose_loss_history)
    phase3_info_loss_history = list(optimizer.info_loss_history)
    phase3_time_loss_history = list(optimizer.time_loss_history)

    full_dose_loss_history = phase12_dose_loss_history + phase3_dose_loss_history
    full_info_loss_history = phase12_info_loss_history + phase3_info_loss_history
    full_time_loss_history = phase12_time_loss_history + phase3_time_loss_history
    optimizer.dose_loss_history = full_dose_loss_history
    optimizer.info_loss_history = full_info_loss_history
    optimizer.time_loss_history = full_time_loss_history

    save_stage_convergence_figures(
        phase12_dose_losses=phase12_dose_loss_history,
        phase12_sparse_losses=phase12_info_loss_history,
        phase12_time_losses=phase12_time_loss_history,
        phase3_dose_losses=phase3_dose_loss_history,
        phase3_sparse_losses=phase3_info_loss_history,
        phase3_time_losses=phase3_time_loss_history,
        phase1_iters=multi_phase_config['phase1_iters'],
        output_dir=Path.cwd(),
        phase12_final_iter=res_opt.get('nit'),
        save_figures=SAVE_CONVERGENCE_FIGURES,
    )

    w_current = res_phase3['w_opt']
    phase3_dose_results = optimizer.evaluate_dose_distribution(w_current)
    phase3_d95 = phase3_dose_results['results']['Target']['D95']
    print(f"  Phase3 D95: {phase3_d95:.2f} Gy (target: {D_PRES:.2f} Gy)")

    final_plan = finalize_plan_after_mu_truncation(
        optimizer,
        w_current,
        prescription_dose=D_PRES,
        threshold_mu=optimizer.physical_mu_active_threshold,
        output_path=None,
    )
    res_stage3 = {'w_opt': final_plan['w_full_course_final']}
    w_final = final_plan['w_per_fraction_final']

    # All reported nominal and robust metrics use the truncated, normalized plan.
    if getattr(optimizer, 'robust_mode', False):
        optimizer.evaluate_robust_distribution(res_stage3['w_opt'])
        optimizer.ensure_nominal_full_available()

    eval_final = optimizer.evaluate_dose_distribution(res_stage3['w_opt'])
    final_d95 = eval_final['results']['Target']['D95']
    print(f"\nFinal plan D95: {final_d95:.2f} Gy")
    optimizer.print_evaluation(eval_final)
    optimizer.print_target_volume()

    print("\nOptimization complete!")


    # ---------------------------------------------------------
    # 3. Final evaluation and saving
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("Full-pipeline optimization complete")
    print("="*60)
    
    eval_results = optimizer.evaluate_dose_distribution(res_stage3['w_opt'])
    optimizer.print_evaluation(eval_results)
    w_eval = res_stage3['w_opt']
    optimizer.print_beam_energy_statistics(w=w_eval, threshold=1e-6)
    
    if optimizer.info_sparsity is not None:
        optimizer.print_sparsity_evaluation(w_eval, threshold=1e-6)
        
    optimizer.save_results(w_final, 'optimized_results_fast_adaptive.mat', full_course_w=res_stage3['w_opt'])

    if getattr(optimizer, 'robust_mode', False):
        optimizer.release_robust_restricted_dij()
        if optimizer.nominal_full_dose_fidelity is not None:
            optimizer.dose_fidelity = optimizer.nominal_full_dose_fidelity
    
    vis = Visualizer(
        spot_energies=optimizer.spot_energies,
        spot_beam_info=optimizer.spot_beam_info,
        spot_energy_layer=optimizer.spot_energy_layer,
        beam_stats=optimizer.beam_stats
    )

    mu_final = optimizer._weights_to_fraction_mu(res_stage3['w_opt'])

    vis.plot_spot_energy_stem(w_opt=mu_final, save_path='final_spot_energy.png')
    vis.print_layer_energies(w_final, time_regularizer=optimizer.time_regularizer)  # keep weights: internal logic includes weight share
    vis.plot_energy_layer_mu(w_opt=mu_final, save_path='final_energy_layers.png')
    
    if SAVE_FINAL_LOSS_HISTORY_FIGURE:
        vis.plot_loss_curves(
            dose_losses=full_dose_loss_history,
            info_losses=full_info_loss_history,
            seq_losses=full_time_loss_history,
            save_path='final_loss_history.png'
        )
    
    if optimizer.time_regularizer is not None and optimizer.gantry_angles is not None:
        print("\n>>> Computing BDT (Beam Delivery Time, per-fraction MU basis)...")

        bdt_after = optimizer.time_regularizer.calculate_physical_bdt(mu_final, optimizer.gantry_angles)

        print(f"  Post-optimization BDT (per fraction, energy-only): {float(bdt_after['BDT']):.2f} s")
        print(f"  Component comparison (After): ELST_energy_only={float(bdt_after['ELST']):.2f}s, T_spot={float(bdt_after['T_spot']):.2f}s, T_drill={float(bdt_after['T_drill']):.2f}s")
        if 'gantry_rotation_time' in bdt_after:
            print(f"  Diagnostic info: gantry_rotation_time={float(bdt_after['gantry_rotation_time']):.2f}s (not included in BDT)")
        
        for k in bdt_after:
            if hasattr(bdt_after[k], 'item'):
                bdt_after[k] = bdt_after[k].item()
        
        
        vis.plot_direction_sector_chart(mu_final, optimizer.gantry_angles, save_path='direction_sector_chart.png')
    
    
    print("\n>>> Generating combined visualization (Energy Polar + Dose Distribution)...")
    try:
        import h5py as h5
        with h5.File(optimizer.mat_file_path, 'r') as f_mat:
            ct_ref = f_mat['ct']['cubeHU'][0, 0]
            ct_cube = np.array(f_mat[ct_ref])  # [z, y, x]
            cube_dim_arr = np.array(f_mat['ct']['cubeDim'][()]).ravel()  # [x, y, z]
            
            # If the input still carries the legacy Heart contour, load it as an optional reference structure.
            heart_indices = None
            if 'idx_Heart' in f_mat:
                heart_indices = np.array(f_mat['idx_Heart'][()]).ravel().astype(int) - 1
        
        # Compute the final nominal full-grid dose; the current optimization engine may retain only ROI rows.
        nominal_full_engine = optimizer.ensure_nominal_full_available()
        dose_final = nominal_full_engine.compute_dose_full(res_stage3['w_opt'])
        
        vis.plot_energy_dose_combined(
            w_opt=mu_final,
            gantry_angles=optimizer.gantry_angles,
            dose_vector=dose_final,
            ct_cube=ct_cube,
            cube_dim=tuple(cube_dim_arr),
            target_indices=optimizer.target_indices,
            heart_indices=heart_indices,
            d_pres=D_PRES,
            save_path='energy_dose_combined.png',
            threshold=1e-6
        )
    except Exception as e:
        print(f"  Combined figure generation failed: {e}")
    
    return optimizer, w_final


def run_case(case_id: str):
    output_dir = output_dir_for_case(case_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_cwd = Path.cwd()
    original_stdout = sys.stdout
    try:
        os.chdir(output_dir)
        return _run_case_in_current_dir(case_id)
    finally:
        current_stdout = sys.stdout
        sys.stdout = original_stdout
        if isinstance(current_stdout, Logger):
            current_stdout.log.close()
        os.chdir(original_cwd)
        gc.collect()


def main():
    if not CASE_IDS:
        raise ValueError("CASE_IDS is empty; fill in the anonymous case IDs at the top of main_ALL_stage3_mu_projection.py.")

    for idx, case_id in enumerate(CASE_IDS, start=1):
        label = case_label(case_id)
        print(f"\n{'='*72}")
        print(f"Running case {idx}/{len(CASE_IDS)}: {label}")
        print(f"Output: {output_dir_for_case(case_id)}")
        print(f"{'='*72}")
        try:
            run_case(case_id)
            print(f"Case finished: {label}")
        except Exception as exc:
            print(f"Case failed: {label}: {exc}")
            raise

if __name__ == "__main__":
    main()
