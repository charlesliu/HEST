from __future__ import annotations

"""
FISTA optimization mixin for the proton arc optimizer.

This module contains the active optimization loop and objective evaluation
helpers.  The concrete optimizer class in the main entry module provides data
loading, dose model setup, sparsity structures, time regularizer, robust
scenario setup, evaluation, and result saving.
"""

import numpy as np
from pathlib import Path

from dose_fidelity import (
    ExpectedRobustDoseFidelity,
    ReducedExpectedRobustDoseFidelity,
    build_expected_robust_dose_fidelity_active_subset,
)


class AdaptiveFISTAOptimizer:
    """Mixin implementing the active FISTA optimization path."""

    def _build_full_course_min_mu_thresholds(
        self,
        minimum_mu_per_fraction: float,
        fixed_zero_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert a per-fraction minimum MU to spot-specific full-course weights.

        The optimized variables are full-course particle weights.  Because the
        machine Protons/MU value depends on energy, the corresponding lower
        bound is spot specific:

            tau_s = minimum_mu_per_fraction * num_fractions
                    * protons_per_mu_s / 1e6.
        """
        minimum_mu = float(minimum_mu_per_fraction)
        if not np.isfinite(minimum_mu) or minimum_mu <= 0.0:
            raise ValueError(
                "minimum_mu_per_fraction must be finite and strictly positive"
            )

        ppm = np.asarray(
            self._get_current_spot_protons_per_mu(), dtype=float
        ).ravel()
        if ppm.size != int(self.S_global):
            raise ValueError(
                f"Protons/MU length mismatch: {ppm.size} vs S_global={self.S_global}"
            )

        locked = np.zeros(int(self.S_global), dtype=bool)
        if fixed_zero_mask is not None:
            locked = np.asarray(fixed_zero_mask, dtype=bool).ravel()
            if locked.size != int(self.S_global):
                raise ValueError(
                    f"fixed_zero_mask length mismatch: {locked.size} vs {self.S_global}"
                )

        invalid_unlocked = (~locked) & (~np.isfinite(ppm) | (ppm <= 0.0))
        if np.any(invalid_unlocked):
            raise ValueError(
                "Stage 3 MU projection requires finite positive Protons/MU "
                f"for every unlocked spot; invalid count={int(np.sum(invalid_unlocked))}."
            )

        tau = np.zeros(int(self.S_global), dtype=float)
        valid = np.isfinite(ppm) & (ppm > 0.0)
        tau[valid] = (
            minimum_mu
            * float(max(1, self.num_fractions))
            * ppm[valid]
            / 1e6
        )
        return tau

    @staticmethod
    def _project_minimum_mu_set(
        values: np.ndarray,
        thresholds: np.ndarray,
        fixed_zero_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Euclidean projection onto the product set {0} union [tau_s, inf).

        For a nonnegative trial value v_s, values below tau_s/2 project to
        zero, values from tau_s/2 to tau_s project to tau_s, and values above
        tau_s remain unchanged.  At the tie v_s=tau_s/2, tau_s is selected
        deterministically.
        """
        projected = np.maximum(np.asarray(values, dtype=float).ravel(), 0.0)
        tau = np.asarray(thresholds, dtype=float).ravel()
        if projected.size != tau.size:
            raise ValueError(
                f"Projection size mismatch: values={projected.size}, tau={tau.size}"
            )

        locked = np.zeros(projected.size, dtype=bool)
        if fixed_zero_mask is not None:
            locked = np.asarray(fixed_zero_mask, dtype=bool).ravel()
            if locked.size != projected.size:
                raise ValueError(
                    f"Projection mask mismatch: mask={locked.size}, values={projected.size}"
                )
            projected[locked] = 0.0

        eligible = (~locked) & (tau > 0.0)
        to_zero = eligible & (projected > 0.0) & (projected < 0.5 * tau)
        to_floor = eligible & (projected >= 0.5 * tau) & (projected < tau)
        projected[to_zero] = 0.0
        projected[to_floor] = tau[to_floor]

        positive = projected > 0.0
        infeasible = eligible & positive & (projected < tau)
        if np.any(infeasible):
            raise RuntimeError("Minimum-MU projection produced an infeasible spot")

        return projected, {
            'projected_to_zero': int(np.sum(to_zero)),
            'projected_to_floor': int(np.sum(to_floor)),
            'positive_spots': int(np.sum(positive)),
        }

    def _load_phase1_checkpoint(
        self,
        path: str | Path,
        expected_size: int,
    ) -> dict | None:
        """Load a Phase 1 checkpoint using only the saved spot weights."""
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            return None

        data = np.load(ckpt_path, allow_pickle=True)
        w = np.asarray(data["w"], dtype=float).ravel()
        if w.size != int(expected_size):
            raise ValueError(
                f"Phase1 checkpoint size mismatch: {w.size} vs S_global={expected_size}"
            )

        return {
            "path": ckpt_path,
            "w": w,
            "iter": int(np.asarray(data.get("iter", 0)).ravel()[0]),
            "L": float(np.asarray(data.get("L", np.nan)).ravel()[0]),
            "rel_change": float(np.asarray(data.get("rel_change", np.inf)).ravel()[0]),
            "dose_loss_history": np.asarray(data.get("dose_loss_history", []), dtype=float).ravel().tolist(),
            "info_loss_history": np.asarray(data.get("info_loss_history", []), dtype=float).ravel().tolist(),
            "time_loss_history": np.asarray(data.get("time_loss_history", []), dtype=float).ravel().tolist(),
            "d95_history": np.asarray(data.get("d95_history", []), dtype=float).ravel().tolist(),
        }

    def _save_phase1_checkpoint(
        self,
        path: str | Path,
        *,
        w: np.ndarray,
        iter_idx: int,
        L: float,
        rel_change: float,
        phase1_iters: int,
        d_pres: float,
        target_d95_ratio: float,
    ) -> None:
        """Persist the Phase 1 endpoint so later runs can start from Phase 2."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ckpt_path,
            w=np.asarray(w, dtype=float).ravel(),
            iter=np.asarray([int(iter_idx)], dtype=np.int32),
            L=np.asarray([float(L)], dtype=np.float64),
            rel_change=np.asarray([float(rel_change)], dtype=np.float64),
            phase1_iters=np.asarray([int(phase1_iters)], dtype=np.int32),
            d_pres=np.asarray([float(d_pres)], dtype=np.float64),
            target_d95_ratio=np.asarray([float(target_d95_ratio)], dtype=np.float64),
            mat_file_path=np.asarray([str(getattr(self, "mat_file_path", ""))], dtype=object),
            dose_loss_history=np.asarray(self.dose_loss_history, dtype=np.float64),
            info_loss_history=np.asarray(self.info_loss_history, dtype=np.float64),
            time_loss_history=np.asarray(self.time_loss_history, dtype=np.float64),
            d95_history=np.asarray(getattr(self, "d95_history", []), dtype=np.float64),
        )

    def _save_phase2_checkpoint(
        self,
        path: str | Path,
        *,
        w: np.ndarray,
        completed_iter: int,
        selected_candidate: dict | None,
        L: float,
        rel_change: float,
        phase1_iters: int,
        d_pres: float,
        target_d95_ratio: float,
        final_loss: float,
        hard_stop_triggered: bool,
        hard_stop_iter: int | None,
        hard_stop_layers: int | None,
        candidate_count: int,
    ) -> None:
        """Persist the selected Phase 2 solution used to initialize Phase 3."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        candidate = selected_candidate or {}

        def optional_float(key: str) -> float:
            value = candidate.get(key)
            return np.nan if value is None else float(value)

        selected_iter = candidate.get('iter')
        kept_layers = candidate.get('kept_layer_count')
        fixed_zero_mask, derived_kept_layers, frozen_layers = (
            self.build_layer_support_fixed_zero_mask(w)
        )
        if kept_layers is None:
            kept_layers = derived_kept_layers

        np.savez_compressed(
            ckpt_path,
            w=np.asarray(w, dtype=float).ravel(),
            fixed_zero_mask=np.asarray(fixed_zero_mask, dtype=bool).ravel(),
            completed_iter=np.asarray([int(completed_iter)], dtype=np.int32),
            iter=np.asarray(
                [-1 if selected_iter is None else int(selected_iter)], dtype=np.int32
            ),
            selected_iter=np.asarray(
                [-1 if selected_iter is None else int(selected_iter)], dtype=np.int32
            ),
            selected_kept_layers=np.asarray([int(kept_layers)], dtype=np.int32),
            selected_frozen_layers=np.asarray([int(frozen_layers)], dtype=np.int32),
            selected_proxy_d95=np.asarray([optional_float('proxy_d95')], dtype=np.float64),
            selected_proxy_underdose_violation=np.asarray(
                [optional_float('proxy_underdose_violation')], dtype=np.float64
            ),
            selected_proxy_oar_violation=np.asarray(
                [optional_float('proxy_oar_violation')], dtype=np.float64
            ),
            selected_proxy_target_dmax=np.asarray(
                [optional_float('proxy_target_dmax')], dtype=np.float64
            ),
            selected_proxy_target_dmax_violation=np.asarray(
                [optional_float('proxy_target_dmax_violation')], dtype=np.float64
            ),
            selected_proxy_score=np.asarray(
                [optional_float('proxy_score')], dtype=np.float64
            ),
            final_loss=np.asarray([float(final_loss)], dtype=np.float64),
            L=np.asarray([float(L)], dtype=np.float64),
            rel_change=np.asarray([float(rel_change)], dtype=np.float64),
            phase1_iters=np.asarray([int(phase1_iters)], dtype=np.int32),
            d_pres=np.asarray([float(d_pres)], dtype=np.float64),
            target_d95_ratio=np.asarray([float(target_d95_ratio)], dtype=np.float64),
            hard_stop_triggered=np.asarray([bool(hard_stop_triggered)], dtype=bool),
            hard_stop_iter=np.asarray(
                [-1 if hard_stop_iter is None else int(hard_stop_iter)], dtype=np.int32
            ),
            hard_stop_layers=np.asarray(
                [-1 if hard_stop_layers is None else int(hard_stop_layers)], dtype=np.int32
            ),
            candidate_count=np.asarray([int(candidate_count)], dtype=np.int32),
            mat_file_path=np.asarray(
                [str(getattr(self, "mat_file_path", ""))], dtype=object
            ),
            dose_loss_history=np.asarray(self.dose_loss_history, dtype=np.float64),
            info_loss_history=np.asarray(self.info_loss_history, dtype=np.float64),
            time_loss_history=np.asarray(self.time_loss_history, dtype=np.float64),
            d95_history=np.asarray(getattr(self, "d95_history", []), dtype=np.float64),
        )

    def _load_phase2_checkpoint(
        self,
        path: str | Path,
        expected_size: int,
    ) -> dict | None:
        """Load the selected Phase 2 spot weights and saved selection metadata."""
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            return None

        data = np.load(ckpt_path, allow_pickle=True)
        w = np.asarray(data['w'], dtype=float).ravel()
        if w.size != int(expected_size):
            raise ValueError(
                f'Phase2 checkpoint size mismatch: {w.size} vs S_global={expected_size}'
            )

        def optional_float(key: str) -> float | None:
            value = float(np.asarray(data.get(key, np.nan)).ravel()[0])
            return value if np.isfinite(value) else None

        def optional_int(key: str) -> int | None:
            value = int(np.asarray(data.get(key, -1)).ravel()[0])
            return value if value >= 0 else None

        selected_candidate = {
            'iter': optional_int('selected_iter'),
            'w': w.copy(),
            'fixed_zero_mask': np.asarray(
                data.get('fixed_zero_mask', np.zeros(expected_size, dtype=bool)),
                dtype=bool,
            ).ravel(),
            'kept_layer_count': optional_int('selected_kept_layers'),
            'frozen_layer_count': optional_int('selected_frozen_layers'),
            'proxy_d95': optional_float('selected_proxy_d95'),
            'proxy_underdose_violation': optional_float(
                'selected_proxy_underdose_violation'
            ),
            'proxy_oar_violation': optional_float('selected_proxy_oar_violation'),
            'proxy_target_dmax': optional_float('selected_proxy_target_dmax'),
            'proxy_target_dmax_violation': optional_float(
                'selected_proxy_target_dmax_violation'
            ),
            'proxy_score': optional_float('selected_proxy_score'),
            'd_pres': optional_float('d_pres'),
        }

        return {
            'path': ckpt_path,
            'w': w,
            'completed_iter': int(
                np.asarray(data.get('completed_iter', data.get('iter', 0))).ravel()[0]
            ),
            'selected_candidate': selected_candidate,
            'L': float(np.asarray(data.get('L', np.nan)).ravel()[0]),
            'rel_change': float(
                np.asarray(data.get('rel_change', np.inf)).ravel()[0]
            ),
            'final_loss': optional_float('final_loss'),
            'hard_stop_triggered': bool(
                np.asarray(data.get('hard_stop_triggered', False)).ravel()[0]
            ),
            'hard_stop_iter': optional_int('hard_stop_iter'),
            'hard_stop_layers': optional_int('hard_stop_layers'),
            'candidate_count': int(
                np.asarray(data.get('candidate_count', 0)).ravel()[0]
            ),
            'dose_loss_history': np.asarray(
                data.get('dose_loss_history', []), dtype=float
            ).ravel().tolist(),
            'info_loss_history': np.asarray(
                data.get('info_loss_history', []), dtype=float
            ).ravel().tolist(),
            'time_loss_history': np.asarray(
                data.get('time_loss_history', []), dtype=float
            ).ravel().tolist(),
            'd95_history': np.asarray(
                data.get('d95_history', []), dtype=float
            ).ravel().tolist(),
        }

    def build_layer_support_fixed_zero_mask(self, w_current: np.ndarray):
        """
        Build the frozen mask using the Phase 2 layer-activity criterion:
        - Energy layers already sparsified (judged inactive) in Phase 2 remain
          frozen in Phase 3 to prevent them from reviving.

        Returns
        -------
        fixed_zero_mask: shape [S_global], bool
        kept_layer_count
        frozen_layer_count
        """
        w_arr = np.asarray(w_current, dtype=float).ravel()
        if w_arr.size != int(self.S_global):
            raise ValueError(
                f"w_current length mismatch with S_global: {w_arr.size} vs {self.S_global}"
            )

        fixed_zero_mask = np.zeros(int(self.S_global), dtype=bool)
        kept_layer_count = 0
        frozen_layer_count = 0

        beam_ids = np.unique(self.spot_beam_info)
        for beam_id in beam_ids:
            beam_mask = (self.spot_beam_info == beam_id)
            layer_ids = np.unique(self.spot_energy_layer[beam_mask])
            beam_total_weight = float(np.sum(w_arr[beam_mask]))

            for layer_id in layer_ids:
                layer_mask = beam_mask & (self.spot_energy_layer == layer_id)
                if not np.any(layer_mask):
                    continue

                layer_weight = float(np.sum(w_arr[layer_mask]))
                if self._is_active_layer(layer_weight, beam_total_weight):
                    kept_layer_count += 1
                else:
                    fixed_zero_mask[layer_mask] = True
                    frozen_layer_count += 1

        return fixed_zero_mask, kept_layer_count, frozen_layer_count

    def _get_phase2_trigger_level(
        self,
        kept_layer_count: int,
        trigger_start_layers: int = 70,
        trigger_step_layers: int = 3,
    ) -> int:
        """
        Compute the trigger level of the Phase 2 support-candidate.

        Design rule:
        - Triggering starts only when kept_layer_count < trigger_start_layers;
        - Monitoring starts at 70 layers by default, so:
          69/68/67 -> 0
          66/65/64 -> 1
          63/62/61 -> 2
        - A return of -1 means the current layer count has not yet entered the
          candidate trigger window.
        """
        kept_layer_count = int(kept_layer_count)
        trigger_start_layers = max(1, int(trigger_start_layers))
        trigger_step_layers = max(1, int(trigger_step_layers))

        if kept_layer_count >= trigger_start_layers:
            return -1

        return int((trigger_start_layers - 1 - kept_layer_count) // trigger_step_layers)

    def _phase2_candidate_sort_key(self, cand: dict):
        """
        Phase 2 candidate ranking rule (lower is better):
        1. proxy_score
        2. iter (deterministic tie-break only when scores are identical)

        The layer-count window is controlled by proxy_trigger_start_layers and
        hard_stop_layers; within the window, selection no longer prioritizes OAR
        or kept_layer_count, so a small OAR improvement cannot override the
        overall proxy score.
        """
        proxy_score = cand.get('proxy_score', np.inf)
        if proxy_score is None or not np.isfinite(proxy_score):
            proxy_score = np.inf

        iter_idx = cand.get('iter', 10**9)

        return (
            float(proxy_score),
            int(iter_idx),
        )

    def _select_phase2_candidate(
        self,
        candidates: list[dict],
        *,
        proxy_score_tolerance: float = 0.005,
        proxy_d95_floor: float = 53.8,
        target_dmax_violation_max: float = 0.03,
        oar_violation_max: float = 0.0,
        prefer_lower_elst: bool = True,
    ) -> dict:
        """Select a dose-feasible support with a delivery-time tie-break.

        Phase 2 originally ranked candidates by dose proxy alone.  The tuned
        experiment first keeps candidates close to the best dose proxy and
        then prefers the realized ELST surrogate, preventing a small proxy
        difference from selecting a much slower support.
        """
        if not candidates:
            raise ValueError("Phase 2 candidate list is empty")

        def finite_float(cand, key, default=np.inf):
            value = cand.get(key, default)
            try:
                value = float(value)
            except (TypeError, ValueError):
                return float(default)
            return value if np.isfinite(value) else float(default)

        feasible = [
            cand for cand in candidates
            if finite_float(cand, 'proxy_d95', -np.inf) >= float(proxy_d95_floor)
            and finite_float(cand, 'proxy_target_dmax_violation') <= float(target_dmax_violation_max)
            and finite_float(cand, 'proxy_oar_violation') <= float(oar_violation_max)
        ]
        pool = feasible if feasible else list(candidates)
        best_score = min(finite_float(c, 'proxy_score') for c in pool)
        near_best = [
            c for c in pool
            if finite_float(c, 'proxy_score') <= best_score + float(proxy_score_tolerance)
        ]
        if prefer_lower_elst and near_best:
            return min(
                near_best,
                key=lambda c: (
                    finite_float(c, 'proxy_elst'),
                    finite_float(c, 'proxy_score'),
                    int(c.get('iter', 10**9)),
                ),
            )
        return min(pool, key=self._phase2_candidate_sort_key)

    @staticmethod
    def _select_matched_layer_candidate(
        candidates: list[dict],
        *,
        matched_kept_layers: int,
        proxy_d95_floor: float,
    ) -> dict:
        """Select the first dose-feasible candidate at an exact layer budget.

        This mode is reserved for matched-layer mechanism analyses. It removes
        layer-count variation from the comparison without changing the Phase 2
        trajectory. ELST and proxy score are deliberately not tie-breakers.
        """
        target_layers = int(matched_kept_layers)
        exact = [
            cand for cand in candidates
            if int(cand.get('kept_layer_count', -1)) == target_layers
        ]
        feasible = []
        for cand in exact:
            try:
                proxy_d95 = float(cand.get('proxy_d95', -np.inf))
            except (TypeError, ValueError):
                proxy_d95 = -np.inf
            if np.isfinite(proxy_d95) and proxy_d95 >= float(proxy_d95_floor):
                feasible.append(cand)

        if not feasible:
            observed_layers = sorted({
                int(cand.get('kept_layer_count', -1))
                for cand in candidates
                if cand.get('kept_layer_count') is not None
            })
            raise RuntimeError(
                "Matched-layer Phase 2 selection found no candidate with "
                f"kept_layers={target_layers} and proxy_D95>={proxy_d95_floor:g}. "
                f"Observed candidate layer counts: {observed_layers}"
            )

        return min(feasible, key=lambda cand: int(cand.get('iter', 10**9)))

    def evaluate_phase2_candidate_proxy(
        self,
        w_candidate: np.ndarray,
        fixed_zero_mask: np.ndarray,
        d_pres: float,
    ):
        """Evaluate the paper-defined nominal-dose score for one support."""
        w_support = np.maximum(np.asarray(w_candidate, dtype=float).ravel(), 0.0)
        fixed_zero_mask = np.asarray(fixed_zero_mask, dtype=bool).ravel()
        if w_support.size != int(self.S_global):
            raise ValueError(
                f"Phase 2 candidate size mismatch: {w_support.size} vs {self.S_global}"
            )
        if fixed_zero_mask.size != int(self.S_global):
            raise ValueError(
                "Phase 2 support mask size mismatch: "
                f"{fixed_zero_mask.size} vs {self.S_global}"
            )

        # Candidate q is evaluated with every layer outside its support set to zero.
        w_support = w_support.copy()
        w_support[fixed_zero_mask] = 0.0

        target_indices = np.asarray(self.target_indices, dtype=np.int64).ravel()
        if target_indices.size == 0:
            raise ValueError("Phase 2 proxy requires a non-empty CTV index set")

        dose_fidelity = getattr(self, 'dose_fidelity', None)
        if dose_fidelity is None or not hasattr(dose_fidelity, 'compute_dose_subset'):
            raise RuntimeError("Phase 2 proxy requires nominal subset-dose evaluation")

        target_dose = np.asarray(
            dose_fidelity.compute_dose_subset(w_support, target_indices),
            dtype=float,
        ).ravel()
        if target_dose.size == 0 or not np.all(np.isfinite(target_dose)):
            raise RuntimeError("Phase 2 proxy produced an invalid nominal CTV dose")

        d_rx = float(d_pres)
        target_limit = float((getattr(self, 'target_config', {}) or {}).get('d_max', np.nan))
        if not np.isfinite(d_rx) or d_rx <= 0.0:
            raise ValueError(f"Invalid prescription dose for Phase 2 proxy: {d_rx}")
        if not np.isfinite(target_limit) or target_limit <= 0.0:
            raise ValueError(f"Invalid CTV Dmax limit for Phase 2 proxy: {target_limit}")

        proxy_d95 = float(np.percentile(target_dose, 5))
        proxy_target_dmax = float(np.max(target_dose))
        proxy_underdose_violation = max(0.0, (d_rx - proxy_d95) / d_rx)
        proxy_target_dmax_violation = max(
            0.0,
            (proxy_target_dmax - target_limit) / target_limit,
        )

        proxy_oar_violation = 0.0
        proxy_oar_dmax = {}
        for cfg in self.oar_configs:
            if 'd_max' not in cfg:
                continue
            indices = np.asarray(cfg.get('indices', []), dtype=np.int64).ravel()
            if indices.size == 0:
                continue
            oar_limit = float(cfg['d_max'])
            if not np.isfinite(oar_limit) or oar_limit <= 0.0:
                raise ValueError(
                    f"Invalid OAR Dmax limit for Phase 2 proxy: {cfg.get('name', '')}"
                )
            oar_dose = np.asarray(
                dose_fidelity.compute_dose_subset(w_support, indices),
                dtype=float,
            ).ravel()
            if oar_dose.size == 0 or not np.all(np.isfinite(oar_dose)):
                raise RuntimeError(
                    f"Phase 2 proxy produced an invalid dose for {cfg.get('name', 'OAR')}"
                )
            oar_dmax = float(np.max(oar_dose))
            proxy_oar_dmax[str(cfg.get('name', 'OAR'))] = oar_dmax
            proxy_oar_violation += max(0.0, (oar_dmax - oar_limit) / oar_limit)

        # Supplementary Eq. S_proxy: an unweighted sum of normalized violations.
        proxy_score = (
            proxy_underdose_violation
            + proxy_target_dmax_violation
            + proxy_oar_violation
        )
        return {
            'proxy_d95': proxy_d95,
            'proxy_target_dmax': proxy_target_dmax,
            'proxy_underdose_violation': float(proxy_underdose_violation),
            'proxy_target_dmax_violation': float(proxy_target_dmax_violation),
            'proxy_oar_violation': float(proxy_oar_violation),
            'proxy_oar_dmax': proxy_oar_dmax,
            'proxy_score': float(proxy_score),
        }

    def _apply_group_proximal(self, w, step, adaptive_weights=None):
        """
        Adaptive Weighted Group Lasso proximal operator.

        Standard mode (adaptive_weights=None):
          prox(v) = max(1 - λ·step·√n / ||v||_2, 0) · v

        Adaptive mode (adaptive_weights is a dict):
          for each group (b, e), use an adaptive penalty weight:
          penalty_{b,e} = λ_gl / (||w_ref_{b,e}||_2^γ + ε)
          prox(v) = max(1 - penalty_{b,e}·step·√n / ||v||_2, 0) · v

          Groups with large norms in w_ref -> smaller penalty -> kept
          Groups with small norms in w_ref -> larger penalty -> removed

        Parameters
        ----------
        w: weight vector
        step: FISTA step size
        adaptive_weights: dict of adaptive parameters; if not None it must
            contain:
                'ref_norms': dict, key=(b,e), value = L2 norm of the group at
                    the end of Phase 1
                'gamma': float, adaptive exponent (default 1.0)
                'epsilon': float, zero-division guard (default 1e-4)

        Returns
        -------
        The weight vector after proximal projection.
        """
        if self.info_sparsity is None or self.lambda_group_lasso <= 0:
            return w
        
        w_out = w.copy()
        
        for (b, e), indices in self.info_sparsity.beam_energy_indices.items():
            if len(indices) == 0:
                continue
            v = w_out[indices]
            norm_v = np.linalg.norm(v)
            
            if adaptive_weights is not None:
                ref_norm = adaptive_weights['ref_norms'].get((b, e), 0.0)
                gamma = adaptive_weights.get('gamma', 1.0)
                epsilon = adaptive_weights.get('epsilon', 1e-4)
                ref_scale = adaptive_weights.get('ref_scale', 1.0)
                ref_scale = max(float(ref_scale), 1e-8)
                ratio = ref_norm / ref_scale

                # Use the relative norm rather than the absolute norm, so that
                # high-norm groups are not almost "exempt from penalty".
                penalty_factor = 1.0 / (ratio ** gamma + epsilon)
                penalty_factor = np.clip(
                    penalty_factor,
                    adaptive_weights.get('min_penalty_factor', 0.25),
                    adaptive_weights.get('max_penalty_factor', 8.0)
                )
                adaptive_penalty = self.lambda_group_lasso * penalty_factor
                # Apply the per-beam layer-count penalty multiplier.
                beam_mult = adaptive_weights.get('beam_layer_multiplier', {}).get(b, 1.0)
                adaptive_penalty *= beam_mult
                threshold = adaptive_penalty * step * np.sqrt(len(indices))
            else:
                threshold = self.lambda_group_lasso * step * np.sqrt(len(indices))
            
            if norm_v <= threshold:
                w_out[indices] = 0.0
            else:
                w_out[indices] = v * (1.0 - threshold / norm_v)
        
        return w_out

    def _compute_group_ref_norms(self, w):
        """
        Compute the reference L2 norm of each energy-layer group (for adaptive
        Group Lasso).
        """
        ref_norms = {}
        for (b, e), indices in self.info_sparsity.beam_energy_indices.items():
            if len(indices) == 0:
                ref_norms[(b, e)] = 0.0
                continue
            ref_norms[(b, e)] = np.linalg.norm(w[indices])
        return ref_norms

    def optimize_fista(
        self,
        w_init: np.ndarray,
        lambda_l1: float = 0.0,
        max_iter: int = 2000,
        min_iter: int = 50,
        step_init: float = 1e-5,
        bt_eta: float = 2.0,
        tol: float = 1e-6,
        verbose: bool = True,
        adaptive_enabled: bool = True,  # online adaptive toggle
        target_d95_ratio: float = 0.95,  # D95 target ratio
        d_pres: float = 54.0,            # generic fallback; the study entry passes the prescription explicitly
        use_fixed_step: bool = True,     # fixed step size (faster but possibly less stable)
        minimum_mu_projection: bool = False,
        minimum_mu_per_fraction: float = 0.02,
        phase_config: dict = None,       # Phase 1/2 configuration
        fixed_zero_mask: np.ndarray = None,
        energy_forbidden_mask: np.ndarray = None,  # energy-layer forbidden-spot mask
        enable_expected_robust: bool = False,   # whether to switch to expected robust dose fidelity
        robust_mat_paths: list = None,          # robust scenario .mat path list
        scenario_weights: list = None,          # scenario weights (None = equal weights)
        reduce_active_spots_for_robust: bool = False,  # whether to keep active-spot columns only
    ):
        """
        FISTA with In-Loop Adaptive Weight Adjustment

        Parameters
        ----------
        use_fixed_step: whether to use a fixed step size. True skips backtracking
            line search; faster but possibly less stable.
        """
        print(f"FISTA Solver Started. L1 Shrinkage (lambda_l1) = {lambda_l1}")
        if use_fixed_step:
            print(f"   fixed step mode: step = {step_init:.1e} (faster)")
        else:
            print(f"   backtracking line-search mode: step_init = {step_init:.1e}")
        if adaptive_enabled:
            print(f"   online adaptive: target D95 >= {target_d95_ratio * d_pres:.1f} Gy")
        paper_mode = bool(getattr(self, 'paper_mode', False))
        if paper_mode:
            print("   Paper mode: fixed published weights and frozen-surrogate backtracking")

        # ============================================================
        # [Robust switch] Decide whether to switch the dose fidelity based on
        # enable_expected_robust. Executed once at the optimize_fista entry,
        # not repeatedly inside the iteration loop.
        # ============================================================
        if enable_expected_robust:
            if not robust_mat_paths or len(robust_mat_paths) == 0:
                raise ValueError(
                    "robust_mat_paths must be non-empty when enable_expected_robust=True"
                )

            if reduce_active_spots_for_robust:
                # -- Active-spot column reduction mode (Phase 3 only) --
                if fixed_zero_mask is None and energy_forbidden_mask is None:
                    raise ValueError(
                        "fixed_zero_mask or energy_forbidden_mask must be provided "
                        "when reduce_active_spots_for_robust=True"
                    )
                # Safety warning: if the sparsity/time terms are non-zero, warn
                # that this mode is intended for pure dose make-up only.
                non_zero_regs = []
                if getattr(self, 'lambda_info', 0.0) > 0:
                    non_zero_regs.append(f'lambda_info={self.lambda_info}')
                if getattr(self, 'lambda_layer', 0.0) > 0:
                    non_zero_regs.append(f'lambda_layer={self.lambda_layer}')
                if getattr(self, 'lambda_cp', 0.0) > 0:
                    non_zero_regs.append(f'lambda_cp={self.lambda_cp}')
                if getattr(self, 'lambda_spot', 0.0) > 0:
                    non_zero_regs.append(f'lambda_spot={self.lambda_spot}')
                if getattr(self, 'lambda_group_lasso', 0.0) > 0:
                    non_zero_regs.append(f'lambda_group_lasso={self.lambda_group_lasso}')
                if getattr(self, 'lambda_time', 0.0) > 0:
                    non_zero_regs.append(f'lambda_time={self.lambda_time}')
                if non_zero_regs:
                    print(f"   WARNING [Optimize]: reduce_active_spots_for_robust=True "
                          f"but the following regularization terms are non-zero: {', '.join(non_zero_regs)}")
                    print(f"   WARNING: this mode is intended for Phase 3 pure dose make-up only "
                          f"(sparsity/time terms use the global spot structure)")

                if isinstance(self.dose_fidelity, ReducedExpectedRobustDoseFidelity):
                    print(f"   [Optimize] already on ReducedExpectedRobustDoseFidelity; skipping rebuild")
                else:
                    # [Key] compute active_spot_indices from the combined mask
                    _reduce_mask = np.zeros(self.S_global, dtype=bool)
                    if fixed_zero_mask is not None:
                        _reduce_mask |= fixed_zero_mask
                    if energy_forbidden_mask is not None:
                        _reduce_mask |= energy_forbidden_mask
                    active_spot_indices = np.where(~_reduce_mask)[0]
                    print(f"   [Optimize] building active-spot reduced robust dose fidelity ...")
                    print(f"   [Phase3-Reduced] active spots after support + energy-layer filtering: {len(active_spot_indices)} / {self.S_global}")

                    union_idx = self.dose_fidelity.union_indices
                    if union_idx is None:
                        raise RuntimeError("dose_fidelity has no union_indices; call setup_optimization_config first")
                    self._release_old_nominal_restricted_before_phase3_rebuild()

                    self.dose_fidelity = build_expected_robust_dose_fidelity_active_subset(
                        nominal_mat_path=self.mat_file_path,
                        robust_mat_paths=robust_mat_paths,
                        union_indices=union_idx,
                        active_spot_indices=active_spot_indices,
                        V_global=self.V,
                        S_global=self.S_global,
                        scenario_weights=scenario_weights,
                        expected_spot_beam_info=self.spot_beam_info,
                        expected_spot_energy_layer=self.spot_energy_layer,
                        # Rely on MATLAB_sparse / doseGrid metadata to keep the
                        # nominal and robust global row spaces consistent.
                        keep_full_rows=True,
                    )
                    self.robust_mode = True
                    self.robust_scenario_paths = list(robust_mat_paths or [])
                    self._record_robust_scenario_metadata(self.robust_scenario_paths, self.dose_fidelity)
                    self.nominal_full_dose_fidelity = None
                    self._release_nominal_full_after_robust_setup()
                    print(f"   [Optimize] Switched to reduced expected robust dose fidelity")
                print(f"   [Optimize] Mode: ROBUST-REDUCED ({len(robust_mat_paths)} scenarios, active spots only)")
            else:
                # -- Original global robust mode --
                if isinstance(self.dose_fidelity, (ExpectedRobustDoseFidelity, ReducedExpectedRobustDoseFidelity)):
                    print(f"   [Optimize] already on robust dose fidelity; skipping rebuild")
                else:
                    print(f"   [Optimize] switching to expected robust dose fidelity ...")
                    self.setup_expected_robust_optimization(
                        robust_mat_paths=robust_mat_paths,
                        scenario_weights=scenario_weights,
                    )
                    print(f"   [Optimize] Switched to expected robust dose fidelity")
                print(f"   [Optimize] Mode: ROBUST ({len(robust_mat_paths)} robust scenarios)")
        else:
            is_robust = isinstance(self.dose_fidelity, (ExpectedRobustDoseFidelity, ReducedExpectedRobustDoseFidelity))
            mode_label = "ROBUST (existing)" if is_robust else "NOMINAL"
            print(f"   [Optimize] Mode: {mode_label}")

        # ============================================================
        # [Energy-layer range restriction] Merge fixed_zero_mask and
        # energy_forbidden_mask
        # ============================================================
        # ============================================================
        if fixed_zero_mask is None and energy_forbidden_mask is None:
            combined_fixed_zero_mask = None
        elif fixed_zero_mask is None:
            combined_fixed_zero_mask = energy_forbidden_mask.copy()
        elif energy_forbidden_mask is None:
            combined_fixed_zero_mask = fixed_zero_mask.copy()
        else:
            combined_fixed_zero_mask = fixed_zero_mask | energy_forbidden_mask

        if energy_forbidden_mask is not None:
            n_efm = int(np.sum(energy_forbidden_mask))
            print(f"   [Optimize] energy-forbidden spots locked: {n_efm} / {len(energy_forbidden_mask)}")
        if combined_fixed_zero_mask is not None:
            n_cfm = int(np.sum(combined_fixed_zero_mask))
            print(f"   [Optimize] combined frozen spots (support + energy): {n_cfm} / {len(combined_fixed_zero_mask)}")

        if minimum_mu_projection and phase_config is not None:
            raise ValueError(
                "minimum_mu_projection is restricted to the support-fixed Stage 3 call"
            )

        minimum_mu_thresholds = None
        if minimum_mu_projection:
            minimum_mu_thresholds = self._build_full_course_min_mu_thresholds(
                minimum_mu_per_fraction,
                fixed_zero_mask=combined_fixed_zero_mask,
            )
            print(
                "   Stage 3 in-loop minimum-MU projection enabled: "
                f"{minimum_mu_per_fraction:g} MU/fraction"
            )
        
        def soft_threshold(v, threshold):
            return np.maximum(v - threshold, 0.0)

        w = np.maximum(w_init, 0.0)
        if combined_fixed_zero_mask is not None:
            w[combined_fixed_zero_mask] = 0.0

        if minimum_mu_projection:
            w, projection_stats = self._project_minimum_mu_set(
                w,
                minimum_mu_thresholds,
                fixed_zero_mask=combined_fixed_zero_mask,
            )
            print(
                "   Stage 3 initial MU projection: "
                f"to_zero={projection_stats['projected_to_zero']}, "
                f"to_floor={projection_stats['projected_to_floor']}"
            )

        # Initialize history
        self.dose_loss_history = []
        self.info_loss_history = []
        self.time_loss_history = []
        self.d95_history = []

        # Internal schedule/cap defaults for the time term (external parameter
        # interface is unchanged)
        self.lambda_time_eff = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
        if phase_config is not None:
            # Two-stage solve starts from Phase 1; the time term is off by default
            self.lambda_time_sched = 0.0
            self.time_grad_ratio_cap = 0.00
        else:
            # Phase 3 (support-frozen make-up) keeps only a tiny time tail when
            # lambda_time is explicitly > 0
            if fixed_zero_mask is not None:
                phase3_lambda_time = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
                if phase3_lambda_time > 0.0:
                    phase3_time_tail = min(0.2, max(0.05, 0.1 * phase3_lambda_time))
                    self.lambda_time_sched = float(phase3_time_tail)
                    self.time_grad_ratio_cap = 0.15
                else:
                    self.lambda_time_sched = 0.0
                    self.time_grad_ratio_cap = 0.00
            else:
                self.lambda_time_sched = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
                self.time_grad_ratio_cap = float(getattr(self, 'time_grad_ratio_cap', 0.35))

        # Initialize smooth/full loss
        initial_frozen_aux = self._build_frozen_auxiliary(w)
        f_smooth_w, g_w, comps = self.eval_smooth_loss_and_grad(
            w, calc_grad=True, frozen_aux=initial_frozen_aux
        )
        f_full_w, comps_full = self.eval_full_objective(
            w, lambda_l1=lambda_l1, frozen_aux=initial_frozen_aux
        )
        total_loss = f_full_w
        current_total_loss = total_loss
        last_accepted_w = w.copy()

        # Phase 3 uses changing entropy support guards, so frozen-surrogate
        # losses from different iterations are not directly comparable.  Track
        # the objective rebuilt at each candidate itself, including iteration 0.
        track_best_full_iterate = phase_config is None and fixed_zero_mask is not None
        best_full_w = w.copy() if track_best_full_iterate else None
        best_full_loss = float(total_loss) if track_best_full_iterate else np.inf
        best_full_iter = 0 if track_best_full_iterate else None
        last_true_full_loss = float(total_loss) if track_best_full_iterate else None

        # FISTA state
        y = w.copy()
        t = 1.0
        L = 1.0 / step_init
        rel_change = np.inf

        # restart / small-step / accepted-step statistics
        restart_next = False
        restart_count = 0
        small_step_consecutive = 0
        restart_tol_rel = 1e-3
        restart_tol_abs = 1e-6
        monotone_bad_count = 0
        restart_cooldown = 0
        has_restarted_for_step = False
        accepted_w_updates = 0
        u_update_interval = 10

        last_accepted_smooth = f_smooth_w
        last_accepted_full = total_loss
        best_recent_smooth = f_smooth_w

        y = w.copy()
        t = 1.0
        L = 1.0 / step_init
        start_iter = 1
        phase1_checkpoint_path = None
        phase1_checkpoint_save = False
        phase1_checkpoint_reuse = False
        phase2_checkpoint_path = None
        phase2_checkpoint_save = False
        phase2_checkpoint_reuse = False
        phase2_checkpoint_loaded = False
        phase2_checkpoint_data = None
        phase2_candidate_count_reported = None

        # === [Fix] Adaptive parameters - including beam sparsity adjustment ===
        adaptive_params = {
            'lambda_dose_scale': 1.0,    # dose weight multiplier
            'lambda_sparse_scale': 1.0,  # sparsity weight multiplier
            'dose_increase_factor': 1.15,  # reduced from 1.30 to 1.15, gentler
            'sparse_increase_factor': 1.08, # reduced from 1.15 to 1.08, gentler
            'sparse_decrease_factor': 0.92, # increased from 0.85 to 0.92, gentler
            'check_interval': 15,  # check more frequently, but with smaller adjustment
            'min_dose_weight': 5000.0,   # minimum dose weight
            'max_dose_weight': 50000.0,  # maximum dose weight
            'min_sparse_weight': 50.0,   # minimum sparsity weight
            'max_sparse_weight': 2000.0, # maximum sparsity weight
            'target_beam_sparsity': 0.4, # target beam sparsity 40%
            'max_cpsparse_weight': 10000.0, # maximum inter-beam sparsity weight
        }
        # ======================================
        
        # ============================================================
        # [Two-stage optimization] initialization
        # ============================================================
        phase1_done = False
        adaptive_gl_weights = None
        frozen_mask = None
        time_update_interval = 1
        phase1_plateau_enabled = False
        phase1_plateau_window = 20
        phase1_plateau_loss_rel_tol = 1e-4
        phase1_plateau_small_step_threshold = 1e-7
        phase1_plateau_small_step_patience = 20
        phase1_plateau_min_zero_increase = 5
        phase1_plateau_small_step_count = 0
        phase1_plateau_loss_hist = []
        phase1_plateau_zeros_hist = []
        phase2_plateau_enabled = False
        phase2_plateau_window = 20
        phase2_plateau_loss_rel_tol = 1e-4
        phase2_plateau_small_step_threshold = 1e-7
        phase2_plateau_small_step_patience = 20
        phase2_plateau_min_zero_increase = 5
        phase2_plateau_min_iters_after_switch = 300
        phase2_plateau_small_step_count = 0
        phase2_plateau_loss_hist = []
        phase2_plateau_zeros_hist = []
        phase2_candidates = []
        last_support_snapshot = None
        last_trigger_level = -1
        p2_matched_kept_layers = None
        phase2_layer_guard_triggered = False
        phase2_layer_guard_iter = None
        phase2_layer_guard_layers = None
        selected_candidate = None
        phase1_min_iter = min_iter
        phase2_min_iter = min_iter
        phase2_max_stage_iters = max_iter
        phase2_end_iter = max_iter

        # Gradual introduction of the time term (internal schedule only; the
        # external interface is unchanged).
        # Phase 2 no longer warms up/ramps by default; the full time term is
        # enabled immediately after the switch.
        phase2_time_warmup_iters = 0
        phase2_time_ramp_iters = 0
        phase2_time_grad_ratio_cap_ramp = 0.50
        phase2_time_grad_ratio_cap_full = 0.50

        def eval_with_time_schedule(
            w_in, calc_grad=True, verbose_flag=False, iter_idx=0, frozen_aux=None
        ):
            """
            Keep the original time scheduling strategy, but internally:
            - when calc_grad=True, return only the smooth loss + smooth grad
            - when calc_grad=False, return the smooth loss (for line search)
              together with full detail (for logging)
            """
            # ===== Whether to apply the time term this round =====
            lambda_time_backup = self.lambda_time
            lambda_time_runtime = float(max(getattr(self, 'lambda_time_sched', self.lambda_time), 0.0))
            time_applied = lambda_time_runtime > 1e-15
            self.lambda_time = lambda_time_runtime

            try:
                if calc_grad:
                    # Used only for smooth line search
                    f_smooth, g_smooth, detail = self.eval_smooth_loss_and_grad(
                        w_in, calc_grad=True, frozen_aux=frozen_aux
                    )
                    return f_smooth, g_smooth, detail, time_applied
                else:
                    # Line search uses the smooth loss only
                    f_smooth = self.eval_smooth_loss_only(w_in, frozen_aux=frozen_aux)
                    return f_smooth, None, None, time_applied
            finally:
                self.lambda_time = lambda_time_backup


        if phase_config is not None:
            phase1_iters = phase_config.get('phase1_iters', 500)
            phase1_min_iter = int(phase_config.get('phase1_min_iter', min_iter))
            phase2_min_iter = int(phase_config.get('phase2_min_iter', min_iter))
            phase2_max_stage_iters = int(
                phase_config.get('phase2_max_iter', max_iter - phase1_iters)
            )
            phase2_end_iter = int(phase1_iters + phase2_max_stage_iters)
            phase1_oversparse_plateau = phase_config.get('phase1_oversparse_plateau', {}) or {}
            phase1_plateau_enabled = bool(phase1_oversparse_plateau.get('enabled', True))
            phase1_plateau_window = max(1, int(phase1_oversparse_plateau.get('window', 20)))
            phase1_plateau_loss_rel_tol = float(phase1_oversparse_plateau.get('loss_rel_tol', 1e-4))
            phase1_plateau_small_step_threshold = float(phase1_oversparse_plateau.get('small_step_threshold', 1e-7))
            phase1_plateau_small_step_patience = max(1, int(phase1_oversparse_plateau.get('small_step_patience', 20)))
            phase1_plateau_min_zero_increase = int(phase1_oversparse_plateau.get('min_zero_increase', 5))

            phase2_oversparse_plateau = phase_config.get('phase2_oversparse_plateau', {}) or {}
            phase2_plateau_enabled = bool(phase2_oversparse_plateau.get('enabled', True))
            phase2_plateau_window = max(1, int(phase2_oversparse_plateau.get('window', 20)))
            phase2_plateau_loss_rel_tol = float(phase2_oversparse_plateau.get('loss_rel_tol', 1e-4))
            phase2_plateau_small_step_threshold = float(phase2_oversparse_plateau.get('small_step_threshold', 1e-7))
            phase2_plateau_small_step_patience = max(1, int(phase2_oversparse_plateau.get('small_step_patience', 20)))
            phase2_plateau_min_zero_increase = int(phase2_oversparse_plateau.get('min_zero_increase', 5))
            phase2_plateau_min_iters_after_switch = max(1, int(phase2_oversparse_plateau.get('min_iters_after_switch', 40)))
            if paper_mode:
                phase1_plateau_enabled = False
                phase2_plateau_enabled = False

            p1 = phase_config.get('phase1', {})
            p1_lambda_dose = p1.get('lambda_dose', self.lambda_dose)
            p1_lambda_info = p1.get('lambda_info', self.lambda_info)
            p1_lambda_layer = p1.get('lambda_layer', self.lambda_layer)
            p1_lambda_cp = p1.get('lambda_cp', self.lambda_cp)
            p1_lambda_spot = p1.get('lambda_spot', self.lambda_spot)
            p1_lambda_gl = p1.get('lambda_gl', 0.0)
            p1_lambda_time = p1.get('lambda_time', self.lambda_time)

            time_update_interval = int(phase_config.get('time_update_interval', 1))
            time_update_interval = max(1, time_update_interval)

            p2 = phase_config.get('phase2', {})
            p2_lambda_dose = p2.get('lambda_dose', self.lambda_dose)
            p2_lambda_info = p2.get('lambda_info', self.lambda_info)
            p2_lambda_layer = p2.get('lambda_layer', self.lambda_layer)
            p2_lambda_cp = p2.get('lambda_cp', self.lambda_cp)
            p2_lambda_spot = p2.get('lambda_spot', self.lambda_spot)
            p2_lambda_gl = p2.get('lambda_gl', 30.0)
            p2_lambda_time = p2.get('lambda_time', self.lambda_time)
            p2_adaptive_gamma = p2.get('adaptive_gamma', 1.0)
            p2_target_layers = p2.get('target_layers_per_beam', 4)  # target layers per beam
            p2_beam_layer_beta = p2.get('beam_layer_beta', 1.0)  # penalty exponent for excess layers
            p2_support_check_interval = max(1, int(p2.get('support_check_interval', 5)))
            p2_proxy_trigger_start_layers = int(p2.get('proxy_trigger_start_layers', 70))
            p2_proxy_trigger_step_layers = max(1, int(p2.get('proxy_trigger_step_layers', 3)))
            p2_hard_stop_layers = int(p2.get('hard_stop_layers', 30))
            p2_candidate_keep_topk = int(p2.get('candidate_keep_topk', 10))
            p2_proxy_score_tolerance = float(p2.get('proxy_score_tolerance', 0.005))
            p2_proxy_d95_floor = float(p2.get('proxy_d95_floor', 53.8))
            p2_target_dmax_violation_max = float(
                p2.get('target_dmax_violation_max', 0.03)
            )
            p2_oar_violation_max = float(p2.get('oar_violation_max', 0.0))
            p2_prefer_lower_elst = bool(p2.get('prefer_lower_elst', True))
            p2_matched_kept_layers_raw = p2.get('matched_kept_layers')
            p2_matched_kept_layers = (
                None
                if p2_matched_kept_layers_raw is None
                else int(p2_matched_kept_layers_raw)
            )
            if p2_matched_kept_layers is not None:
                if not (
                    p2_hard_stop_layers < p2_matched_kept_layers
                    < p2_proxy_trigger_start_layers
                ):
                    raise ValueError(
                        "matched_kept_layers must lie strictly inside the Phase 2 "
                        "candidate window: "
                        f"hard_stop={p2_hard_stop_layers} < "
                        f"matched={p2_matched_kept_layers} < "
                        f"trigger_start={p2_proxy_trigger_start_layers}"
                    )
            phase2_time_warmup_iters = max(0, int(p2.get('time_warmup_iters', phase2_time_warmup_iters)))
            phase2_time_ramp_iters = max(0, int(p2.get('time_ramp_iters', phase2_time_ramp_iters)))
            phase2_time_grad_ratio_cap_ramp = float(
                p2.get('time_grad_ratio_cap_ramp', phase2_time_grad_ratio_cap_ramp)
            )
            phase2_time_grad_ratio_cap_full = float(
                p2.get('time_grad_ratio_cap_full', phase2_time_grad_ratio_cap_full)
            )

            phase1_checkpoint_cfg = phase_config.get('phase1_checkpoint', {}) or {}
            phase1_checkpoint_path = phase1_checkpoint_cfg.get('path')
            phase1_checkpoint_save = bool(phase1_checkpoint_cfg.get('save', False))
            phase1_checkpoint_reuse = bool(phase1_checkpoint_cfg.get('reuse', False))
            if phase1_checkpoint_path:
                print(
                    f"     Phase 1 checkpoint: path={phase1_checkpoint_path}, "
                    f"save={phase1_checkpoint_save}, reuse={phase1_checkpoint_reuse}"
                )

            phase2_checkpoint_cfg = phase_config.get('phase2_checkpoint', {}) or {}
            phase2_checkpoint_path = phase2_checkpoint_cfg.get('path')
            phase2_checkpoint_save = bool(phase2_checkpoint_cfg.get('save', False))
            phase2_checkpoint_reuse = bool(phase2_checkpoint_cfg.get('reuse', False))
            if phase2_checkpoint_path:
                print(
                    f"     Phase 2 checkpoint: path={phase2_checkpoint_path}, "
                    f"save={phase2_checkpoint_save}, reuse={phase2_checkpoint_reuse}"
                )

            self.lambda_dose = p1_lambda_dose
            self.lambda_info = p1_lambda_info
            self.lambda_layer = p1_lambda_layer
            self.lambda_cp = p1_lambda_cp
            self.lambda_spot = p1_lambda_spot
            self.lambda_group_lasso = p1_lambda_gl
            self.lambda_time = p1_lambda_time
            
            print(f"\n  Three-stage optimization enabled:")
            print(f"     Phase 1 (iter 1-{phase1_iters}): dose-first")
            print(
                f"       λ_dose={p1_lambda_dose}, λ_info={p1_lambda_info}, "
                f"λ_layer={p1_lambda_layer}, λ_cp={p1_lambda_cp}, "
                f"λ_spot={p1_lambda_spot}, "
                f"λ_gl={p1_lambda_gl}, λ_time={p1_lambda_time}"
            )
            print(
                f"     Phase 2 (iter {phase1_iters + 1}-"
                f"{phase1_iters + phase2_max_stage_iters}): adaptive sparsification"
            )
            print(
                f"       λ_dose={p2_lambda_dose}, λ_info={p2_lambda_info}, λ_layer={p2_lambda_layer}, "
                f"λ_cp={p2_lambda_cp}, λ_spot={p2_lambda_spot}, λ_gl={p2_lambda_gl}, "
                f"λ_time={p2_lambda_time}, "
                f"support_check_interval={p2_support_check_interval}, "
                f"trigger_start={p2_proxy_trigger_start_layers}, trigger_step={p2_proxy_trigger_step_layers}, "
                f"hard_stop_layers={p2_hard_stop_layers}, topK={p2_candidate_keep_topk}"
            )
            if p2_prefer_lower_elst:
                print(
                    f"       candidate selection: dose-feasible proxy within "
                    f"{p2_proxy_score_tolerance:g}, D95>={p2_proxy_d95_floor:g}, "
                    f"then lower ELST"
                )
            if p2_matched_kept_layers is not None:
                print(
                    "       matched-layer override: "
                    f"first candidate with kept_layers={p2_matched_kept_layers} "
                    f"and proxy_D95>={p2_proxy_d95_floor:g}; ELST tie-break disabled"
                )
            if p2_lambda_time > 0:
                print(
                    f"       time-term schedule: warmup={phase2_time_warmup_iters}, "
                    f"ramp={phase2_time_ramp_iters}, "
                    f"cap={phase2_time_grad_ratio_cap_ramp:.2f}->{phase2_time_grad_ratio_cap_full:.2f}"
                )

            # Reuse precedence: Phase 2 -> Phase 1 -> full rerun.
            if phase2_checkpoint_reuse and phase2_checkpoint_path:
                try:
                    phase2_checkpoint_data = self._load_phase2_checkpoint(
                        phase2_checkpoint_path,
                        self.S_global,
                    )
                except (ValueError, KeyError, OSError) as exc:
                    print(f"  Phase 2 checkpoint load failed, falling back to Phase 1: {exc}")
                    phase2_checkpoint_data = None

                if phase2_checkpoint_data is not None:
                    phase2_checkpoint_loaded = True
                    w = np.maximum(phase2_checkpoint_data['w'], 0.0)
                    if combined_fixed_zero_mask is not None:
                        w[combined_fixed_zero_mask] = 0.0
                    y = w.copy()
                    t = 1.0
                    if (
                        np.isfinite(phase2_checkpoint_data['L'])
                        and phase2_checkpoint_data['L'] > 0.0
                    ):
                        L = float(phase2_checkpoint_data['L'])
                    else:
                        L = 1.0 / step_init
                    rel_change = float(phase2_checkpoint_data['rel_change'])
                    self.dose_loss_history = list(
                        phase2_checkpoint_data['dose_loss_history']
                    )
                    self.info_loss_history = list(
                        phase2_checkpoint_data['info_loss_history']
                    )
                    self.time_loss_history = list(
                        phase2_checkpoint_data['time_loss_history']
                    )
                    self.d95_history = list(phase2_checkpoint_data['d95_history'])
                    selected_candidate = phase2_checkpoint_data['selected_candidate']
                    phase2_layer_guard_triggered = bool(
                        phase2_checkpoint_data['hard_stop_triggered']
                    )
                    phase2_layer_guard_iter = phase2_checkpoint_data['hard_stop_iter']
                    phase2_layer_guard_layers = phase2_checkpoint_data['hard_stop_layers']
                    phase2_candidate_count_reported = int(
                        phase2_checkpoint_data['candidate_count']
                    )
                    phase1_done = True
                    start_iter = max_iter + 1

                    self.lambda_dose = p2_lambda_dose
                    self.lambda_info = p2_lambda_info
                    self.lambda_layer = p2_lambda_layer
                    self.lambda_cp = p2_lambda_cp
                    self.lambda_spot = p2_lambda_spot
                    self.lambda_group_lasso = p2_lambda_gl
                    self.lambda_time = p2_lambda_time
                    self.lambda_time_sched = float(max(p2_lambda_time, 0.0))

                    print(
                        f"  Phase 2 checkpoint loaded: "
                        f"{phase2_checkpoint_data['path']} "
                        f"(selected_iter={selected_candidate.get('iter')}, "
                        f"kept_layers={selected_candidate.get('kept_layer_count')})"
                    )
                    print("  Phase 1/2 skipped; entering Phase 3 directly")
                else:
                    print(
                        f"  Phase 2 checkpoint not found; checking Phase 1: "
                        f"{phase2_checkpoint_path}"
                    )

            if (
                not phase2_checkpoint_loaded
                and phase1_checkpoint_reuse
                and phase1_checkpoint_path
            ):
                try:
                    checkpoint = self._load_phase1_checkpoint(
                        phase1_checkpoint_path,
                        self.S_global,
                    )
                except (ValueError, KeyError, OSError) as exc:
                    print(f"  Phase 1 checkpoint load failed; rerunning Phase 1: {exc}")
                    checkpoint = None

                if checkpoint is not None:
                    w = np.maximum(checkpoint["w"], 0.0)
                    if combined_fixed_zero_mask is not None:
                        w[combined_fixed_zero_mask] = 0.0
                    y = w.copy()
                    t = 1.0
                    if np.isfinite(checkpoint["L"]) and checkpoint["L"] > 0.0:
                        L = float(checkpoint["L"])
                    else:
                        L = 1.0 / step_init
                    rel_change = float(checkpoint["rel_change"])
                    self.dose_loss_history = list(checkpoint["dose_loss_history"])
                    self.info_loss_history = list(checkpoint["info_loss_history"])
                    self.time_loss_history = list(checkpoint["time_loss_history"])
                    self.d95_history = list(checkpoint["d95_history"])
                    phase1_iters = min(int(checkpoint["iter"]), int(phase1_iters))
                    start_iter = int(phase1_iters) + 1
                    print(
                        f"  Phase 1 checkpoint loaded: {checkpoint['path']} "
                        f"(iter={checkpoint['iter']}, start Phase2 at iter={start_iter})"
                    )
                else:
                    print(f"  Phase 1 checkpoint not found; running Phase 1 normally: {phase1_checkpoint_path}")
        else:
            phase1_iters = max_iter + 1

        # Gradient rebalancing at the stage entry (Phase1 cap: info<=0.1*dose,
        # time<=0.05*dose)
        self._rebalance_effective_lambdas(w, info_ratio_cap=0.10, time_ratio_cap=0.05, verbose=verbose)
        phase_switched_this_iter = False
        step_init_phase = step_init
        k = (
            int(phase2_checkpoint_data['completed_iter'])
            if phase2_checkpoint_loaded
            else max(int(start_iter) - 1, 0)
        )

        for k in range(start_iter, max_iter + 1):
            # ============================================================
            # [Two-stage switch] Phase 1 -> Phase 2
            # ============================================================
            if phase_config is not None and k == phase1_iters + 1 and not phase1_done:
                phase1_done = True
                phase2_end_iter = int(phase1_iters + phase2_max_stage_iters)
                print(f"\n{'='*60}")
                print(f"  Phase 1 complete (iter {phase1_iters}), switching to Phase 2: adaptive sparsification")
                print(f"{'='*60}")

                if phase1_checkpoint_save and phase1_checkpoint_path:
                    self._save_phase1_checkpoint(
                        phase1_checkpoint_path,
                        w=w,
                        iter_idx=phase1_iters,
                        L=L,
                        rel_change=rel_change,
                        phase1_iters=phase1_iters,
                        d_pres=d_pres,
                        target_d95_ratio=target_d95_ratio,
                    )
                    print(f"  Phase 1 checkpoint saved: {phase1_checkpoint_path}")
	                
                ref_norms = self._compute_group_ref_norms(w)
                
                # Compute the active-layer multiplier per beam.
                beam_active_count = {}  # beam_id -> active layer count
                for b in range(1, self.num_beams + 1):
                    count = 0
                    for e in self.info_sparsity.beam_to_energy_layers.get(b, []):
                        if ref_norms.get((b, e), 0.0) > 1e-6:
                            count += 1
                    beam_active_count[b] = count
                
                # For beams above the target layer count, multiply the GL penalty
                # of all layers by (active/target)^beta
                beam_layer_multiplier = {}
                for b, count in beam_active_count.items():
                    if count > p2_target_layers:
                        beam_layer_multiplier[b] = (count / p2_target_layers) ** p2_beam_layer_beta
                    else:
                        beam_layer_multiplier[b] = 1.0
                
                # Print per-beam layer-count penalty information
                over_beams = {b: (c, beam_layer_multiplier[b]) for b, c in beam_active_count.items() if c > p2_target_layers}
                if over_beams:
                    print(f"  Per-beam layer penalty (target <= {p2_target_layers} layers, β={p2_beam_layer_beta}):")
                    for b in sorted(over_beams.keys()):
                        c, m = over_beams[b]
                        print(f"    Beam {b:2d}: {c} layers -> penalty x{m:.1f}")
                    print(f"  beams over target: {len(over_beams)}/{len(beam_active_count)}")
                
                norms_list = list(ref_norms.values())
                norms_arr = np.array(norms_list)
                nonzero_norms = norms_arr[norms_arr > 1e-6]

                adaptive_gl_weights = {
                    'ref_norms': ref_norms,
                    'gamma': p2_adaptive_gamma,
                    'epsilon': 1e-4,
                    'ref_scale': np.median(nonzero_norms) if len(nonzero_norms) > 0 else 1.0,
                    'min_penalty_factor': 0.25,
                    'max_penalty_factor': 8.0,
                    'beam_layer_multiplier': beam_layer_multiplier,
                }
                if paper_mode:
                    # The published lambda_GL is a fixed scalar, not an
                    # iteration-dependent reweighted group penalty.
                    adaptive_gl_weights = None
                print(f"  Reference norms: total groups={len(norms_list)}, non-zero groups={len(nonzero_norms)}")
                if len(nonzero_norms) > 0:
                    print(f"    norm range: [{nonzero_norms.min():.2f}, {nonzero_norms.max():.2f}]")
                    print(f"    median: {np.median(nonzero_norms):.2f}, mean: {nonzero_norms.mean():.2f}")
                
                dose_p1 = self.dose_fidelity.compute_dose(w)
                d_target_p1 = dose_p1[self.target_indices]
                d95_p1 = np.percentile(d_target_p1, 5)
                print(f"  Phase 1 D95: {d95_p1:.2f} Gy, Dmax={np.max(d_target_p1):.2f} Gy, Dmean={np.mean(d_target_p1):.2f} Gy")
                
                self.lambda_dose = p2_lambda_dose
                self.lambda_info = p2_lambda_info
                self.lambda_layer = p2_lambda_layer
                self.lambda_cp = p2_lambda_cp
                self.lambda_spot = p2_lambda_spot
                self.lambda_group_lasso = p2_lambda_gl
                self.lambda_time = p2_lambda_time
                
                print(
                    f"  Phase 2 parameters applied: λ_dose={p2_lambda_dose}, "
                    f"λ_info={p2_lambda_info}, λ_layer={p2_lambda_layer}, "
                    f"λ_cp={p2_lambda_cp}, λ_spot={p2_lambda_spot}, "
                    f"λ_gl={p2_lambda_gl}"
                )

                # Build the frozen mask: groups that are zero at the end of Phase 1
                # remain zero in Phase 2.
                frozen_mask = np.zeros(len(w), dtype=bool)
                n_frozen_groups = 0
                n_alive_groups = 0
                for (b_key, e_key), indices in self.info_sparsity.beam_energy_indices.items():
                    if len(indices) == 0:
                        continue
                    group_norm = np.linalg.norm(w[indices])
                    if group_norm < 1e-8:  # relaxed threshold to avoid freezing weak contributing layers too early
                        frozen_mask[indices] = True
                        n_frozen_groups += 1
                    else:
                        n_alive_groups += 1
                print(f"  Frozen mask: {n_frozen_groups} groups frozen, {n_alive_groups} groups alive ({n_alive_groups/72:.1f} layers/beam)")

                # Reset the FISTA momentum to prevent extrapolation from reviving zero groups.
                t = 1.0

                # Phase 2 switches to the support-candidate selection logic; clear
                # all candidate state at the switch.
                phase2_candidates = []
                last_support_snapshot = None
                last_trigger_level = -1
                phase2_layer_guard_triggered = False
                phase2_layer_guard_iter = None
                phase2_layer_guard_layers = None
                selected_candidate = None

                print(f"  FISTA momentum reset (t=1.0)")
                print(f"  Phase 2 candidate state cleared; solution will be selected uniformly by support proxy")
                # Gradient rebalancing at the stage switch (Phase2 cap: info<=0.25*dose,
                # time relaxed to the ramp cap)
                self._rebalance_effective_lambdas(
                    w,
                    info_ratio_cap=0.25,
                    time_ratio_cap=phase2_time_grad_ratio_cap_ramp,
                    verbose=verbose,
                )
                phase_switched_this_iter = True
                step_init_phase = float(p2.get('step_init', step_init))
                print(f"{'='*60}\n")

            # ============================================================
            # Stage-wise time-term schedule + stage-wise gradient ratio cap
            # (internal variables only)
            # ============================================================
            if phase_config is not None:
                in_phase1 = (not phase1_done) and (k <= phase1_iters)
                if paper_mode:
                    self.lambda_time_sched = 0.0 if in_phase1 else float(
                        max(self.lambda_time, 0.0)
                    )
                    self.time_grad_ratio_cap = np.inf
                elif in_phase1:
                    self.lambda_time_sched = 0.0
                    self.time_grad_ratio_cap = 0.00
                else:
                    phase2_start_iter = phase1_iters + 1
                    tau = max(0, k - phase2_start_iter)
                    phase2_time_target = float(max(self.lambda_time, 0.0))
                    if tau < phase2_time_warmup_iters:
                        self.lambda_time_sched = 0.0
                        self.time_grad_ratio_cap = phase2_time_grad_ratio_cap_ramp
                    elif tau < (phase2_time_warmup_iters + phase2_time_ramp_iters):
                        r = min(
                            1.0,
                            (tau - phase2_time_warmup_iters + 1) / float(max(1, phase2_time_ramp_iters)),
                        )
                        self.lambda_time_sched = r * phase2_time_target
                        self.time_grad_ratio_cap = (
                            phase2_time_grad_ratio_cap_ramp
                            + r * (phase2_time_grad_ratio_cap_full - phase2_time_grad_ratio_cap_ramp)
                        )
                    else:
                        self.lambda_time_sched = phase2_time_target
                        self.time_grad_ratio_cap = phase2_time_grad_ratio_cap_full
            else:
                # Phase 3 dose make-up: keep only a tiny time tail when lambda_time>0
                if fixed_zero_mask is not None:
                    phase3_lambda_time = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
                    if phase3_lambda_time > 0.0:
                        phase3_time_tail = min(0.2, max(0.05, 0.1 * phase3_lambda_time))
                        self.lambda_time_sched = float(phase3_time_tail)
                        self.time_grad_ratio_cap = 0.15
                    else:
                        self.lambda_time_sched = 0.0
                        self.time_grad_ratio_cap = 0.00
                else:
                    self.lambda_time_sched = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
                    self.time_grad_ratio_cap = float(getattr(self, 'time_grad_ratio_cap', 0.35))

            # Monotonically increasing binarization penalty γ(t) (document §4.4.1)
            # [Fix] Must be updated before this round's loss/grad computation,
            # otherwise the previous round's γ is reused.
            if (not paper_mode) and self.time_regularizer is not None and self.lambda_time > 0:
                progress = k / max_iter
                self.gamma_binary_current = self.gamma_binary_max * progress

            # ============================================================
            # Restart handling
            #
            # The published algorithm resets FISTA momentum only when
            # switching from Phase 1 to Phase 2.  Legacy restarts remain
            # available outside paper_mode, but must not alter a paper run.
            # ============================================================
            if phase_switched_this_iter or (restart_next and not paper_mode):
                y = w.copy()
                t = 1.0
                if not paper_mode:
                    L = 1.0 / max(float(step_init_phase), 1e-12)
                restart_next = False
                phase_switched_this_iter = False

                if not paper_mode:
                    monotone_bad_count = 0
                    restart_cooldown = 5

                if 'last_accepted_smooth' in locals():
                    best_recent_smooth = last_accepted_smooth
                elif 'f_smooth_new' in locals():
                    best_recent_smooth = f_smooth_new
                else:
                    best_recent_smooth = f_smooth_w

                restart_count += 1
                if verbose:
                    if paper_mode:
                        print(f"  Phase transition at iter {k}: reset FISTA momentum")
                    else:
                        print(f"  Restart triggered at iter {k}: reset momentum, L={L:.2e}")

            # ============================================================
            # [New kernel] evaluate smooth loss / smooth grad at the y point
            # ============================================================
            frozen_aux = self._build_frozen_auxiliary(y)
            f_y, g_y, detail_y, time_applied = eval_with_time_schedule(
                y, calc_grad=True, verbose_flag=False, iter_idx=k,
                frozen_aux=frozen_aux,
            )

            # ============================================================
            # [New kernel] candidate generation
            # Order: gradient step -> soft-threshold -> group prox -> masks
            # ============================================================
            if use_fixed_step:
                step = step_init

                w_new = soft_threshold(y - step * g_y, step * lambda_l1)
                w_new = self._apply_group_proximal(w_new, step, adaptive_weights=adaptive_gl_weights)

                if phase1_done and frozen_mask is not None:
                    w_new[frozen_mask] = 0.0
                if combined_fixed_zero_mask is not None:
                    w_new[combined_fixed_zero_mask] = 0.0

                if minimum_mu_projection:
                    w_new, _ = self._project_minimum_mu_set(
                        w_new,
                        minimum_mu_thresholds,
                        fixed_zero_mask=combined_fixed_zero_mask,
                    )

                f_smooth_new, _, comps_new, _ = eval_with_time_schedule(
                    w_new, calc_grad=False, verbose_flag=False, iter_idx=k,
                    frozen_aux=frozen_aux,
                )
            else:
                bt_iter = 0

                while True:
                    step = 1.0 / L

                    w_new = soft_threshold(y - step * g_y, step * lambda_l1)
                    w_new = self._apply_group_proximal(w_new, step, adaptive_weights=adaptive_gl_weights)

                    if phase1_done and frozen_mask is not None:
                        w_new[frozen_mask] = 0.0
                    if combined_fixed_zero_mask is not None:
                        w_new[combined_fixed_zero_mask] = 0.0

                    if minimum_mu_projection:
                        w_new, _ = self._project_minimum_mu_set(
                            w_new,
                            minimum_mu_thresholds,
                            fixed_zero_mask=combined_fixed_zero_mask,
                        )

                    f_smooth_new, _, comps_new, _ = eval_with_time_schedule(
                        w_new, calc_grad=False, verbose_flag=False, iter_idx=k,
                        frozen_aux=frozen_aux,
                    )

                    diff = w_new - y
                    diff_sq = diff.dot(diff)
                    q_val = f_y + diff.dot(g_y) + 0.5 * L * diff_sq

                    # A trial is accepted only when it satisfies the frozen
                    # surrogate inequality in SM3.1.  The cached auxiliary
                    # tuple remains unchanged for every retry in this loop.
                    if not np.isfinite(f_smooth_new) or not np.isfinite(q_val):
                        raise FloatingPointError(
                            "Frozen-surrogate backtracking encountered a non-finite "
                            f"value at iteration {k} (trial {bt_iter + 1})."
                        )
                    if f_smooth_new <= q_val:
                        break

                    bt_iter += 1
                    next_L = L * bt_eta
                    if not np.isfinite(next_L):
                        raise FloatingPointError(
                            "Frozen-surrogate backtracking could not find an "
                            f"acceptable step at iteration {k}: L overflowed."
                        )
                    L = next_L

            # ============================================================
            # [New kernel] after the candidate is accepted, compute the full objective
            # ============================================================
            monitoring_aux = (
                self._build_frozen_auxiliary(w_new)
                if track_best_full_iterate
                else frozen_aux
            )
            f_full_new, comps_full_new = self.eval_full_objective(
                w_new, lambda_l1=lambda_l1, frozen_aux=monitoring_aux
            )
            current_total_loss = f_full_new

            if track_best_full_iterate:
                last_true_full_loss = float(current_total_loss)
                if np.isfinite(current_total_loss) and current_total_loss < best_full_loss:
                    best_full_loss = float(current_total_loss)
                    best_full_w = w_new.copy()
                    best_full_iter = int(k)

            # Compatibility with the later logging logic in legacy code
            f_new = current_total_loss
            comps_new = comps_full_new

            # ============================================================
            # [New kernel] update u only after the accepted step
            # ============================================================
            accepted_w_updates += 1

            if ((not paper_mode)
                and self.time_regularizer is not None
                and self.lambda_time > 0
                and time_applied
                and accepted_w_updates % u_update_interval == 0):

                lr_u_eff = min(float(self.lr_u), 1e-3)
                u_prev = self.time_regularizer.get_u() if hasattr(self.time_regularizer, "get_u") else None
                if hasattr(self.time_regularizer, 'step_u_stable'):
                    delta_u = self.time_regularizer.step_u_stable(lr=lr_u_eff)
                else:
                    self.time_regularizer.step_u(lr=lr_u_eff)
                    if u_prev is not None and hasattr(self.time_regularizer, "get_u"):
                        delta_u = float(np.linalg.norm(self.time_regularizer.get_u() - u_prev))
                    else:
                        delta_u = 0.0

                if delta_u > 5e-3:
                    restart_next = True
                    if verbose:
                        print(f"  Restart: u updated significantly (||Δu||={delta_u:.3e})")

            # Monotone-loss restarts are a legacy numerical heuristic.  They
            # are not part of the paper algorithm, which uses phase-transition
            # momentum resets only.
            if not paper_mode:
                monotone_ref = last_accepted_smooth
                monotone_tol = max(
                    restart_tol_abs,
                    restart_tol_rel * max(1.0, abs(monotone_ref))
                )

                # During cooldown: skip the monotone check entirely and do not
                # accumulate bad_count
                if restart_cooldown > 0:
                    restart_cooldown -= 1
                    monotone_bad_count = 0
                else:
                    if f_smooth_new > monotone_ref + monotone_tol:
                        monotone_bad_count += 1
                        if monotone_bad_count >= 3:
                            restart_next = True
                            if verbose:
                                print(
                                    f"  Monotone restart at iter {k}: "
                                    f"smooth_new={f_smooth_new:.4e} > ref={monotone_ref:.4e} "
                                    f"(tol={monotone_tol:.2e}, bad_count={monotone_bad_count})"
                                )
                    else:
                        monotone_bad_count = 0

            # After an accepted step, always update the most recent accepted reference
            last_accepted_w = w_new.copy()
            last_accepted_smooth = f_smooth_new
            last_accepted_full = current_total_loss

            # best_recent_smooth records only the best smooth value of this stage;
            # it is not a restart criterion
            best_recent_smooth = min(best_recent_smooth, f_smooth_new)

            # Tiny-step restart/termination is also a legacy heuristic.  In
            # paper_mode, termination is controlled exclusively by the phase
            # minimum/maximum iteration counts and relative iterate change.
            if not paper_mode:
                if step < 1e-10:
                    small_step_consecutive += 1
                    if small_step_consecutive >= 3:
                        if not has_restarted_for_step:
                            restart_next = True
                            has_restarted_for_step = True
                            small_step_consecutive = 0
                            if verbose:
                                print(f"  Tiny step detected repeatedly at iter {k}, try restart first")
                        else:
                            if verbose:
                                print(f"  Warning: tiny step persisted after restart at iter {k}, stop early")
                            break
                else:
                    small_step_consecutive = 0
                    has_restarted_for_step = False

            # [Phase 1 over-sparse plateau detection]: loss nearly flat + step
            # persistently tiny + zeros keep rising
            if (phase_config is not None
                and phase1_plateau_enabled
                and (not phase1_done)
                and k <= phase1_iters):
                if step < phase1_plateau_small_step_threshold:
                    phase1_plateau_small_step_count += 1
                else:
                    phase1_plateau_small_step_count = 0

                current_zeros = int(np.sum(w_new == 0.0))
                phase1_plateau_loss_hist.append(float(current_total_loss))
                phase1_plateau_zeros_hist.append(current_zeros)
                if len(phase1_plateau_loss_hist) > phase1_plateau_window:
                    phase1_plateau_loss_hist.pop(0)
                    phase1_plateau_zeros_hist.pop(0)

                if len(phase1_plateau_loss_hist) >= phase1_plateau_window:
                    loss_arr = np.asarray(phase1_plateau_loss_hist, dtype=float)
                    loss_mean = float(np.mean(loss_arr))
                    loss_rel_fluct = float((np.max(loss_arr) - np.min(loss_arr)) / (abs(loss_mean) + 1e-12))
                    zeros_increase = int(phase1_plateau_zeros_hist[-1] - phase1_plateau_zeros_hist[0])

                    if (
                        loss_rel_fluct <= phase1_plateau_loss_rel_tol
                        and phase1_plateau_small_step_count >= phase1_plateau_small_step_patience
                        and zeros_increase >= phase1_plateau_min_zero_increase
                    ):
                        print(
                            f"  Phase 1 over-sparse plateau triggered (iter {k}): "
                            f"loss_rel_fluct={loss_rel_fluct:.2e}, "
                            f"small_step_count={phase1_plateau_small_step_count}, "
                            f"zeros+={zeros_increase} (window={phase1_plateau_window})"
                        )
                        print(f"  Ending Phase 1 early; switching to Phase 2 at the next iteration")
                        phase1_iters = k
                        phase1_plateau_enabled = False

            # [Phase 2 over-sparse plateau detection]: loss nearly flat + step
            # persistently tiny + zeros keep rising
            if (phase_config is not None
                and phase2_plateau_enabled
                and phase1_done
                and k > phase1_iters):
                if step < phase2_plateau_small_step_threshold:
                    phase2_plateau_small_step_count += 1
                else:
                    phase2_plateau_small_step_count = 0

                current_zeros = int(np.sum(w_new == 0.0))
                phase2_plateau_loss_hist.append(float(current_total_loss))
                phase2_plateau_zeros_hist.append(current_zeros)
                if len(phase2_plateau_loss_hist) > phase2_plateau_window:
                    phase2_plateau_loss_hist.pop(0)
                    phase2_plateau_zeros_hist.pop(0)

                if (
                    len(phase2_plateau_loss_hist) >= phase2_plateau_window
                    and (k - phase1_iters) >= phase2_plateau_min_iters_after_switch
                ):
                    loss_arr = np.asarray(phase2_plateau_loss_hist, dtype=float)
                    loss_mean = float(np.mean(loss_arr))
                    loss_rel_fluct = float((np.max(loss_arr) - np.min(loss_arr)) / (abs(loss_mean) + 1e-12))
                    zeros_increase = int(phase2_plateau_zeros_hist[-1] - phase2_plateau_zeros_hist[0])

                    if (
                        loss_rel_fluct <= phase2_plateau_loss_rel_tol
                        and phase2_plateau_small_step_count >= phase2_plateau_small_step_patience
                        and zeros_increase >= phase2_plateau_min_zero_increase
                    ):
                        print(
                            f"  Phase 2 over-sparse plateau triggered (iter {k}): "
                            f"loss_rel_fluct={loss_rel_fluct:.2e}, "
                            f"small_step_count={phase2_plateau_small_step_count}, "
                            f"zeros+={zeros_increase} (window={phase2_plateau_window})"
                        )
                        print(f"  Ending Phase 2 early; switching to Phase 3")
                        phase2_plateau_enabled = False
                        break
            self.dose_loss_history.append(float(comps_new['dose']))
            self.info_loss_history.append(float(comps_new['info']))
            self.time_loss_history.append(float(comps_new['time']))
            
            # ==============================================
            # Evaluate D95 and adjust weights when adaptive mode is enabled.
            # ==============================================
            if adaptive_enabled and k % adaptive_params['check_interval'] == 0:
                # Compute the current D95
                dose_actual = self.dose_fidelity.compute_dose(w_new)
                d_target = dose_actual[self.target_indices]
                d95_current = np.percentile(d_target, 5)
                self.d95_history.append(d95_current)

                target_d95 = target_d95_ratio * d_pres
                dose_ok = d95_current >= target_d95

                # Check whether D95 is improving (compared with 20 steps ago)
                d95_improving = False
                if len(self.d95_history) >= 2:
                    d95_prev = self.d95_history[-2]
                    if d95_current - d95_prev > 0.5:  # increase above 0.5 Gy
                        d95_improving = True

                # === [Fix] smarter adaptive strategy - including beam sparsity ===
                # Check whether OAR constraints are satisfied
                oar_violations = []
                for oar_config in self.oar_configs:
                    oar_name = oar_config.get('name', '')
                    if oar_name in self.oar_indices and len(self.oar_indices[oar_name]) > 0:
                        oar_dose = dose_actual[self.oar_indices[oar_name]]
                        oar_max = np.max(oar_dose)
                        if 'd_max' in oar_config and oar_max > oar_config['d_max']:
                            violation = (oar_max - oar_config['d_max']) / oar_config['d_max']
                            oar_violations.append((oar_name, violation))

                has_oar_violation = len(oar_violations) > 0
                max_oar_violation = max([v for _, v in oar_violations]) if oar_violations else 0.0

                # Check beam sparsity (simplified for now; the active-spot ratio is used as a proxy)
                active_spots = np.sum(w_new > 1e-6)
                total_spots = len(w_new)
                beam_sparsity = 1.0 - (active_spots / total_spots)  # simplified sparsity estimate
                beam_sparsity_low = beam_sparsity < 0.3  # sparsity below 30%

                # Smart weight adjustment strategy
                if dose_ok and not has_oar_violation:
                    # Dose and OAR both acceptable -> gently increase the sparsity weight
                    old_sparse = self.lambda_info
                    self.lambda_info = min(self.lambda_info * adaptive_params['sparse_increase_factor'],
                                         adaptive_params['max_sparse_weight'])
                    adaptive_params['lambda_sparse_scale'] = self.lambda_info / old_sparse

                    if verbose:
                        print(f"\n  [Adaptive] Iter={k}: D95={d95_current:.2f} OK, OAR OK")
                        print(f"             sparsity weight: {old_sparse:.1f} -> {self.lambda_info:.1f}")

                elif has_oar_violation:
                    # OAR violation -> the strategy depends on the D95 status
                    old_dose = self.lambda_dose
                    old_sparse = self.lambda_info

                    # Key: if D95 already meets (or exceeds) the target, reduce the
                    # dose weight to protect the OAR
                    if d95_current >= target_d95:
                        # D95 meets target but OAR violates -> reduce the dose weight
                        # to give the OAR some room
                        violation_factor = min(max_oar_violation, 3.0)
                        dose_reduction = 0.95 - violation_factor * 0.02  # moderately reduce the dose weight
                        dose_reduction = max(dose_reduction, 0.8)  # reduce at most 20%

                        self.lambda_dose = max(self.lambda_dose * dose_reduction, 10000.0)  # keep a minimum dose weight
                        # Also slightly increase the sparsity weight to help reduce OAR dose
                        self.lambda_info = min(self.lambda_info * 1.1, adaptive_params['max_sparse_weight'])

                        if verbose:
                            print(f"\n  [Adaptive] Iter={k}: D95 meets target but OAR violates")
                            print(f"             D95={d95_current:.2f} >= {target_d95:.2f}, max violation: {max_oar_violation:.3f}")
                            print(f"             dose weight: {old_dose:.1f} -> {self.lambda_dose:.1f} (reduced to protect OAR)")
                            print(f"             sparsity weight: {old_sparse:.1f} -> {self.lambda_info:.1f}")
                    else:
                        # D95 below target and OAR violates -> strategy depends on the D95 gap
                        d95_gap = target_d95 - d95_current  # gap to the target
                        gap_ratio = d95_gap / target_d95  # gap ratio
                        old_layer = self.lambda_layer

                        if gap_ratio > 0.1:  # gap above 10% -> reduce the sparsity weight to raise D95
                            if gap_ratio > 0.3:
                                sparse_reduction = 0.5
                            else:
                                sparse_reduction = 0.7
                            self.lambda_info = max(self.lambda_info * sparse_reduction, 0.01)
                            self.lambda_layer = max(self.lambda_layer * sparse_reduction, 500.0)

                            if verbose:
                                print(f"\n  [Adaptive] Iter={k}: large D95 gap")
                                print(f"             D95={d95_current:.2f} < {target_d95:.2f} (gap {gap_ratio*100:.1f}%)")
                                print(f"             reducing sparsity to raise D95:")
                                print(f"             lambda_info: {old_sparse:.2f} -> {self.lambda_info:.2f}")
                                print(f"             lambda_layer: {old_layer:.1f} -> {self.lambda_layer:.1f}")
                        else:
                            # Gap below 10% -> D95 is near target; start increasing the
                            # sparsity weight. Also check target hotspots; a hotspot that is
                            # too high needs adjustment too.
                            sparse_boost = 1.2  # moderately increase the sparsity weight
                            self.lambda_layer = min(self.lambda_layer * sparse_boost, 100000.0)
                            self.lambda_info = min(self.lambda_info * sparse_boost, 10.0)

                            if verbose:
                                print(f"\n  [Adaptive] Iter={k}: D95 near target, increasing sparsity")
                                print(f"             D95={d95_current:.2f} < {target_d95:.2f} (gap {gap_ratio*100:.1f}%)")
                                print(f"             lambda_layer: {old_layer:.1f} -> {self.lambda_layer:.1f}")

                    adaptive_params['lambda_dose_scale'] = self.lambda_dose / old_dose
                    adaptive_params['lambda_sparse_scale'] = self.lambda_info / old_sparse

                elif d95_improving:
                    # Dose improving but below target -> gently increase the dose weight
                    old_dose = self.lambda_dose
                    dose_boost = adaptive_params['dose_increase_factor']
                    self.lambda_dose = min(self.lambda_dose * dose_boost, adaptive_params['max_dose_weight'])
                    adaptive_params['lambda_dose_scale'] = self.lambda_dose / old_dose

                    if verbose:
                        print(f"\n  [Adaptive] Iter={k}: D95={d95_current:.2f} improving")
                        print(f"             dose weight: {old_dose:.1f} -> {self.lambda_dose:.1f}")

                elif beam_sparsity_low:
                    # Beam sparsity insufficient -> increase the inter-beam sparsity weight
                    old_cpsparse = self.lambda_cpsparse
                    cpsparse_boost = 1.5  # stronger than the ordinary adjustment
                    self.lambda_cpsparse = min(self.lambda_cpsparse * cpsparse_boost,
                                             adaptive_params['max_cpsparse_weight'])

                    if verbose:
                        print(f"\n  [Adaptive] Iter={k}: beam sparsity={beam_sparsity:.1%} < {adaptive_params['target_beam_sparsity']:.1%}")
                        print(f"             inter-beam sparsity weight: {old_cpsparse:.1f} -> {self.lambda_cpsparse:.1f}")

                else:
                    # Dose stalled -> increase the dose weight and reduce the sparsity weight
                    old_dose = self.lambda_dose
                    old_sparse = self.lambda_info

                    self.lambda_dose = min(self.lambda_dose * adaptive_params['dose_increase_factor'],
                                         adaptive_params['max_dose_weight'])
                    self.lambda_info = max(self.lambda_info * adaptive_params['sparse_decrease_factor'],
                                         adaptive_params['min_sparse_weight'])

                    adaptive_params['lambda_dose_scale'] = self.lambda_dose / old_dose
                    adaptive_params['lambda_sparse_scale'] = self.lambda_info / old_sparse

                    if verbose:
                        print(f"\n  [Adaptive] Iter={k}: D95={d95_current:.2f} stalled")
                        print(f"             dose weight: {old_dose:.1f} -> {self.lambda_dose:.1f}")
                        print(f"             sparsity weight: {old_sparse:.1f} -> {self.lambda_info:.1f}")
            # ═══════════════════════════════════════════
            
            if phase1_done and phase_config is not None:
                if k % p2_support_check_interval == 0:
                    fixed_zero_mask_p2, kept_layer_count, frozen_layer_count = self.build_layer_support_fixed_zero_mask(w_new)

                    # Routine support inspection uses low-frequency logging; debug
                    # info is strengthened as the trigger window is approached.
                    if verbose and (
                        kept_layer_count < p2_proxy_trigger_start_layers
                        or (k % max(10, p2_support_check_interval * 2) == 0)
                    ):
                        print(
                            f"[P2-Support] iter={k}, kept_layers={kept_layer_count}, "
                            f"frozen_layers={frozen_layer_count}"
                        )

                    # Check the hard stop first, so a support that collapses through
                    # the window (e.g. 72 -> 30) is not mistakenly recorded as a snapshot.
                    if kept_layer_count <= p2_hard_stop_layers:
                        phase2_layer_guard_triggered = True
                        phase2_layer_guard_iter = k
                        phase2_layer_guard_layers = int(kept_layer_count)
                        if verbose:
                            print(f"[P2-Stop] hard-stop triggered at iter={k}, kept_layers={kept_layer_count}")
                        break

                    # If no collapse has occurred, record the most recent healthy
                    # support snapshot for the hard-stop fallback.
                    last_support_snapshot = {
                        'iter': k,
                        'w': w_new.copy(),
                        'fixed_zero_mask': fixed_zero_mask_p2.copy(),
                        'kept_layer_count': int(kept_layer_count),
                        'frozen_layer_count': int(frozen_layer_count),
                    }

                    # Once the kept layers enter the threshold window, a proxy
                    # candidate is triggered only per trigger_step layers lost.
                    if kept_layer_count < p2_proxy_trigger_start_layers:
                        trigger_level = self._get_phase2_trigger_level(
                            kept_layer_count,
                            trigger_start_layers=p2_proxy_trigger_start_layers,
                            trigger_step_layers=p2_proxy_trigger_step_layers,
                        )
                        if trigger_level > last_trigger_level:
                            last_trigger_level = trigger_level
                            proxy = self.evaluate_phase2_candidate_proxy(
                                w_candidate=w_new,
                                fixed_zero_mask=fixed_zero_mask_p2,
                                d_pres=d_pres,
                            )

                            candidate = {
                                'iter': k,
                                'w': w_new.copy(),
                                'fixed_zero_mask': fixed_zero_mask_p2.copy(),
                                'kept_layer_count': int(kept_layer_count),
                                'frozen_layer_count': int(frozen_layer_count),
                                'proxy_d95': float(proxy['proxy_d95']),
                                'proxy_underdose_violation': float(
                                    proxy['proxy_underdose_violation']
                                ),
                                'proxy_oar_violation': float(proxy['proxy_oar_violation']),
                                'proxy_target_dmax': float(proxy['proxy_target_dmax']),
                                'proxy_target_dmax_violation': float(
                                    proxy['proxy_target_dmax_violation']
                                ),
                                'proxy_score': float(proxy['proxy_score']),
                                'd_pres': float(d_pres),
                            }
                            # Evaluate the realized energy-switching cost of
                            # this support using the same 0.02 MU/fraction
                            # delivery threshold used in final reporting.
                            if (
                                p2_prefer_lower_elst
                                and self.time_regularizer is not None
                                and self.gantry_angles is not None
                            ):
                                try:
                                    candidate_mu = self._weights_to_fraction_mu(
                                        np.maximum(w_new, 0.0)
                                    )
                                    candidate_bdt = self.time_regularizer.calculate_physical_bdt(
                                        candidate_mu,
                                        self.gantry_angles,
                                        weight_threshold=0.02,
                                    )
                                    candidate['proxy_elst'] = float(candidate_bdt['ELST'])
                                    candidate['proxy_bdt'] = float(candidate_bdt['BDT'])
                                except (RuntimeError, ValueError, TypeError) as exc:
                                    candidate['proxy_elst'] = np.inf
                                    candidate['proxy_bdt'] = np.inf
                                    if verbose:
                                        print(
                                            f"[P2-Delivery] candidate ELST evaluation failed at iter={k}: {exc}"
                                        )
                            else:
                                candidate['proxy_elst'] = np.inf
                                candidate['proxy_bdt'] = np.inf
                            phase2_candidates.append(candidate)

                            if p2_candidate_keep_topk > 0 and len(phase2_candidates) > p2_candidate_keep_topk:
                                phase2_candidates = sorted(
                                    phase2_candidates,
                                    key=self._phase2_candidate_sort_key,
                                )[:p2_candidate_keep_topk]

                            if verbose:
                                print(
                                    f"[P2-Trigger] iter={k}, kept_layers={kept_layer_count}, "
                                    f"trigger_level={trigger_level}, proxy_D95={proxy['proxy_d95']:.2f}, "
                                    f"under={proxy['proxy_underdose_violation']:.4f}, "
                                    f"CTV_Dmax={proxy['proxy_target_dmax']:.2f}Gy"
                                    f"(+{proxy['proxy_target_dmax_violation']:.4f}), "
                                    f"OAR={proxy['proxy_oar_violation']:.4f}, "
                                    f"score={candidate['proxy_score']:.3f}"
                                )
            
            # FISTA update
            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
            momentum = (t - 1.0) / t_new
            y_next = w_new + momentum * (w_new - w)
            y = np.maximum(y_next, 0.0)

            if minimum_mu_projection:
                y, _ = self._project_minimum_mu_set(
                    y,
                    minimum_mu_thresholds,
                    fixed_zero_mask=combined_fixed_zero_mask,
                )
            
            # Phase 2 freezing: force frozen groups to remain zero.
            if phase1_done and frozen_mask is not None:
                y[frozen_mask] = 0.0
            if combined_fixed_zero_mask is not None:
                y[combined_fixed_zero_mask] = 0.0
            
            
            w_norm = np.linalg.norm(w)
            rel_change = np.linalg.norm(w_new - w) / (w_norm + 1e-12)
            w = w_new
            t = t_new
            
            # Update L only in non-fixed-step mode
            if not use_fixed_step:
                if restart_cooldown == 0:
                    L = max(1e-9, L * 0.9)
            
            if verbose and (k % 10 == 0 or k == 1):
                n_zeros = np.sum(w == 0.0)
                print(f"[FISTA] Iter={k:4d} | Total Loss={current_total_loss:.4e} | Step={step:.1e} | Rel={rel_change:.1e} | Zeros={n_zeros}")
            
            # Convergence check
            if rel_change < tol:
                if phase_config is not None and not phase1_done:
                    if k >= phase1_min_iter:
                        phase1_iters = k
                        if verbose:
                            print(f"\nPhase 1 converged at iter {k}; switching next iteration.")
                elif phase_config is not None:
                    if (k - phase1_iters) >= phase2_min_iter:
                        if verbose:
                            print(f"\nPhase 2 converged at iter {k}.")
                        break
                elif k >= min_iter:
                    if verbose:
                        print(f"\nFISTA converged at iter {k}.")
                    break
            if phase_config is not None and phase1_done and k >= phase2_end_iter:
                if verbose:
                    print(f"\nPhase 2 reached its maximum of {phase2_max_stage_iters} iterations.")
                break
        
        if phase_config is not None:
            if phase2_checkpoint_loaded:
                selected_candidate = phase2_checkpoint_data['selected_candidate']
                final_w = phase2_checkpoint_data['w'].copy()
                final_message = "FISTA skipped Phase 1/2 (reused selected Phase 2 checkpoint)"
                if verbose:
                    print(
                        f"  Phase 2 checkpoint reused: "
                        f"selected_iter={selected_candidate.get('iter')}, "
                        f"kept_layers={selected_candidate.get('kept_layer_count')}"
                    )
            elif len(phase2_candidates) > 0:
                if p2_matched_kept_layers is not None:
                    best_candidate = self._select_matched_layer_candidate(
                        phase2_candidates,
                        matched_kept_layers=p2_matched_kept_layers,
                        proxy_d95_floor=p2_proxy_d95_floor,
                    )
                    selection_description = (
                        "matched-layer first dose-feasible candidate"
                    )
                else:
                    best_candidate = self._select_phase2_candidate(
                        phase2_candidates,
                        proxy_score_tolerance=p2_proxy_score_tolerance,
                        proxy_d95_floor=p2_proxy_d95_floor,
                        target_dmax_violation_max=p2_target_dmax_violation_max,
                        oar_violation_max=p2_oar_violation_max,
                        prefer_lower_elst=p2_prefer_lower_elst,
                    )
                    selection_description = "proxy-ranked candidate"
                selected_candidate = best_candidate
                final_w = best_candidate['w'].copy()
                final_message = (
                    f"FISTA finished (Phase 2 selected {selection_description})"
                )
                if verbose:
                    print(
                        f"  Phase 2 selected {selection_description}: "
                        f"iter={best_candidate['iter']}, "
                        f"kept_layers={best_candidate['kept_layer_count']}, "
                        f"proxy_D95={best_candidate['proxy_d95']:.2f} Gy, "
                        f"under={best_candidate.get('proxy_underdose_violation', np.nan):.4f}, "
                        f"CTV_Dmax={best_candidate.get('proxy_target_dmax', np.nan):.2f} Gy "
                        f"(+{best_candidate.get('proxy_target_dmax_violation', np.nan):.4f}), "
                        f"OAR={best_candidate['proxy_oar_violation']:.4f}, "
                        f"score={best_candidate.get('proxy_score', np.nan):.3f}, "
                        f"proxy_ELST={best_candidate.get('proxy_elst', np.nan):.3f}s"
                    )
            elif phase2_layer_guard_triggered and last_support_snapshot is not None:
                selected_candidate = {
                    'iter': int(last_support_snapshot['iter']),
                    'kept_layer_count': int(last_support_snapshot['kept_layer_count']),
                    'proxy_d95': None,
                    'proxy_oar_violation': None,
                }
                final_w = last_support_snapshot['w'].copy()
                final_message = "FISTA finished (Phase 2 hard-stop triggered, returned last support snapshot)"
                if verbose:
                    print(
                        f"  After Phase 2 hard-stop, fell back to the latest support snapshot: "
                        f"iter={last_support_snapshot['iter']}, "
                        f"kept_layers={last_support_snapshot['kept_layer_count']}"
                    )
            else:
                final_w = w.copy()
                final_iter = int(max(k - 1, 0)) if phase2_layer_guard_triggered else int(k)
                selected_candidate = {
                    'iter': final_iter,
                    'kept_layer_count': None,
                    'proxy_d95': None,
                    'proxy_oar_violation': None,
                }
                try:
                    _, final_kept_layer_count, _ = self.build_layer_support_fixed_zero_mask(final_w)
                    selected_candidate['kept_layer_count'] = int(final_kept_layer_count)
                except Exception:
                    pass
                final_message = "FISTA finished (Phase 2 no candidate triggered, returned last iterate)"
                if verbose:
                    print("  Phase 2 triggered no usable candidate; returning the last iterate")

            final_loss, _ = self.eval_full_objective(final_w, lambda_l1=lambda_l1)
            final_loss = float(final_loss)

            if (
                phase2_checkpoint_save
                and phase2_checkpoint_path
                and not phase2_checkpoint_loaded
            ):
                self._save_phase2_checkpoint(
                    phase2_checkpoint_path,
                    w=final_w,
                    completed_iter=k,
                    selected_candidate=selected_candidate,
                    L=L,
                    rel_change=rel_change,
                    phase1_iters=phase1_iters,
                    d_pres=d_pres,
                    target_d95_ratio=target_d95_ratio,
                    final_loss=final_loss,
                    hard_stop_triggered=phase2_layer_guard_triggered,
                    hard_stop_iter=phase2_layer_guard_iter,
                    hard_stop_layers=phase2_layer_guard_layers,
                    candidate_count=len(phase2_candidates),
                )
                if verbose:
                    print(f"  Phase 2 checkpoint saved: {phase2_checkpoint_path}")
        else:
            if track_best_full_iterate:
                final_w = best_full_w.copy()
                final_loss = float(best_full_loss)
                final_message = "FISTA finished (Phase 3 returned minimum true full-objective iterate)"
                if verbose:
                    print(
                        f"  Phase 3 selected the iterate with minimum true total loss: "
                        f"iter={best_full_iter}, loss={best_full_loss:.6e}, "
                        f"last_iter={k}, last_loss={last_true_full_loss:.6e}"
                    )
            else:
                final_w = last_accepted_w.copy()
                final_loss_eval, _ = self.eval_full_objective(final_w, lambda_l1=lambda_l1)
                final_loss = float(final_loss_eval)
                final_message = "FISTA finished (returned final accepted iterate)"

        return {
            "w_opt": final_w,
            "loss": final_loss,
            "success": True,
            "message": final_message,
            "nit": k,
            "last_step_size": float(1.0 / L),
            "final_L": float(L),
            "rel_change": float(rel_change),
            "adaptive_params": adaptive_params,  # final weight multipliers
            "phase2_selected_iter": (
                int(selected_candidate['iter'])
                if selected_candidate is not None and selected_candidate.get('iter') is not None
                else None
            ),
            "phase2_selected_kept_layers": (
                int(selected_candidate['kept_layer_count'])
                if selected_candidate is not None and selected_candidate.get('kept_layer_count') is not None
                else None
            ),
            "phase2_selected_proxy_d95": (
                float(selected_candidate['proxy_d95'])
                if selected_candidate is not None and selected_candidate.get('proxy_d95') is not None
                else None
            ),
            "phase2_selected_proxy_oar_violation": (
                float(selected_candidate['proxy_oar_violation'])
                if selected_candidate is not None and selected_candidate.get('proxy_oar_violation') is not None
                else None
            ),
            "phase2_selected_proxy_underdose_violation": (
                float(selected_candidate['proxy_underdose_violation'])
                if selected_candidate is not None
                and selected_candidate.get('proxy_underdose_violation') is not None
                else None
            ),
            "phase2_selected_proxy_target_dmax": (
                float(selected_candidate['proxy_target_dmax'])
                if selected_candidate is not None
                and selected_candidate.get('proxy_target_dmax') is not None
                else None
            ),
            "phase2_selected_proxy_target_dmax_violation": (
                float(selected_candidate['proxy_target_dmax_violation'])
                if selected_candidate is not None
                and selected_candidate.get('proxy_target_dmax_violation') is not None
                else None
            ),
            "phase2_selected_candidate_score": (
                float(selected_candidate['proxy_score'])
                if selected_candidate is not None and selected_candidate.get('proxy_score') is not None
                else None
            ),
            "phase2_hard_stop_triggered": phase2_layer_guard_triggered,
            "phase2_hard_stop_iter": phase2_layer_guard_iter,
            "phase2_hard_stop_layers": phase2_layer_guard_layers,
            "phase2_candidate_count": int(
                phase2_candidate_count_reported
                if phase2_candidate_count_reported is not None
                else len(phase2_candidates)
            ),
            "phase2_checkpoint_reused": bool(phase2_checkpoint_loaded),
            "phase2_matched_target_layers": p2_matched_kept_layers,
            "phase3_best_iter": best_full_iter,
            "phase3_best_loss": (
                float(best_full_loss) if track_best_full_iterate else None
            ),
            "phase3_last_iter_loss": (
                float(last_true_full_loss) if track_best_full_iterate else None
            ),
        }



    def _cap_time_gradient_with_dose(self, grad_dose: np.ndarray, grad_time_weighted: np.ndarray, ratio_cap: float = 0.10) -> np.ndarray:
        """Cap the time-gradient strength by the dose-gradient norm so the time term cannot dominate."""
        if grad_time_weighted is None:
            return grad_time_weighted
        nd = float(np.linalg.norm(grad_dose))
        nt = float(np.linalg.norm(grad_time_weighted))
        if nd <= 0.0 or nt <= 0.0:
            return grad_time_weighted
        max_nt = float(ratio_cap) * nd
        if nt > max_nt:
            grad_time_weighted = grad_time_weighted * (max_nt / (nt + 1e-12))
        return grad_time_weighted

    def _rebalance_effective_lambdas(self, w: np.ndarray, info_ratio_cap: float, time_ratio_cap: float, verbose: bool = False):
        """Set internal effective weights at stage entry/switch points based on get_gradient_ratios."""
        if bool(getattr(self, 'paper_mode', False)):
            self.lambda_info_eff = float(max(getattr(self, 'lambda_info', 0.0), 0.0))
            self.lambda_time_eff = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
            self.info_grad_ratio_cap = np.inf
            self.time_grad_ratio_cap = np.inf
            return
        norm_dose, norm_info, norm_time = self.get_gradient_ratios(w)

        base_info = float(getattr(self, 'lambda_info', 0.0))
        base_time = float(getattr(self, 'lambda_time', 0.0))

        # Save the ratio caps for later time-gradient clipping
        self.info_grad_ratio_cap = float(info_ratio_cap)
        self.time_grad_ratio_cap = float(time_ratio_cap)

        info_eff = base_info
        if norm_info > 1e-16 and base_info > 0.0:
            info_eff = min(base_info, info_ratio_cap * (self.lambda_dose * norm_dose) / (norm_info + 1e-12))

        time_eff = base_time
        if norm_time > 1e-16 and base_time > 0.0:
            time_eff = min(base_time, time_ratio_cap * (self.lambda_dose * norm_dose) / (norm_time + 1e-12))

        self.lambda_info_eff = float(max(info_eff, 0.0))
        self.lambda_time_eff = float(max(time_eff, 0.0))

        if verbose:
            print(
                f"  [GradBalance] ||g_dose||={norm_dose:.3e}, ||g_info||={norm_info:.3e}, ||g_time||={norm_time:.3e} | "
                f"λ_info_eff={self.lambda_info_eff:.3e} (base {base_info:.3e}), "
                f"λ_time_eff={self.lambda_time_eff:.3e} (base {base_time:.3e})"
            )

    def _build_frozen_auxiliary(self, z: np.ndarray) -> dict:
        """Build one iteration's cached guard and time-scale tuple at ``z``."""
        aux = {}
        if self.info_sparsity is not None:
            aux['info_guards'] = self.info_sparsity.build_frozen_guards(z)
        if self.time_regularizer is not None:
            aux['time_state'] = self.time_regularizer.build_frozen_surrogate(
                np.asarray(z, dtype=float) / float(self.num_fractions)
            )
        return aux

    def eval_smooth_loss_and_grad(
        self,
        w: np.ndarray,
        calc_grad: bool = True,
        verbose: bool = False,
        frozen_aux: dict | None = None,
    ):
        """
        Smooth objective for FISTA:
            dose + info + time
        (prox handles group-lasso + l1 + mask indicator)
        """
        w = np.maximum(w, 0)

        paper_mode = bool(getattr(self, 'paper_mode', False))
        lambda_info_eff = float(
            self.lambda_info if paper_mode else getattr(self, 'lambda_info_eff', self.lambda_info)
        )
        lambda_time_used = float(max(getattr(self, 'lambda_time_sched', self.lambda_time), 0.0))
        if paper_mode:
            lambda_time_eff = lambda_time_used
        else:
            lambda_time_eff_cap = float(max(getattr(self, 'lambda_time_eff', self.lambda_time), 0.0))
            lambda_time_base = float(max(getattr(self, 'lambda_time', 0.0), 0.0))
            if lambda_time_base > 1e-12:
                time_eff_scale = min(1.0, lambda_time_eff_cap / (lambda_time_base + 1e-12))
            else:
                time_eff_scale = 1.0
            lambda_time_eff = lambda_time_used * time_eff_scale

        # 1) Dose
        loss_dose_raw, grad_dose_raw = self.dose_fidelity.compute_total_dose_fidelity(
            w, self.target_config, self.oar_configs, calc_grad=calc_grad
        )
        loss_dose = self.lambda_dose * loss_dose_raw

        grad_dose = None
        if calc_grad:
            grad_dose = self.lambda_dose * grad_dose_raw

        # 2) Info
        loss_info = 0.0
        grad_info = np.zeros(self.S_global) if calc_grad else None
        if (
            self.info_sparsity is not None
            and lambda_info_eff > 0
            and (self.lambda_layer > 0 or self.lambda_cp > 0 or self.lambda_spot > 0)
        ):
            self.info_sparsity.update_weights(
                mu_layer=self.lambda_layer,
                mu_cp=self.lambda_cp,
                mu_spot=self.lambda_spot,
            )
            loss_info_raw, grad_info_raw = self.info_sparsity.compute_triple_sparsity(
                w,
                frozen_guards=(frozen_aux or {}).get('info_guards'),
            )
            loss_info = lambda_info_eff * loss_info_raw
            if calc_grad:
                grad_info = lambda_info_eff * grad_info_raw

        # 3) Time
        loss_time = 0.0
        grad_time = np.zeros(self.S_global) if calc_grad else None
        if self.time_regularizer is not None and lambda_time_eff > 0:
            w_time = w / float(self.num_fractions)
            loss_time_raw, grad_time_raw = self.time_regularizer.compute_time_regularization(
                w_time,
                lambda_intra=self.lambda_intra,
                lambda_inter=self.lambda_inter,
                gamma_binary=0.0 if paper_mode else self.gamma_binary_current,
                frozen_state=(frozen_aux or {}).get('time_state'),
            )
            loss_time = lambda_time_eff * loss_time_raw
            if calc_grad:
                grad_time = lambda_time_eff * (grad_time_raw / float(self.num_fractions))
                if not paper_mode:
                    time_cap = float(getattr(self, 'time_grad_ratio_cap', 0.10))
                    grad_time = self._cap_time_gradient_with_dose(
                        grad_dose, grad_time, ratio_cap=time_cap
                    )

        total_loss = loss_dose + loss_info + loss_time
        total_grad = None
        if calc_grad:
            total_grad = grad_dose + grad_info + grad_time

        if verbose:
            print(f"smooth: dose={loss_dose:.3e}, info={loss_info:.3e}, time={loss_time:.3e}")

        return total_loss, total_grad, (loss_dose, loss_info, loss_time)

    def eval_smooth_loss_only(self, w: np.ndarray, frozen_aux: dict | None = None):
        loss_smooth, _, _ = self.eval_smooth_loss_and_grad(
            w, calc_grad=False, verbose=False, frozen_aux=frozen_aux
        )
        return loss_smooth

    def eval_full_objective(
        self, w: np.ndarray, lambda_l1: float = 0.0, frozen_aux: dict | None = None
    ):
        """
        Full objective for monitoring:
            dose + info + time + group_lasso + l1
        """
        w = np.maximum(w, 0)

        f_smooth, _, smooth_comps = self.eval_smooth_loss_and_grad(
            w, calc_grad=False, verbose=False, frozen_aux=frozen_aux
        )

        loss_gl = 0.0
        if self.info_sparsity is not None and self.lambda_group_lasso > 0:
            loss_gl_raw, _ = self.info_sparsity.compute_group_lasso_layer(w)
            loss_gl = self.lambda_group_lasso * loss_gl_raw

        loss_l1 = float(lambda_l1) * float(np.sum(w))

        total_loss = f_smooth + loss_gl + loss_l1
        detail = {
            'dose': float(smooth_comps[0]),
            'info': float(smooth_comps[1]),
            'time': float(smooth_comps[2]),
            'group_lasso': float(loss_gl),
            'l1': float(loss_l1),
            'smooth_loss': float(f_smooth),
            'full_loss_no_l1': float(f_smooth + loss_gl),
            'full_loss': float(total_loss),
        }
        return total_loss, detail

    def get_gradient_ratios(self, w: np.ndarray):
        """
        Compute the norms of the [dose, sparsity, time] gradients for adaptive
        weight balancing.
        Returns: (norm_dose, norm_info, norm_time)
        """
        w = np.maximum(w, 0)

        _, grad_dose = self.dose_fidelity.compute_total_dose_fidelity(
            w, self.target_config, self.oar_configs, calc_grad=True
        )
        norm_dose = np.linalg.norm(grad_dose)

        if self.info_sparsity is not None:
            old_mu_layer = getattr(self.info_sparsity, 'mu_layer', None)
            old_mu_cp = getattr(self.info_sparsity, 'mu_cp', None)
            old_mu_spot = getattr(self.info_sparsity, 'mu_spot', None)

            try:
                if hasattr(self.info_sparsity, 'update_weights'):
                    self.info_sparsity.update_weights(mu_layer=1.0, mu_cp=1.0, mu_spot=0.0)
                else:
                    if old_mu_layer is not None:
                        self.info_sparsity.mu_layer = 1.0
                    if old_mu_cp is not None:
                        self.info_sparsity.mu_cp = 1.0
                    if old_mu_spot is not None:
                        self.info_sparsity.mu_spot = 0.0

                _, grad_info = self.info_sparsity.compute_triple_sparsity(w)
            finally:
                if hasattr(self.info_sparsity, 'update_weights'):
                    self.info_sparsity.update_weights(
                        mu_layer=old_mu_layer,
                        mu_cp=old_mu_cp,
                        mu_spot=old_mu_spot,
                    )
                else:
                    if old_mu_layer is not None:
                        self.info_sparsity.mu_layer = old_mu_layer
                    if old_mu_cp is not None:
                        self.info_sparsity.mu_cp = old_mu_cp
                    if old_mu_spot is not None:
                        self.info_sparsity.mu_spot = old_mu_spot

            norm_info = np.linalg.norm(grad_info)
        else:
            norm_info = 0.0

        if self.time_regularizer is not None:
            w_time = w / float(self.num_fractions)
            _, grad_time_raw = self.time_regularizer.compute_time_regularization(
                w_time, lambda_intra=1.0, lambda_inter=1.0, gamma_binary=0.0
            )
            grad_time = grad_time_raw / float(self.num_fractions)
            norm_time = np.linalg.norm(grad_time)
        else:
            norm_time = 0.0

        return norm_dose, norm_info, norm_time
