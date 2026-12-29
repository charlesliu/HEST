"""
Dose fidelity term implementation.

Follows the normalized quadratic hinge loss defined in the HEST paper and
its supplementary material. Sparse matrices are supported; the average
(mean) is used instead of the sum.
"""

import gc
import os
import numpy as np
import h5py
from typing import Dict, Tuple, Optional, List, Any
from scipy.sparse import issparse, csc_matrix


class DoseProxy:
    def __init__(self, d_union: np.ndarray, union_indices: np.ndarray, global_to_local: np.ndarray, V_global: int):
        self.d_union = d_union
        self.union_indices = union_indices
        self.global_to_local = global_to_local
        self.V_global = int(V_global)

    @property
    def shape(self):
        return (self.V_global,)

    def __getitem__(self, idx):
        local = self.global_to_local[idx]
        if np.any(local < 0):
            raise ValueError("indices not in union; add this ROI to union or use compute_dose_full()")
        return self.d_union[local]

    def __array__(self, dtype=None):
        full = np.full(self.V_global, np.nan, dtype=float)
        full[self.union_indices] = self.d_union
        return full.astype(dtype) if dtype is not None else full


class DoseFidelity:
    """
    Dose fidelity term calculator. Supports both sparse and dense matrices.
    """

    def __init__(self, dij, cst=None):
        """
        Initialize the dose fidelity calculator.

        Parameters
        ----------
        dij: dose influence matrix [V × S_global] (sparse or dense)
        cst: structure constraint table (optional)
        """
        self.dij = dij  # dose influence matrix D_inf
        self.V = dij.shape[0]  # total number of voxels
        self.S_global = dij.shape[1]  # total number of spots
        self.cst = cst
        self.is_sparse = issparse(dij)
        self.V_global = self.V
        self._restricted = False
        self.union_indices = None
        self._global_to_local = None
        self.dij_obj = None
        self.dij_full = self.dij

        if self.is_sparse:
            print(f"  Sparse matrix mode active (memory saving)")
        else:
            print(f"  Dense matrix mode active")

    def restrict_to_voxels(self, union_indices: np.ndarray, V_global: int):
        union_indices = np.unique(np.asarray(union_indices, dtype=np.int64))

        if issparse(self.dij_full):
            self.dij_full = self.dij_full.tocsr(copy=False)

        self.dij_obj = self.dij_full[union_indices, :]
        if issparse(self.dij_obj):
            self.dij_obj = self.dij_obj.tocsr(copy=False)

        self._global_to_local = np.full(int(V_global), -1, dtype=np.int32)
        self._global_to_local[union_indices] = np.arange(len(union_indices), dtype=np.int32)

        self._restricted = True
        self.V_global = int(V_global)
        self.union_indices = union_indices

        print(f"Restricted dose matrix: V_global={V_global} -> V_obj={len(union_indices)}")

    def has_full_dij(self) -> bool:
        return self.dij_full is not None

    def has_restricted_dij(self) -> bool:
        return self.dij_obj is not None

    def describe_memory_state(self) -> Dict[str, Any]:
        restricted_shape = None
        if self.dij_obj is not None and hasattr(self.dij_obj, 'shape'):
            restricted_shape = tuple(self.dij_obj.shape)
        state = {
            'has_full_dij': bool(self.dij_full is not None),
            'has_restricted_dij': bool(self.dij_obj is not None),
            'restricted_shape': restricted_shape,
            'is_restricted': bool(self._restricted),
        }
        print(f"[DoseFidelityMemory] {state}")
        return state

    def release_full_dij(self):
        """Release the full Dij; the restricted Dij (if any) is kept for optimization."""
        if self._restricted and self.dij_obj is not None:
            self.dij = self.dij_obj
        else:
            self.dij = None
        self.dij_full = None
        gc.collect()

    def release_restricted_dij(self):
        """Release the restricted Dij (memory cleanup after robust aggregation)."""
        self.dij_obj = None
        self.union_indices = None
        self._global_to_local = None
        self._restricted = False
        self.dij = self.dij_full if self.dij_full is not None else None
        gc.collect()


    def _to_local_indices(self, global_indices):
        local = self._global_to_local[global_indices]
        if np.any(local < 0):
            raise ValueError("indices not in union; add this ROI to union or use compute_dose_full()")
        return local

    def _rows_T_dot(self, global_indices, coeff):
        if not self._restricted:
            if self.dij_full is None:
                raise RuntimeError("full Dij has been released; row back-propagation is unavailable in non-restricted mode")
            return self.dij_full[global_indices, :].T @ coeff
        if self.dij_obj is None:
            raise RuntimeError("restricted Dij has been released; row back-propagation is unavailable")
        local = self._to_local_indices(global_indices)
        return self.dij_obj[local, :].T @ coeff

    def compute_dose(self, w: np.ndarray) -> np.ndarray:
        """
        Compute the actual dose distribution.
        d_actual = D_inf @ w

        Parameters
        ----------
        w: spot intensity vector [S_global]

        Returns
        -------
        d_actual: actual dose distribution [V]
        """
        if not self._restricted:
            if self.dij_full is None:
                raise RuntimeError("full Dij has been released; dose cannot be computed in non-restricted mode")
            return self.dij_full @ w

        if self.dij_obj is None:
            raise RuntimeError("restricted Dij has been released; dose cannot be computed")

        d_union = self.dij_obj @ w
        return DoseProxy(d_union, self.union_indices, self._global_to_local, self.V_global)

    def compute_dose_full(self, w: np.ndarray) -> np.ndarray:
        if self.dij_full is None:
            raise RuntimeError("full Dij is not in memory. Reload the nominal full Dij before calling compute_dose_full()")
        return self.dij_full @ w

    def compute_dose_subset(self, w: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """
        Compute the dose for a subset of voxels.

        Parameters
        ----------
        w: spot intensity vector [S_global]
        indices: voxel indices

        Returns
        -------
        d_subset: subset dose [len(indices)]
        """
        if not self._restricted:
            if self.dij_full is None:
                raise RuntimeError("full Dij has been released; subset dose cannot be computed")
            return self.dij_full[indices, :] @ w

        if self.dij_obj is None:
            raise RuntimeError("restricted Dij has been released; subset dose cannot be computed")

        local = self._to_local_indices(indices)
        return self.dij_obj[local, :] @ w

    def target_underdose_penalty(
        self, w: np.ndarray, target_indices: np.ndarray,
        d_pres: float, lambda_min: float = 1.0, p_min: float = 2.0,
        calc_grad: bool = True,
    ) -> Tuple[float, np.ndarray]:

        # Compute the dose (required to evaluate the loss)
        d_target = self.compute_dose_subset(w, target_indices)
        N = len(target_indices)
        if N == 0: return 0.0, np.zeros(self.S_global) if calc_grad else None

        norm_factor = d_pres + 1e-6
        diff = d_pres - d_target
        rel_underdose = np.maximum(0, diff) / norm_factor

        # Compute the loss
        loss = lambda_min * np.mean(rel_underdose ** p_min)

        # Key optimization: return immediately when no gradient is required
        if not calc_grad:
            return loss, None

        # Compute the gradient (the most expensive step, involving D.T multiplication)
        if p_min == 2.0:
            grad_coeff = -lambda_min * p_min * rel_underdose / norm_factor
        else:
            grad_coeff = -lambda_min * p_min * (rel_underdose ** (p_min - 1)) / norm_factor

        grad_coeff /= N
        grad_coeff[diff <= 0] = 0
        grad = self._rows_T_dot(target_indices, grad_coeff)

        return loss, grad

    def target_cvar_underdose_penalty(
        self,
        w: np.ndarray,
        target_indices: np.ndarray,
        d_threshold: float,
        lambda_d95: float = 1.0,
        alpha: float = 0.05,
        p: float = 2.0,
        calc_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        d_target = self.compute_dose_subset(w, target_indices)
        N = len(target_indices)
        if N == 0:
            return 0.0, (np.zeros(self.S_global) if calc_grad else None)

        norm = float(d_threshold) + 1e-6
        under = np.maximum(0.0, float(d_threshold) - d_target) / norm

        k = max(1, int(np.ceil(float(alpha) * N)))
        if k >= N:
            top_idx = np.arange(N)
        else:
            top_idx = np.argpartition(under, -k)[-k:]

        under_top = under[top_idx]
        loss = float(lambda_d95) * float(np.mean(under_top ** float(p)))

        if not calc_grad:
            return loss, None

        grad_coeff = np.zeros(N, dtype=float)
        if float(p) == 2.0:
            grad_coeff[top_idx] = -float(lambda_d95) * float(p) * under_top / norm / float(k)
        else:
            grad_coeff[top_idx] = -float(lambda_d95) * float(p) * (under_top ** (float(p) - 1.0)) / norm / float(k)

        grad_coeff[(float(d_threshold) - d_target) <= 0] = 0.0

        grad = self._rows_T_dot(target_indices, grad_coeff)
        return loss, grad

    def target_cvar_upper_d95_penalty(
        self,
        w: np.ndarray,
        target_indices: np.ndarray,
        d_threshold: float,
        lambda_d95_max: float = 1.0,
        alpha: float = 0.05,
        p: float = 2.0,
        calc_grad: bool = True,
    ) -> Tuple[float, Optional[np.ndarray]]:
        """
        Approximate constraint D95 <= d_threshold.

        D95 is the low percentile (5th percentile) of the target dose
        distribution, so its upper bound should act on the alpha fraction of
        lowest-dose voxels rather than the highest-dose voxels.
        """
        d_target = self.compute_dose_subset(w, target_indices)
        N = len(target_indices)
        if N == 0:
            return 0.0, (np.zeros(self.S_global) if calc_grad else None)

        norm = float(d_threshold) + 1e-6
        k = max(1, int(np.ceil(float(alpha) * N)))
        if k >= N:
            low_idx = np.arange(N)
        else:
            low_idx = np.argpartition(d_target, k - 1)[:k]

        d_low = d_target[low_idx]
        over_low = np.maximum(0.0, d_low - float(d_threshold)) / norm
        loss = float(lambda_d95_max) * float(np.mean(over_low ** float(p)))

        if not calc_grad:
            return loss, None

        grad_coeff = np.zeros(N, dtype=float)
        if float(p) == 2.0:
            grad_coeff_low = float(lambda_d95_max) * float(p) * over_low / norm / float(k)
        else:
            grad_coeff_low = (
                float(lambda_d95_max)
                * float(p)
                * (over_low ** (float(p) - 1.0))
                / norm
                / float(k)
            )

        grad_coeff_low[(d_low - float(d_threshold)) <= 0] = 0.0
        grad_coeff[low_idx] = grad_coeff_low

        grad = self._rows_T_dot(target_indices, grad_coeff)
        return loss, grad

    def target_cvar_hotspot_penalty(
        self,
        w: np.ndarray,
        target_indices: np.ndarray,
        d_threshold: float,
        lambda_hotspot: float = 1.0,
        alpha: float = 0.01,
        p: float = 2.0,
        calc_grad: bool = True,
    ) -> Tuple[float, Optional[np.ndarray]]:
        """
        Constrain the high-dose tail of the target, approximately suppressing
        Dmax / hotspots.

        Unlike averaging over all over-dose voxels, this focuses on the hottest
        alpha fraction of voxels, making it more sensitive to small-volume but
        very high hotspots.
        """
        d_target = self.compute_dose_subset(w, target_indices)
        N = len(target_indices)
        if N == 0:
            return 0.0, (np.zeros(self.S_global) if calc_grad else None)

        norm = float(d_threshold) + 1e-6
        k = max(1, int(np.ceil(float(alpha) * N)))
        if k >= N:
            hot_idx = np.arange(N)
        else:
            hot_idx = np.argpartition(d_target, N - k)[N - k:]

        d_hot = d_target[hot_idx]
        over_hot = np.maximum(0.0, d_hot - float(d_threshold)) / norm
        loss = float(lambda_hotspot) * float(np.mean(over_hot ** float(p)))

        if not calc_grad:
            return loss, None

        grad_coeff = np.zeros(N, dtype=float)
        if float(p) == 2.0:
            grad_coeff_hot = float(lambda_hotspot) * float(p) * over_hot / norm / float(k)
        else:
            grad_coeff_hot = (
                float(lambda_hotspot)
                * float(p)
                * (over_hot ** (float(p) - 1.0))
                / norm
                / float(k)
            )

        grad_coeff_hot[(d_hot - float(d_threshold)) <= 0] = 0.0
        grad_coeff[hot_idx] = grad_coeff_hot

        grad = self._rows_T_dot(target_indices, grad_coeff)
        return loss, grad

    def target_overdose_penalty(
        self, w: np.ndarray, target_indices: np.ndarray,
        d_max: float, lambda_max: float = 1.0, p_max: float = 2.0,
        calc_grad: bool = True,
    ) -> Tuple[float, np.ndarray]:

        d_target = self.compute_dose_subset(w, target_indices)
        N = len(target_indices)
        if N == 0: return 0.0, np.zeros(self.S_global) if calc_grad else None

        norm_factor = d_max + 1e-6
        diff = d_target - d_max
        rel_overdose = np.maximum(0, diff) / norm_factor

        loss = lambda_max * np.mean(rel_overdose ** p_max)

        if not calc_grad: return loss, None

        if p_max == 2.0:
            grad_coeff = lambda_max * p_max * rel_overdose / norm_factor
        else:
            grad_coeff = lambda_max * p_max * (rel_overdose ** (p_max - 1)) / norm_factor

        grad_coeff /= N
        grad_coeff[diff <= 0] = 0
        grad = self._rows_T_dot(target_indices, grad_coeff)

        return loss, grad

    def oar_max_dose_penalty(
        self, w: np.ndarray, oar_indices: np.ndarray,
        d_max: float, lambda_max: float = 1.0, p_max: float = 2.0,
        calc_grad: bool = True,
    ) -> Tuple[float, np.ndarray]:

        d_oar = self.compute_dose_subset(w, oar_indices)
        N = len(oar_indices)
        if N == 0: return 0.0, np.zeros(self.S_global) if calc_grad else None

        norm_factor = d_max + 1e-6
        diff = d_oar - d_max
        rel_excess = np.maximum(0, diff) / norm_factor

        loss = lambda_max * np.mean(rel_excess ** p_max)

        if not calc_grad: return loss, None

        if p_max == 2.0:
            grad_coeff = lambda_max * p_max * rel_excess / norm_factor
        else:
            grad_coeff = lambda_max * p_max * (rel_excess ** (p_max - 1)) / norm_factor

        grad_coeff /= N
        grad_coeff[diff <= 0] = 0
        grad = self._rows_T_dot(oar_indices, grad_coeff)

        return loss, grad

    def oar_mean_dose_penalty(
        self, w: np.ndarray, oar_indices: np.ndarray,
        d_mean: float, lambda_mean: float = 1.0, p_mean: float = 2.0,
        calc_grad: bool = True,
    ) -> Tuple[float, np.ndarray]:
        """OAR mean dose penalty (loss-only acceleration supported)."""

        # 1. Compute the dose (required)
        d_oar = self.compute_dose_subset(w, oar_indices)

        # Return directly when there are no voxels
        if len(d_oar) == 0:
            return 0.0, np.zeros(self.S_global) if calc_grad else None

        # 2. Compute the loss
        d_oar_mean = np.mean(d_oar)
        excess_mean = max(0, d_oar_mean - d_mean)
        loss = lambda_mean * (excess_mean ** p_mean)

        # Skip the expensive self.dij[...] @ ... matrix multiplication when
        # no gradient is required.
        if not calc_grad:
            return loss, None

        # 3. Compute the gradient (reached only when calc_grad=True)
        if excess_mean > 0:
            # Chain rule: d(Loss)/dw = d(Loss)/d(Mean) * d(Mean)/dw
            # d(Mean)/dw = (1/N) * sum(d_i/dw) = (1/N) * (ones vector * Dij)

            if p_mean == 2.0:
                grad_scale = lambda_mean * p_mean * excess_mean
            else:
                grad_scale = lambda_mean * p_mean * (excess_mean ** (p_mean - 1))

            # The derivative of the mean carries a 1/N factor
            grad_scale /= len(oar_indices)

            # Matrix multiplication: D^T * ones * scalar.
            # Equivalent to summing the rows corresponding to the OAR, then
            # multiplying by the coefficient; the ones vector indicates that
            # the mean derivative contributes uniformly.
            ones_vec = np.ones(len(oar_indices), dtype=float)
            grad = self._rows_T_dot(oar_indices, ones_vec) * grad_scale
        else:
            # Gradient is zero when the limit is not exceeded
            grad = np.zeros(self.S_global)

        return loss, grad

    def compute_total_dose_fidelity(
        self, w: np.ndarray, target_config: Dict, oar_configs: list,
        calc_grad: bool = True,
    ) -> Tuple[float, Optional[np.ndarray]]:

        total_loss = 0.0
        total_grad = np.zeros(self.S_global) if calc_grad else None  # initialized only when needed
        # 1. Target underdose
        l, g = self.target_underdose_penalty(
            w, target_config['indices'], target_config['d_pres'],
            target_config.get('lambda_min', 1.0), target_config.get('p_min', 2.0),
            calc_grad=calc_grad
        )
        total_loss += l
        if calc_grad:
            total_grad += g

        # 2. Target overdose
        l, g = self.target_overdose_penalty(
            w, target_config['indices'], target_config['d_max'],
            target_config.get('lambda_max', 1.0), target_config.get('p_max', 2.0),
            calc_grad=calc_grad
        )
        total_loss += l
        if calc_grad:
            total_grad += g

        # 2.5 Optional D95-like CVaR underdose penalty
        lambda_d95 = float(target_config.get('lambda_d95', 0.0))
        if lambda_d95 > 0.0:
            d95_min = float(target_config.get('d95_min', target_config.get('d_pres')))
            alpha = float(target_config.get('d95_alpha', 0.05))
            p_d95 = float(target_config.get('p_d95', 2.0))
            l, g = self.target_cvar_underdose_penalty(
                w,
                target_config['indices'],
                d95_min,
                lambda_d95=lambda_d95,
                alpha=alpha,
                p=p_d95,
                calc_grad=calc_grad,
            )
            total_loss += l
            if calc_grad:
                total_grad += g

        # 2.6 Optional D95 upper-bound penalty
        lambda_d95_max = float(target_config.get('lambda_d95_max', 0.0))
        if lambda_d95_max > 0.0:
            d95_max = float(target_config.get('d95_max', target_config.get('d_max')))
            alpha_max = float(target_config.get('d95_alpha', 0.05))
            p_d95_max = float(target_config.get('p_d95_max', target_config.get('p_d95', 2.0)))
            l, g = self.target_cvar_upper_d95_penalty(
                w,
                target_config['indices'],
                d95_max,
                lambda_d95_max=lambda_d95_max,
                alpha=alpha_max,
                p=p_d95_max,
                calc_grad=calc_grad,
            )
            total_loss += l
            if calc_grad:
                total_grad += g

        # 2.7 Optional hotspot-tail penalty on the hottest alpha fraction
        lambda_hotspot = float(target_config.get('lambda_hotspot', 0.0))
        if lambda_hotspot > 0.0:
            hotspot_max = float(target_config.get('hotspot_max', target_config.get('d_max')))
            hotspot_alpha = float(target_config.get('hotspot_alpha', 0.01))
            p_hotspot = float(target_config.get('p_hotspot', 2.0))
            l, g = self.target_cvar_hotspot_penalty(
                w,
                target_config['indices'],
                hotspot_max,
                lambda_hotspot=lambda_hotspot,
                alpha=hotspot_alpha,
                p=p_hotspot,
                calc_grad=calc_grad,
            )
            total_loss += l
            if calc_grad:
                total_grad += g

        # 3. OARs
        for oar_config in oar_configs:
            if 'd_max' in oar_config:
                l, g = self.oar_max_dose_penalty(
                    w, oar_config['indices'], oar_config['d_max'],
                    oar_config.get('lambda_max', 1.0), oar_config.get('p_max', 2.0),
                    calc_grad=calc_grad
                )
                total_loss += l
                if calc_grad:
                    total_grad += g

            if 'd_mean' in oar_config:
                l, g = self.oar_mean_dose_penalty(
                    w, oar_config['indices'], oar_config['d_mean'],
                    oar_config.get('lambda_mean', 1.0), oar_config.get('p_mean', 2.0),
                    calc_grad=calc_grad
                )
                total_loss += l
                if calc_grad:
                    total_grad += g

        return total_loss, total_grad


    def compute_total_dose_fidelity_loss(
        self,
        w: np.ndarray,
        target_config: Dict,
        oar_configs: list,
    ) -> float:
        loss, _ = self.compute_total_dose_fidelity(
            w, target_config, oar_configs, calc_grad=False
        )
        return float(loss)



def _load_dij_from_mat(mat_path: str):
    """Load the full Dij from a .mat (HDF5) file (build-time use, called one scenario at a time)."""
    with h5py.File(mat_path, 'r') as f:
        if 'dij' not in f:
            raise ValueError(f"dij not found in file: {mat_path}")
        g = f['dij']
        data = g['data'][()]
        ir = g['ir'][()]
        jc = g['jc'][()]

        if 'dij_structure' in f and 'doseGrid' in f['dij_structure']:
            num_vox = f['dij_structure']['doseGrid']['numOfVoxels'][()]
            n_rows = int(np.array(num_vox).ravel()[0])
        elif 'MATLAB_sparse' in g.attrs:
            # MATLAB v7.3 sparse HDF5 stores the sparse row count in the group
            # attribute; using only max(ir)+1 would drop trailing all-zero
            # rows and mismatch the nominal / robust row space.
            n_rows = int(np.array(g.attrs['MATLAB_sparse']).ravel()[0])
        else:
            n_rows = int(np.max(ir)) + 1

        n_cols = len(jc) - 1
        csc = csc_matrix((data, ir, jc), shape=(n_rows, n_cols))
        dij = csc.tocsr()

        sig = {}
        if 'verification_data' in f and isinstance(f['verification_data'], h5py.Group):
            ver = f['verification_data']
            if 'spot_beam_info' in ver:
                sbi = ver['spot_beam_info'][()]
                sig['spot_beam_info'] = sbi.flatten().astype(int) if sbi.ndim == 1 else sbi.T.flatten().astype(int)
            if 'spot_energy_layer' in ver:
                sel = ver['spot_energy_layer'][()]
                sig['spot_energy_layer'] = sel.flatten().astype(int) if sel.ndim == 1 else sel.T.flatten().astype(int)

    return dij, n_rows, n_cols, sig


def load_full_dij_csc_from_mat(mat_path: str):
    """Load and return the full Dij (CSC), avoiding an extra CSR conversion."""
    with h5py.File(mat_path, 'r') as f:
        if 'dij' not in f:
            raise ValueError(f"dij not found in file: {mat_path}")
        g = f['dij']
        data = g['data'][()]
        ir = g['ir'][()]
        jc = g['jc'][()]

        if 'dij_structure' in f and 'doseGrid' in f['dij_structure']:
            num_vox = f['dij_structure']['doseGrid']['numOfVoxels'][()]
            n_rows = int(np.array(num_vox).ravel()[0])
        elif 'MATLAB_sparse' in g.attrs:
            n_rows = int(np.array(g.attrs['MATLAB_sparse']).ravel()[0])
        else:
            n_rows = int(np.max(ir)) + 1

        n_cols = len(jc) - 1
        return csc_matrix((data, ir, jc), shape=(n_rows, n_cols))


def compute_dose_vector_from_mat_streaming(
    mat_path: str,
    w: np.ndarray,
    column_chunk_size: int = 1024,
) -> np.ndarray:
    """
    Compute the full dose vector ``d = Dij @ w`` in chunks directly from the
    HDF5 `.mat` file.

    Design goals:
    - Avoid constructing the full sparse Dij solely to store robust scenario doses
    - Keep in memory only:
      1. the output dose vector
      2. the ``data/ir/jc`` for the current column chunk

    Parameters
    ----------
    mat_path:
        HDF5 `.mat` file containing `dij/data`, `dij/ir`, `dij/jc`.
    w:
        weight vector aligned with `S_global`.
    column_chunk_size:
        number of columns read and multiplied per chunk. Default 1024,
        deliberately conservative to lower peak memory.
    """
    if column_chunk_size <= 0:
        raise ValueError(f"column_chunk_size must be positive, got {column_chunk_size}")

    w_arr = np.asarray(w, dtype=float).ravel()

    with h5py.File(mat_path, "r") as f:
        if "dij" not in f:
            raise ValueError(f"dij not found in file: {mat_path}")
        g = f["dij"]
        data_ds = g["data"]
        ir_ds = g["ir"]
        jc = np.asarray(g["jc"][()], dtype=np.int64).ravel()

        if "dij_structure" in f and "doseGrid" in f["dij_structure"]:
            num_vox = f["dij_structure"]["doseGrid"]["numOfVoxels"][()]
            n_rows = int(np.asarray(num_vox).ravel()[0])
        elif "MATLAB_sparse" in g.attrs:
            n_rows = int(np.asarray(g.attrs["MATLAB_sparse"]).ravel()[0])
        else:
            # Fallback for legacy files missing doseGrid metadata; this reads
            # the full ir array once.
            n_rows = int(np.max(np.asarray(ir_ds[()], dtype=np.int64))) + 1

        n_cols = int(len(jc) - 1)
        if w_arr.size != n_cols:
            raise ValueError(
                f"weight length mismatch with Dij columns: w={w_arr.size}, S_global={n_cols}, file={mat_path}"
            )

        dose = np.zeros(n_rows, dtype=np.float64)

        for col_start in range(0, n_cols, column_chunk_size):
            col_end = min(col_start + column_chunk_size, n_cols)
            w_chunk = w_arr[col_start:col_end]
            if not np.any(w_chunk):
                continue

            nnz_start = int(jc[col_start])
            nnz_end = int(jc[col_end])
            if nnz_end <= nnz_start:
                continue

            data_chunk = np.asarray(data_ds[nnz_start:nnz_end], dtype=np.float64)
            ir_chunk = np.asarray(ir_ds[nnz_start:nnz_end], dtype=np.int64)
            jc_chunk = np.asarray(jc[col_start : col_end + 1], dtype=np.int64) - nnz_start

            dij_chunk = csc_matrix(
                (data_chunk, ir_chunk, jc_chunk),
                shape=(n_rows, col_end - col_start),
            )
            dose += np.asarray(dij_chunk @ w_chunk, dtype=np.float64).reshape(-1)

            del data_chunk, ir_chunk, jc_chunk, dij_chunk

    return dose


class ExpectedRobustDoseFidelity:
    """
    Multi-scenario expected robust Dose Fidelity wrapper.
    - Only the dose fidelity uses scenario expectation
    - Sparse and time terms are still handled by the external optimizer on a single w
    """

    def __init__(self, scenarios: List[Dict[str, Any]], nominal_name: str = 'nominal'):
        if len(scenarios) == 0:
            raise ValueError('scenarios must not be empty')

        self.scenarios = scenarios
        self.nominal_name = nominal_name
        self._scenario_map = {s['name']: s for s in scenarios}

        # Dimension consistency check
        s0 = scenarios[0]['dose_fidelity'].S_global
        for s in scenarios:
            df = s['dose_fidelity']
            if df.S_global != s0:
                raise ValueError('S_global must be identical across all scenarios')

        self.S_global = s0
        self.nominal = self._scenario_map.get(nominal_name, scenarios[0])['dose_fidelity']

    def get_scenario_names(self) -> List[str]:
        return [s['name'] for s in self.scenarios]

    def has_full_dij(self) -> bool:
        return any(s['dose_fidelity'].has_full_dij() for s in self.scenarios)

    def has_restricted_dij(self) -> bool:
        return any(s['dose_fidelity'].has_restricted_dij() for s in self.scenarios)

    def describe_memory_state(self) -> Dict[str, Any]:
        per = {}
        for s in self.scenarios:
            per[s['name']] = s['dose_fidelity'].describe_memory_state()
        state = {
            'has_full_dij': any(v.get('has_full_dij', False) for v in per.values()),
            'has_restricted_dij': any(v.get('has_restricted_dij', False) for v in per.values()),
            'per_scenario': per,
        }
        print(f"[ExpectedRobustMemory] has_full={state['has_full_dij']} has_restricted={state['has_restricted_dij']}")
        return state

    def _check_restricted_alive(self):
        for s in self.scenarios:
            if s['dose_fidelity'].dij_obj is None and s['dose_fidelity']._restricted:
                raise RuntimeError('the restricted Dij of some scenario has been released; robust computation cannot continue')

    def compute_total_dose_fidelity(self, w: np.ndarray, target_config: Dict, oar_configs: list, calc_grad: bool = True):
        self._check_restricted_alive()
        total_loss = 0.0
        total_grad = np.zeros(self.S_global) if calc_grad else None

        for s in self.scenarios:
            p = float(s['weight'])
            df = s['dose_fidelity']
            loss_s, grad_s = df.compute_total_dose_fidelity(
                w, target_config, oar_configs, calc_grad=calc_grad
            )
            total_loss += p * float(loss_s)
            if calc_grad:
                total_grad += p * grad_s

        return total_loss, total_grad

    def compute_total_dose_fidelity_loss(self, w: np.ndarray, target_config: Dict, oar_configs: list) -> float:
        loss, _ = self.compute_total_dose_fidelity(w, target_config, oar_configs, calc_grad=False)
        return float(loss)

    def compute_dose(self, w: np.ndarray):
        # Backward-compatible with the single-scenario interface: return the nominal scenario dose by default
        return self.nominal.compute_dose(w)

    def compute_dose_full(self, w: np.ndarray):
        return self.nominal.compute_dose_full(w)

    def compute_dose_for_scenario(self, w: np.ndarray, scenario_name: str):
        if scenario_name not in self._scenario_map:
            raise KeyError(f'unknown scenario: {scenario_name}')
        return self._scenario_map[scenario_name]['dose_fidelity'].compute_dose(w)

    def evaluate_robust_metrics(self, w: np.ndarray, target_config: Dict, oar_configs: list):
        self._check_restricted_alive()

        per_scenario = []
        d95_vals = []
        d98_vals = []
        dmean_vals = []
        oar_name_to_max = {}
        oar_name_to_mean = {}

        for s in self.scenarios:
            name = s['name']
            p = float(s['weight'])
            df = s['dose_fidelity']
            d = df.compute_dose(w)
            idx_t = target_config['indices']
            d_t = d[idx_t]

            d95 = float(np.percentile(d_t, 5))
            d98 = float(np.percentile(d_t, 2))
            dmean = float(np.mean(d_t))
            d95_vals.append((p, d95))
            d98_vals.append((p, d98))
            dmean_vals.append((p, dmean))

            oar_stats = {}
            for cfg in oar_configs:
                n = cfg['name']
                idx = cfg['indices']
                if len(idx) == 0:
                    continue
                d_o = d[idx]
                vmax = float(np.max(d_o))
                vmean = float(np.mean(d_o))
                oar_stats[n] = {'max': vmax, 'mean': vmean}
                oar_name_to_max.setdefault(n, []).append((p, vmax))
                oar_name_to_mean.setdefault(n, []).append((p, vmean))

            dmax = float(np.max(d_t))

            per_scenario.append({
                'name': name,
                'weight': p,
                'target': {'D95': d95, 'D98': d98, 'Dmean': dmean, 'Dmax': dmax},
                'oars': oar_stats,
            })

        exp_d95 = float(sum(p * v for p, v in d95_vals))
        exp_d98 = float(sum(p * v for p, v in d98_vals))
        exp_dmean = float(sum(p * v for p, v in dmean_vals))
        worst_d95 = float(min(v for _, v in d95_vals))

        expected_oar = {}
        worst_oar = {}
        for n in oar_name_to_max:
            expected_oar[n] = {
                'max': float(sum(p * v for p, v in oar_name_to_max[n])),
                'mean': float(sum(p * v for p, v in oar_name_to_mean[n])),
            }
            worst_oar[n] = {
                'max': float(max(v for _, v in oar_name_to_max[n])),
                'mean': float(max(v for _, v in oar_name_to_mean[n])),
            }

        nominal = None
        for s in per_scenario:
            if s['name'] == self.nominal_name:
                nominal = s
                break
        if nominal is None:
            nominal = per_scenario[0]

        return {
            'per_scenario': per_scenario,
            'expected': {
                'target': {'D95': exp_d95, 'D98': exp_d98, 'Dmean': exp_dmean},
                'oars': expected_oar,
            },
            'worst_case': {
                'target': {'D95': worst_d95},
                'oars': worst_oar,
            },
            'nominal': nominal,
        }

    def release_all_restricted_dij(self):
        for s in self.scenarios:
            s['dose_fidelity'].release_restricted_dij()


class ReducedExpectedRobustDoseFidelity:
    """
    Active-spot reduced multi-scenario expected robust Dose Fidelity wrapper.

    Difference from ExpectedRobustDoseFidelity:
    - Each scenario's Dij is restricted to both ROI rows and active-spot columns
    - The public interface still accepts the full-length w; internally w[active_spot_idx] is extracted
    - The gradient is automatically zero-padded back to the full dimension
    - Designed for the Phase 3 pure dose-recovery scenario
    """

    def __init__(
        self,
        scenarios: List[Dict[str, Any]],
        active_spot_indices: np.ndarray,
        S_global: int,
        union_indices: np.ndarray,
        V_global: int,
        nominal_name: str = 'nominal',
    ):
        if len(scenarios) == 0:
            raise ValueError('scenarios must not be empty')

        self.scenarios = scenarios
        self.nominal_name = nominal_name
        self._scenario_map = {s['name']: s for s in scenarios}

        self.active_spot_indices = np.asarray(active_spot_indices, dtype=np.int64)
        self.N_active = len(self.active_spot_indices)
        self.S_global = int(S_global)

        self.union_indices = np.asarray(union_indices, dtype=np.int64)
        self.V_global = int(V_global)
        self._global_to_local = np.full(int(V_global), -1, dtype=np.int32)
        self._global_to_local[self.union_indices] = np.arange(len(self.union_indices), dtype=np.int32)

        # nominal reference (for compute_dose compatibility)
        self.nominal = self._scenario_map.get(nominal_name, scenarios[0])

    # ── Public query interface ──

    def get_scenario_names(self) -> List[str]:
        return [s['name'] for s in self.scenarios]

    def has_full_dij(self) -> bool:
        return False

    def has_restricted_dij(self) -> bool:
        return any(s['dij_reduced'] is not None for s in self.scenarios)

    def describe_memory_state(self) -> Dict[str, Any]:
        per = {}
        for s in self.scenarios:
            shape = tuple(s['dij_reduced'].shape) if s['dij_reduced'] is not None else None
            per[s['name']] = {'reduced_shape': shape}
        state = {
            'has_full_dij': False,
            'has_restricted_dij': self.has_restricted_dij(),
            'N_active': self.N_active,
            'per_scenario': per,
        }
        print(f"[ReducedRobustMemory] N_active={self.N_active}  has_restricted={state['has_restricted_dij']}")
        return state

    # ── Internal helpers ──

    def _w_active(self, w: np.ndarray) -> np.ndarray:
        return w[self.active_spot_indices]

    def _expand_grad(self, grad_active: np.ndarray) -> np.ndarray:
        grad_full = np.zeros(self.S_global, dtype=float)
        grad_full[self.active_spot_indices] = grad_active
        return grad_full

    def _to_local_vox(self, global_indices: np.ndarray) -> np.ndarray:
        local = self._global_to_local[global_indices]
        if np.any(local < 0):
            raise ValueError("indices not in union")
        return local

    def _validate_dij_reduced_shape(self, scenario_name: str, dij_reduced) -> None:
        expected_rows = len(self.union_indices)
        expected_cols = self.N_active
        actual_rows, actual_cols = dij_reduced.shape
        if actual_rows != expected_rows or actual_cols != expected_cols:
            raise ValueError(
                f"scenario {scenario_name} dij_reduced has shape {dij_reduced.shape}, "
                f"but the expected shape is ({expected_rows}, {expected_cols}). "
                "Check that the voxel row space of the robust scenario matches the current union_indices / active_spot_indices."
            )

    # ── Expected dose fidelity (for optimization) ──

    def compute_total_dose_fidelity(
        self, w: np.ndarray, target_config: Dict, oar_configs: list, calc_grad: bool = True,
    ):
        w_active = self._w_active(w)
        total_loss = 0.0
        total_grad_active = np.zeros(self.N_active, dtype=float) if calc_grad else None

        idx_t = target_config['indices']
        local_t = self._to_local_vox(idx_t)

        oar_local = []
        for cfg in oar_configs:
            idx = cfg['indices']
            if len(idx) == 0:
                oar_local.append((cfg, None))
            else:
                oar_local.append((cfg, self._to_local_vox(idx)))

        for s in self.scenarios:
            p = float(s['weight'])
            dij_r = s['dij_reduced']
            self._validate_dij_reduced_shape(s['name'], dij_r)
            d_union = dij_r @ w_active  # (V_obj,)

            # ── target underdose ──
            d_t = d_union[local_t]
            norm_factor = float(target_config['d_pres']) + 1e-6
            diff_under = float(target_config['d_pres']) - d_t
            rel_under = np.maximum(0.0, diff_under) / norm_factor
            p_min = float(target_config.get('p_min', 2.0))
            lam_min = float(target_config.get('lambda_min', 1.0))
            N_t = len(local_t)
            loss_under = lam_min * float(np.mean(rel_under ** p_min))

            # ── target overdose ──
            d_max_t = float(target_config['d_max'])
            norm_over = d_max_t + 1e-6
            diff_over = d_t - d_max_t
            rel_over = np.maximum(0.0, diff_over) / norm_over
            p_max_t = float(target_config.get('p_max', 2.0))
            lam_max_t = float(target_config.get('lambda_max', 1.0))
            loss_over = lam_max_t * float(np.mean(rel_over ** p_max_t))

            # ── CVaR (D95-like) ──
            lambda_d95 = float(target_config.get('lambda_d95', 0.0))
            loss_cvar = 0.0
            low_idx = None
            d95_min = None
            p_cvar = float(target_config.get('p_d95', 2.0))
            if lambda_d95 > 0.0:
                d95_min = float(target_config.get('d95_min', target_config.get('d_pres')))
                alpha = float(target_config.get('d95_alpha', 0.05))
                norm_cvar = d95_min + 1e-6
                under_cvar = np.maximum(0.0, d95_min - d_t) / norm_cvar
                k_low = max(1, int(np.ceil(alpha * N_t)))
                if k_low >= N_t:
                    low_idx = np.arange(N_t)
                else:
                    low_idx = np.argpartition(under_cvar, -k_low)[-k_low:]
                under_top = under_cvar[low_idx]
                loss_cvar = lambda_d95 * float(np.mean(under_top ** p_cvar))

            # ── D95 upper-bound penalty ──
            lambda_d95_max = float(target_config.get('lambda_d95_max', 0.0))
            loss_cvar_upper = 0.0
            low_dose_idx = None
            d95_max = None
            p_cvar_upper = float(target_config.get('p_d95_max', target_config.get('p_d95', 2.0)))
            if lambda_d95_max > 0.0:
                d95_max = float(target_config.get('d95_max', target_config.get('d_max')))
                alpha_upper = float(target_config.get('d95_alpha', 0.05))
                norm_cvar_upper = d95_max + 1e-6
                k_upper = max(1, int(np.ceil(alpha_upper * N_t)))
                if k_upper >= N_t:
                    low_dose_idx = np.arange(N_t)
                else:
                    low_dose_idx = np.argpartition(d_t, k_upper - 1)[:k_upper]
                over_low = np.maximum(0.0, d_t[low_dose_idx] - d95_max) / norm_cvar_upper
                loss_cvar_upper = lambda_d95_max * float(np.mean(over_low ** p_cvar_upper))

            # ── hotspot-tail penalty on hottest alpha fraction ──
            lambda_hotspot = float(target_config.get('lambda_hotspot', 0.0))
            loss_hotspot = 0.0
            hot_idx = None
            hotspot_max = None
            p_hotspot = float(target_config.get('p_hotspot', 2.0))
            if lambda_hotspot > 0.0:
                hotspot_max = float(target_config.get('hotspot_max', target_config.get('d_max')))
                hotspot_alpha = float(target_config.get('hotspot_alpha', 0.01))
                norm_hotspot = hotspot_max + 1e-6
                k_hot = max(1, int(np.ceil(hotspot_alpha * N_t)))
                if k_hot >= N_t:
                    hot_idx = np.arange(N_t)
                else:
                    hot_idx = np.argpartition(d_t, N_t - k_hot)[N_t - k_hot:]
                over_hot = np.maximum(0.0, d_t[hot_idx] - hotspot_max) / norm_hotspot
                loss_hotspot = lambda_hotspot * float(np.mean(over_hot ** p_hotspot))

            loss_s = loss_under + loss_over + loss_cvar + loss_cvar_upper + loss_hotspot

            # ── OAR penalties ──
            for cfg, loc in oar_local:
                if loc is None:
                    continue
                d_o = d_union[loc]
                if 'd_max' in cfg:
                    d_max_o = float(cfg['d_max'])
                    lam_o = float(cfg.get('lambda_max', 1.0))
                    p_o = float(cfg.get('p_max', 2.0))
                    norm_o = d_max_o + 1e-6
                    diff_o = d_o - d_max_o
                    rel_o = np.maximum(0.0, diff_o) / norm_o
                    loss_s += lam_o * float(np.mean(rel_o ** p_o))
                if 'd_mean' in cfg:
                    d_mean_o = float(cfg['d_mean'])
                    lam_m = float(cfg.get('lambda_mean', 1.0))
                    p_m = float(cfg.get('p_mean', 2.0))
                    excess = max(0.0, float(np.mean(d_o)) - d_mean_o)
                    loss_s += lam_m * (excess ** p_m)

            total_loss += p * loss_s

            # ── Gradient (only when calc_grad=True) ──
            if calc_grad:
                # target underdose grad
                if p_min == 2.0:
                    gc_under = -lam_min * 2.0 * rel_under / norm_factor / N_t
                else:
                    gc_under = -lam_min * p_min * (rel_under ** (p_min - 1.0)) / norm_factor / N_t
                gc_under[diff_under <= 0] = 0.0

                # target overdose grad
                if p_max_t == 2.0:
                    gc_over = lam_max_t * 2.0 * rel_over / norm_over / N_t
                else:
                    gc_over = lam_max_t * p_max_t * (rel_over ** (p_max_t - 1.0)) / norm_over / N_t
                gc_over[diff_over <= 0] = 0.0

                # CVaR grad
                gc_cvar_full = np.zeros(N_t, dtype=float)
                if lambda_d95 > 0.0 and loss_cvar > 0.0:
                    if p_cvar == 2.0:
                        gc_cvar_full[low_idx] = -lambda_d95 * 2.0 * under_top / norm_cvar / len(low_idx)
                    else:
                        gc_cvar_full[low_idx] = -lambda_d95 * p_cvar * (under_top ** (p_cvar - 1.0)) / norm_cvar / len(low_idx)
                    gc_cvar_full[(d95_min - d_t) <= 0] = 0.0

                # D95 upper-bound grad
                gc_cvar_upper_full = np.zeros(N_t, dtype=float)
                if lambda_d95_max > 0.0 and loss_cvar_upper > 0.0:
                    norm_cvar_upper = d95_max + 1e-6
                    over_low = np.maximum(0.0, d_t[low_dose_idx] - d95_max) / norm_cvar_upper
                    if p_cvar_upper == 2.0:
                        gc_cvar_upper_full[low_dose_idx] = (
                            lambda_d95_max * 2.0 * over_low / norm_cvar_upper / len(low_dose_idx)
                        )
                    else:
                        gc_cvar_upper_full[low_dose_idx] = (
                            lambda_d95_max
                            * p_cvar_upper
                            * (over_low ** (p_cvar_upper - 1.0))
                            / norm_cvar_upper
                            / len(low_dose_idx)
                        )
                    gc_cvar_upper_full[(d_t - d95_max) <= 0] = 0.0

                # hotspot-tail grad
                gc_hotspot_full = np.zeros(N_t, dtype=float)
                if lambda_hotspot > 0.0 and loss_hotspot > 0.0:
                    norm_hotspot = hotspot_max + 1e-6
                    over_hot = np.maximum(0.0, d_t[hot_idx] - hotspot_max) / norm_hotspot
                    if p_hotspot == 2.0:
                        gc_hotspot_full[hot_idx] = (
                            lambda_hotspot * 2.0 * over_hot / norm_hotspot / len(hot_idx)
                        )
                    else:
                        gc_hotspot_full[hot_idx] = (
                            lambda_hotspot
                            * p_hotspot
                            * (over_hot ** (p_hotspot - 1.0))
                            / norm_hotspot
                            / len(hot_idx)
                        )
                    gc_hotspot_full[(d_t - hotspot_max) <= 0] = 0.0

                # Combine target gradient coefficients
                gc_target = gc_under + gc_over + gc_cvar_full + gc_cvar_upper_full + gc_hotspot_full  # (N_t,)

                # Assemble the full voxel gradient coefficient
                gc_all = np.zeros(len(self.union_indices), dtype=float)
                gc_all[local_t] += gc_target

                # OAR gradient coefficients
                for cfg, loc in oar_local:
                    if loc is None:
                        continue
                    d_o = d_union[loc]
                    N_o = len(loc)
                    if 'd_max' in cfg:
                        d_max_o = float(cfg['d_max'])
                        lam_o = float(cfg.get('lambda_max', 1.0))
                        p_o = float(cfg.get('p_max', 2.0))
                        norm_o = d_max_o + 1e-6
                        diff_o = d_o - d_max_o
                        rel_o = np.maximum(0.0, diff_o) / norm_o
                        if p_o == 2.0:
                            gc_o = lam_o * 2.0 * rel_o / norm_o / N_o
                        else:
                            gc_o = lam_o * p_o * (rel_o ** (p_o - 1.0)) / norm_o / N_o
                        gc_o[diff_o <= 0] = 0.0
                        gc_all[loc] += gc_o
                    if 'd_mean' in cfg:
                        d_mean_o = float(cfg['d_mean'])
                        lam_m = float(cfg.get('lambda_mean', 1.0))
                        p_m = float(cfg.get('p_mean', 2.0))
                        excess = max(0.0, float(np.mean(d_o)) - d_mean_o)
                        if excess > 0.0:
                            if p_m == 2.0:
                                gs = lam_m * 2.0 * excess / N_o
                            else:
                                gs = lam_m * p_m * (excess ** (p_m - 1.0)) / N_o
                            gc_all[loc] += gs

                # D_reduced.T @ gc_all -> grad_active
                grad_active_s = dij_r.T @ gc_all
                total_grad_active += p * grad_active_s

        total_grad = self._expand_grad(total_grad_active) if calc_grad else None
        return total_loss, total_grad

    def compute_total_dose_fidelity_loss(
        self, w: np.ndarray, target_config: Dict, oar_configs: list,
    ) -> float:
        loss, _ = self.compute_total_dose_fidelity(w, target_config, oar_configs, calc_grad=False)
        return float(loss)

    # ── compute_dose compatibility interface ──

    def compute_dose(self, w: np.ndarray):
        dij_r = self.nominal['dij_reduced']
        self._validate_dij_reduced_shape(self.nominal['name'], dij_r)
        w_active = self._w_active(w)
        return DoseProxy(dij_r @ w_active, self.union_indices, self._global_to_local, self.V_global)

    def compute_dose_full(self, w: np.ndarray):
        raise RuntimeError("ReducedExpectedRobustDoseFidelity does not support compute_dose_full; reload the nominal full Dij first")

    def compute_dose_for_scenario(self, w: np.ndarray, scenario_name: str):
        if scenario_name not in self._scenario_map:
            raise KeyError(f'unknown scenario: {scenario_name}')
        s = self._scenario_map[scenario_name]
        w_active = self._w_active(w)
        self._validate_dij_reduced_shape(s['name'], s['dij_reduced'])
        return DoseProxy(s['dij_reduced'] @ w_active, self.union_indices, self._global_to_local, self.V_global)

    # ── evaluate_robust_metrics (return structure matches ExpectedRobustDoseFidelity) ──

    def evaluate_robust_metrics(self, w: np.ndarray, target_config: Dict, oar_configs: list):
        w_active = self._w_active(w)
        idx_t = target_config['indices']
        local_t = self._to_local_vox(idx_t)

        per_scenario = []
        d95_vals = []
        d98_vals = []
        dmean_vals = []
        oar_name_to_max = {}
        oar_name_to_mean = {}

        for s in self.scenarios:
            name = s['name']
            p = float(s['weight'])
            dij_r = s['dij_reduced']
            self._validate_dij_reduced_shape(name, dij_r)
            d_union = dij_r @ w_active
            d_t = d_union[local_t]

            d95 = float(np.percentile(d_t, 5))
            d98 = float(np.percentile(d_t, 2))
            dmean = float(np.mean(d_t))
            dmax = float(np.max(d_t))
            d95_vals.append((p, d95))
            d98_vals.append((p, d98))
            dmean_vals.append((p, dmean))

            oar_stats = {}
            for cfg in oar_configs:
                n = cfg['name']
                idx = cfg['indices']
                if len(idx) == 0:
                    continue
                loc = self._to_local_vox(idx)
                d_o = d_union[loc]
                vmax = float(np.max(d_o))
                vmean = float(np.mean(d_o))
                oar_stats[n] = {'max': vmax, 'mean': vmean}
                oar_name_to_max.setdefault(n, []).append((p, vmax))
                oar_name_to_mean.setdefault(n, []).append((p, vmean))

            per_scenario.append({
                'name': name,
                'weight': p,
                'target': {'D95': d95, 'D98': d98, 'Dmean': dmean, 'Dmax': dmax},
                'oars': oar_stats,
            })

        exp_d95 = float(sum(p * v for p, v in d95_vals))
        exp_d98 = float(sum(p * v for p, v in d98_vals))
        exp_dmean = float(sum(p * v for p, v in dmean_vals))
        worst_d95 = float(min(v for _, v in d95_vals))

        expected_oar = {}
        worst_oar = {}
        for n in oar_name_to_max:
            expected_oar[n] = {
                'max': float(sum(p * v for p, v in oar_name_to_max[n])),
                'mean': float(sum(p * v for p, v in oar_name_to_mean[n])),
            }
            worst_oar[n] = {
                'max': float(max(v for _, v in oar_name_to_max[n])),
                'mean': float(max(v for _, v in oar_name_to_mean[n])),
            }

        nominal_entry = None
        for s in per_scenario:
            if s['name'] == self.nominal_name:
                nominal_entry = s
                break
        if nominal_entry is None:
            nominal_entry = per_scenario[0]

        return {
            'per_scenario': per_scenario,
            'expected': {
                'target': {'D95': exp_d95, 'D98': exp_d98, 'Dmean': exp_dmean},
                'oars': expected_oar,
            },
            'worst_case': {
                'target': {'D95': worst_d95},
                'oars': worst_oar,
            },
            'nominal': nominal_entry,
        }

    # ── Release ──

    def release_all_restricted_dij(self):
        for s in self.scenarios:
            s['dij_reduced'] = None
        gc.collect()

def _scenario_name_from_path(path: str, is_nominal: bool = False) -> str:
    """Extract the scenario name from a .mat file path (strip the .mat suffix and Dij_ prefix)."""
    if is_nominal:
        return 'nominal'
    basename = os.path.basename(path)
    stem = os.path.splitext(basename)[0]
    if stem.startswith('Dij_'):
        stem = stem[4:]
    return stem


def build_expected_robust_dose_fidelity(
    nominal_mat_path: str,
    robust_mat_paths: List[str],
    union_indices: np.ndarray,
    V_global: int,
    scenario_weights: Optional[List[float]] = None,
    release_full_after_restrict: bool = True,
    expected_s_global: Optional[int] = None,
    expected_spot_beam_info: Optional[np.ndarray] = None,
    expected_spot_energy_layer: Optional[np.ndarray] = None,
) -> ExpectedRobustDoseFidelity:
    """
    Sequentially load the full Dij -> restrict -> release the full Dij,
    and build the expected robust object.

    Memory constraint: only one full Dij is processed at any time.
    """
    all_paths = [nominal_mat_path] + list(robust_mat_paths or [])
    n = len(all_paths)
    if n == 0:
        raise ValueError('at least one scenario (nominal) is required')

    if scenario_weights is None:
        w = np.ones(n, dtype=float) / float(n)
    else:
        w = np.asarray(scenario_weights, dtype=float).ravel()
        if w.size != n:
            raise ValueError(f"scenario_weights length ({w.size}) does not match the number of scenarios ({n})")
        s = float(np.sum(w))
        if s <= 0:
            raise ValueError('the sum of scenario_weights must be > 0')
        w = w / s

    # NOTE: robust files serve only as the dij provider and are no longer
    # treated as the ground-truth source of spot metadata;
    # the spot_energy_layer consistency comparison has been removed.

    scenarios = []

    for i, p in enumerate(all_paths):
        name = _scenario_name_from_path(p, is_nominal=(i == 0))
        print(f"[RobustLoad] loading scenario: {name} -> {p}")

        dij_full, n_rows, n_cols, sig = _load_dij_from_mat(p)

        if expected_s_global is not None and int(n_cols) != int(expected_s_global):
            raise ValueError(f"scenario {name} S_global={n_cols} does not match nominal={expected_s_global}")

        # Optional weak check: spot_beam_info (warning only, non-blocking)
        if i > 0 and expected_spot_beam_info is not None and 'spot_beam_info' in sig:
            if not np.array_equal(sig['spot_beam_info'], expected_spot_beam_info):
                print(f"[RobustLoad] WARNING: scenario {name} spot_beam_info differs from nominal (warning only)")
            else:
                print(f"[RobustLoad] OK: scenario {name} spot_beam_info matches nominal")

        # Robust scenarios no longer compare spot_energy_layer — nominal metadata is the sole ground-truth source
        if i > 0:
            print(f"[RobustLoad] skip robust spot_energy_layer consistency check (nominal metadata is authoritative)")
        print(f"[RobustLoad] robust scenarios reuse nominal spot metadata")

        df = DoseFidelity(dij_full)
        df.restrict_to_voxels(union_indices, V_global=V_global)
        print(f"[RobustLoad] restricted done: {name}")

        if release_full_after_restrict:
            df.release_full_dij()
            print(f"[RobustLoad] full dij released: {name}")

        scenarios.append({
            'name': name,
            'weight': float(w[i]),
            'dose_fidelity': df,
            'kind': 'nominal' if i == 0 else 'robust',
        })

        # Ensure the current full reference is released before the next scenario starts
        del dij_full
        gc.collect()

    # Check for duplicate scenario names
    seen_names = set()
    for s in scenarios:
        if s['name'] in seen_names:
            raise ValueError(f"duplicate scenario name: '{s['name']}'  —  ensure robust mat file names are distinct")
        seen_names.add(s['name'])

    return ExpectedRobustDoseFidelity(scenarios=scenarios, nominal_name='nominal')


def build_expected_robust_dose_fidelity_active_subset(
    nominal_mat_path: str,
    robust_mat_paths: List[str],
    union_indices: np.ndarray,
    active_spot_indices: np.ndarray,
    V_global: int,
    S_global: int,
    scenario_weights: Optional[List[float]] = None,
    expected_spot_beam_info: Optional[np.ndarray] = None,
    expected_spot_energy_layer: Optional[np.ndarray] = None,
    keep_full_rows: bool = False,
) -> ReducedExpectedRobustDoseFidelity:
    """
    Build the active-spot reduced expected robust dose fidelity.

    For each scenario in sequence:
    1. Load the full Dij
    2. Optional ROI row restriction -> D[union_idx, :]
    3. Active-spot column restriction
    4. Keep the reduced sparse matrix
    5. Release the full Dij

    Memory constraint: only one full Dij is retained at any time.
    """
    all_paths = [nominal_mat_path] + list(robust_mat_paths or [])
    n = len(all_paths)
    if n == 0:
        raise ValueError('at least one scenario (nominal) is required')

    union_indices = np.unique(np.asarray(union_indices, dtype=np.int64))
    active_spot_indices = np.asarray(active_spot_indices, dtype=np.int64)
    N_active = len(active_spot_indices)
    union_max = int(np.max(union_indices)) if union_indices.size > 0 else -1
    effective_union_indices = (
        np.arange(int(V_global), dtype=np.int64)
        if keep_full_rows
        else union_indices
    )

    if scenario_weights is None:
        w = np.ones(n, dtype=float) / float(n)
    else:
        w = np.asarray(scenario_weights, dtype=float).ravel()
        if w.size != n:
            raise ValueError(f"scenario_weights length ({w.size}) does not match the number of scenarios ({n})")
        s_sum = float(np.sum(w))
        if s_sum <= 0:
            raise ValueError('the sum of scenario_weights must be > 0')
        w = w / s_sum

    # NOTE: robust files serve only as the dij provider and are no longer
    # treated as the ground-truth source of spot metadata;
    # the spot_energy_layer consistency comparison has been removed.

    print(f"[Phase3-Reduced] active spots kept: {N_active} / {S_global}")
    if keep_full_rows:
        print(f"[Phase3-Reduced] building robust Dij with full rows + active spot columns")
    else:
        print(f"[Phase3-Reduced] building robust Dij with ROI rows + active spot columns")

    scenarios = []

    for i, p in enumerate(all_paths):
        name = _scenario_name_from_path(p, is_nominal=(i == 0))
        print(f"[Phase3-Reduced] loading scenario: {name} -> {p}")

        if keep_full_rows:
            dij_full = load_full_dij_csc_from_mat(p)
            n_rows, n_cols = dij_full.shape
            sig = {}
            with h5py.File(p, 'r') as f:
                if 'verification_data' in f and isinstance(f['verification_data'], h5py.Group):
                    ver = f['verification_data']
                    if 'spot_beam_info' in ver:
                        sbi = ver['spot_beam_info'][()]
                        sig['spot_beam_info'] = sbi.flatten().astype(int) if sbi.ndim == 1 else sbi.T.flatten().astype(int)
                    if 'spot_energy_layer' in ver:
                        sel = ver['spot_energy_layer'][()]
                        sig['spot_energy_layer'] = sel.flatten().astype(int) if sel.ndim == 1 else sel.T.flatten().astype(int)
        else:
            dij_full, n_rows, n_cols, sig = _load_dij_from_mat(p)

        if int(n_cols) != int(S_global):
            raise ValueError(
                f"scenario {name} S_global={n_cols} does not match expected={S_global}"
            )
        if keep_full_rows and int(n_rows) != int(V_global):
            raise ValueError(
                f"scenario {name} n_rows={n_rows} does not match V_global={V_global}; "
                "the reduced robust Dij cannot be built in keep_full_rows=True mode. "
                "This usually means the robust .mat does not store the full global voxel row space; "
                "use keep_full_rows=False instead."
            )
        if (not keep_full_rows) and union_max >= int(n_rows):
            raise ValueError(
                f"scenario {name} n_rows={n_rows} is smaller than union_indices max+1={union_max + 1}; "
                "the robust Dij cannot be restricted by ROI rows. Check whether the voxel index spaces "
                "of the nominal and robust scenarios match."
            )

        # Consistency check: column count only + optional weak check
        if i > 0 and expected_spot_beam_info is not None and 'spot_beam_info' in sig:
            if not np.array_equal(sig['spot_beam_info'], expected_spot_beam_info):
                print(f"[Phase3-Reduced] WARNING: scenario {name} spot_beam_info differs from nominal (warning only)")
            else:
                print(f"[Phase3-Reduced] OK: scenario {name} spot_beam_info matches nominal")
        # Robust scenarios no longer compare spot_energy_layer
        if i > 0:
            print(f"[Phase3-Reduced] skip robust spot_energy_layer consistency check (nominal metadata is authoritative)")
        print(f"[Phase3-Reduced] robust scenarios reuse nominal spot metadata")

        # ── Row/column restriction ──
        if keep_full_rows:
            dij_reduced = dij_full[:, active_spot_indices]
            if hasattr(dij_reduced, "tocsr"):
                dij_reduced = dij_reduced.tocsr(copy=False)
        else:
            from scipy.sparse import issparse as _issparse
            if _issparse(dij_full):
                dij_full = dij_full.tocsr(copy=False)
            dij_row = dij_full[union_indices, :]
            dij_reduced = dij_row[:, active_spot_indices]
            if _issparse(dij_reduced):
                dij_reduced = dij_reduced.tocsr(copy=False)

        print(f"[Phase3-Reduced] scenario {name} reduced shape: {dij_reduced.shape}")

        # Release the full Dij
        if keep_full_rows:
            del dij_full
        else:
            del dij_full, dij_row
        gc.collect()

        scenarios.append({
            'name': name,
            'weight': float(w[i]),
            'dij_reduced': dij_reduced,
            'kind': 'nominal' if i == 0 else 'robust',
        })

    # Duplicate-name check
    seen = set()
    for s in scenarios:
        if s['name'] in seen:
            raise ValueError(f"duplicate scenario name: '{s['name']}'")
        seen.add(s['name'])

    print(f"[Phase3-Reduced] switched to reduced expected robust dose fidelity")

    return ReducedExpectedRobustDoseFidelity(
        scenarios=scenarios,
        active_spot_indices=active_spot_indices,
        S_global=S_global,
        union_indices=effective_union_indices,
        V_global=V_global,
        nominal_name='nominal',
    )
