"""
Information-theoretic triple-sparsity regularization.

Three terms are included:
1. R_layer_sparse: energy-layer sparsity (Layer Sparsity)
2. R_cp_sparse: control-point sparsity (Control Point Sparsity)
3. R_spot_sparse: intra-layer spot sparsity (Spot Sparsity)
"""

import numpy as np
from typing import Dict, Optional, Tuple
from scipy.sparse import issparse


class InformationSparsity:
    """
    Information-theoretic triple-sparsity regularizer.

    Mathematical definition:
    R_info(w, y) = μ_layer * R_layer_sparse(y) + μ_cp * R_cp_sparse(y) + μ_spot * R_spot_sparse(w)

    where:
    - μ_layer: energy-layer weight
    - μ_cp: control-point weight
    - μ_spot: spot weight
    """

    def __init__(
        self,
        dij,
        spot_beam_info: np.ndarray,
        spot_energy_layer: np.ndarray,
        num_beams: int,
        num_energy_layers_per_beam: np.ndarray = None,  # optional; computed automatically if omitted
        mu_layer: float = 100.0,   # energy-layer sparsity weight
        mu_cp: float = 1.0,        # control-point sparsity weight
        mu_spot: float = 0.005     # spot sparsity weight
    ):
        """
        Initialize the information-theoretic triple-sparsity calculator.

        Parameters
        ----------
        dij: dose influence matrix [V × S_global]
        spot_beam_info: beam index of each spot [S_global]
        spot_energy_layer: energy-layer index of each spot [S_global]
        num_beams: total number of beams B_total
        num_energy_layers_per_beam: total number of energy layers per beam [B_total] (optional, auto-computed)
        mu_layer: energy-layer sparsity weight μ_layer
        mu_cp: control-point sparsity weight μ_cp
        mu_spot: spot sparsity weight μ_spot
        """
        self.dij = dij
        if dij is not None:
            self.V = int(dij.shape[0])
            self.S_global = int(dij.shape[1])
            self.is_sparse = issparse(dij)
        else:
            self.V = None
            self.S_global = int(len(spot_beam_info))
            self.is_sparse = False

        # Beam and energy-layer metadata
        self.spot_beam_info = spot_beam_info
        self.spot_energy_layer = spot_energy_layer
        self.num_beams = num_beams

        self.mu_layer = mu_layer
        self.mu_cp = mu_cp
        self.mu_spot = mu_spot

        # Compute the number of energy layers per beam when not provided
        if num_energy_layers_per_beam is None:
            self.num_energy_layers_per_beam = np.zeros(num_beams)
            for b in range(num_beams):
                beam_mask = (spot_beam_info == b + 1)
                self.num_energy_layers_per_beam[b] = len(np.unique(spot_energy_layer[beam_mask]))
        else:
            self.num_energy_layers_per_beam = num_energy_layers_per_beam

        # Precompute index mappings
        self._precompute_indices()

    def update_weights(self, mu_layer: float = None, mu_cp: float = None, mu_spot: float = None):
        """
        Update sparsity weights.

        Parameters
        ----------
        mu_layer: energy-layer sparsity weight
        mu_cp: control-point sparsity weight
        mu_spot: spot sparsity weight
        """
        if mu_layer is not None:
            self.mu_layer = mu_layer
        if mu_cp is not None:
            self.mu_cp = mu_cp
        if mu_spot is not None:
            self.mu_spot = mu_spot

    def release_dij_reference(self):
        """Release the reference to the full dij while keeping the sparse structure indices."""
        self.dij = None
        self.is_sparse = False

    def describe_memory_state(self) -> Dict:
        state = {
            'has_dij': self.dij is not None,
            'V': self.V,
            'S_global': self.S_global,
            'num_beams': self.num_beams,
        }
        print(f"[InfoSparsityMemory] {state}")
        return state

    def _precompute_indices(self):
        """
        Precompute beam/energy-layer-to-spot index mappings.

        beam_energy_indices[(b, e)] = [spot indices for beam b, energy layer e]

        [Important fix] The actual energy-layer IDs of each beam are used
        (they may be globally non-contiguous), rather than assuming 1..N
        consecutive numbering. This fixes the index-coverage issue after the
        global energy-layer ID mapping was corrected.
        """
        self.beam_energy_indices = {}
        self.beam_to_energy_layers = {}  # beam_id -> sorted list of actual energy layer IDs
        self.beam_to_spots = {}

        for b in range(1, self.num_beams + 1):
            beam_mask = (self.spot_beam_info == b)
            actual_energy_layers = np.unique(self.spot_energy_layer[beam_mask])
            self.beam_to_spots[b] = np.where(beam_mask)[0]
            # Update num_energy_layers_per_beam to match the actual number of layers
            self.num_energy_layers_per_beam[b - 1] = len(actual_energy_layers)
            self.beam_to_energy_layers[b] = [int(e) for e in actual_energy_layers]
            for e in actual_energy_layers:
                e = int(e)
                mask = beam_mask & (self.spot_energy_layer == e)
                indices = np.where(mask)[0]
                self.beam_energy_indices[(b, e)] = indices

    def _compute_energy_layer_weights(self, w: np.ndarray) -> Dict:
        """
        Compute the total weight y_{b,e} of each energy layer.

        y_{b,e} = sum_{s in beam b, energy layer e} w_s

        Parameters
        ----------
        w: spot intensity vector [S_global]

        Returns
        -------
        Dict {(b, e): weight}
        """
        y_be = {}

        for (b, e), indices in self.beam_energy_indices.items():
            if len(indices) > 0:
                y_be[(b, e)] = np.sum(w[indices])
            else:
                y_be[(b, e)] = 0.0

        return y_be

    def _compute_beam_total_weights(self, y_be: Dict) -> np.ndarray:
        """
        Compute the total weight w_b of each beam.

        w_b = sum_{e=1}^{E_total} y_{b,e}

        Parameters
        ----------
        y_be: energy-layer weight dictionary

        Returns
        -------
        Beam total weights [B_total]
        """
        w_b = np.zeros(self.num_beams)

        for b in range(1, self.num_beams + 1):
            total = 0.0
            for e in self.beam_to_energy_layers.get(b, []):
                total += y_be.get((b, e), 0.0)
            w_b[b - 1] = total

        return w_b

    def build_frozen_guards(self, w: np.ndarray) -> Dict:
        """Cache the paper-defined entropy support guards at an outer iterate."""
        w_nonnegative = np.maximum(np.asarray(w, dtype=float).ravel(), 0.0)
        y_be = self._compute_energy_layer_weights(w_nonnegative)
        beam_totals = self._compute_beam_total_weights(y_be)
        beam_guard = {}
        layer_guard = {}
        for b in range(1, self.num_beams + 1):
            total = float(beam_totals[b - 1])
            beam_guard[b] = total > 1e-8
            for e in self.beam_to_energy_layers.get(b, []):
                y_value = float(y_be.get((b, e), 0.0))
                layer_guard[(b, e)] = (
                    y_value >= 1e-4
                    and total > 0.0
                    and y_value / total >= 1e-3
                )
        return {'beam_guard': beam_guard, 'layer_guard': layer_guard}

    def _compute_layer_probs(self, y_be: Dict) -> Dict:
        P_be = {}
        eps = 1e-10
        for b in range(1, self.num_beams + 1):
            energy_layers = self.beam_to_energy_layers.get(b, [])
            if not energy_layers:
                continue
            y_vec = np.array([max(float(y_be.get((b, e), 0.0)), 0.0) for e in energy_layers], dtype=float)
            denom = float(np.sum(y_vec)) + eps * len(y_vec)
            probs = (y_vec + eps) / denom
            for e, p in zip(energy_layers, probs):
                P_be[(b, e)] = float(p)
        return P_be

    def _compute_beam_probs(self, w_b: np.ndarray) -> np.ndarray:
        """
        Compute the normalized control-point distribution Q(b).

        Q(b) = w_b / Σ_{k=1}^{B_total} w_k

        Parameters
        ----------
        w_b: beam total weights [B_total]

        Returns
        -------
        Normalized probability distribution [B_total]
        """
        epsilon = 1e-10
        total_weight = np.sum(w_b) + epsilon * self.num_beams
        Q = (w_b + epsilon) / total_weight
        return Q

    def compute_layer_sparsity(
        self, w: np.ndarray, frozen_guards: Optional[Dict] = None
    ) -> Tuple[float, np.ndarray]:
        """
        Compute the energy-layer sparsity penalty R_layer_sparse(y).

        R_layer_sparse = Σ_{b=1}^{B_total} H(P_b)
        H(P_b) = -Σ_{e=1}^{E_total} P_b(e) ln P_b(e)

        Parameters
        ----------
        w: spot intensity vector [S_global]

        Returns
        -------
        (loss, grad): loss value and gradient [S_global]
        """
        # 1. Compute energy-layer weights
        y_be = self._compute_energy_layer_weights(w)

        # 2. Compute energy-layer probability distribution
        P_be = self._compute_layer_probs(y_be)

        # 3. Compute the entropy loss
        loss = 0.0
        grad = np.zeros_like(w)
        beam_guard = (
            frozen_guards.get('beam_guard', {})
            if frozen_guards is not None
            else self.build_frozen_guards(w).get('beam_guard', {})
        )
        epsilon = 1e-10

        for b in range(1, self.num_beams + 1):
            energy_layers_b = self.beam_to_energy_layers.get(b, [])
            if not energy_layers_b:
                continue

            y_vec = np.array([max(float(y_be.get((b, e), 0.0)), 0.0) for e in energy_layers_b], dtype=float)
            beam_total = float(np.sum(y_vec))
            if not beam_guard.get(b, False):
                continue

            P_vec = np.array([max(float(P_be.get((b, e), 0.0)), 0.0) for e in energy_layers_b], dtype=float)
            p_sum = float(np.sum(P_vec))
            P_vec = P_vec / p_sum

            loss -= float(np.sum(P_vec * np.log(P_vec)))

            dH_dP = -np.log(P_vec) - 1.0
            expected = float(np.sum(P_vec * dH_dP))

            for e_idx, e in enumerate(energy_layers_b):
                indices = self.beam_energy_indices.get((b, e), [])
                if len(indices) == 0:
                    continue
                P_j = P_vec[e_idx]
                dH_dy = (dH_dP[e_idx] - expected) / (
                    beam_total + len(energy_layers_b) * epsilon
                )
                grad[indices] += dH_dy

        return loss, grad

    def compute_control_point_sparsity(self, w: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Compute the control-point sparsity penalty R_cp_sparse(y).

        R_cp_sparse = H(Q) = -Σ_{b=1}^{B_total} Q(b) ln Q(b)

        Parameters
        ----------
        w: spot intensity vector [S_global]

        Returns
        -------
        (loss, grad): loss value and gradient [S_global]
        """
        # 1. Compute energy-layer weights and beam total weights
        y_be = self._compute_energy_layer_weights(w)
        w_b = self._compute_beam_total_weights(y_be)

        # 2. Compute the control-point probability distribution
        Q = self._compute_beam_probs(w_b)

        # 3. Compute the entropy loss
        loss = 0.0
        for q_val in Q:
            if q_val > 0.0:
                loss -= q_val * np.log(q_val)

        # 4. Compute the gradient
        grad = np.zeros_like(w)

        eps = 1e-10
        W = np.sum(w_b) + eps * self.num_beams
        dH_dQ = -np.log(Q) - 1.0
        expected = np.sum(Q * dH_dQ)

        for b_idx in range(self.num_beams):
            dH_dw_b = (dH_dQ[b_idx] - expected) / W
            b = b_idx + 1
            beam_indices = []
            for e in self.beam_to_energy_layers.get(b, []):
                beam_indices.extend(self.beam_energy_indices.get((b, e), []))
            if beam_indices:
                grad[beam_indices] += dH_dw_b

        return loss, grad

    def compute_group_lasso_layer(self, w: np.ndarray, epsilon: float = 1e-8) -> Tuple[float, np.ndarray]:
        """
        Group Lasso (L_{2,1} norm) regularization at the energy-layer level.

        R_GL = Σ_{b=1}^{B} Σ_{e=1}^{E_b} √(n_{b,e}) * ‖w_{(b,e)}‖_2

        where w_{(b,e)} contains all spot weights of beam b, layer e, and
        n_{b,e} is the number of spots in that group. √(n_{b,e}) is the
        group-size normalization factor, ensuring groups of different sizes
        are penalized fairly.

        Gradient: ∂R_GL/∂w_i = √(n_{b,e}) * w_i / ‖w_{(b,e)}‖_2

        Parameters
        ----------
        w: spot intensity vector [S_global]
        epsilon: small numerical-stability constant to prevent division by zero

        Returns
        -------
        (loss, grad): Group Lasso loss and gradient [S_global]
        """
        loss = 0.0
        grad = np.zeros_like(w)

        for b in range(1, self.num_beams + 1):
            for e in self.beam_to_energy_layers.get(b, []):
                indices = self.beam_energy_indices.get((b, e), [])
                if len(indices) == 0:
                    continue

                w_group = w[indices]
                group_norm = np.linalg.norm(w_group)  # ‖w_{(b,e)}‖_2
                group_size_factor = np.sqrt(len(indices))  # √(n_{b,e})

                # Loss: √(n) * ‖w_group‖_2
                loss += group_size_factor * group_norm

                # Gradient: √(n) * w_i / ‖w_group‖_2
                if group_norm > epsilon:
                    grad[indices] += group_size_factor * w_group / group_norm

        return loss, grad

    def compute_triple_sparsity(
        self, w: np.ndarray, frozen_guards: Optional[Dict] = None
    ) -> Tuple[float, np.ndarray]:
        """
        Compute the full triple entropy-sparsity penalty.

        R_info = μ_layer * R_layer_sparse + μ_cp * R_cp_sparse + μ_spot * R_spot_sparse

        Parameters
        ----------
        w: spot intensity vector [S_global]

        Returns
        -------
        (loss, grad): total loss and gradient [S_global]
        """
        # Compute the three components
        loss_layer, grad_layer = self.compute_layer_sparsity(w, frozen_guards=frozen_guards)
        loss_cp, grad_cp = self.compute_control_point_sparsity(w)
        loss_spot, grad_spot = self.compute_spot_sparsity(w, frozen_guards=frozen_guards)

        # Total loss and gradient
        total_loss = self.mu_layer * loss_layer + self.mu_cp * loss_cp + self.mu_spot * loss_spot
        total_grad = self.mu_layer * grad_layer + self.mu_cp * grad_cp + self.mu_spot * grad_spot

        return total_loss, total_grad

    def compute_spot_sparsity(
        self,
        w: np.ndarray,
        epsilon: float = 1e-10,
        frozen_guards: Optional[Dict] = None,
    ) -> Tuple[float, np.ndarray]:
        """
        Compute the intra-layer spot sparsity penalty (Shannon entropy).

        Formula:
        R_spot = sum_{b,e} H(Z_{b,e})

        where:
        - Z_{b,e} = [w_s for s in beam b, energy layer e]
        - H(Z_{b,e}) = -sum_s (w_s / sum_{s'} w_{s'}) * ln(w_s / sum_{s'} w_{s'})

        Physical interpretation:
        - Within each energy layer, it promotes a sparse spot intensity distribution.
        - Lower entropy means the spot distribution is concentrated (a few spots carry
          the main dose); higher entropy means a more uniform distribution.

        Parameters
        ----------
        w: spot intensity vector [S_global]
        epsilon: numerical-stability constant

        Returns
        -------
        (loss, grad): loss value and gradient [S_global]
        """
        total_entropy = 0.0
        grad = np.zeros(self.S_global)
        layer_guard = (
            frozen_guards.get('layer_guard', {})
            if frozen_guards is not None
            else self.build_frozen_guards(w).get('layer_guard', {})
        )

        for (b, e), indices in self.beam_energy_indices.items():
            if not layer_guard.get((b, e), False):
                continue

            # Retrieve all spot weights of this energy layer
            w_layer = np.maximum(w[indices], 0.0)
            w_sum = np.sum(w_layer) + (len(indices) * epsilon)

            # Compute the probability distribution
            P_s = (w_layer + epsilon) / w_sum

            # Compute the entropy
            H_layer = -np.sum(P_s * np.log(P_s))
            total_entropy += H_layer

            # Compute the gradient
            for i, idx in enumerate(indices):
                P_s_val = P_s[i]
                grad_coeff = (-np.log(P_s_val) - H_layer) / w_sum
                grad[idx] += grad_coeff

        return total_entropy, grad

    def evaluate_sparsity_metrics(self, w: np.ndarray, threshold: float = 1e-6) -> Dict:
        """Evaluate sparsity metrics (including spot entropy)."""
        w = np.asarray(w, dtype=float)

        y_be = self._compute_energy_layer_weights(w)
        w_b = self._compute_beam_total_weights(y_be)

        # Unified threshold rules
        spot_active_threshold = float(threshold)
        layer_abs_threshold = 1e-4
        layer_rel_threshold = 1e-3

        active_spots = int(np.sum(w > spot_active_threshold))

        active_energy_layers = 0
        total_energy_layers = 0
        active_beams = 0
        active_energy_layers_per_beam = []

        for b in range(1, self.num_beams + 1):
            num_energy_layers = int(self.num_energy_layers_per_beam[b - 1])
            total_energy_layers += num_energy_layers
            beam_total_weight = float(w_b[b - 1]) if b - 1 < len(w_b) else 0.0

            beam_active_layers = 0
            beam_active = False

            for e in self.beam_to_energy_layers.get(b, []):
                energy_weight = float(y_be.get((b, e), 0.0))
                layer_active = (energy_weight > layer_abs_threshold) and (
                    beam_total_weight <= 0.0
                    or energy_weight / (beam_total_weight + 1e-12) > layer_rel_threshold
                )
                if layer_active:
                    active_energy_layers += 1
                    beam_active_layers += 1
                    beam_active = True

            if beam_active:
                active_beams += 1
            active_energy_layers_per_beam.append(beam_active_layers)

        # Compute the three entropy values
        loss_layer, _ = self.compute_layer_sparsity(w)
        loss_cp, _ = self.compute_control_point_sparsity(w)
        loss_spot, _ = self.compute_spot_sparsity(w)

        # Compute the theoretical maximum spot entropy
        max_spot_entropy = 0.0
        for indices in self.beam_energy_indices.values():
            n_spots = len(indices)
            if n_spots > 0:
                max_spot_entropy += np.log(n_spots)

        return {
            'active_beams': active_beams,
            'total_beams': self.num_beams,
            'active_energy_layers': active_energy_layers,
            'total_energy_layers': total_energy_layers,
            'active_spots': active_spots,
            'total_spots': int(w.size),
            'energy_layer_sparsity': 1.0 - (active_energy_layers / total_energy_layers),
            'beam_sparsity': 1.0 - (active_beams / self.num_beams),
            'spot_sparsity': 1.0 - (active_spots / max(1, int(w.size))),
            'active_energy_layers_per_beam': active_energy_layers_per_beam,

            # Three entropy values
            'layer_entropy': loss_layer,
            'cp_entropy': loss_cp,
            'spot_entropy': loss_spot,

            'max_layer_entropy': np.sum(np.log(self.num_energy_layers_per_beam)),
            'max_cp_entropy': np.log(self.num_beams),
            'max_spot_entropy': max_spot_entropy,
        }
