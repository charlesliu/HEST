"""
Fixed high-to-low energy scan time regularization.

The active implementation follows the paper's iteration-wise frozen
surrogate: every beam is delivered from high to low energy, and the
span-aware inter-beam term uses the raw machine switching relation
``f(Delta E)``.

Indexing convention:
  Energy layers are ordered by physical energy from high to low:
  E_{phys,0} > E_{phys,1} > ... > E_{phys,n-1}.
  The paper mode always uses descending order (High E -> Low E).
  u is retained only for backward-compatible callers and is fixed to 0.
"""

import numpy as np
from typing import Tuple, Optional


class DynamicDirectionTimeRegularizer:
    """
    Fixed descending-order energy-switching regularizer.
    """

    def __init__(
        self,
        spot_beam_info: np.ndarray,
        spot_energy_layer: np.ndarray,
        spot_energies: np.ndarray,       # physical energy values (MeV)
        num_beams: int,
        beam_stats: dict,
        gantry_angles: np.ndarray = None,
        alpha_sigmoid: float = 65.0,     # Sigmoid sharpness coefficient alpha (doc sec4.1.2)
        epsilon_active: float = 0.10,    # Activation threshold eps_active (relative to layer intensity)
        beta_softplus: float = 10.0,     # Softplus smoothing coefficient beta (doc sec4.2.2)
        omega_gantry: float = 6.0,       # Gantry rotation speed (deg/s)
        gamma: float = 0.0,              # Rotation time discount factor eta
    ):
        self.spot_beam_info = spot_beam_info.astype(int)
        self.spot_energy_layer = spot_energy_layer.astype(int)
        self.spot_energies = spot_energies
        self.num_beams = num_beams
        self.beam_stats = beam_stats
        self.gantry_angles = (
            None if gantry_angles is None
            else np.array(gantry_angles, dtype=float)
        )

        # Physical / numerical parameters
        self.alpha = float(np.clip(alpha_sigmoid, 30.0, 80.0))
        self.epsilon_active = epsilon_active
        self.beta = beta_softplus
        self.omega_gantry = omega_gantry
        self.gamma = float(gamma)

        # Internal stability parameters (the external API is unchanged;
        # these may be overridden externally if needed)
        self.y_scale_floor = 5e-2
        self.dJ_dy_clip_percentile = 95.0
        self.dJ_dy_clip_scale = 1.5
        self.dJ_dy_clip_hard_floor = 100.0
        self.u_step_cap = 5e-2

        # =============================================
        # Legacy free-direction field API; in paper mode u_b is always 0
        # (fully descending order).
        # =============================================
        self.u = np.zeros(num_beams, dtype=float)
        self._grad_u = np.zeros(num_beams, dtype=float)
        self.spot_protons_per_mu = None

        # Inter-beam cost cache: key=(energies_curr, energies_next, t_budget)
        self._inter_cost_cache = {}

        # Precompute data structures
        self._precompute_structures(
            gantry_angles if gantry_angles is not None
            else np.linspace(0, 360, num_beams + 1)[:-1]
        )
        # Precompute the physical cost matrices
        self._precompute_cost_matrices()

        print("\n  Fixed-descending time regularizer initialized:")
        print(f"    Sigmoid alpha={self.alpha}, epsilon_active={self.epsilon_active}")
        print(f"    y_floor={self.y_scale_floor}, lambda_inter uses raw f(Delta E)")

    def set_spot_protons_per_mu(self, spot_protons_per_mu: Optional[np.ndarray]):
        """
        Set the Protons/MU of each spot, used for physical BDT post-processing.

        Non-finite values are allowed: they indicate that the spot should not
        participate in the real MU/particle conversion, but all finite values
        must be positive.
        """
        if spot_protons_per_mu is None:
            self.spot_protons_per_mu = None
            return

        arr = np.asarray(spot_protons_per_mu, dtype=float).ravel()
        if arr.shape[0] != self.spot_beam_info.shape[0]:
            raise ValueError(
                "set_spot_protons_per_mu: length mismatch with spot metadata, "
                f"got {arr.shape[0]} vs {self.spot_beam_info.shape[0]}"
            )

        finite_mask = np.isfinite(arr)
        if np.any(arr[finite_mask] <= 0):
            raise ValueError("set_spot_protons_per_mu: finite Protons/MU must be positive")

        self.spot_protons_per_mu = arr.copy()

    # ================================================================
    #  Preprocessing
    # ================================================================

    def _precompute_structures(self, gantry_angles):
        """
        Preprocess the data structure of each beam:
        - Energy layers are ordered by physical energy from high to low (index 0 = highest energy)
        - Compute the inter-beam time budget T_budget
        """
        self.beam_data = []
        self.gantry_angles = np.array(gantry_angles, dtype=float)

        for b_idx in range(self.num_beams):
            beam_id = b_idx + 1
            stats = self.beam_stats.get(beam_id)

            if stats is None:
                self.beam_data.append(None)
                continue

            unique_layers = sorted(stats['energy_layers'])

            # Collect layer data
            temp_layers = []
            for layer_id in unique_layers:
                mask = (
                    (self.spot_beam_info == beam_id)
                    & (self.spot_energy_layer == layer_id)
                )
                indices = np.where(mask)[0]
                e_val = (
                    self.spot_energies[indices[0]] if len(indices) > 0 else 0.0
                )
                temp_layers.append({
                    'layer_id': layer_id,
                    'indices': indices,
                    'phys_energy': e_val,
                })

            # Sort by physical energy from high to low (index 0 = highest energy,
            # consistent with the doc convention)
            temp_layers.sort(key=lambda x: x['phys_energy'], reverse=True)
            phys_energies = np.array(
                [item['phys_energy'] for item in temp_layers]
            )

            # Compute the inter-beam time budget T_budget (doc sec4.2.2)
            t_budget = 0.0
            if b_idx < self.num_beams - 1:
                angle_curr = gantry_angles[b_idx]
                if b_idx + 1 < len(gantry_angles):
                    angle_next = gantry_angles[b_idx + 1]
                    delta_angle = abs(angle_next - angle_curr)
                    if delta_angle > 180:
                        delta_angle = 360 - delta_angle
                    t_budget = (
                        (delta_angle / self.omega_gantry) * (1.0 - self.gamma)
                    )

            self.beam_data.append({
                'layers': temp_layers,
                'phys_energies': phys_energies,
                't_budget': t_budget,
            })

    def update_gamma(self, gamma: float):
        """Update the rotation time discount factor eta and recompute T_budget."""
        self.gamma = float(gamma)
        gantry_angles = (
            self.gantry_angles
            if self.gantry_angles is not None
            else np.linspace(0, 360, self.num_beams + 1)[:-1]
        )

        for b_idx, b_data in enumerate(self.beam_data):
            if b_data is None:
                continue
            t_budget = 0.0
            if b_idx < self.num_beams - 1 and b_idx + 1 < len(gantry_angles):
                angle_curr = gantry_angles[b_idx]
                angle_next = gantry_angles[b_idx + 1]
                delta_angle = abs(angle_next - angle_curr)
                if delta_angle > 180:
                    delta_angle = 360 - delta_angle
                t_budget = (
                    (delta_angle / self.omega_gantry) * (1.0 - self.gamma)
                )
            b_data['t_budget'] = t_budget

    # ================================================================
    #  Physical cost function (doc sec4.2.1)
    # ================================================================

    def _f_cost(self, delta_E: float, source_energy: Optional[float] = None) -> float:
        """
        Energy-layer switching time from Wang et al. (2025), Eq. (5) —
        the switching-time model used by the ELO-EJT baseline.

        This relation is used both by the HEST frozen optimization surrogate
        and by the post-optimization BDT evaluation:

            delta_E = E_target - E_source

            t = 0.008358 * E_source - 0.01771,       delta_E < 0
            t = polynomial(delta_E),                 delta_E >= 0

        The descending branch depends on the source energy.  At delta_E=0,
        the published non-negative branch gives 0.4641 s; this is retained
        because the ELO-EJT baseline implementation counts equal-energy
        inter-beam transitions as a switching event.

        Parameters
        ----------
        delta_E:
            Target energy minus source energy (MeV).
        source_energy:
            Source energy (MeV), required for a descending transition.
        """
        x = float(delta_E)
        if x < 0.0:
            if source_energy is None:
                raise ValueError(
                    "source_energy is required for the descending switching-time branch"
                )
            return 0.008358 * float(source_energy) - 0.01771

        return (
            -4e-8 * (x ** 4)
            + 2e-5 * (x ** 3)
            - 0.0025 * (x ** 2)
            + 0.165 * x
            + 0.4641
        )

    def _precompute_cost_matrices(self):
        """
        Precompute the physical cost matrix of each beam (doc sec4.2.2).

        M_raw[i][j] = f_cost(E_phys[j] - E_phys[i])

        Descending (i -> j, i < j): E[j] < E[i], delta < 0 -> Eq. (5) source-energy branch
        Ascending  (j -> i, j > i): E[i] > E[j], delta > 0 -> polynomial
        """
        for b_data in self.beam_data:
            if b_data is None:
                continue
            energies = b_data['phys_energies']
            n = len(energies)
            M = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    M[i, j] = self._f_cost(
                        energies[j] - energies[i], source_energy=energies[i]
                    )
            b_data['M_raw'] = M

    # ================================================================
    #  Numerical utilities
    # ================================================================

    def _sigmoid(self, x):
        """Numerically stable Sigmoid."""
        out = np.zeros_like(x, dtype=float)
        mask_pos = x >= 0
        z_pos = np.exp(-x[mask_pos])
        out[mask_pos] = 1.0 / (1.0 + z_pos)
        mask_neg = ~mask_pos
        z_neg = np.exp(x[mask_neg])
        out[mask_neg] = z_neg / (1.0 + z_neg)
        return out

    def _dsigmoid(self, s):
        """Sigmoid derivative: s*(1-s)."""
        return s * (1.0 - s)

    # ================================================================
    #  Endpoint probabilities (doc sec4.3.2)
    # ================================================================

    def _compute_endpoint_probs(self, s_vec):
        """
        Compute the highest-energy and lowest-energy endpoint probabilities.

        P_High(e) = s[e] * prod_{m=0}^{e-1} (1 - s[m])
        P_Low(e)  = s[e] * prod_{m=e+1}^{n-1} (1 - s[m])

        Efficiently computed via prefix/suffix products.

        Returns: (P_High, P_Low, prefix_prod, suffix_prod)
        """
        n = len(s_vec)
        one_minus_s = 1.0 - s_vec

        # Prefix product: prefix[e] = prod_{m=0}^{e-1} (1-s[m])
        prefix = np.ones(n + 1)
        for e in range(n):
            prefix[e + 1] = prefix[e] * one_minus_s[e]

        # Suffix product: suffix[e] = prod_{m=e}^{n-1} (1-s[m])
        suffix = np.ones(n + 1)
        for e in range(n - 1, -1, -1):
            suffix[e] = suffix[e + 1] * one_minus_s[e]

        P_High = s_vec * prefix[:n]    # P_High[e] = s[e] * prod_{m<e}(1-s[m])
        P_Low = s_vec * suffix[1:]      # P_Low[e]  = s[e] * prod_{m>e}(1-s[m])

        return P_High, P_Low, prefix, suffix

    # ================================================================
    #  Inter-beam cost matrix (doc sec4.2.2)
    # ================================================================

    def _compute_inter_cost_matrix(self, energies_curr, energies_next, t_budget):
        """
        Compute the raw inter-beam switching cost matrix defined in the paper.

        M_inter(i,j) = f_cost(E_next[j] - E_curr[i]).  The ``t_budget``
        argument is kept only for backward-compatible callers and is not part
        of the paper surrogate.

        Parameters
        ----------
        energies_curr: energy array of the current beam
        energies_next: energy array of the next beam
        t_budget: gantry rotation time budget T_budget^{(b)}

        Returns
        -------
        M_inter: (n_curr, n_next) matrix
        """
        n_curr = len(energies_curr)
        n_next = len(energies_next)
        M = np.zeros((n_curr, n_next))

        for i in range(n_curr):
            for j in range(n_next):
                M[i, j] = self._f_cost(
                    energies_next[j] - energies_curr[i],
                    source_energy=energies_curr[i],
                )

        return M


    def _get_inter_cost_matrix(self, energies_curr, energies_next, t_budget):
        """
        Get the inter-beam cost matrix (cached).
        The cache key is built from stabilized energies_curr / energies_next / t_budget.
        """
        e_curr = np.asarray(energies_curr, dtype=float).ravel()
        e_next = np.asarray(energies_next, dtype=float).ravel()

        # Moderate rounding improves key stability and prevents floating-point
        # noise from invalidating the cache.
        e_curr_key = tuple(np.round(e_curr, 6).tolist())
        e_next_key = tuple(np.round(e_next, 6).tolist())
        key = (e_curr_key, e_next_key)

        M = self._inter_cost_cache.get(key)
        if M is None:
            M = self._compute_inter_cost_matrix(e_curr, e_next, t_budget)
            self._inter_cost_cache[key] = M
        return M

    # Historical implementation kept private for reproducibility of earlier
    # experiments.  The public method below is the only active objective.

    def _legacy_free_direction_regularization(
        self,
        w: np.ndarray,
        lambda_intra: float = 1.0,
        lambda_inter: float = 1.0,
        gamma_binary: float = 0.0,
    ) -> Tuple[float, np.ndarray]:
        """
        Historical free-direction implementation.  It is not called by the
        optimizer and is excluded from paper-mode execution.

        Do not use this method for plan optimization.
        """
        total_loss = 0.0
        total_grad = np.zeros_like(w)
        self._grad_u = np.zeros(self.num_beams)

        # ===========================================================
        # Phase 1: preprocess each beam (y -> s, endpoint probabilities)
        # ===========================================================
        beam_cache = []

        for b_idx, b_data in enumerate(self.beam_data):
            if b_data is None:
                beam_cache.append(None)
                continue

            layers = b_data['layers']
            n_layers = len(layers)

            # Compute y_vec: per-layer total intensity y_{b,e} = Sum_s w_{b,e,s}
            y_vec = np.zeros(n_layers)
            layer_spot_map = []
            for i, layer_info in enumerate(layers):
                indices = layer_info['indices']
                y_vec[i] = np.sum(w[indices]) if len(indices) > 0 else 0.0
                layer_spot_map.append(indices)

            # Normalization scaling (improves Sigmoid numerical stability)
            y_scale = float(np.percentile(y_vec, 90)) if np.any(y_vec > 0) else 1.0
            y_scale = max(y_scale, float(getattr(self, 'y_scale_floor', 5e-2)))

            # Soft threshold on relative layer intensity keeps the activation
            # of zero and very weak layers stably close to 0.
            activation_threshold = max(
                1e-6,
                float(self.epsilon_active) * y_scale,
            )
            denom = max(y_scale, activation_threshold, float(getattr(self, 'y_scale_floor', 5e-2)))

            # Sigmoid activation: s_{b,e} = sigma(alpha * (y - y_thr) / denom)
            val_in = self.alpha * ((y_vec - activation_threshold) / denom)
            s_vec = self._sigmoid(val_in)

            # Chain rule: ds/dy = (alpha / y_scale) * s * (1-s)
            grad_s_to_y = (self.alpha / y_scale) * self._dsigmoid(s_vec)

            # Endpoint probabilities (sec4.3.2)
            P_High, P_Low, prefix, suffix = self._compute_endpoint_probs(s_vec)

            cache = {
                's_vec': s_vec,
                'one_minus_s': 1.0 - s_vec,
                'grad_s_to_y': grad_s_to_y,
                'layer_spot_map': layer_spot_map,
                'n_layers': n_layers,
                'energies': b_data['phys_energies'],
                't_budget': b_data['t_budget'],
                'P_High': P_High,
                'P_Low': P_Low,
                'prefix': prefix,
                'suffix': suffix,
                'dJ_ds_total': np.zeros(n_layers),
            }
            beam_cache.append(cache)

        # ===========================================================
        # Phase 2: intra-beam cost J_intra^Total (doc sec4.3.1)
        #
        # J_intra^Total = Sum_b [(1 - u_b)*J_desc(b) + u_b*J_asc(b)]
        #
        # J_desc(b) = Sum_{i<j} s_i*s_j*prod_{k=i+1}^{j-1}(1-s_k)*M[i,j]
        # J_asc(b)  = Sum_{j>i} s_j*s_i*prod_{k=i+1}^{j-1}(1-s_k)*M[j,i]
        # ===========================================================
        if lambda_intra > 0:
            for b_idx in range(self.num_beams):
                c = beam_cache[b_idx]
                if c is None or c['n_layers'] < 2:
                    continue

                M = self.beam_data[b_idx]['M_raw']
                s = c['s_vec']
                one_minus_s = c['one_minus_s']
                n = c['n_layers']
                u_b = self.u[b_idx]

                # --- Pure descending cost J_desc(b) (sec4.3.1) ---
                loss_desc = 0.0
                grad_s_desc = np.zeros(n)

                for i in range(n - 1):
                    for j in range(i + 1, n):
                        cost = M[i, j]   # f_cost(E[j]-E[i]), energy down
                        if cost == 0:
                            continue

                        # Shield product: prod_{k=i+1}^{j-1} (1 - s[k])
                        if j > i + 1:
                            shield = np.prod(one_minus_s[i + 1: j])
                        else:
                            shield = 1.0

                        P_val = s[i] * s[j] * shield
                        term = P_val * cost
                        loss_desc += term

                        # Gradient dJ_desc / ds
                        if s[i] > 1e-12:
                            grad_s_desc[i] += term / s[i]
                        if s[j] > 1e-12:
                            grad_s_desc[j] += term / s[j]
                        if shield > 0:
                            for k in range(i + 1, j):
                                if one_minus_s[k] > 1e-12:
                                    grad_s_desc[k] -= term / one_minus_s[k]

                # --- Pure ascending cost J_asc(b) (sec4.3.1) ---
                loss_asc = 0.0
                grad_s_asc = np.zeros(n)

                for j in range(1, n):
                    for i in range(j):
                        cost = M[j, i]   # f_cost(E[i]-E[j]), energy up
                        if cost == 0:
                            continue

                        # Shield product: prod_{k=i+1}^{j-1} (1 - s[k])
                        if j > i + 1:
                            shield = np.prod(one_minus_s[i + 1: j])
                        else:
                            shield = 1.0

                        P_val = s[j] * s[i] * shield
                        term = P_val * cost
                        loss_asc += term

                        # Gradient dJ_asc / ds
                        if s[j] > 1e-12:
                            grad_s_asc[j] += term / s[j]
                        if s[i] > 1e-12:
                            grad_s_asc[i] += term / s[i]
                        if shield > 0:
                            for k in range(i + 1, j):
                                if one_minus_s[k] > 1e-12:
                                    grad_s_asc[k] -= term / one_minus_s[k]

                # --- Mixed: J_intra(b) = (1-u_b)*J_desc + u_b*J_asc (sec4.3.1) ---
                loss_intra_b = (1.0 - u_b) * loss_desc + u_b * loss_asc
                total_loss += lambda_intra * loss_intra_b

                # Mixed gradient w.r.t. s
                grad_s_intra = (
                    (1.0 - u_b) * grad_s_desc + u_b * grad_s_asc
                )
                c['dJ_ds_total'] += lambda_intra * grad_s_intra

                # Gradient w.r.t. u_b: dJ_intra/du_b = -J_desc + J_asc
                self._grad_u[b_idx] += lambda_intra * (-loss_desc + loss_asc)

        # ===========================================================
        # Phase 3: inter-beam cost J_inter^Total (doc sec4.3.2)
        #
        # P_Entry^{(b)}(e) = (1-u_b)*P_High(e) + u_b*P_Low(e)
        # P_Exit^{(b)}(e)  = (1-u_b)*P_Low(e)  + u_b*P_High(e)
        #
        # J_inter = Sum_b Sum_i Sum_j P_Exit^(b)(i)*P_Entry^(b+1)(j)*M_inter(i,j)
        # ===========================================================
        if lambda_inter > 0:
            for b_idx in range(self.num_beams - 1):
                c_curr = beam_cache[b_idx]
                c_next = beam_cache[b_idx + 1]

                if c_curr is None or c_next is None:
                    continue

                u_curr = self.u[b_idx]
                u_next = self.u[b_idx + 1]

                # Dynamic exit probability (sec4.3.2)
                # Descending -> exit at the low-energy end; ascending -> exit at the high-energy end
                P_Exit = (
                    (1.0 - u_curr) * c_curr['P_Low']
                    + u_curr * c_curr['P_High']
                )
                # Dynamic entry probability (sec4.3.2)
                # Descending -> entry at the high-energy end; ascending -> entry at the low-energy end
                P_Entry = (
                    (1.0 - u_next) * c_next['P_High']
                    + u_next * c_next['P_Low']
                )

                # Inter-beam cost matrix M_inter^Full (with Softplus excess penalty)
                M_inter = self._get_inter_cost_matrix(
                    c_curr['energies'],
                    c_next['energies'],
                    c_curr['t_budget'],
                )

                # Inter-beam loss (sec4.3.2)
                weighted_M = M_inter * np.outer(P_Exit, P_Entry)
                loss_inter = np.sum(weighted_M)
                total_loss += lambda_inter * loss_inter

                # --- Gradient w.r.t. u ---
                # v_curr[i] = Sum_j P_Entry[j] * M[i,j]
                v_curr = M_inter @ P_Entry
                # v_next[j] = Sum_i P_Exit[i] * M[i,j]
                v_next = P_Exit @ M_inter

                # dP_Exit/du_curr = P_High_curr - P_Low_curr
                dPExit_du = c_curr['P_High'] - c_curr['P_Low']
                self._grad_u[b_idx] += lambda_inter * np.dot(dPExit_du, v_curr)

                # dP_Entry/du_next = P_Low_next - P_High_next
                dPEntry_du = c_next['P_Low'] - c_next['P_High']
                self._grad_u[b_idx + 1] += lambda_inter * np.dot(
                    dPEntry_du, v_next
                )

                # --- Gradient w.r.t. s (chain rule through endpoint probabilities) ---
                grad_s_curr = self._compute_endpoint_grad_s(
                    c_curr, v_curr, u_curr, mode='exit'
                )
                c_curr['dJ_ds_total'] += lambda_inter * grad_s_curr

                grad_s_next = self._compute_endpoint_grad_s(
                    c_next, v_next, u_next, mode='entry'
                )
                c_next['dJ_ds_total'] += lambda_inter * grad_s_next

        # ===========================================================
        # Phase 4: binarization penalty R_binary(u) (doc sec4.4.1)
        #
        # R_binary = Sum_b u_b * (1 - u_b)
        # dR/du_b = 1 - 2*u_b
        # ===========================================================
        if gamma_binary > 0:
            R_binary = np.sum(self.u * (1.0 - self.u))
            total_loss += gamma_binary * R_binary
            self._grad_u += gamma_binary * (1.0 - 2.0 * self.u)

        # ===========================================================
        # Phase 5: backpropagation s -> y -> w
        #
        # dJ/dw_{b,e,s} = dJ/ds_{b,e} * ds/dy * dy/dw
        #               = dJ/ds * (alpha/y_scale)*s*(1-s) * 1
        # ===========================================================
        for c in beam_cache:
            if c is None:
                continue
            dJ_dy = c['dJ_ds_total'] * c['grad_s_to_y']
            abs_dJ_dy = np.abs(dJ_dy)
            if abs_dJ_dy.size > 0:
                perc = float(np.percentile(abs_dJ_dy, float(getattr(self, 'dJ_dy_clip_percentile', 95.0))))
                clip_bound = max(
                    float(getattr(self, 'dJ_dy_clip_hard_floor', 100.0)),
                    float(getattr(self, 'dJ_dy_clip_scale', 1.5)) * perc,
                )
            else:
                clip_bound = float(getattr(self, 'dJ_dy_clip_hard_floor', 100.0))
            # Internal softening of the time term: intermediate gradient clipping
            # (does not change the external lambda_time semantics).
            dJ_dy = np.clip(dJ_dy, -clip_bound, clip_bound)
            for i in range(c['n_layers']):
                indices = c['layer_spot_map'][i]
                if len(indices) > 0:
                    total_grad[indices] += dJ_dy[i]

        # Internal softening of the time term: a further conservative clip on the
        # final grad_time; the external dose-ratio cap is retained.
        abs_g = np.abs(total_grad)
        if abs_g.size > 0:
            g_perc = float(np.percentile(abs_g, 95.0))
            g_clip = max(50.0, 1.5 * g_perc)
            total_grad = np.clip(total_grad, -g_clip, g_clip)

        return total_loss, total_grad

    def build_frozen_surrogate(self, z: np.ndarray) -> dict:
        """Cache ``c_b`` and ``theta_b`` once for one outer APG update."""
        z = np.maximum(np.asarray(z, dtype=float).ravel(), 0.0)
        beam_params = {}
        for b_idx, b_data in enumerate(self.beam_data):
            if b_data is None:
                continue
            y_vec = np.asarray([
                float(np.sum(z[layer['indices']])) if len(layer['indices']) else 0.0
                for layer in b_data['layers']
            ])
            c_b = max(float(np.percentile(y_vec, 90)), self.y_scale_floor)
            beam_params[b_idx] = {
                'c_b': c_b,
                'theta_b': max(1e-6, float(self.epsilon_active) * c_b),
            }
        return {'beam_params': beam_params}

    def compute_time_regularization(
        self,
        w: np.ndarray,
        lambda_intra: float = 1.0,
        lambda_inter: float = 1.0,
        gamma_binary: float = 0.0,
        frozen_state: Optional[dict] = None,
    ) -> Tuple[float, np.ndarray]:
        """Evaluate the paper's frozen, fixed-descending time surrogate.

        The inter-beam component spans any pair of downstream candidate beams
        and weights each pair by the inactivity probability of all intervening
        beams, as defined in Supplementary SM2.

        ``gamma_binary`` is accepted for API compatibility but deliberately has
        no effect: the published method has no optimized scan-direction field.
        """
        del gamma_binary
        w = np.asarray(w, dtype=float).ravel()
        total_loss = 0.0
        total_grad = np.zeros_like(w)
        self._grad_u = np.zeros(self.num_beams)
        frozen_state = frozen_state or self.build_frozen_surrogate(w)
        frozen_params = frozen_state.get('beam_params', {})
        beam_cache = []

        for b_idx, b_data in enumerate(self.beam_data):
            if b_data is None:
                beam_cache.append(None)
                continue
            params = frozen_params.get(b_idx)
            if params is None:
                raise ValueError(f'Missing frozen time parameters for beam {b_idx}')
            layers = b_data['layers']
            y_vec = np.asarray([
                float(np.sum(w[layer['indices']])) if len(layer['indices']) else 0.0
                for layer in layers
            ])
            c_b = float(params['c_b'])
            theta_b = float(params['theta_b'])
            s_vec = self._sigmoid(self.alpha * (y_vec - theta_b) / c_b)
            grad_s_to_y = (self.alpha / c_b) * self._dsigmoid(s_vec)
            p_high, p_low, prefix, suffix = self._compute_endpoint_probs(s_vec)
            beam_cache.append({
                's_vec': s_vec,
                'one_minus_s': 1.0 - s_vec,
                'grad_s_to_y': grad_s_to_y,
                'layer_spot_map': [layer['indices'] for layer in layers],
                'n_layers': len(layers),
                'energies': b_data['phys_energies'],
                'P_High': p_high,
                'P_Low': p_low,
                'P_Zero': float(prefix[-1]),
                'prefix': prefix,
                'suffix': suffix,
                'dJ_ds_total': np.zeros(len(layers)),
            })

        if lambda_intra > 0.0:
            for b_idx, cache in enumerate(beam_cache):
                if cache is None or cache['n_layers'] < 2:
                    continue
                s_vec = cache['s_vec']
                one_minus_s = cache['one_minus_s']
                M_raw = self.beam_data[b_idx]['M_raw']
                grad_s = np.zeros(cache['n_layers'])
                for i in range(cache['n_layers'] - 1):
                    for j in range(i + 1, cache['n_layers']):
                        shield = (
                            float(np.prod(one_minus_s[i + 1:j]))
                            if j > i + 1 else 1.0
                        )
                        term = s_vec[i] * s_vec[j] * shield * M_raw[i, j]
                        total_loss += lambda_intra * term
                        if s_vec[i] > 1e-15:
                            grad_s[i] += term / s_vec[i]
                        if s_vec[j] > 1e-15:
                            grad_s[j] += term / s_vec[j]
                        for k in range(i + 1, j):
                            if one_minus_s[k] > 1e-15:
                                grad_s[k] -= term / one_minus_s[k]
                cache['dJ_ds_total'] += lambda_intra * grad_s

        if lambda_inter > 0.0:
            # Supplementary Eq. (SM2): the transition from beam b to every
            # downstream beam c is enabled only when all candidate beams in
            # between are inactive. This represents consecutive active beams
            # even when they are separated by inactive candidate positions.
            for b_idx in range(self.num_beams - 1):
                current = beam_cache[b_idx]
                if current is None:
                    continue

                for c_idx in range(b_idx + 1, self.num_beams):
                    following = beam_cache[c_idx]
                    if following is None:
                        continue

                    intermediate_indices = range(b_idx + 1, c_idx)
                    intermediate_inactivity = 1.0
                    for mid_idx in intermediate_indices:
                        middle = beam_cache[mid_idx]
                        if middle is not None:
                            intermediate_inactivity *= middle['P_Zero']

                    M_inter = self._get_inter_cost_matrix(
                        current['energies'], following['energies'], 0.0
                    )
                    p_exit = current['P_Low']
                    p_entry = following['P_High']
                    pair_cost = float(np.sum(M_inter * np.outer(p_exit, p_entry)))
                    total_loss += lambda_inter * intermediate_inactivity * pair_cost

                    v_current = M_inter @ p_entry
                    v_following = p_exit @ M_inter
                    current['dJ_ds_total'] += (
                        lambda_inter
                        * intermediate_inactivity
                        * self._compute_endpoint_grad_s(current, v_current, 0.0, mode='exit')
                    )
                    following['dJ_ds_total'] += (
                        lambda_inter
                        * intermediate_inactivity
                        * self._compute_endpoint_grad_s(following, v_following, 0.0, mode='entry')
                    )

                    # For every intermediate beam l, dP_l^0 / ds_{l,k} is
                    # -prod_{m != k}(1 - s_{l,m}). Prefix/suffix products
                    # avoid division by a near-zero inactivity probability.
                    for mid_idx in range(b_idx + 1, c_idx):
                        middle = beam_cache[mid_idx]
                        if middle is None:
                            continue

                        other_inactivity = 1.0
                        for other_idx in range(b_idx + 1, c_idx):
                            if other_idx == mid_idx:
                                continue
                            other = beam_cache[other_idx]
                            if other is not None:
                                other_inactivity *= other['P_Zero']

                        d_p_zero_ds = -(
                            middle['prefix'][:middle['n_layers']]
                            * middle['suffix'][1:]
                        )
                        middle['dJ_ds_total'] += (
                            lambda_inter * pair_cost * other_inactivity * d_p_zero_ds
                        )

        for cache in beam_cache:
            if cache is None:
                continue
            dJ_dy = cache['dJ_ds_total'] * cache['grad_s_to_y']
            for layer_idx, indices in enumerate(cache['layer_spot_map']):
                if len(indices):
                    total_grad[indices] += dJ_dy[layer_idx]

        return float(total_loss), total_grad

    # ================================================================
    #  Gradient of endpoint probabilities w.r.t. s (helper)
    # ================================================================

    def _compute_endpoint_grad_s(self, cache, v, u_b, mode='exit'):
        """
        Compute the gradient of endpoint probabilities w.r.t. s (used to
        back-propagate the inter-beam term).

        Exit:  P_Exit(e)  = (1-u)*P_Low(e) + u*P_High(e)
        Entry: P_Entry(e) = (1-u)*P_High(e) + u*P_Low(e)

        Target: Sum_e dP(e)/ds_k * v[e]

        where:
        dP_High(e)/ds_e = P_High(e) / s_e
        dP_High(e)/ds_k = -P_High(e)/(1-s_k) for k < e
        dP_Low(e)/ds_e  = P_Low(e) / s_e
        dP_Low(e)/ds_k  = -P_Low(e)/(1-s_k)  for k > e
        """
        n = cache['n_layers']
        s = cache['s_vec']
        one_minus_s = cache['one_minus_s']
        P_High = cache['P_High']
        P_Low = cache['P_Low']

        grad_s = np.zeros(n)

        if mode == 'exit':
            # P_Exit(e) = (1-u)*P_Low(e) + u*P_High(e)
            coeff_high = u_b
            coeff_low = 1.0 - u_b
        else:
            # P_Entry(e) = (1-u)*P_High(e) + u*P_Low(e)
            coeff_high = 1.0 - u_b
            coeff_low = u_b

        # --- Gradient of the P_High component ---
        if coeff_high > 1e-15:
            for e in range(n):
                weighted_v = coeff_high * v[e]
                if P_High[e] < 1e-15 or abs(weighted_v) < 1e-18:
                    continue
                # dP_High(e)/ds_e
                if s[e] > 1e-12:
                    grad_s[e] += weighted_v * P_High[e] / s[e]
                # dP_High(e)/ds_k = -P_High(e)/(1-s_k) for k < e
                for k in range(e):
                    if one_minus_s[k] > 1e-12:
                        grad_s[k] -= weighted_v * P_High[e] / one_minus_s[k]

        # --- Gradient of the P_Low component ---
        if coeff_low > 1e-15:
            for e in range(n):
                weighted_v = coeff_low * v[e]
                if P_Low[e] < 1e-15 or abs(weighted_v) < 1e-18:
                    continue
                # dP_Low(e)/ds_e
                if s[e] > 1e-12:
                    grad_s[e] += weighted_v * P_Low[e] / s[e]
                # dP_Low(e)/ds_k = -P_Low(e)/(1-s_k) for k > e
                for k in range(e + 1, n):
                    if one_minus_s[k] > 1e-12:
                        grad_s[k] -= weighted_v * P_Low[e] / one_minus_s[k]

        return grad_s

    # ================================================================
    #  Direction field u management (doc sec4.1.1 + sec4.4)
    # ================================================================

    def step_u(self, lr: float = 0.01):
        """No-op: the published model fixes every beam to descending order."""
        del lr
        self.u.fill(0.0)

    def step_u_stable(self, lr: float = 0.01):
        """No-op retained for callers of the former free-direction API."""
        del lr
        self.u.fill(0.0)
        return 0.0

    def get_u(self) -> np.ndarray:
        """Return a copy of the current direction field."""
        return self.u.copy()

    def get_direction_summary(self) -> dict:
        """Return the fixed descending delivery order used by the paper."""
        n_ascending = 0
        n_descending = int(self.num_beams)
        n_uncertain = 0
        return {
            'n_ascending': n_ascending,
            'n_descending': n_descending,
            'n_uncertain': n_uncertain,
            'u_mean': float(np.mean(self.u)),
            'u_std': float(np.std(self.u)),
        }

    # ================================================================
    #  Physical BDT computation (post-processing evaluation)
    # ================================================================


    def calculate_physical_bdt(
        self,
        w: np.ndarray,
        gantry_angles: np.ndarray,
        weight_threshold: float = 0.02,
    ) -> dict:
        """
        Compute the physical BDT (Beam Delivery Time) under a fixed convention:
          - SPOT_SWITCH_TIME = 0.002 s
          - DRILL_TIME_PER_MU = 0.005 s/MU (5 ms per MU)
          - WEIGHT_THRESHOLD = 0.02 MU

        Conventions:
          - The input w must be per-fraction spot MU, not the optimization weight w.
          - T_drill uses the fixed convention: T_drill = MU * 0.005 s.
          - ELST counts only the energy-layer switching time between adjacent
            delivered energy layers, Eq. (5).
          - Gantry rotation time is not counted in the inter-beam BDT;
            t_budget/gantry_rotation_time are retained as diagnostic fields only.

        Output fields:
          BDT, ELST, T_spot, T_drill,
          n_total_layers, n_total_spots,
          n_switches, n_up, n_down, n_same,
          per_beam_info, switch_details
        """
        # Fixed parameters (consistent with the reference algorithm)
        SPOT_SWITCH_TIME = 0.002
        DRILL_TIME_PER_MU = 0.005
        WEIGHT_THRESHOLD = float(weight_threshold)

        # Input validation: fail explicitly when data is missing, do not
        # silently fall back.
        if w is None:
            raise ValueError("calculate_physical_bdt: w must not be None")
        spot_mu = np.asarray(w, dtype=float).ravel()
        if spot_mu.shape[0] != self.spot_beam_info.shape[0]:
            raise ValueError(
                "calculate_physical_bdt: length mismatch between w and spot metadata, "
                f"got {spot_mu.shape[0]} vs {self.spot_beam_info.shape[0]}"
            )
        if gantry_angles is None:
            raise ValueError("calculate_physical_bdt: gantry_angles is missing")
        gantry_angles = np.asarray(gantry_angles, dtype=float).ravel()
        if gantry_angles.shape[0] != self.num_beams:
            raise ValueError(
                "calculate_physical_bdt: gantry_angles length mismatch with num_beams, "
                f"got {gantry_angles.shape[0]} vs {self.num_beams}"
            )
        if self.beam_data is None or len(self.beam_data) != self.num_beams:
            raise ValueError("calculate_physical_bdt: beam_data is missing or has the wrong length")


        # Statistics
        ELST = 0.0
        ELST_intra = 0.0
        ELST_inter = 0.0
        ELST_inter_raw = 0.0
        ELST_inter_overlap = 0.0
        ELST_inter_residual = 0.0
        gantry_rotation_time = 0.0
        T_spot = 0.0
        T_drill = 0.0
        n_total_layers = 0
        n_total_spots = 0
        n_switches = 0
        n_up = 0
        n_down = 0
        n_same = 0

        per_beam_info = []
        switch_details = []
        active_layers_per_beam = []

        # 1) Build the effective delivery layer sequence of each beam
        for b_idx in range(self.num_beams):
            b_data = self.beam_data[b_idx]
            if b_data is None:
                raise ValueError(f"calculate_physical_bdt: beam_data[{b_idx}] is empty")
            if 'layers' not in b_data:
                raise ValueError(
                    f"calculate_physical_bdt: beam_data[{b_idx}] lacks 'layers'"
                )

            layers = b_data['layers']
            active_layers = []
            beam_spot_count = 0
            beam_mu_total = 0.0
            beam_t_drill = 0.0

            for layer_info in layers:
                if 'indices' not in layer_info or 'phys_energy' not in layer_info:
                    raise ValueError(
                        "calculate_physical_bdt: layer_info lacks indices/phys_energy"
                    )

                indices = np.asarray(layer_info['indices'], dtype=int)
                if indices.size == 0:
                    continue

                mu_layer = spot_mu[indices]
                active_mask = mu_layer >= WEIGHT_THRESHOLD
                if not np.any(active_mask):
                    continue

                active_mu = mu_layer[active_mask]
                layer_mu = float(np.sum(active_mu))
                layer_num_spots = int(active_mu.size)
                layer_num_protons = 0.0
                layer_t_drill = float(layer_mu * DRILL_TIME_PER_MU)

                beam_spot_count += layer_num_spots
                beam_mu_total += layer_mu
                beam_t_drill += layer_t_drill

                active_layers.append({
                    'energy': float(layer_info['phys_energy']),
                    'mu': layer_mu,
                    'num_spots': layer_num_spots,
                    'num_protons': float(layer_num_protons),
                    'T_drill': layer_t_drill,
                })

            # Paper delivery order is always high physical energy to low.
            is_ascending = False
            active_layers.sort(key=lambda x: x['energy'], reverse=True)
            active_layers_per_beam.append(active_layers)

            beam_layer_count = len(active_layers)
            beam_t_spot = beam_spot_count * SPOT_SWITCH_TIME

            n_total_layers += beam_layer_count
            n_total_spots += beam_spot_count
            T_spot += beam_t_spot
            T_drill += beam_t_drill

            per_beam_info.append({
                'beam_index': int(b_idx),
                'gantry_angle': float(gantry_angles[b_idx]),
                'direction': 'asc' if is_ascending else 'desc',
                'n_layers': int(beam_layer_count),
                'n_spots': int(beam_spot_count),
                'total_MU': float(beam_mu_total),
                'T_spot': float(beam_t_spot),
                'T_drill': float(beam_t_drill),
                'start_energy': (
                    float(active_layers[0]['energy']) if beam_layer_count > 0 else None
                ),
                'end_energy': (
                    float(active_layers[-1]['energy']) if beam_layer_count > 0 else None
                ),
                'layer_energies': [float(x['energy']) for x in active_layers],
                'layer_mu': [float(x['mu']) for x in active_layers],
            })

        def _gantry_budget_between(from_beam_idx: int, to_beam_idx: int) -> float:
            angle_from = float(gantry_angles[from_beam_idx])
            angle_to = float(gantry_angles[to_beam_idx])
            delta_angle = abs(angle_to - angle_from)
            if delta_angle > 180.0:
                delta_angle = 360.0 - delta_angle
            return float((delta_angle / self.omega_gantry) * (1.0 - self.gamma))

        # 2) Intra-beam and inter-beam energy-layer switching time (ELST)
        # Energy-only convention:
        # - Intra-beam: energy-layer switching time
        # - Inter-beam: energy-layer switching time between adjacent active beams
        # - Gantry rotation time is not counted in the BDT; recorded only as a diagnostic field
        for b_idx in range(self.num_beams):
            curr_layers = active_layers_per_beam[b_idx]
            if len(curr_layers) >= 2:
                for j in range(len(curr_layers) - 1):
                    e_from = float(curr_layers[j]['energy'])
                    e_to = float(curr_layers[j + 1]['energy'])
                    delta_e = e_to - e_from
                    raw_switch_time = float(
                        self._f_cost(delta_e, source_energy=e_from)
                    )
                    effective_switch_time = raw_switch_time
                    ELST += effective_switch_time
                    ELST_intra += effective_switch_time

                    n_switches += 1
                    if delta_e > 0:
                        n_up += 1
                        switch_type = 'up'
                    elif delta_e < 0:
                        n_down += 1
                        switch_type = 'down'
                    else:
                        n_same += 1
                        switch_type = 'same'

                    switch_details.append({
                        'kind': 'intra_beam',
                        'from_beam': int(b_idx),
                        'to_beam': int(b_idx),
                        'from_energy': e_from,
                        'to_energy': e_to,
                        'delta_E': float(delta_e),
                        'raw_switch_time': raw_switch_time,
                        't_budget': 0.0,
                        'switch_time': effective_switch_time,
                        'residual_switch_time': effective_switch_time,
                        'type': switch_type,
                    })

        active_beam_indices = [
            int(idx)
            for idx, layers in enumerate(active_layers_per_beam)
            if len(layers) > 0
        ]
        for from_idx, to_idx in zip(active_beam_indices[:-1], active_beam_indices[1:]):
            curr_layers = active_layers_per_beam[from_idx]
            next_layers = active_layers_per_beam[to_idx]
            e_from = float(curr_layers[-1]['energy'])
            e_to = float(next_layers[0]['energy'])
            delta_e = e_to - e_from
            raw_switch_time = float(
                self._f_cost(delta_e, source_energy=e_from)
            )
            t_budget = _gantry_budget_between(from_idx, to_idx)
            effective_switch_time = raw_switch_time
            ELST += effective_switch_time
            ELST_inter += effective_switch_time
            ELST_inter_raw += raw_switch_time
            ELST_inter_residual += effective_switch_time
            gantry_rotation_time += t_budget

            n_switches += 1
            if delta_e > 0:
                n_up += 1
                switch_type = 'up'
            elif delta_e < 0:
                n_down += 1
                switch_type = 'down'
            else:
                n_same += 1
                switch_type = 'same'

            switch_details.append({
                'kind': 'inter_beam',
                'from_beam': int(from_idx),
                'to_beam': int(to_idx),
                'from_energy': e_from,
                'to_energy': e_to,
                'delta_E': float(delta_e),
                'raw_switch_time': raw_switch_time,
                't_budget': t_budget,
                'switch_time': effective_switch_time,
                'residual_switch_time': effective_switch_time,
                'type': switch_type,
            })

        BDT = ELST + T_spot + T_drill

        return {
            'BDT': float(BDT),
            'ELST': float(ELST),
            'ELST_intra': float(ELST_intra),
            'ELST_inter': float(ELST_inter),
            'ELST_inter_raw': float(ELST_inter_raw),
            'ELST_inter_overlap': float(ELST_inter_overlap),
            'ELST_inter_residual': float(ELST_inter_residual),
            'gantry_rotation_time': float(gantry_rotation_time),
            'ELST_energy_only': float(ELST),
            'ELST_elapsed': float(ELST),
            'ELST_residual': float(ELST),
            'time_model': 'energy_only_no_gantry_rotation',
            'T_spot': float(T_spot),
            'T_drill': float(T_drill),
            'n_total_layers': int(n_total_layers),
            'n_total_spots': int(n_total_spots),
            'n_switches': int(n_switches),
            'n_up': int(n_up),
            'n_down': int(n_down),
            'n_same': int(n_same),
            'per_beam_info': per_beam_info,
            'switch_details': switch_details,
        }
