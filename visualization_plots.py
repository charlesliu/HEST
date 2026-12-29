"""
Visualization script: three curves for spot energy / energy-layer MU / loss.

Usage example:
    from visualization_plots import Visualizer

    vis = Visualizer(
        spot_energies=optimizer.spot_energies,
        spot_beam_info=optimizer.spot_beam_info,
        spot_energy_layer=optimizer.spot_energy_layer,
        beam_stats=optimizer.beam_stats
    )

    vis.plot_spot_energy_stem()
    vis.plot_energy_layer_mu(w_opt=result['w_opt'])
    vis.plot_loss_curves(
        dose_losses=dose_loss_list,
        info_losses=info_loss_list,
        seq_losses=seq_loss_list
    )
"""

import numpy as np
import matplotlib.pyplot as plt


class Visualizer:
    def __init__(
        self,
        spot_energies: np.ndarray,
        spot_beam_info: np.ndarray,
        spot_energy_layer: np.ndarray,
        beam_stats: dict
    ):
        """
        Initialize the visualizer.

        Parameters
        ----------
        spot_energies:     [S_global] physical energy of each spot (MeV)
        spot_beam_info:    [S_global] beam index of each spot (1-based)
        spot_energy_layer: [S_global] layer index of each spot (1-based)
        beam_stats:        precomputed information from the optimizer, at least
                           containing:
                               beam_stats[beam_id]['spot_indices']
                               beam_stats[beam_id]['energy_layers']
        """
        self.spot_energies = spot_energies.flatten()
        self.spot_beam_info = spot_beam_info.flatten().astype(int)
        self.spot_energy_layer = spot_energy_layer.flatten().astype(int)
        self.beam_stats = beam_stats

        self.num_beams = int(self.spot_beam_info.max())
        self.S_global = len(self.spot_energies)

    # -------------------------------------------------------------
    def plot_spot_energy_stem(
        self,
        w_opt: np.ndarray,
        save_path: str = None,
        mu_threshold: float = 1e-6
        ):
        """
        Figure 1: energy plot of active spots only (stem/bar chart).

        - Active spot definition: w > mu_threshold (based on raw weights)
        - x-axis: global index of active spots
        - y-axis: physical energy of the corresponding spot (MeV)
        """
        # Indices and energies of all spots
        x_all = np.arange(self.S_global)
        y_all = self.spot_energies
        w_all = w_opt.flatten()

        # Keep active spots only: w > threshold (based on raw weights)
        active_mask = (w_all > mu_threshold)
        x = x_all[active_mask]
        y = y_all[active_mask]

        num_active = len(x)
        print(f"[Visualizer] total spots: {self.S_global}, active spots: {num_active}")

        if num_active == 0:
            print("[Visualizer] no active spots; cannot plot.")
            return

        plt.figure(figsize=(14, 5))

        # Render as vertical lines (more compatible than stem); one line per
        # active spot, from y=0 to the energy value.
        plt.vlines(x, 0.0, y, colors='b', linewidth=0.3)
        # Scatter alternative: plt.plot(x, y, '.', markersize=1)

        plt.xlabel('Spot index (global, active only)', fontsize=12)
        plt.ylabel('Energy (MeV)', fontsize=12)
        plt.title('Energy of Active Spots (w > {:.1e})'.format(mu_threshold), fontsize=14)
        plt.grid(True, alpha=0.3)

        # Keep the x-axis ticks from being too dense
        if num_active > 1:
            xticks_pos = np.linspace(x.min(), x.max(), 10, dtype=int)
            plt.xticks(xticks_pos)

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[Visualizer] active spot energy plot saved to: {save_path}")
        plt.show()


    # -------------------------------------------------------------
    # Figure 2: MU histogram per energy layer (grouped by beam)
    # -------------------------------------------------------------
    def plot_energy_layer_mu(self, w_opt: np.ndarray, save_path: str = None):
        """
        Figure 2: energy-layer MU distribution.
        - Each x-axis position corresponds to one energy layer (beam, layer)
        - y-axis: total MU of that layer: y_{b,e} = Σ_{s∈(b,e)} w_s
        - Beams are distinguished by color

        Parameters
        ----------
        w_opt: [S_global] optimized spot intensities (MU)
        """
        # First compute the MU per (beam, layer)
        layer_mu_list = []  # (beam_id, layer_id, mu_sum)
        for beam_id in sorted(self.beam_stats.keys()):
            stats = self.beam_stats[beam_id]
            spot_indices = stats['spot_indices']
            energy_layers = sorted(stats['energy_layers'])

            for el in energy_layers:
                mask_layer = (self.spot_beam_info[spot_indices] == beam_id) & \
                             (self.spot_energy_layer[spot_indices] == el)
                idx_layer = spot_indices[mask_layer]
                if len(idx_layer) == 0:
                    mu_sum = 0.0
                else:
                    mu_sum = float(np.sum(w_opt[idx_layer]))
                layer_mu_list.append((beam_id, el, mu_sum))

        # Prepare the plot
        layer_mu_array = np.array(layer_mu_list, dtype=object)
        n_layers = len(layer_mu_array)
        x = np.arange(n_layers)
        mu_values = layer_mu_array[:, 2].astype(float)
        beam_ids = layer_mu_array[:, 0].astype(int)

        # Define colors
        cmap = plt.get_cmap('tab10')
        colors = [cmap((b - 1) % 10) for b in beam_ids]

        plt.figure(figsize=(16, 5))
        plt.bar(x, mu_values, color=colors, edgecolor='none')

        # Mark beam boundaries on the x-axis
        plt.xlabel('Energy Layers (grouped by Beams)', fontsize=12)
        plt.ylabel('MU per Energy Layer', fontsize=12)
        plt.title('MU Distribution of Each Energy Layer (Colored by Beam)', fontsize=14)

        # Draw the beam boundaries
        current_beam = beam_ids[0]
        last_boundary = 0
        for i in range(1, n_layers):
            if beam_ids[i] != current_beam:
                plt.axvline(i - 0.5, color='k', linestyle='--', alpha=0.3)
                mid = (last_boundary + i - 1) / 2.0
                plt.text(mid, plt.ylim()[1] * 1.01, f"Beam {current_beam}",
                         ha='center', va='bottom', fontsize=9, rotation=0)
                current_beam = beam_ids[i]
                last_boundary = i
        # Label for the last beam
        mid = (last_boundary + n_layers - 1) / 2.0
        plt.text(mid, plt.ylim()[1] * 1.01, f"Beam {current_beam}",
                 ha='center', va='bottom', fontsize=9, rotation=0)

        plt.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[Visualizer] energy-layer MU plot saved to: {save_path}")
        plt.show()

    # -------------------------------------------------------------
    # Figure 3: three regularization / loss terms over iterations
    # -------------------------------------------------------------
    def plot_loss_curves(
        self,
        dose_losses: list,
        info_losses: list,
        seq_losses: list,
        save_path: str = None
    ):
        """
        Figure 3: three loss curves.
        - x-axis: iteration number (0, 1, 2, ...)
        - y-axis: individual loss values
        - three lines: F_dose, R_info, R_seq

        Parameters
        ----------
        dose_losses: per-iteration dose fidelity loss list
        info_losses: per-iteration information-theoretic sparsity loss list
        seq_losses:  per-iteration ELAST physical cost loss list
        """
        dose_losses = np.array(dose_losses, dtype=float)
        info_losses = np.array(info_losses, dtype=float)
        seq_losses = np.array(seq_losses, dtype=float)

        # Check the lengths of the three loss lists
        len_dose = len(dose_losses)
        len_info = len(info_losses)
        len_seq = len(seq_losses)

        print(f"[Visualizer] loss list lengths: dose={len_dose}, info={len_info}, seq={len_seq}")
        print(f"[Visualizer] loss value ranges:")
        print(f"  dose: [{dose_losses.min():.2e}, {dose_losses.max():.2e}]")
        print(f"  info: [{info_losses.min():.2e}, {info_losses.max():.2e}]")
        print(f"  seq:  [{seq_losses.min():.2e}, {seq_losses.max():.2e}]")

        # Use the shortest length as the x-axis (prevents length-mismatch errors)
        min_len = min(len_dose, len_info, len_seq)
        if min_len == 0:
            print("[Visualizer] WARNING: loss list is empty; cannot plot")
            return

        # Truncate the loss values to the same length
        dose_losses = dose_losses[:min_len]
        info_losses = info_losses[:min_len]
        seq_losses = seq_losses[:min_len]

        # Check for valid loss values
        has_dose = np.any(dose_losses > 1e-10)
        has_info = np.any(info_losses > 1e-10)
        has_seq = np.any(seq_losses > 1e-10)

        print(f"[Visualizer] active loss terms: dose={has_dose}, info={has_info}, seq={has_seq}")

        total_losses = dose_losses + info_losses + seq_losses

        iters = np.arange(min_len)


        # Two subplots: raw loss on the left, normalized loss on the right
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Left: raw loss (log scale)
        if has_dose:
            ax1.plot(iters, dose_losses, 'r-', label='Dose fidelity F_dose', linewidth=2)
        if has_info:
            ax1.plot(iters, info_losses, 'b-', label='Info sparsity R_info', linewidth=2)
        if has_seq:
            ax1.plot(iters, seq_losses, 'g-', label='Time Regularization J_Time', linewidth=2)
        ax1.plot(iters, total_losses, 'k-', linewidth=2.5, label='Total Loss ($F_{total}$)')

        ax1.set_yscale('log')
        ax1.set_xlabel('Iteration', fontsize=12)
        ax1.set_ylabel('Loss value (Log Scale)', fontsize=12)
        ax1.set_title('Loss Components (Log Scale)', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Right: normalized loss (linear scale)
        if has_dose and dose_losses.max() > 0:
            dose_norm = dose_losses / dose_losses.max()
            ax2.plot(iters, dose_norm, 'r-', label=f'Dose (max={dose_losses.max():.2e})', linewidth=2)
        if has_info and info_losses.max() > 0:
            info_norm = info_losses / info_losses.max()
            ax2.plot(iters, info_norm, 'b-', label=f'Info (max={info_losses.max():.2e})', linewidth=2)
        if has_seq and seq_losses.max() > 0:
            seq_norm = seq_losses / seq_losses.max()
            ax2.plot(iters, seq_norm, 'g-', label=f'Time (max={seq_losses.max():.2e})', linewidth=2)

        ax2.set_xlabel('Iteration', fontsize=12)
        ax2.set_ylabel('Normalized Loss', fontsize=12)
        ax2.set_title('Normalized Loss Components', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.1)

        plt.suptitle('Loss Analysis: Raw vs Normalized', fontsize=16)
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[Visualizer] loss curves saved to: {save_path}")
        plt.show()

    # =========================================================
    # Feature 1: print the energy (MeV) of active layers per beam
    # =========================================================
    def print_layer_energies(self, w_opt: np.ndarray, time_regularizer=None, threshold: float = 1e-6):
        """
        Print the physical energy of active layers per beam, ordered by the
        delivery sequence (high-to-low).

        Parameters
        ----------
        time_regularizer: the time_regularizer object from the optimizer,
                          used to read the actual scan direction
        """
        print("\n" + "=" * 80)
        print("Active layer energy statistics per beam (high-to-low delivery order)")
        print("=" * 80)

        sorted_beam_ids = sorted(self.beam_stats.keys())

        for i, b_id in enumerate(sorted_beam_ids):
            stats = self.beam_stats[b_id]
            spot_indices = stats['spot_indices']

            # --- 1. Collect all active energies of this beam ---
            active_energies = []
            unique_layers = sorted(stats['energy_layers']) # ascending by energy

            # Beam total weight, used for the share criterion
            beam_total_weight = np.sum(w_opt[spot_indices])

            for layer_id in unique_layers:
                mask = (self.spot_energy_layer[spot_indices] == layer_id)
                idx_layer = spot_indices[mask]
                energy_weight = np.sum(w_opt[idx_layer])

                # Same activity criterion as the sparsity evaluation:
                # layer active when sum(w_layer) > 1e-4 and share of beam total > 0.1%
                if energy_weight > 1e-4 and (beam_total_weight <= 0 or energy_weight / (beam_total_weight + 1e-12) > 0.001):
                    e_val = self.spot_energies[idx_layer[0]]
                    active_energies.append(e_val)

            if not active_energies:
                print(f"Beam {b_id:02d}: [Inactive]")
                continue

            # --- 2. Determine the layer order for printing ---
            # The paper workflow fixes the time regularizer to descending order.
            # Without a regularizer, an alternating order is used only for
            # backward-compatible visualization output; it does not affect
            # optimization or BDT computation.
            is_descending = True

            if time_regularizer is not None and hasattr(time_regularizer, 'u'):
                # Backward-compatible legacy direction field; in the current
                # paper mode u_b is always 0, so the order is always descending.
                if i < len(time_regularizer.u):
                    if time_regularizer.u[i] > 0.5:
                        is_descending = False
            else:
                # Default: Beam 1 (i=0) descending, Beam 2 (i=1) ascending, ...
                is_descending = (i % 2 == 0)

            # --- 3. Sort and print ---
            if is_descending:
                active_energies.sort(reverse=True) # descending: 200 -> 150 -> 70
                dir_str = "High -> Low (Desc)"
            else:
                active_energies.sort(reverse=False) # ascending: 70 -> 150 -> 200
                dir_str = "Low -> High (Asc) "

            # Format output; wrap lines when there are too many layers
            e_str_list = [f"{e:.1f}" for e in active_energies]
            e_str = " -> ".join(e_str_list)

            print(f"Beam {b_id:02d} [{len(active_energies)} Layers | {dir_str}]:")
            print(f"  {e_str}")
            print("-" * 40)

        print("=" * 80 + "\n")

    # =========================================================
    # Feature 3: energy-layer sector distribution chart
    # =========================================================
    def plot_direction_sector_chart(self, w_opt: np.ndarray, gantry_angles: np.ndarray, save_path: str = None, threshold: float = 1e-6):
        """
        Polar sector chart showing the scan path.
        - Polar angle (theta): gantry angle
        - Radius (r): energy (MeV)
        - Points: active energy layers
        - Lines: connections between the highest/lowest layers within a beam
          and between beams
        """
        if gantry_angles is None:
            print("[Visualizer] gantry angles missing; sector chart cannot be drawn.")
            return

        # Prepare data
        active_points = [] # (angle_rad, energy, beam_idx)
        beam_connectors = [] # intra-beam connectors (angle, min_E, max_E)
        inter_connectors = [] # inter-beam connectors

        # Active energies per beam
        beam_active_energies = {} # {beam_idx: [e1, e2, ...]}

        sorted_beam_ids = sorted(self.beam_stats.keys())

        # 1. Extract data
        for i, b_id in enumerate(sorted_beam_ids):
            stats = self.beam_stats[b_id]
            angle_deg = gantry_angles[i]
            angle_rad = np.deg2rad(angle_deg) # polar coordinates need radians

            # Beam total weight, used for the share criterion
            beam_total_weight = np.sum(w_opt[stats['spot_indices']])

            energies = []
            for layer_id in stats['energy_layers']:
                # Find the spots of this layer
                mask = (self.spot_energy_layer[stats['spot_indices']] == layer_id)
                idx = stats['spot_indices'][mask]
                energy_weight = np.sum(w_opt[idx])
                # Same activity criterion as the sparsity evaluation:
                # layer active when sum(w_layer) > 1e-4 and share of beam total > 0.1%
                if energy_weight > 1e-4 and (beam_total_weight <= 0 or energy_weight / (beam_total_weight + 1e-12) > 0.001):
                    e_val = self.spot_energies[idx[0]]
                    energies.append(e_val)
                    active_points.append((angle_rad, e_val))

            if energies:
                beam_active_energies[i] = sorted(energies) # ascending
                # Record the energy range for the "spoke"
                beam_connectors.append((angle_rad, min(energies), max(energies)))
            else:
                beam_active_energies[i] = []

        # 2. Plot
        plt.figure(figsize=(10, 10))
        ax = plt.subplot(111, projection='polar')

        # A. Intra-beam coverage (blue radial lines)
        for theta, r_min, r_max in beam_connectors:
            ax.plot([theta, theta], [r_min, r_max], color='skyblue', linewidth=2, alpha=0.6)

        # B. Active energy points (scatter)
        if active_points:
            thetas, rs = zip(*active_points)
            ax.scatter(thetas, rs, s=20, c='blue', alpha=0.8, label='Active Layer')

        # C. Alternating-order connectors (key part)
        # Traverse adjacent beams and draw connectors.
        # Rule: even beams descending (High->Low), odd beams ascending (Low->High)
        # Note: beam_idx i corresponds to beam_id i+1.
        # i=0 (Beam 1): descending (end at Low)
        # i=1 (Beam 2): ascending (start at Low) -> Low to Low

        for i in range(len(sorted_beam_ids) - 1):
            curr_Es = beam_active_energies[i]
            next_Es = beam_active_energies[i+1]

            if not curr_Es or not next_Es: continue

            theta_curr = np.deg2rad(gantry_angles[i])
            theta_next = np.deg2rad(gantry_angles[i+1])

            # Determine connection points
            # Beam 1 (i=0): Desc (High->Low) -> End Point = min(E)
            # Beam 2 (i=1): Asc  (Low->High) -> Start Point = min(E)
            # Beam 3 (i=2): Desc (High->Low) -> Start Point = max(E)

            # i is 0-based.
            # i=0 (Beam 1, odd):  Descending. Output: Min E
            # i=1 (Beam 2, even): Ascending.  Input: Min E. Output: Max E

            if i % 2 == 0:
                # Even index (Beam 1, 3...): descending, exit at lowest energy
                p1_r = min(curr_Es)
                # Next is ascending, entry also at lowest energy
                p2_r = min(next_Es)
                color = 'green' # Low-to-Low connection
            else:
                # Odd index (Beam 2, 4...): ascending, exit at highest energy
                p1_r = max(curr_Es)
                # Next is descending, entry also at highest energy
                p2_r = max(next_Es)
                color = 'red'   # High-to-High connection

            ax.plot([theta_curr, theta_next], [p1_r, p2_r], color=color, linestyle='--', linewidth=1.5, alpha=0.8)

        # Figure properties
        ax.set_theta_zero_location("N") # 0 degrees at north
        ax.set_theta_direction(-1)      # clockwise
        ax.set_rlabel_position(45)
        plt.title("Proton Arc Energy Layer Map\nGreen: Low-to-Low, Red: High-to-High", fontsize=14, y=1.08)

        # Adjust the radius range to leave a center blank
        if active_points:
            max_E = max(rs)
            ax.set_ylim(0, max_E + 20)
            ax.set_rorigin(-50) # hollow the center into a ring chart

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[Visualizer] sector chart saved: {save_path}")
        plt.show()
    def plot_energy_dose_combined(
        self,
        w_opt: np.ndarray,
        gantry_angles: np.ndarray,
        dose_vector: np.ndarray,
        ct_cube: np.ndarray,
        cube_dim: tuple,
        target_indices: np.ndarray,
        body_indices: np.ndarray = None,
        heart_indices: np.ndarray = None,
        d_pres: float = 50.0,
        save_path: str = None,
        threshold: float = 1e-6
    ):
        """
        Combined plot: left = energy-layer polar view, right = dose distribution
        overlaid on the CT.

        Parameters
        ----------
        w_opt: optimized spot weights (not divided by fraction count)
        gantry_angles: gantry angle array
        dose_vector: dose vector (all voxels)
        ct_cube: 3D CT HU cube [z, y, x]
        cube_dim: cube dimensions (x, y, z)
        target_indices: CTV voxel indices (0-based)
        body_indices: Body voxel indices (0-based), used to mask out-of-patient air dose
        heart_indices: Heart voxel indices (0-based), optional
        d_pres: prescription dose (Gy)
        save_path: save path
        threshold: compatibility parameter (spot threshold, default 1e-6). Layer
                   activation always uses sum(w_layer) > 1e-4 and share > 0.1%
        """
        from matplotlib.patches import Patch

        fig = plt.figure(figsize=(18, 8))

        # ========================
        # Left: Energy Sequence (Polar)
        # ========================
        ax1 = fig.add_subplot(121, projection='polar')

        active_points = []
        beam_connectors = []
        beam_active_energies = {}
        sorted_beam_ids = sorted(self.beam_stats.keys())

        for i, b_id in enumerate(sorted_beam_ids):
            stats = self.beam_stats[b_id]
            if i >= len(gantry_angles):
                break
            angle_rad = np.deg2rad(gantry_angles[i])
            beam_total_weight = np.sum(w_opt[stats['spot_indices']])
            energies = []
            for layer_id in stats['energy_layers']:
                mask = (self.spot_energy_layer[stats['spot_indices']] == layer_id)
                idx = stats['spot_indices'][mask]
                energy_weight = np.sum(w_opt[idx])
                if energy_weight > 1e-4 and (beam_total_weight <= 0 or energy_weight / (beam_total_weight + 1e-12) > 0.001):
                    e_val = self.spot_energies[idx[0]]
                    energies.append(e_val)
                    active_points.append((angle_rad, e_val))
            if energies:
                beam_active_energies[i] = sorted(energies)
                beam_connectors.append((angle_rad, min(energies), max(energies)))
            else:
                beam_active_energies[i] = []

        # Intra-beam connectors
        for theta, r_min, r_max in beam_connectors:
            ax1.plot([theta, theta], [r_min, r_max], color='royalblue', linewidth=1.5, alpha=0.5)

        # Active points
        if active_points:
            thetas, rs = zip(*active_points)
            ax1.scatter(thetas, rs, s=25, c='blue', alpha=0.9, label='Energy Layer', zorder=5)

        # Alternating-order connectors
        for i in range(len(sorted_beam_ids) - 1):
            if i >= len(gantry_angles) - 1:
                break
            curr_Es = beam_active_energies.get(i, [])
            next_Es = beam_active_energies.get(i + 1, [])
            if not curr_Es or not next_Es:
                continue
            theta_curr = np.deg2rad(gantry_angles[i])
            theta_next = np.deg2rad(gantry_angles[i + 1])
            if i % 2 == 0:
                p1_r, p2_r = min(curr_Es), min(next_Es)
            else:
                p1_r, p2_r = max(curr_Es), max(next_Es)
            ax1.plot([theta_curr, theta_next], [p1_r, p2_r], color='royalblue',
                     linestyle='--', linewidth=1, alpha=0.6)

        ax1.set_theta_zero_location("N")
        ax1.set_theta_direction(-1)
        ax1.set_rlabel_position(45)
        ax1.set_title("Energy Sequence (Polar)", fontsize=14, y=1.08)
        if active_points:
            max_E = max(rs)
            ax1.set_ylim(0, max_E + 20)
            ax1.set_rorigin(-50)
        ax1.legend(loc='upper right', fontsize=9)

        # ========================
        # Right: Dose Distribution
        # ========================
        ax2 = fig.add_subplot(122)

        nx, ny, nz = int(cube_dim[0]), int(cube_dim[1]), int(cube_dim[2])

        # Reshape the dose vector to 3D (MATLAB column-major Fortran order:
        # x fastest -> z slowest). reshape(nx, ny, nz, F), then transpose to
        # [z, y, x] to match the CT cube.
        dose_3d = dose_vector.reshape((nx, ny, nz), order='F').transpose(2, 1, 0)
        # ct_cube is already [z, y, x]

        # Find the central CTV slice (MATLAB Fortran order indexing)
        ctv_x = target_indices % nx
        ctv_y = (target_indices // nx) % ny
        ctv_z = target_indices // (nx * ny)
        ctv_z_center = int(np.median(ctv_z))

        # Extract the CT and dose for that slice
        # [Fix] .T transpose: slices read from HDF5 into Python are [y, x],
        # while MATLAB imagesc displays [x, y]. Adding .T makes imshow rows=x
        # (vertical), columns=y (horizontal), consistent with the matRad
        # standard axial view.
        # Standard axial view (from foot end): top = Anterior, right = Patient Left
        ct_slice = ct_cube[ctv_z_center, :, :].T
        dose_slice = dose_3d[ctv_z_center, :, :].T

        # CT background (grayscale)
        ax2.imshow(ct_slice, cmap='gray', vmin=-1000, vmax=1000, aspect='equal')

        # Dose overlay: show regions inside the patient above 1% of prescription.
        dose_display_mask = dose_slice < d_pres * 0.01
        if body_indices is not None and len(body_indices) > 0:
            body_mask_flat = np.zeros(nx * ny * nz, dtype=bool)
            body_mask_flat[np.asarray(body_indices, dtype=np.int64).ravel()] = True
            body_mask = body_mask_flat.reshape((nx, ny, nz), order='F').transpose(2, 1, 0)
            body_slice = body_mask[ctv_z_center, :, :].T
            dose_display_mask |= ~body_slice
        dose_masked = np.ma.masked_where(dose_display_mask, dose_slice)
        dose_im = ax2.imshow(dose_masked, cmap='jet', alpha=0.6, vmin=0, vmax=d_pres * 1.1, aspect='equal')

        # CTV contour (MATLAB Fortran order conversion)
        # [Fix] np.zeros() defaults to C-contiguous; ravel(order='F') returns a
        # copy, so assignment does not take effect. Instead, mark indices on a
        # flat array first, then reshape(order='F').
        ctv_mask_flat = np.zeros(nx * ny * nz, dtype=bool)
        ctv_mask_flat[target_indices] = True
        ctv_mask = ctv_mask_flat.reshape((nx, ny, nz), order='F').transpose(2, 1, 0)  # -> [z, y, x]
        ctv_slice = ctv_mask[ctv_z_center, :, :].T  # .T aligned with CT/Dose
        ax2.contour(ctv_slice, levels=[0.5], colors='red', linewidths=1.5)

        # Heart contour
        if heart_indices is not None and len(heart_indices) > 0:
            # [Fix] avoid the ravel(order='F') copy issue
            heart_mask_flat = np.zeros(nx * ny * nz, dtype=bool)
            heart_mask_flat[heart_indices] = True
            heart_mask = heart_mask_flat.reshape((nx, ny, nz), order='F').transpose(2, 1, 0)  # -> [z, y, x]
            heart_slice = heart_mask[ctv_z_center, :, :].T  # .T aligned with CT/Dose
            if np.any(heart_slice):
                ax2.contour(heart_slice, levels=[0.5], colors='cyan', linewidths=1.5)

        # Colorbar
        cbar = plt.colorbar(dose_im, ax=ax2, shrink=0.8, pad=0.02)
        cbar.set_label('Dose (Gy)', fontsize=11)

        # Dose statistics
        d_target = dose_vector[target_indices]
        d95 = np.percentile(d_target, 5)
        d_max = np.max(d_target)
        d_mean = np.mean(d_target)

        # Text box
        stats_text = f'D95: {d95:.1f} Gy\nDmax: {d_max:.1f} Gy\nDmean: {d_mean:.1f} Gy\nRx: {d_pres:.1f} Gy'
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, fontsize=10,
                 verticalalignment='top', bbox=props)

        ax2.set_title("Dose Distribution (Axial)", fontsize=14)
        ax2.set_xticks([])
        ax2.set_yticks([])

        # Orientation labels (IEC standard axial view, from foot end)
        # matRad coordinates: x+ = dim1 increasing (rows down), y+ = dim2 increasing (columns right)
        img_h, img_w = ct_slice.shape  # after .T: (nx, ny)
        ax2.text(img_w / 2, -5, 'A', ha='center', va='bottom', fontsize=12,
                 fontweight='bold', color='yellow')   # top = Anterior
        ax2.text(img_w / 2, img_h + 5, 'P', ha='center', va='top', fontsize=12,
                 fontweight='bold', color='yellow')   # bottom = Posterior
        ax2.text(img_w + 5, img_h / 2, 'L', ha='left', va='center', fontsize=12,
                 fontweight='bold', color='yellow')   # right = Patient Left
        ax2.text(-5, img_h / 2, 'R', ha='right', va='center', fontsize=12,
                 fontweight='bold', color='yellow')   # left = Patient Right

        # Legend
        legend_elements = [Patch(facecolor='red', edgecolor='red', label='CTV', alpha=0.7)]
        if heart_indices is not None:
            legend_elements.append(Patch(facecolor='cyan', edgecolor='cyan', label='Heart', alpha=0.7))
        ax2.legend(handles=legend_elements, loc='lower right', fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[Visualizer] combined plot saved: {save_path}")
        plt.close()
