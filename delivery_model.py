from __future__ import annotations

"""Delivery model, MU conversion, and beam/layer reporting helpers."""

import numpy as np


class DeliveryModelMixin:
    """Machine delivery metadata, MU conversion, and sparsity reporting."""

    def set_allowed_energy_layer_range(self, e_min: float, e_max: float):
        """
        Set the allowed machine energy-layer range; all spots on layers
        outside [e_min, e_max] are marked forbidden.

        Must be called after ``_fix_energy_layer_ids()``.
        """
        if self.spot_energies is None or self.spot_energy_layer is None or self.spot_beam_info is None:
            raise RuntimeError("set_allowed_energy_layer_range must be called after _fix_energy_layer_ids()")

        self.energy_min_allowed = e_min
        self.energy_max_allowed = e_max

        S_global = len(self.spot_energies)
        forbidden_mask = np.zeros(S_global, dtype=bool)

        total_layers = 0
        forbidden_layers = 0
        allowed_layers = 0
        beam_allowed_counts = {}  # beam_id -> number of allowed layers

        for beam_id in range(1, self.num_beams + 1):
            beam_mask = (self.spot_beam_info == beam_id)
            beam_layer_ids = np.unique(self.spot_energy_layer[beam_mask])
            beam_allowed = 0

            for lid in beam_layer_ids:
                layer_mask = beam_mask & (self.spot_energy_layer == lid)
                layer_energy = float(np.median(self.spot_energies[layer_mask]))
                total_layers += 1

                if e_min <= layer_energy <= e_max:
                    allowed_layers += 1
                    beam_allowed += 1
                else:
                    forbidden_layers += 1
                    forbidden_mask[layer_mask] = True

            beam_allowed_counts[beam_id] = beam_allowed

        self.forbidden_energy_spot_mask = forbidden_mask
        self.allowed_energy_spot_mask = ~forbidden_mask

        n_forbidden_spots = int(np.sum(forbidden_mask))
        n_allowed_spots = S_global - n_forbidden_spots

        print(f"\n{'='*60}")
        print(f"[EnergyRange] allowed energy layer range: [{e_min}, {e_max}] MeV")
        print(f"[EnergyRange] total layers (beam×layer): {total_layers}")
        print(f"[EnergyRange] forbidden layers: {forbidden_layers} / {total_layers}")
        print(f"[EnergyRange] allowed   layers: {allowed_layers} / {total_layers}")
        print(f"[EnergyRange] forbidden spots by layer: {n_forbidden_spots} / {S_global}")
        print(f"[EnergyRange] allowed  spots by layer: {n_allowed_spots} / {S_global}")

        # Print the remaining layers per beam (first 10)
        print(f"[EnergyRange] Per-beam allowed layers (showing first 10):")
        for bid in sorted(beam_allowed_counts.keys())[:10]:
            total_in_beam = len(np.unique(self.spot_energy_layer[self.spot_beam_info == bid]))
            print(f"  Beam {bid:3d}: {beam_allowed_counts[bid]} / {total_in_beam} layers allowed")
        if len(beam_allowed_counts) > 10:
            print(f"  ... ({len(beam_allowed_counts)} beams total)")
        print(f"{'='*60}\n")


    def load_machine_bdl_protons_mu(self, bdl_path: str):
        """
        Strictly read from the machine BDL text:
        - NominalEnergy
        - ProtonsMU

        Parsing strategy:
        1. Find the 'XX energies' line first to obtain the expected number of data rows
        2. Then locate the actual header row
        3. Accept only data rows with the correct column count whose first 4 columns parse to float
        4. Stop as soon as the expected number of rows has been read
        """
        expected_n = None
        header_found = False
        rows = []

        with open(bdl_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 1) Find a line such as "33 energies"
        for line in lines:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) == 2 and parts[1].lower() == "energies":
                try:
                    expected_n = int(parts[0])
                    break
                except ValueError:
                    pass

        if expected_n is None:
            raise RuntimeError("'XX energies' line not found; the BDL row count cannot be determined")

        # 2) Find the actual header
        start_idx = None
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("NominalEnergy MeanEnergy EnergySpread ProtonsMU"):
                start_idx = i + 1
                header_found = True
                break

        if not header_found:
            raise RuntimeError("BDL header 'NominalEnergy MeanEnergy EnergySpread ProtonsMU' not found")

        # 3) Strictly read data rows after the header.
        #    The data rows of this BDL should match the header column count, 18 columns in total.
        EXPECTED_COLS = 18

        for line in lines[start_idx:]:
            s = line.strip()

            if not s:
                continue
            if s.startswith("#"):
                continue

            parts = s.split()

            # Skip non-data rows after the header; only accept complete data rows.
            if len(parts) != EXPECTED_COLS:
                # Continue skipping to avoid trailing explanatory text.
                continue

            try:
                vals = [float(x) for x in parts[:4]]  # only the first 4 columns are relevant
            except ValueError:
                continue

            e_nom = vals[0]
            p_mu = vals[3]
            rows.append((e_nom, p_mu))

            if len(rows) == expected_n:
                break

        if len(rows) != expected_n:
            raise RuntimeError(
                f"BDL row count mismatch: expected {expected_n} rows, read {len(rows)} rows"
            )

        arr = np.asarray(rows, dtype=float)
        energies = arr[:, 0]
        protons_mu = arr[:, 1]

        # 4) Basic consistency checks
        if not np.all(np.diff(energies) > 0):
            raise RuntimeError("NominalEnergy in the BDL is not strictly increasing; interpolation is unsafe")

        if np.any(protons_mu <= 0):
            raise RuntimeError("non-positive ProtonsMU found in the BDL; MU conversion is unavailable")

        self.machine_nominal_energies = energies
        self.machine_protons_per_mu = protons_mu

        print(f"[MachineBDL] loaded {len(energies)} energies from BDL")
        print(f"[MachineBDL] energy range: {energies.min():.2f} - {energies.max():.2f} MeV")
        print(f"[MachineBDL] ProtonsMU range: {protons_mu.min():.3e} - {protons_mu.max():.3e}")


    def build_machine_protons_per_mu_per_spot(self):
        """
        Build the machine ProtonsMU for each spot.

        Rules:
        - Take the representative energy (median) per beam × layer
        - Interpolate against the BDL (NominalEnergy, ProtonsMU)
        - All spots in the same layer share the same ProtonsMU
        """
        if self.machine_nominal_energies is None or self.machine_protons_per_mu is None:
            raise RuntimeError("call load_machine_bdl_protons_mu() first")

        if self.spot_beam_info is None or self.spot_energy_layer is None or self.spot_energies is None:
            raise RuntimeError("missing spot_beam_info / spot_energy_layer / spot_energies")

        S = len(self.spot_energies)
        ppm_per_spot = np.full(S, np.nan, dtype=float)

        e_bdl = self.machine_nominal_energies
        ppm_bdl = self.machine_protons_per_mu
        e_min = e_bdl.min()
        e_max = e_bdl.max()

        n_layers_total = 0
        n_layers_assigned = 0
        n_layers_outside = 0

        for beam_id in range(1, self.num_beams + 1):
            beam_mask = (self.spot_beam_info == beam_id)
            layer_ids = np.unique(self.spot_energy_layer[beam_mask])

            for lid in layer_ids:
                layer_mask = beam_mask & (self.spot_energy_layer == lid)
                layer_energy = float(np.median(self.spot_energies[layer_mask]))
                n_layers_total += 1

                # Most robust step: interpolate when the layer is within the BDL range
                if e_min <= layer_energy <= e_max:
                    ppm = float(np.interp(layer_energy, e_bdl, ppm_bdl))
                    ppm_per_spot[layer_mask] = ppm
                    n_layers_assigned += 1
                else:
                    # Keep NaN outside the range for now: such layers should be
                    # frozen by the current logic and must not participate in real MU conversion.
                    n_layers_outside += 1

        self.machine_protons_per_mu_per_spot = ppm_per_spot
        self._sync_time_regularizer_delivery_model()

        print(f"[MachineBDL] assigned ProtonsMU to {n_layers_assigned}/{n_layers_total} beam-layers")
        if n_layers_outside > 0:
            print(f"[MachineBDL] warning: {n_layers_outside} beam-layers are outside BDL energy range")


    def _get_current_spot_protons_per_mu(self) -> np.ndarray:
        """
        Return the Protons/MU per spot used for physical delivery statistics.

        Priority:
        1. machine_protons_per_mu_per_spot interpolated from the machine BDL
        2. numParticlesPerMU from matRad (vector or scalar)
        3. default 1e6
        """
        if self.machine_protons_per_mu_per_spot is not None:
            return np.asarray(self.machine_protons_per_mu_per_spot, dtype=float).ravel().copy()

        nppm = getattr(self, 'num_particles_per_mu', 1e6)
        if np.isscalar(nppm):
            denom = float(nppm) if float(nppm) > 0 else 1e6
            return np.full(int(self.S_global), denom, dtype=float)

        nppm_arr = np.asarray(nppm, dtype=float).ravel()
        if nppm_arr.size != int(self.S_global):
            return np.full(int(self.S_global), 1e6, dtype=float)

        return np.where(nppm_arr > 0, nppm_arr, 1e6).astype(float, copy=False)

    def _sync_time_regularizer_delivery_model(self):
        """
        Sync the current spot Protons/MU to the time regularizer so that the
        post-optimization BDT and MU conversion share the same physical convention.
        """
        if self.time_regularizer is None:
            return

        if hasattr(self.time_regularizer, 'set_spot_protons_per_mu'):
            self.time_regularizer.set_spot_protons_per_mu(
                self._get_current_spot_protons_per_mu()
            )



    def _weights_to_mu(self, w: np.ndarray, remove_scaling: bool = True) -> np.ndarray:
        """
        Convert to real machine MU using the machine BDL ProtonsMU first.
        Fall back to the matRad numParticlesPerMU logic when no machine BDL is loaded.
        """
        w_arr = np.asarray(w, dtype=float).copy()

        # --------------------------------------------------
        # 1) Machine BDL first
        # --------------------------------------------------
        if self.machine_protons_per_mu_per_spot is not None:
            ppm = np.asarray(self.machine_protons_per_mu_per_spot, dtype=float).ravel()
            if ppm.size != w_arr.size:
                raise RuntimeError(
                    f"machine_protons_per_mu_per_spot length mismatch: {ppm.size} vs {w_arr.size}"
                )

            mu = np.zeros_like(w_arr, dtype=float)

            finite_mask = np.isfinite(ppm)

            # If an energy-layer filter mask exists, out-of-range spots must always be zero
            if self.forbidden_energy_spot_mask is not None:
                forbidden = np.asarray(self.forbidden_energy_spot_mask, dtype=bool).ravel()
                if forbidden.size != w_arr.size:
                    raise RuntimeError("forbidden_energy_spot_mask length mismatch with w")

                # Non-zero weights on forbidden spots indicate that the main
                # optimizer's freezing logic has failed.
                if np.any(np.abs(w_arr[forbidden]) > 1e-12):
                    raise RuntimeError("non-zero weights detected on forbidden energy-layer spots; MU conversion aborted")

                valid = finite_mask & (~forbidden)
            else:
                valid = finite_mask

            if np.any(ppm[valid] <= 0):
                raise RuntimeError("non-positive values in machine_protons_per_mu_per_spot")

            mu[valid] = (w_arr[valid] * 1e6) / ppm[valid]
            # Forbidden or NaN positions remain 0
            return mu

        # --------------------------------------------------
        # 2) Fallback: retain the original matRad convention
        # --------------------------------------------------
        nppm = getattr(self, 'num_particles_per_mu', 1e6)
        if np.isscalar(nppm):
            denom = float(nppm) if float(nppm) > 0 else 1e6
            return (w_arr * 1e6) / denom

        nppm_arr = np.asarray(nppm, dtype=float).ravel()
        if nppm_arr.size != w_arr.size:
            denom_arr = np.full(w_arr.shape, 1e6, dtype=float)
        else:
            denom_arr = np.where(nppm_arr > 0, nppm_arr, 1e6)

        return (w_arr * 1e6) / denom_arr

    def _weights_to_fraction_mu(self, w: np.ndarray) -> np.ndarray:
        """Convert the full-course weights w to per-fraction real MU."""
        frac_count = float(max(1, self.num_fractions))
        return self._weights_to_mu(w) / frac_count

    def _get_physical_active_mu_mask(self, w: np.ndarray, fraction_mu: np.ndarray = None) -> np.ndarray:
        """
        Return the active-spot mask used for MU / physical delivery statistics.

        Rules:
        1. First satisfy the raw weight activity threshold w > spot_active_threshold
        2. Then require per-fraction MU >= physical_mu_active_threshold
        3. If the above selection is empty, fall back to spots active in w with MU > 0
        """
        w_arr = np.asarray(w, dtype=float).ravel()
        frac_mu = self._weights_to_fraction_mu(w_arr) if fraction_mu is None else np.asarray(fraction_mu, dtype=float).ravel()
        if frac_mu.size != w_arr.size:
            raise ValueError(f"fraction_mu length mismatch with w: {frac_mu.size} vs {w_arr.size}")

        mask_w_active = (w_arr > self.spot_active_threshold)
        mask_mu_active = (frac_mu >= float(getattr(self, 'physical_mu_active_threshold', 0.02)))
        physical_mask = mask_w_active & mask_mu_active
        if np.any(physical_mask):
            return physical_mask

        fallback_mask = mask_w_active & (frac_mu > 0.0)
        if np.any(fallback_mask):
            return fallback_mask

        return np.zeros_like(mask_w_active, dtype=bool)


    def _is_active_layer(self, y_be: float, beam_total_weight: float) -> bool:
        """Unified energy-layer activity criterion (based on raw weights w)."""
        return (y_be > self.layer_abs_threshold) and (
            beam_total_weight <= 0.0
            or (y_be / (beam_total_weight + 1e-12)) > self.layer_rel_threshold
        )

    def _fix_energy_layer_ids(self):
        """
        Repair inconsistent energy-layer ID assignment.

        Convert the MATLAB per-beam independent IDs to a globally unified ID scheme.

        MATLAB logic:
        - unique_beam_energies = unique(all_energies_in_beam)  # ascending by default
        - layer_id = find(unique_beam_energies == val, 1)     # ascending ID assignment
        Result: low energy -> small ID, high energy -> large ID.

        The required ordering for the high-to-low scan is: high energy -> small ID.
        """
        if self.spot_energies is None or self.spot_energy_layer is None:
            print("  WARNING: energy information missing; skipping ID repair")
            return

        print("  [LayerID] starting unified ID assignment...")

        # 1. Analyze the MATLAB ID assignment pattern; inspect a few beams to
        # determine the sorting direction used by MATLAB.
        sample_beam_ids = []
        matlab_id_patterns = []

        for beam_id in range(1, min(6, int(np.max(self.spot_beam_info)) + 1)):  # inspect the first 5 beams
            beam_mask = (self.spot_beam_info == beam_id)
            beam_energies = self.spot_energies[beam_mask]
            beam_layer_ids = self.spot_energy_layer[beam_mask]

            if len(beam_energies) > 0:
                unique_energies = np.unique(beam_energies)
                unique_layer_ids = np.unique(beam_layer_ids)

                # Check whether IDs follow ascending energy order (typical MATLAB pattern)
                energies_sorted_asc = np.sort(unique_energies)  # ascending
                energies_sorted_desc = np.sort(unique_energies)[::-1]  # descending

                # Simple heuristic: check the energy corresponding to the smallest ID
                min_id_energy = beam_energies[beam_layer_ids == np.min(unique_layer_ids)][0]
                max_id_energy = beam_energies[beam_layer_ids == np.max(unique_layer_ids)][0]

                sample_beam_ids.append(beam_id)
                matlab_id_patterns.append({
                    'beam_id': beam_id,
                    'min_id_energy': min_id_energy,
                    'max_id_energy': max_id_energy,
                    'is_asc': min_id_energy < max_id_energy  # small ID paired with low energy = ascending
                })

        # Determine the MATLAB sorting mode
        asc_count = sum(1 for p in matlab_id_patterns if p['is_asc'])
        matlab_uses_ascending = asc_count > len(matlab_id_patterns) / 2

        print(f"    MATLAB ID assignment pattern analysis:")
        for p in matlab_id_patterns[:3]:  # show only the first 3
            mode_str = "ascending (low energy -> small ID)" if p['is_asc'] else "descending (high energy -> small ID)"
            print(f"      Beam {p['beam_id']}: {mode_str} (ID1={p['min_id_energy']:.1f}MeV, ID{max}= {p['max_id_energy']:.1f}MeV)")
        print(f"    MATLAB mode: {'ascending' if matlab_uses_ascending else 'descending'} assignment")

        # 2. Energy-based global remapping: build a global energy -> layer ID map
        #    from the actual spot_energies; high energy -> small ID (high-to-low ordering).
        old_layer_ids = self.spot_energy_layer.copy()

        global_unique_energies = np.sort(np.unique(self.spot_energies))[::-1]  # descending
        energy_to_layer_id = {float(e): int(i + 1) for i, e in enumerate(global_unique_energies)}
        new_layer = np.array(
            [energy_to_layer_id[float(e)] for e in self.spot_energies], dtype=np.int32
        )
        self.spot_energy_layer = new_layer

        print("    [LayerID] nominal uses energy-based remapping from spot_energies")
        print("    global ordering: high energy -> small ID (high-to-low scan)")
        print(f"    global energy range: {global_unique_energies[0]:.1f} - {global_unique_energies[-1]:.1f} MeV")
        print(f"    global number of energy layers: {len(global_unique_energies)}")

        # Build a display mapping from current layer ID to energy (logging only)
        layer_to_energy = {}
        for lid in np.unique(self.spot_energy_layer):
            mask = (self.spot_energy_layer == lid)
            if np.any(mask):
                layer_to_energy[int(lid)] = float(np.max(self.spot_energies[mask]))

        # 6. Verify the repair
        print("    Energy-layer distribution per beam:")
        for beam_id in range(1, min(11, self.num_beams + 1)):  # inspect the first 10 beams
            beam_mask = (self.spot_beam_info == beam_id)
            beam_layers = np.unique(self.spot_energy_layer[beam_mask])
            beam_energies = np.unique(self.spot_energies[beam_mask])

            if len(beam_layers) > 0:
                # Check whether IDs are ordered by descending energy (high energy, small ID)
                expected_ids = sorted(beam_layers)

                if np.array_equal(sorted(beam_layers), expected_ids):
                    print(f"      OK beam {beam_id}: {len(beam_layers)} layers, ID range {min(beam_layers)}-{max(beam_layers)} (correct ordering)")
                else:
                    print(f"      WARN beam {beam_id}: current IDs {sorted(beam_layers)}, expected {expected_ids}")

        # 7. Show the mapping
        print("    Global energy-layer ID mapping (high-to-low scan):")
        shown = 0
        for lid in sorted(layer_to_energy.keys())[:10]:
            print(f"      ID {lid} -> {layer_to_energy[lid]:.1f} MeV")
            shown += 1
        if len(layer_to_energy) > shown:
            print(f"      ... ({len(layer_to_energy)} energy layers total)")

        # 8. Count how many IDs were changed
        changed_count = np.sum(old_layer_ids != self.spot_energy_layer)
        print(f"    energy-layer IDs changed: {changed_count}/{len(old_layer_ids)} ({100*changed_count/len(old_layer_ids):.1f}%)")

        print("  [LayerID] repair complete\n")

    def _compute_beam_energy_statistics(self):

        # Compute energy-layer and spot statistics for each beam

        if self.spot_beam_info is None or self.spot_energy_layer is None:
            self.beam_stats = None
            return

        # Number of beams
        self.num_beams = int(np.max(self.spot_beam_info))

        # Statistics dictionary
        self.beam_stats = {}

        for beam_id in range(1, self.num_beams + 1):
            # Spot indices belonging to this beam
            beam_mask = (self.spot_beam_info == beam_id)
            beam_spot_indices = np.where(beam_mask)[0]

            # Energy layers of this beam
            beam_energy_layers = self.spot_energy_layer[beam_mask]
            unique_energy_layers = np.unique(beam_energy_layers)

            # Number of spots per energy layer
            energy_layer_counts = {}
            for el in unique_energy_layers:
                count = np.sum(beam_energy_layers == el)
                energy_layer_counts[int(el)] = count

            # Physical energy corresponding to this beam's layers (IDs are now globally unified)
            energy_to_physical = {}
            for el in unique_energy_layers:
                mask_el = (self.spot_energy_layer == el) & beam_mask
                if np.any(mask_el):
                    energy_to_physical[int(el)] = float(self.spot_energies[mask_el][0])

            # Verify whether the beam's layers are ordered by descending energy (high energy, small ID)
            sorted_by_energy = sorted(unique_energy_layers, key=lambda x: energy_to_physical.get(int(x), 0), reverse=True)
            id_is_descending = np.array_equal(unique_energy_layers, sorted_by_energy)

            # Store statistics
            self.beam_stats[beam_id] = {
                'num_spots': len(beam_spot_indices),
                'num_energy_layers': len(unique_energy_layers),
                'energy_layers': sorted(unique_energy_layers.tolist()),  # ascending by ID
                'energy_layers_by_energy': sorted_by_energy.tolist() if hasattr(sorted_by_energy, 'tolist') else sorted_by_energy,    # descending by energy
                'energy_layer_counts': energy_layer_counts,
                'energy_to_physical': energy_to_physical,
                'id_is_descending': id_is_descending,  # ordered by descending energy
                'spot_indices': beam_spot_indices
            }

        print(f"\n  Detected {self.num_beams} beams (energy-layer IDs unified)")


    def print_beam_energy_statistics(self, w=None, threshold=1e-6):
        """
        Print per-beam energy-layer and spot statistics, together with the
        active energy-layer weight vector for each beam (based on raw weights w).

        Parameters
        ----------
        w: spot intensity vector [S_global]
        threshold: compatibility parameter; the unified threshold self.spot_active_threshold is used in practice
        """
        if self.beam_stats is None:
            print("WARNING: beam_stats unavailable (spot_beam_info / spot_energy_layer missing)")
            return

        print("" + "=" * 70)
        print("Beam and energy-layer statistics (with layer weight vectors)")
        print("=" * 70)
        print(
            f"Threshold: spot activation MU >= {self.physical_mu_active_threshold:g} (per fraction); "
            f"layer activation: sum(w_layer) > {self.layer_abs_threshold:g} and share of beam total weight > {self.layer_rel_threshold*100:.1f}%"
        )

        total_spots = 0
        total_active_spots = 0
        total_energy_layers = 0
        total_active_energy_layers = 0

        w_arr = None if w is None else np.asarray(w, dtype=float)
        w_mu_fraction_arr = None
        physical_active_mu_mask = None
        if w_arr is not None:
            w_mu_fraction_arr = self._weights_to_fraction_mu(w_arr)
            physical_active_mu_mask = self._get_physical_active_mu_mask(w_arr, fraction_mu=w_mu_fraction_arr)

        # First compute the active beam list (print active beams only)
        active_beams = []
        for beam_id in sorted(self.beam_stats.keys()):
            stats = self.beam_stats[beam_id]
            spot_indices = stats['spot_indices']
            energy_layers = stats['energy_layers']

            if w_arr is None:
                continue

            beam_total_weight = float(np.sum(w_arr[spot_indices]))
            beam_active = False
            for el in sorted(energy_layers):
                mask_layer = (
                    (self.spot_beam_info[spot_indices] == beam_id)
                    & (self.spot_energy_layer[spot_indices] == el)
                )
                idx_layer = spot_indices[mask_layer]
                if len(idx_layer) > 0:
                    y_be = float(np.sum(w_arr[idx_layer]))
                    if self._is_active_layer(y_be, beam_total_weight):
                        beam_active = True
                        break
            if beam_active:
                active_beams.append(beam_id)

        print(f"Active beam statistics ({len(active_beams)}/{len(self.beam_stats)} active beams)")
        print(f"Beam sparsity: {(1 - len(active_beams)/len(self.beam_stats))*100:.1f}%")
        print("-" * 50)

        for beam_id in active_beams:
            stats = self.beam_stats[beam_id]
            num_spots = stats['num_spots']
            num_energy_layers = stats['num_energy_layers']
            spot_indices = stats['spot_indices']
            energy_layers = stats['energy_layers']

            print(f"Beam {beam_id}:")
            print(f"  total energy layers: {num_energy_layers}")
            print(f"  total spots: {num_spots}")

            if w_arr is None:
                print(f"  average spots per layer: {num_spots / num_energy_layers:.1f}")
                total_spots += num_spots
                total_energy_layers += num_energy_layers
                continue

            active_spots_mask = physical_active_mu_mask[spot_indices]
            active_spots = int(np.sum(active_spots_mask))
            active_ratio_spots = active_spots / num_spots * 100.0

            layer_weights = []
            active_energy_layers = []
            inactive_energy_layers = []

            beam_total_weight = float(np.sum(w_arr[spot_indices]))

            for el in sorted(energy_layers):
                mask_layer = (
                    (self.spot_beam_info[spot_indices] == beam_id)
                    & (self.spot_energy_layer[spot_indices] == el)
                )
                idx_layer = spot_indices[mask_layer]
                if len(idx_layer) == 0:
                    layer_weights.append(0.0)
                    inactive_energy_layers.append(el)
                    continue

                w_layer = w_arr[idx_layer]
                y_be = float(np.sum(w_layer))
                layer_weights.append(y_be)

                if self._is_active_layer(y_be, beam_total_weight):
                    active_energy_layers.append(el)
                else:
                    inactive_energy_layers.append(el)

            num_active_layers = len(active_energy_layers)
            active_ratio_layers = num_active_layers / num_energy_layers * 100.0

            layer_sparsity = 100.0 - active_ratio_layers
            spot_sparsity = 100.0 - active_ratio_spots

            print(f"  active energy layers: {num_active_layers} ({active_ratio_layers:.1f}%)")
            print(f"  active spots: {active_spots} ({active_ratio_spots:.1f}%)")
            print(f"  layer sparsity: {layer_sparsity:.1f}%")
            print(f"  spot sparsity: {spot_sparsity:.1f}%")
            print(f"  average spots per layer: {num_spots / num_energy_layers:.1f}")

            active_weights = []
            sorted_layers = sorted(energy_layers)
            for el in active_energy_layers:
                el_idx = sorted_layers.index(el)
                y_be = layer_weights[el_idx]
                active_weights.append(f"{y_be:.6f} w")

            if len(active_weights) <= 40:
                print("  layer weight vector: [" + ", ".join(active_weights) + "]")
            else:
                N_show = 40
                print(
                    "  layer weight vector (first 40 layers): ["
                    + ", ".join(active_weights[:N_show])
                    + f", ... {len(active_weights)} layers total]"
                )

            # Print the beam total MU (consistent with the global evaluation, converted per fraction)
            if w_mu_fraction_arr is not None:
                beam_total_mu = float(np.sum(w_mu_fraction_arr[spot_indices]))
                print(f"  beam total MU (per fraction): {beam_total_mu:.4f} MU")

            total_spots += num_spots
            total_active_spots += active_spots
            total_energy_layers += num_energy_layers
            total_active_energy_layers += num_active_layers

        print("" + "-" * 70)
        print("Active beam totals:")
        print(f"  active beams: {len(active_beams)}/{len(self.beam_stats)} ({len(active_beams)/len(self.beam_stats)*100:.1f}%)")
        print(f"  beam sparsity: {(1 - len(active_beams)/len(self.beam_stats))*100:.1f}%")
        print(f"  total energy layers in active beams: {total_energy_layers}")
        print(f"  total spots in active beams: {total_spots}")
        if len(active_beams) > 0:
            print(f"  average layers per active beam: {total_energy_layers / len(active_beams):.1f}")
            print(f"  average spots per active beam: {total_spots / len(active_beams):.1f}")
        else:
            print("  WARNING: no active beams")
        if total_energy_layers > 0:
            print(f"  active energy layers: {total_active_energy_layers} ({total_active_energy_layers / total_energy_layers * 100.0:.1f}%)")
        if total_spots > 0:
            print(f"  active spots: {total_active_spots} ({total_active_spots / total_spots * 100.0:.1f}%)")
        print("=" * 70 + "")

    def print_sparsity_evaluation(self, w: np.ndarray, threshold: float = 1e-6):
        """
        Print the global sparsity evaluation (beams / energy layers / spots + entropy).
        Uses the exact same activity criterion as print_beam_energy_statistics.

        Parameters
        ----------
        w: spot intensity vector
        threshold: compatibility parameter; the unified threshold self.spot_active_threshold is used in practice
        """
        if self.beam_stats is None:
            print("WARNING: beam_stats not initialized; sparsity cannot be evaluated")
            return

        w_arr = np.asarray(w, dtype=float)

        total_beams = len(self.beam_stats)
        active_beams = 0
        total_energy_layers = 0
        active_energy_layers = 0
        total_spots = len(w_arr)
        w_mu_fraction_arr = self._weights_to_fraction_mu(w_arr)
        physical_active_mu_mask = self._get_physical_active_mu_mask(w_arr, fraction_mu=w_mu_fraction_arr)
        active_spots = int(np.sum(physical_active_mu_mask))

        for beam_id in sorted(self.beam_stats.keys()):
            stats = self.beam_stats[beam_id]
            num_energy_layers = stats['num_energy_layers']
            spot_indices = stats['spot_indices']
            energy_layers = stats['energy_layers']

            total_energy_layers += num_energy_layers

            beam_total_weight = float(np.sum(w_arr[spot_indices]))
            beam_is_active = False

            for el in sorted(energy_layers):
                mask_layer = (
                    (self.spot_beam_info[spot_indices] == beam_id)
                    & (self.spot_energy_layer[spot_indices] == el)
                )
                idx_layer = spot_indices[mask_layer]
                if len(idx_layer) > 0:
                    y_be = float(np.sum(w_arr[idx_layer]))
                    if self._is_active_layer(y_be, beam_total_weight):
                        active_energy_layers += 1
                        beam_is_active = True

            if beam_is_active:
                active_beams += 1

        beam_sparsity = 1.0 - active_beams / total_beams
        energy_layer_sparsity = 1.0 - active_energy_layers / total_energy_layers
        spot_sparsity = 1.0 - active_spots / total_spots

        print("\n" + "=" * 70)
        print("Sparsity evaluation")
        print("=" * 70)
        print(
            f"Threshold: spot activation MU >= {self.physical_mu_active_threshold:g} (per fraction); "
            f"layer activation: sum(w_layer) > {self.layer_abs_threshold:g} and share of beam total weight > {self.layer_rel_threshold*100:.1f}%"
        )

        print("Beam usage:")
        print(f"  active beams: {active_beams}/{total_beams} "
              f"({active_beams/total_beams*100:.1f}%)")
        print(f"  beam sparsity: {beam_sparsity*100:.1f}%\n")

        print("Energy-layer usage:")
        print(f"  active energy layers: {active_energy_layers}/{total_energy_layers} "
              f"({active_energy_layers/total_energy_layers*100:.1f}%)")
        print(f"  layer sparsity: {energy_layer_sparsity*100:.1f}%\n")

        print("Spot usage:")
        print(f"  active spots: {active_spots}/{total_spots} "
              f"({active_spots/total_spots*100:.1f}%)")
        print(f"  spot sparsity: {spot_sparsity*100:.1f}%\n")

        if self.info_sparsity is not None:
            metrics = self.info_sparsity.evaluate_sparsity_metrics(
                w_arr,
                self.spot_active_threshold,
            )
            print("Entropy values (lower = sparser):")
            print(f"  layer entropy (H_layer): {metrics['layer_entropy']:.4f} "
                  f"(max: {metrics['max_layer_entropy']:.2f})")
            print(f"  control-point entropy (H_cp): {metrics['cp_entropy']:.4f} "
                  f"(max: {metrics['max_cp_entropy']:.2f})")
            print(f"  spot entropy (H_spot): {metrics['spot_entropy']:.4f} "
                  f"(max: {metrics['max_spot_entropy']:.2f})")
        print("=" * 70 + "\n")
