from __future__ import annotations

"""Result evaluation and MAT export helpers for proton arc experiments."""

import os

import numpy as np
import scipy.io as sio

from dose_fidelity import (
    DoseFidelity,
    ExpectedRobustDoseFidelity,
    ReducedExpectedRobustDoseFidelity,
    compute_dose_vector_from_mat_streaming,
    load_full_dij_csc_from_mat,
)


class ResultEvaluationMixin:
    """Post-optimization dose evaluation, robust reporting, and result export."""

    def _release_nominal_full_after_roi_restrict(self):
        """
        When Phase 1/2 uses only the nominal restricted Dij, release the full
        nominal Dij ahead of time.

        Goals:
        - Lower the resident memory of Phase 1/2
        - Reserve space for building the new robust dose fidelity in Phase 3
        """
        if isinstance(self.dose_fidelity, DoseFidelity) and self.dose_fidelity.has_full_dij():
            self.dose_fidelity.release_full_dij()
            print("[Memory] released nominal full Dij after ROI restriction")

        if getattr(self, 'dij', None) is not None:
            self.dij = None
            print("[Memory] released optimizer nominal full Dij reference after ROI restriction")

    def _release_old_nominal_restricted_before_phase3_rebuild(self):
        """
        Release the old nominal restricted Dij before rebuilding the new
        robust / full-row dose fidelity in Phase 3.
        """
        if isinstance(self.dose_fidelity, DoseFidelity) and self.dose_fidelity.has_restricted_dij():
            self.dose_fidelity.release_restricted_dij()
            print("[Memory] released old nominal restricted Dij before Phase 3 rebuild")

    def ensure_nominal_full_available(self, set_as_active: bool = False):
        """
        Reload the full nominal Dij on demand when required (for saving / visualization).
        """
        if self.nominal_full_dose_fidelity is None:
            current = getattr(self, 'dose_fidelity', None)
            if isinstance(current, DoseFidelity) and current.has_full_dij():
                self.nominal_full_dose_fidelity = current
            else:
                self.reload_nominal_full_for_visualization()
        if set_as_active and self.nominal_full_dose_fidelity is not None:
            self.dose_fidelity = self.nominal_full_dose_fidelity
        return self.nominal_full_dose_fidelity

    def _record_robust_scenario_metadata(self, robust_paths, scenario_holder=None):
        """
        Record the stable metadata required for scenario export, so that
        scenario information is not lost after switching back to nominal.
        """
        robust_paths = list(robust_paths or [])
        scenarios = list(getattr(scenario_holder, 'scenarios', []) or [])

        weight_by_name = {}
        for scenario in scenarios:
            name = str(scenario.get('name', ''))
            if not name:
                continue
            try:
                weight_by_name[name] = float(scenario.get('weight'))
            except (TypeError, ValueError):
                continue

        metadata = []
        all_paths = [self.mat_file_path] + robust_paths
        for idx, path in enumerate(all_paths):
            is_nominal = (idx == 0)
            stem = os.path.splitext(os.path.basename(str(path)))[0]
            if stem.startswith('Dij_'):
                stem = stem[4:]
            name = 'nominal' if is_nominal else stem

            entry = {
                'name': name,
                'path': str(path),
                'kind': 'nominal' if is_nominal else 'robust',
            }
            if name in weight_by_name:
                entry['weight'] = weight_by_name[name]
            metadata.append(entry)

        self.robust_scenario_paths = robust_paths
        self.robust_scenario_metadata = metadata

    def _export_saved_robust_scenario_doses(self, w_opt):
        """
        Export full-dose scenario vectors using the in-memory robust dose fidelity.
        """
        metadata = list(getattr(self, 'robust_scenario_metadata', []) or [])
        if not metadata and self.robust_scenario_paths:
            self._record_robust_scenario_metadata(self.robust_scenario_paths)
            metadata = list(self.robust_scenario_metadata)

        if not metadata:
            return {}, {}

        dose_scenarios = {}
        all_scenario_names = [str(entry['name']) for entry in metadata]
        all_scenario_weights = [float(entry.get('weight', np.nan)) for entry in metadata]
        all_scenario_paths = [str(entry['path']) for entry in metadata]
        scenario_names = []
        scenario_weights = []
        scenario_paths = []

        if not hasattr(self.dose_fidelity, 'compute_dose_for_scenario'):
            raise RuntimeError(
                "the current dose_fidelity is not a robust wrapper; dose_scenarios cannot be exported directly from memory."
            )

        for entry in metadata:
            if entry.get('kind') == 'nominal':
                # Nominal metrics were computed above and are passed separately
                # into the nominal-plus-perturbations worst-case summaries.
                continue

            scenario_name = str(entry['name'])
            scenario_path = str(entry['path'])
            print(f"[RobustSave] exporting full dose from in-memory robust Dij: {scenario_name}")

            dose_proxy = self.dose_fidelity.compute_dose_for_scenario(w_opt, scenario_name)
            dose_scenarios[scenario_name] = np.asarray(dose_proxy, dtype=np.float64).reshape(-1)

            scenario_names.append(scenario_name)
            scenario_weights.append(float(entry.get('weight', np.nan)))
            scenario_paths.append(scenario_path)

        if not dose_scenarios:
            return {}, {}

        metadata_dict = {
            'scenario_names': np.asarray(all_scenario_names, dtype=object),
            'scenario_weights': np.asarray(all_scenario_weights, dtype=np.float64),
            'scenario_source_paths': np.asarray(all_scenario_paths, dtype=object),
            'robust_scenario_names': np.asarray(scenario_names, dtype=object),
            'robust_scenario_weights': np.asarray(scenario_weights, dtype=np.float64),
            'robust_scenario_source_paths': np.asarray(scenario_paths, dtype=object),
        }
        return dose_scenarios, metadata_dict

    def _indices_to_full_mask(self, indices):
        """Convert a 0-based voxel index array to a full-grid bool mask."""
        if indices is None:
            return None
        flat = np.asarray(indices, dtype=np.int64).ravel()
        if flat.size == 0:
            return np.zeros(int(self.V), dtype=bool)
        mask = np.zeros(int(self.V), dtype=bool)
        valid = (flat >= 0) & (flat < int(self.V))
        mask[flat[valid]] = True
        return mask

    def _coerce_metric_column(self, values):
        """Flatten a row-wise metric list into a savemat-friendly column array."""
        if not values:
            return np.asarray([], dtype=object)

        if all(isinstance(v, (bool, np.bool_)) for v in values):
            return np.asarray(values, dtype=np.bool_)

        if all(v is None or isinstance(v, (int, float, np.integer, np.floating, bool, np.bool_)) for v in values):
            return np.asarray(
                [np.nan if v is None else float(v) for v in values],
                dtype=np.float64,
            )

        return np.asarray(
            ["" if v is None else str(v) for v in values],
            dtype=object,
        )

    def _pack_metric_rows(self, rows):
        """Pack a list[dict] into a MAT-friendly column-wise struct."""
        if not rows:
            return {}

        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)

        packed = {}
        for key in keys:
            packed[key] = self._coerce_metric_column([row.get(key) for row in rows])
        return packed

    def _build_saved_analysis_metrics_payload(self, nominal_dose, w_opt, scenario_dose_cache=None):
        """
        Save target/OAR metrics consistent with analyze_metrics.py directly,
        avoiding the need to export the full robust dose.
        """
        from analyze_metrics import (
            compute_metrics_for_one_scenario,
            compute_oar_metrics_for_one_scenario,
            is_body_like_name,
            is_target_like_name,
            oar_scenario_metrics_to_rows,
            percentile_dose,
            scenario_metrics_to_rows,
            summarize_nominal_worst_expected,
            summarize_oar_nominal_worst,
        )

        if nominal_dose is None or self.target_indices is None:
            return {}

        metadata = list(getattr(self, 'robust_scenario_metadata', []) or [])
        if not metadata and self.robust_scenario_paths:
            self._record_robust_scenario_metadata(self.robust_scenario_paths)
            metadata = list(self.robust_scenario_metadata)
        if not metadata:
            metadata = [{'name': 'nominal', 'path': self.mat_file_path, 'kind': 'nominal', 'weight': 1.0}]

        prescription = float(self.target_config['d_pres']) if self.target_config is not None else float(self.target_dose)
        voxel_spacing = tuple(float(x) for x in np.asarray(self.voxel_size_mm, dtype=float).ravel()[:3]) if self.voxel_size_mm is not None else None

        target_mask = self._indices_to_full_mask(self.target_indices)
        body_mask = None
        for name, idxs in self.oar_indices.items():
            if is_body_like_name(name):
                body_mask = self._indices_to_full_mask(idxs)
                break

        structure_masks = {}
        oar_masks = {}
        structure_catalog_rows = []
        for name in sorted(self.oar_indices):
            mask = self._indices_to_full_mask(self.oar_indices[name])
            if mask is None or not np.any(mask):
                continue

            role = 'body' if is_body_like_name(name) else ('target_like' if is_target_like_name(name, target_name_hint=self.target_name) else 'oar')
            structure_masks[name] = mask
            if role == 'oar':
                oar_masks[name] = mask

            structure_catalog_rows.append(
                {
                    'structure_name': name,
                    'role': role,
                    'voxel_count': int(np.count_nonzero(mask)),
                }
            )

        warnings_nominal_d95 = []
        nominal_target_d95_before = percentile_dose(np.asarray(nominal_dose, dtype=float)[target_mask], 95.0)
        if nominal_target_d95_before == 0.0:
            nominal_scale = 1.0
            warnings_nominal_d95.append("Nominal D95 before normalization is zero; falling back to scale=1.0.")
        else:
            nominal_scale = float(prescription / nominal_target_d95_before)

        nominal_target_metrics_raw = compute_metrics_for_one_scenario(
            dose=np.asarray(nominal_dose, dtype=float),
            target_mask=target_mask,
            body_mask=body_mask,
            prescription=prescription,
            voxel_spacing=voxel_spacing,
            scenario_name='nominal',
            normalization_scale=1.0,
            is_nominal=True,
            warnings_list=[],
        )
        nominal_target_metrics_norm = compute_metrics_for_one_scenario(
            dose=np.asarray(nominal_dose, dtype=float) * nominal_scale,
            target_mask=target_mask,
            body_mask=body_mask,
            prescription=prescription,
            voxel_spacing=voxel_spacing,
            scenario_name='nominal',
            normalization_scale=nominal_scale,
            is_nominal=True,
            warnings_list=warnings_nominal_d95,
        )

        nominal_oar_metrics_raw = compute_oar_metrics_for_one_scenario(
            dose=np.asarray(nominal_dose, dtype=float),
            oar_masks=oar_masks,
            scenario_name='nominal',
            normalization_scale=1.0,
            is_nominal=True,
        )
        nominal_oar_metrics_norm = compute_oar_metrics_for_one_scenario(
            dose=np.asarray(nominal_dose, dtype=float) * nominal_scale,
            oar_masks=oar_masks,
            scenario_name='nominal',
            normalization_scale=nominal_scale,
            is_nominal=True,
        )

        nominal_structure_metrics_raw = compute_oar_metrics_for_one_scenario(
            dose=np.asarray(nominal_dose, dtype=float),
            oar_masks=structure_masks,
            scenario_name='nominal',
            normalization_scale=1.0,
            is_nominal=True,
        )
        nominal_structure_metrics_norm = compute_oar_metrics_for_one_scenario(
            dose=np.asarray(nominal_dose, dtype=float) * nominal_scale,
            oar_masks=structure_masks,
            scenario_name='nominal',
            normalization_scale=nominal_scale,
            is_nominal=True,
        )

        scenario_target_metrics_raw = []
        scenario_target_metrics_norm = []
        scenario_oar_metrics_raw = []
        scenario_oar_metrics_norm = []
        scenario_structure_metrics_raw = []
        scenario_structure_metrics_norm = []
        scenario_scale_rows = []

        for entry in metadata:
            if entry.get('kind') == 'nominal':
                continue

            scenario_name = str(entry['name'])
            scenario_path = str(entry['path'])
            if scenario_dose_cache is not None and scenario_name in scenario_dose_cache:
                dose_raw = np.asarray(scenario_dose_cache[scenario_name], dtype=float)
                print(f"[AnalysisSave] reusing cached full dose for scenario: {scenario_name}")
            else:
                print(f"[AnalysisSave] computing per-scenario metrics: {scenario_name} -> {scenario_path}")
                dose_raw = compute_dose_vector_from_mat_streaming(
                    scenario_path,
                    w_opt,
                    column_chunk_size=1024,
                )
            target_d95_raw = percentile_dose(dose_raw[target_mask], 95.0)
            scenario_scale_to_prescription = (
                float(prescription / target_d95_raw) if target_d95_raw != 0.0 else np.nan
            )

            scenario_target_metrics_raw.append(
                compute_metrics_for_one_scenario(
                    dose=dose_raw,
                    target_mask=target_mask,
                    body_mask=body_mask,
                    prescription=prescription,
                    voxel_spacing=voxel_spacing,
                    scenario_name=scenario_name,
                    normalization_scale=1.0,
                    is_nominal=False,
                    warnings_list=[],
                )
            )
            scenario_target_metrics_norm.append(
                compute_metrics_for_one_scenario(
                    dose=dose_raw * nominal_scale,
                    target_mask=target_mask,
                    body_mask=body_mask,
                    prescription=prescription,
                    voxel_spacing=voxel_spacing,
                    scenario_name=scenario_name,
                    normalization_scale=nominal_scale,
                    is_nominal=False,
                    warnings_list=warnings_nominal_d95,
                )
            )

            scenario_oar_metrics_raw.extend(
                compute_oar_metrics_for_one_scenario(
                    dose=dose_raw,
                    oar_masks=oar_masks,
                    scenario_name=scenario_name,
                    normalization_scale=1.0,
                    is_nominal=False,
                ).values()
            )
            scenario_oar_metrics_norm.extend(
                compute_oar_metrics_for_one_scenario(
                    dose=dose_raw * nominal_scale,
                    oar_masks=oar_masks,
                    scenario_name=scenario_name,
                    normalization_scale=nominal_scale,
                    is_nominal=False,
                ).values()
            )

            scenario_structure_metrics_raw.extend(
                compute_oar_metrics_for_one_scenario(
                    dose=dose_raw,
                    oar_masks=structure_masks,
                    scenario_name=scenario_name,
                    normalization_scale=1.0,
                    is_nominal=False,
                ).values()
            )
            scenario_structure_metrics_norm.extend(
                compute_oar_metrics_for_one_scenario(
                    dose=dose_raw * nominal_scale,
                    oar_masks=structure_masks,
                    scenario_name=scenario_name,
                    normalization_scale=nominal_scale,
                    is_nominal=False,
                ).values()
            )

            scenario_scale_rows.append(
                {
                    'scenario_name': scenario_name,
                    'nominal_D95_scale': nominal_scale,
                    'per_scenario_D95_scale': scenario_scale_to_prescription,
                    'raw_target_D95': float(target_d95_raw),
                    'scenario_weight': float(entry.get('weight', np.nan)),
                    'source_path': scenario_path,
                }
            )

        target_rows_raw = scenario_metrics_to_rows([nominal_target_metrics_raw] + scenario_target_metrics_raw)
        target_rows_norm = scenario_metrics_to_rows([nominal_target_metrics_norm] + scenario_target_metrics_norm)
        oar_rows_raw = oar_scenario_metrics_to_rows(list(nominal_oar_metrics_raw.values()) + scenario_oar_metrics_raw)
        oar_rows_norm = oar_scenario_metrics_to_rows(list(nominal_oar_metrics_norm.values()) + scenario_oar_metrics_norm)
        structure_rows_raw = oar_scenario_metrics_to_rows(list(nominal_structure_metrics_raw.values()) + scenario_structure_metrics_raw)
        structure_rows_norm = oar_scenario_metrics_to_rows(list(nominal_structure_metrics_norm.values()) + scenario_structure_metrics_norm)

        summary_rows_norm, worst_case_names_norm = summarize_nominal_worst_expected(
            nominal_metrics=nominal_target_metrics_norm,
            scenario_metrics=scenario_target_metrics_norm,
            include_nominal_in_expectation=True,
            prescription=prescription,
        )
        oar_summary_rows_norm, oar_worst_case_names_norm = summarize_oar_nominal_worst(
            nominal_oar_metrics=nominal_oar_metrics_norm,
            scenario_oar_metrics=scenario_oar_metrics_norm,
        )

        scenario_names = [str(entry['name']) for entry in metadata]
        scenario_weights = [float(entry.get('weight', np.nan)) for entry in metadata]
        scenario_paths = [str(entry['path']) for entry in metadata]
        robust_scenario_names = [name for name in scenario_names if name != 'nominal']
        robust_scenario_weights = [
            float(entry.get('weight', np.nan))
            for entry in metadata
            if str(entry['name']) != 'nominal'
        ]
        robust_scenario_paths = [
            str(entry['path'])
            for entry in metadata
            if str(entry['name']) != 'nominal'
        ]

        payload = {
            'scenario_names': np.asarray(scenario_names, dtype=object),
            'scenario_weights': np.asarray(scenario_weights, dtype=np.float64),
            'scenario_source_paths': np.asarray(scenario_paths, dtype=object),
            'robust_scenario_names': np.asarray(robust_scenario_names, dtype=object),
            'robust_scenario_weights': np.asarray(robust_scenario_weights, dtype=np.float64),
            'robust_scenario_source_paths': np.asarray(robust_scenario_paths, dtype=object),
            'analysis_metrics_available': True,
            'analysis_metrics_config': {
                'target_name': str(self.target_name),
                'prescription': float(prescription),
                'voxel_spacing': np.asarray(voxel_spacing if voxel_spacing is not None else [], dtype=np.float64),
                'normalization_mode_saved': 'nominal_D95',
                'include_nominal_in_expectation': True,
                'worst_case_scenario_set': 'nominal_plus_perturbations',
                'body_mask_available': bool(body_mask is not None),
                'oar_count_for_summary': int(len(oar_masks)),
                'structure_count_all': int(len(structure_masks)),
            },
            'analysis_normalization_nominal_D95': {
                'nominal_d95_before': float(nominal_target_d95_before),
                'nominal_scale': float(nominal_scale),
                'nominal_d95_after': float(nominal_target_d95_before * nominal_scale),
            },
            'analysis_structure_catalog': self._pack_metric_rows(structure_catalog_rows),
            'analysis_target_metrics_none': self._pack_metric_rows(target_rows_raw),
            'analysis_target_metrics_nominal_D95': self._pack_metric_rows(target_rows_norm),
            'analysis_oar_metrics_none': self._pack_metric_rows(oar_rows_raw),
            'analysis_oar_metrics_nominal_D95': self._pack_metric_rows(oar_rows_norm),
            'analysis_structure_metrics_none': self._pack_metric_rows(structure_rows_raw),
            'analysis_structure_metrics_nominal_D95': self._pack_metric_rows(structure_rows_norm),
            'analysis_target_summary_nominal_D95': self._pack_metric_rows(summary_rows_norm),
            'analysis_oar_summary_nominal_D95': self._pack_metric_rows(oar_summary_rows_norm),
            'analysis_target_worst_case_scenarios_nominal_D95': worst_case_names_norm,
            'analysis_oar_worst_case_scenarios_nominal_D95': oar_worst_case_names_norm,
            'analysis_scenario_scales': self._pack_metric_rows(scenario_scale_rows),
            'analysis_warnings_nominal_D95': np.asarray(warnings_nominal_d95, dtype=object),
        }

        return payload

    def _pack_bdt_per_beam_info(self, per_beam_info):
        """Pack per-beam BDT information into a savemat-friendly array structure."""
        if not per_beam_info:
            return {}

        return {
            'beam_index': np.asarray([int(item['beam_index']) for item in per_beam_info], dtype=np.int32),
            'gantry_angle': np.asarray([float(item['gantry_angle']) for item in per_beam_info], dtype=np.float64),
            'direction': np.asarray([str(item['direction']) for item in per_beam_info], dtype=object),
            'direction_is_ascending': np.asarray(
                [1 if str(item['direction']) == 'asc' else 0 for item in per_beam_info],
                dtype=np.int32,
            ),
            'n_layers': np.asarray([int(item['n_layers']) for item in per_beam_info], dtype=np.int32),
            'n_spots': np.asarray([int(item['n_spots']) for item in per_beam_info], dtype=np.int32),
            'total_MU': np.asarray([float(item['total_MU']) for item in per_beam_info], dtype=np.float64),
            'T_spot': np.asarray([float(item['T_spot']) for item in per_beam_info], dtype=np.float64),
            'T_drill': np.asarray([float(item['T_drill']) for item in per_beam_info], dtype=np.float64),
            'start_energy': np.asarray(
                [np.nan if item['start_energy'] is None else float(item['start_energy']) for item in per_beam_info],
                dtype=np.float64,
            ),
            'end_energy': np.asarray(
                [np.nan if item['end_energy'] is None else float(item['end_energy']) for item in per_beam_info],
                dtype=np.float64,
            ),
            'layer_energies': np.asarray(
                [np.asarray(item['layer_energies'], dtype=np.float64) for item in per_beam_info],
                dtype=object,
            ),
            'layer_mu': np.asarray(
                [np.asarray(item['layer_mu'], dtype=np.float64) for item in per_beam_info],
                dtype=object,
            ),
        }

    def _pack_bdt_switch_details(self, switch_details):
        """Pack BDT switch details into a savemat-friendly array structure."""
        if not switch_details:
            return {}

        return {
            'kind': np.asarray([str(item['kind']) for item in switch_details], dtype=object),
            'from_beam': np.asarray([int(item['from_beam']) for item in switch_details], dtype=np.int32),
            'to_beam': np.asarray([int(item['to_beam']) for item in switch_details], dtype=np.int32),
            'from_energy': np.asarray([float(item['from_energy']) for item in switch_details], dtype=np.float64),
            'to_energy': np.asarray([float(item['to_energy']) for item in switch_details], dtype=np.float64),
            'delta_E': np.asarray([float(item['delta_E']) for item in switch_details], dtype=np.float64),
            'raw_switch_time': np.asarray([float(item['raw_switch_time']) for item in switch_details], dtype=np.float64),
            't_budget': np.asarray([float(item['t_budget']) for item in switch_details], dtype=np.float64),
            'switch_time': np.asarray([float(item['switch_time']) for item in switch_details], dtype=np.float64),
            'residual_switch_time': np.asarray(
                [float(item.get('residual_switch_time', item['switch_time'])) for item in switch_details],
                dtype=np.float64,
            ),
            'type': np.asarray([str(item['type']) for item in switch_details], dtype=object),
        }

    def _build_saved_bdt_payload(self, saved_w_opt, full_course_w=None):
        """
        Construct traceable BDT-related fields:
        - Directly inspectable BDT summary
        - Re-computable delivery metadata
        """
        payload = {}

        if self.spot_beam_info is None or self.spot_energy_layer is None or self.spot_energies is None:
            return payload

        saved_w_arr = np.asarray(saved_w_opt, dtype=float).ravel()
        payload['bdt_num_beams'] = int(self.num_beams)
        payload['bdt_spot_beam_info'] = np.asarray(self.spot_beam_info, dtype=np.int32).ravel()
        payload['bdt_spot_energy_layer'] = np.asarray(self.spot_energy_layer, dtype=np.int32).ravel()
        payload['bdt_spot_energies'] = np.asarray(self.spot_energies, dtype=np.float64).ravel()
        payload['bdt_spot_protons_per_mu'] = np.asarray(self._get_current_spot_protons_per_mu(), dtype=np.float64).ravel()

        if full_course_w is not None:
            full_course_arr = np.asarray(full_course_w, dtype=float).ravel()
            payload['w_opt_full_course'] = full_course_arr
            spot_mu_fraction = self._weights_to_fraction_mu(full_course_arr)
        else:
            spot_mu_fraction = self._weights_to_mu(saved_w_arr)

        payload['bdt_spot_mu_fraction'] = np.asarray(spot_mu_fraction, dtype=np.float64).ravel()

        if self.gantry_angles is not None:
            payload['bdt_gantry_angles'] = np.asarray(self.gantry_angles, dtype=np.float64).ravel()

        machine_nominal_energies = getattr(self, 'machine_nominal_energies', None)
        if machine_nominal_energies is not None:
            payload['bdt_machine_nominal_energies'] = np.asarray(machine_nominal_energies, dtype=np.float64).ravel()

        machine_protons_per_mu = getattr(self, 'machine_protons_per_mu', None)
        if machine_protons_per_mu is not None:
            payload['bdt_machine_protons_per_mu'] = np.asarray(machine_protons_per_mu, dtype=np.float64).ravel()

        machine_protons_per_mu_per_spot = getattr(self, 'machine_protons_per_mu_per_spot', None)
        if machine_protons_per_mu_per_spot is not None:
            payload['bdt_machine_protons_per_mu_per_spot'] = np.asarray(
                machine_protons_per_mu_per_spot,
                dtype=np.float64,
            ).ravel()

        delivery_config = {
            'bdt_time_model': 'energy_only_no_gantry_rotation',
            'energy_switch_model': 'Wang2025_Eq5',
            'energy_switch_down_slope_s_per_MeV': 0.008358,
            'energy_switch_down_intercept_s': -0.01771,
            'energy_switch_up_polynomial': (
                '-4e-8*dE^4 + 2e-5*dE^3 - 0.0025*dE^2 '
                '+ 0.165*dE + 0.4641'
            ),
            'energy_switch_equal_time_s': 0.4641,
            'spot_switch_time_s': 0.002,
            'drill_time_per_mu_s': 0.005,
            'weight_threshold_mu': 0.02,
            'num_fractions': int(self.num_fractions),
            'num_particles_per_mu_fallback': float(getattr(self, 'num_particles_per_mu', 1e6))
            if np.isscalar(getattr(self, 'num_particles_per_mu', 1e6))
            else np.nan,
        }

        if self.time_regularizer is not None:
            if hasattr(self.time_regularizer, 'get_u'):
                direction_u = np.asarray(self.time_regularizer.get_u(), dtype=np.float64).ravel()
                payload['bdt_direction_u'] = direction_u
                payload['bdt_direction_u_binary'] = (direction_u > 0.5).astype(np.float64)
            if hasattr(self.time_regularizer, 'get_direction_summary'):
                payload['bdt_direction_summary'] = self.time_regularizer.get_direction_summary()
            delivery_config['omega_gantry_deg_per_s'] = float(getattr(self.time_regularizer, 'omega_gantry', np.nan))
            delivery_config['gamma_rotation_discount'] = float(getattr(self.time_regularizer, 'gamma', np.nan))

        payload['bdt_delivery_config'] = delivery_config

        if self.time_regularizer is None or self.gantry_angles is None:
            return payload

        bdt_result = self.time_regularizer.calculate_physical_bdt(spot_mu_fraction, self.gantry_angles)
        payload['bdt_summary'] = {
            key: value
            for key, value in bdt_result.items()
            if key not in {'per_beam_info', 'switch_details'}
        }

        per_beam_info = bdt_result.get('per_beam_info', [])
        if per_beam_info:
            payload['bdt_per_beam'] = self._pack_bdt_per_beam_info(per_beam_info)

        switch_details = bdt_result.get('switch_details', [])
        if switch_details:
            payload['bdt_switch_details'] = self._pack_bdt_switch_details(switch_details)

        return payload

    def _release_nominal_full_after_robust_setup(self):
        """Before robust-mode optimization, clear the nominal full reference and keep only the restricted one."""
        if getattr(self, 'dij', None) is not None:
            self.dij = None
            print("[Memory] released optimizer nominal full Dij reference")

        if self.info_sparsity is not None:
            if hasattr(self.info_sparsity, 'release_dij_reference'):
                self.info_sparsity.release_dij_reference()
                print("[Memory] information sparsity no longer holds full Dij")
            elif hasattr(self.info_sparsity, 'dij') and self.info_sparsity.dij is not None:
                self.info_sparsity.dij = None
                print("[Memory] information sparsity no longer holds full Dij")

        if isinstance(self.dose_fidelity, ExpectedRobustDoseFidelity):
            self.dose_fidelity.describe_memory_state()

    def evaluate_robust_distribution(self, w):
        """Compute robust scenario statistics (expected and worst case)."""
        if not isinstance(self.dose_fidelity, (ExpectedRobustDoseFidelity, ReducedExpectedRobustDoseFidelity)):
            raise RuntimeError("the current dose_fidelity is not a robust wrapper")

        robust_res = self.dose_fidelity.evaluate_robust_metrics(
            w, self.target_config, self.oar_configs
        )
        self.robust_summary = robust_res

        # ── Per-scenario printout ──
        per = robust_res['per_scenario']
        worst_t = robust_res['worst_case']['target']

        print("\nRobust scenario evaluation (using the preloaded partial Dij)")
        print("=" * 70)

        for s in per:
            name = s.get('name', '?')
            t = s.get('target', {})
            d95  = t.get('D95')
            dmax = t.get('Dmax')
            dmean = t.get('Dmean')
            d95_str  = f"{d95:.2f}Gy"  if d95  is not None else "N/A"
            dmax_str = f"{dmax:.2f}Gy" if dmax is not None else "N/A"
            dmean_str = f"{dmean:.2f}Gy" if dmean is not None else "N/A"
            print(f"  {name:<15}: D95= {d95_str}, Dmax= {dmax_str}, Dmean= {dmean_str}")

        # ── Summary ──
        d95_all  = [s['target']['D95']  for s in per if 'D95'  in s.get('target', {})]
        dmax_all = [s['target']['Dmax'] for s in per if 'Dmax' in s.get('target', {})]

        print(f"\nRobustness analysis:")
        if d95_all:
            print(f"  D95 range: {min(d95_all):.2f} - {max(d95_all):.2f} Gy")
        print(f"  D95 worst case: {worst_t['D95']:.2f} Gy")
        if dmax_all:
            print(f"  Dmax range: {min(dmax_all):.2f} - {max(dmax_all):.2f} Gy")

        d_pres = getattr(self, 'target_dose', None)
        if d_pres is not None:
            print(f"\n  Prescription dose: {d_pres:.1f} Gy")
        print("=" * 70)

        return robust_res

    def release_robust_restricted_dij(self):
        """Release the restricted Dij of the robust scenarios."""
        if isinstance(self.dose_fidelity, (ExpectedRobustDoseFidelity, ReducedExpectedRobustDoseFidelity)):
            self.dose_fidelity.release_all_restricted_dij()
            print("released all robust restricted Dij")

    def reload_nominal_full_for_visualization(self, nominal_mat_path=None):
        """Reload the nominal full Dij (for final full-dose visualization / export)."""
        path = nominal_mat_path or self.mat_file_path
        print(f"[RobustLoad] reloading nominal full Dij: {path}")
        dij_full = load_full_dij_csc_from_mat(path)
        self.nominal_full_dose_fidelity = DoseFidelity(dij_full)
        return self.nominal_full_dose_fidelity

    def evaluate_dose_distribution(self, w):
        """Evaluate the dose distribution."""
        d_actual = self.dose_fidelity.compute_dose(w)
        w_arr = np.asarray(w, dtype=float)
        w_mu = self._weights_to_mu(w_arr)
        w_mu_fraction = w_mu / max(1, self.num_fractions)

        results = {}

        # 1. Evaluate the target
        d_target = d_actual[self.target_indices]
        results['Target'] = {
            'mean': np.mean(d_target),
            'max': np.max(d_target),
            'min': np.min(d_target),
            'D95': np.percentile(d_target, 5),
            'D98': np.percentile(d_target, 2)
        }

        # 2. Evaluate all loaded OARs
        results['OARs'] = {}
        for cfg in self.oar_configs:
            name = cfg['name']
            indices = cfg['indices']
            if len(indices) == 0:
                continue
            d_oar = d_actual[indices]
            results['OARs'][name] = {
                'mean': np.mean(d_oar),
                'max': np.max(d_oar),
                'D1cc': np.percentile(d_oar, 99)  # simplified approximation
            }

        active_mask_w = (w_arr > self.spot_active_threshold)
        physical_active_mu_mask = self._get_physical_active_mu_mask(w_arr, fraction_mu=w_mu_fraction)
        physical_active_mu_count = int(np.sum(physical_active_mu_mask))

        spot_stats = {
            'total_spots': self.S_global,
            # Activity statistics use the physical per-fraction MU activation threshold
            'active_spots': physical_active_mu_count,
            'sparsity': physical_active_mu_count / self.S_global,
            # Physical MU output reports the real per-fraction MU
            'total_MU': float(np.sum(w_mu_fraction)),
            'max_MU': float(np.max(w_mu_fraction)) if w_mu_fraction.size > 0 else 0.0,
            'min_MU': float(np.min(w_mu_fraction[physical_active_mu_mask])) if physical_active_mu_count > 0 else 0.0,
            'mean_w_active': float(np.mean(w_arr[physical_active_mu_mask])) if physical_active_mu_count > 0 else 0.0,
            # MU statistics keep only spots that would physically be delivered
            'mean_MU': float(np.mean(w_mu_fraction[physical_active_mu_mask])) if physical_active_mu_count > 0 else 0.0,
        }

        return {
            'results': results,
            'spots': spot_stats,
            'd_actual': d_actual
        }

    def print_target_volume(self):
        """Compute and print the target volume (cc)."""
        if self.target_indices is None:
            print("  [WARNING] target indices not loaded; volume cannot be computed")
            return
        n_voxels = len(self.target_indices)
        vx, vy, vz = self.voxel_size_mm  # mm
        voxel_vol_mm3 = vx * vy * vz
        voxel_vol_cc = voxel_vol_mm3 / 1000.0  # 1 cc = 1000 mm³
        target_vol_cc = n_voxels * voxel_vol_cc
        print(f"\nTarget volume:")
        print(f"  voxel count: {n_voxels}")
        print(f"  voxel size: {vx:.1f} × {vy:.1f} × {vz:.1f} mm")
        print(f"  target volume: {target_vol_cc:.1f} cc ({target_vol_cc/1000:.3f} L)")

    def print_evaluation(self, eval_results):
        """
        Print evaluation results:
        - Only OARs with configured constraints are printed
        - Target and Spot statistics are still printed
        """
        # eval_results is the dict returned by evaluate_dose_distribution
        stats = eval_results['results']        # {'Target': {...}, 'OARs': {...}}
        target = stats['Target']
        oars_all = stats.get('OARs', {})       # dict: name -> {mean, max, D1cc}
        spot_stats = eval_results['spots']

        print("\n=== Dose statistics ===")

        # --- Target ---
        print("\n[Target]")
        print(f"  mean : {target['mean']:.2f}")
        print(f"  max  : {target['max']:.2f}")
        print(f"  min  : {target['min']:.2f}")
        print(f"  D95  : {target['D95']:.2f}")
        print(f"  D98  : {target['D98']:.2f}")

        # --- OARs (only those with constraints) ---
        print("\n[OARs]")

        # Take the constrained OAR names from self.oar_configs, keeping the configured order
        constrained_oars = []
        if hasattr(self, "oar_configs"):
            for cfg in self.oar_configs:
                name = cfg.get("name")
                if name is not None:
                    constrained_oars.append(name)

        if not constrained_oars:
            print("  (no OAR constraints configured)")
        else:
            for name in constrained_oars:
                if name not in oars_all:
                    # This should not happen; if the structure is absent in the .mat,
                    # it was already skipped in setup_optimization_config.
                    print(f"  [{name}] (dose statistics not found)")
                    continue

                vals = oars_all[name]
                print(f"  [{name}]")
                print(f"    mean : {vals['mean']:.2f}")
                print(f"    max  : {vals['max']:.2f}")
                print(f"    D1cc : {vals['D1cc']:.2f}")

        # --- Spots ---
        print("\n[Spots]")
        for key, value in spot_stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")



    def save_results(self, w_opt, output_path='optimized_results.mat', full_course_w=None):
        """
        Generic result saving:
        - Does not assume a rectum exists
        - Supports any number and names of OARs
        - Saves the common CTV statistics
        """
        # `w_opt` is retained as the per-fraction export vector.  All dose,
        # robust, DVH, and BDT-derived metrics must instead use the supplied
        # full-course final plan.
        dose_weights = (
            np.asarray(full_course_w, dtype=float).ravel()
            if full_course_w is not None
            else np.asarray(w_opt, dtype=float).ravel()
        )

        # 1. Recompute the final dose. Regardless of whether the current
        # engine is robust or nominal restricted, the saving path obtains the
        # full nominal Dij on demand.
        dose_engine_for_full = self.ensure_nominal_full_available()
        if dose_engine_for_full is None:
            raise RuntimeError("reloading the nominal full Dij failed; full dose cannot be exported.")

        d_actual = dose_engine_for_full.compute_dose_full(dose_weights)

        # 2. Use the evaluate_dose_distribution dict interface uniformly
        eval_results = self.evaluate_dose_distribution(dose_weights)
        stats = eval_results['results']          # {'Target': {...}, 'OARs': {...}}
        target_stats = stats['Target']           # small dict
        oar_stats = stats.get('OARs', {})        # may be an empty dict

        # 3. CTV voxel indices (note: self.target_indices is assumed to be a 0-based index array)
        #    If it is actually a bool mask, use: np.where(self.target_indices)[0]
        idx_ctv_for_matlab = self.target_indices + 1

        # 4. Voxel indices of all OARs (oar_indices[name] is likewise assumed to be a 0-based index array)
        #    If a bool mask: idxs = np.where(mask)[0]
        oar_indices_mat = {}
        for oar_name, idxs in self.oar_indices.items():
            try:
                oar_indices_mat[oar_name] = idxs + 1
            except TypeError:
                # Compatibility for the case where idxs is a bool mask
                oar_indices_mat[oar_name] = np.where(idxs)[0] + 1

        # 5. Build the saving dict
        prescription = float(self.target_config['d_pres']) if self.target_config is not None else float(self.target_dose)
        save_dict = {
            # Optimization result
            'w_opt': w_opt,
            'w_opt_full_course': dose_weights,
            'd_actual': d_actual,
            'prescription': prescription,
            'voxel_spacing': np.asarray(self.voxel_size_mm, dtype=np.float64),
            'num_fractions': int(self.num_fractions),

            # CTV-related
            'idx_CTV': idx_ctv_for_matlab,
            'CTV_mean': target_stats['mean'],
            'CTV_min': target_stats['min'],
            'CTV_max': target_stats['max'],
            'CTV_D95': target_stats['D95'],

            # Spot usage
            'total_MU': eval_results['spots']['total_MU'],
            'active_spots': eval_results['spots']['active_spots'],

            # Generic OAR information
            # - OAR_indices: struct, one field per OAR name, holding the voxel index array
            # - OAR_stats:   struct, one field per OAR name, holding mean/max/D2cc etc.
            'OAR_indices': oar_indices_mat,
            'OAR_stats': oar_stats,
        }

        dose_scenarios, robust_metadata = self._export_saved_robust_scenario_doses(dose_weights)
        if dose_scenarios:
            save_dict['dose_scenarios'] = dose_scenarios
            save_dict.update(robust_metadata)
            print(f"[RobustSave] saved {len(dose_scenarios)} robust full-dose scenarios")

        analysis_metrics_payload = self._build_saved_analysis_metrics_payload(
            d_actual,
            dose_weights,
            scenario_dose_cache=dose_scenarios,
        )
        if analysis_metrics_payload:
            save_dict.update(analysis_metrics_payload)
            print("[AnalysisSave] saved per-scenario target/OAR metrics and summaries")

        bdt_payload = self._build_saved_bdt_payload(w_opt, full_course_w=full_course_w)
        if bdt_payload:
            save_dict.update(bdt_payload)
            print("[BDTSave] saved BDT summary and delivery metadata")

        # 7. Write the .mat file for real.
        # BDT provenance uses descriptive MATLAB struct fields longer than
        # the legacy 31-character limit. MATLAB R2023b supports the v5
        # format's extended (up to 63-character) field names.
        sio.savemat(output_path, save_dict, long_field_names=True)
        print(f"\nResults saved to: {output_path}")
