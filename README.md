# HEST: Proton Arc Optimization

This repository contains the implementation of **HEST**, the proton arc therapy
optimization method evaluated in the associated study. The pipeline combines
dose fidelity, hierarchical energy-layer / control-point / spot sparsity, and
a delivery-time regularization across three optimization phases.

> **Method naming.** HEST is the method implemented in this repository. The
> comparator baseline in the study is **ELO-EJT** (referenced as **Wang et al.,
> 2025**). The two names must not be interchanged in comments, logs, or output
> metadata.

## Repository contents

Only source code is published here. Patient data, dose-influence matrices
(Dij), and the machine BDL/MU calibration file are **not** included; see
[Data access](#data-access) below.

| File | Role |
| --- | --- |
| `main_ALL_stage3_mu_projection.py` | Main entry: case setup, three-stage FISTA optimization, Phase 3 minimum-MU projection, evaluation and plotting |
| `adaptive_fista_stage3_mu_projection.py` | Adaptive FISTA optimizer, group-lasso sparsity, support-candidate selection, checkpoints and fallback |
| `dose_fidelity.py` | Nominal and expected-robust dose fidelity (hinge / CVaR / hotspot-tail penalties, streaming Dij loading) |
| `dynamic_direction_time_regularization.py` | Frozen time surrogate and physical BDT evaluation; energy-layer switching-time model |
| `information_sparsity.py` | Entropy-based layer / control-point / spot sparsity and group-lasso regularizer |
| `delivery_model.py` | BDL reading, MU conversion, delivery statistics |
| `result_exporter.py` | Metric evaluation, target-volume statistics, metadata and `.mat` export |
| `analyze_metrics.py` | Standalone CLI for nominal/robust plan metrics from a result `.mat` file |
| `visualization_plots.py` | Stem, layer MU, loss-curve, energy-layer and combined energy/dose figures |

## Requirements

- Python 3.9+
- Dependencies listed in `requirements.txt` (`numpy`, `scipy`, `h5py`, `matplotlib`, `mat73`)

Install:

```bash
pip install -r requirements.txt
```

## Data access

The published repository does **not** bundle patient or treatment-planning data.
The following inputs are obtained through the separate data-access procedure and
are expected under the data directory (see below):

- Nominal Dij `.mat` (72 gantry angles, Monte Carlo)
- Eight robust scenario Dij `.mat` files (setup and range perturbations)
- Machine BDL / protons-per-MU calibration file

Point the code to the local data root via the environment variable
`HEST_MAT_DATA_DIR`; otherwise it defaults to `data/mat_data` inside the project
directory.

> **Data request procedure and contact:** *[to be completed: applicant
> eligibility, institutional/IRB approval required, and the contact address or
> request channel.]*

## Usage

### Run the optimization

1. Place the obtained Dij and BDL files under the data directory (or set
   `HEST_MAT_DATA_DIR`).
2. Edit `CASE_IDS` at the top of `main_ALL_stage3_mu_projection.py` with the
   anonymized case identifiers to process.
3. Run:

```bash
python main_ALL_stage3_mu_projection.py
```

Outputs (plans, checkpoints, logs and figures) are written under `HEST_results/`.

### Analyze a saved plan

```bash
python analyze_metrics.py --mat-file path/to/optimized_results.mat
```

Run `python analyze_metrics.py --help` for all mask-key, normalization and
output options.

## Notes on conventions and references

- The energy-layer switching-time relation in the physical BDT evaluation
  follows Wang et al. (2025), Eq. (5) — the model used by the ELO-EJT baseline;
  the HEST frozen surrogate and post-processing BDT evaluation reuse this
  relation.
- Coordinate and voxel conventions follow the matRad convention for reference.
- Case identifiers in the code are anonymized labels (`Case01`, ...); no
  patient name, MRN, or other PHI is stored in the source.

## License

*[to be confirmed: license type and copyright holder.]*
