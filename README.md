# Patient-level conformal prediction for clustered clinical data

Code and results for the manuscript *"Where conformal guarantees break for patient-level physiological data, and a patient-and-class guarantee that holds"* (Zahra Bagheri; manuscript in preparation).

Most clinical datasets hold many records per patient: heartbeats, sensor windows, repeat visits. Standard conformal prediction treats every record as exchangeable and gives a guarantee averaged over all records. This repository tests what happens to individual patients and rare classes under that assumption, and evaluates calibration methods that treat the patient as the unit:

- **Patient-and-class PAC calibration:** for each class, a conformal quantile over patients of each patient's own coverage quantile. With probability at least 1 − δ, a new patient's coverage for that class is at least 1 − α.
- **Simultaneous patient-and-class calibration:** one rank-based cut-off that holds for all classes of a new patient at once, without a Bonferroni correction and without splitting the calibration set.
- **Design-effect check:** how far the spread of coverage across calibration draws follows the cluster-sampling formula Var ≈ α(1 − α)(1 + (n̄ − 1)ρ)/N.

## Datasets

| Dataset | Records | Patients | Source |
|---|---|---|---|
| MIT-BIH Arrhythmia | heartbeats | 44 (paced excluded) | PhysioNet |
| INCART 12-lead | heartbeats | 32 | PhysioNet |
| Icentia11k | heartbeats, 2 segments per patient | 4,446 | PhysioNet |
| WESAD (wrist) | 60 s windows | 15 | Schmidt et al., 2018 |
| FLCHAIN | one visit per person (control) | 7,679 analysed | scikit-survival |

All datasets are public. They are not stored in this repository; `download_data.sh` fetches them.

## Running

```bash
pip install -r requirements.txt
./download_data.sh

# features
python scripts/prep_ecg.py
python scripts/prep_incart.py
python scripts/prep_wesad.py
python scripts/prep_icentia2.py 4500 2 data/icentia_beats2.npz   # patients, segments per patient, output; several hours

# experiments (each writes a CSV to results/)
python scripts/exp_ecg2.py        # MIT-BIH, 50 patient splits
python scripts/exp_incart.py      # train MIT-BIH, test INCART
python scripts/exp_wesad.py
python scripts/exp_flc50.py       # FLCHAIN
python scripts/sim_clusters.py    # simulation, 24 settings
python scripts/formula.py         # design-effect check on real data
python scripts/exp_personal.py    # per-patient calibration from early records
python scripts/exp_combined.py
python scripts/exp_robust.py
python scripts/exp_icentia2.py data/icentia_beats2.npz   # gradient boosting and 1D-CNN
python scripts/exp_joint.py       # simultaneous methods

python scripts/make_figs.py       # Figures 1–4 from results/
```

`results/` holds the CSV outputs used in the manuscript, so the figures can be redrawn without rerunning the experiments. `scripts/exploratory/` holds earlier analyses that are not in the manuscript.

Runs used two CPU cores and no GPU. The Icentia11k download and the CNN training take the longest.

## License

MIT. The datasets keep their own licences (PhysioNet Open Data / ODC-By for the ECG data; WESAD under its authors' terms).
