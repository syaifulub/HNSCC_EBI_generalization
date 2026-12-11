# Patient-independent generalization in HNSCC bioimpedance classification

Code, data, and results for the manuscript

> **Reassessing Patient-Independent Generalization in Head and Neck Cancer Bioimpedance Classification: A Leakage-Aware Reanalysis of Spectral Features and Patient and Tissue Heterogeneity**
> Syaiful Anam, Ahmad Zarkasi, Zahari Md Rodzi. Submitted to *Biomedical Engineering Letters*.

The repository re-analyses a public ex vivo electrical bioimpedance (EBI) dataset of head and neck squamous cell carcinoma (2,015 measurements, 43 patients) under strictly patient-disjoint validation. It contains everything needed to reproduce the tables and figures of the manuscript and Online Resource 1: the data, the analysis code, the patient-fold assignments, the out-of-fold predictions of every model, and the result tables.

---

## Contents

```
HNSCC_EBI_generalization/
├── README.md                 this file
├── requirements.txt          Python packages (tabular analyses)
├── run_all.sh                runs every tabular analysis and figure in order
├── data/
│   ├── Dataset_EBI.csv       public dataset (see data/README.md)
│   └── README.md             source, citation, and column description
├── code/
│   ├── common.py             data loading, 106 frequency-aware features, metrics, Holm correction
│   ├── pipeline.py           shared pipeline: FE96 representation, patient-grouped splits, models,
│   │                         inner CV, patient-weighted AUC, patient-cluster bootstrap and permutation test
│   ├── stage1_core.py        primary analysis, operating points, recalibration, baselines, ensembles,
│   │                         tuned MLP, validation protocol, 10 repeated partitions, LOPO,
│   │                         uncertainty decomposition
│   ├── stage2_secondary.py   feature-family ablation, shape vs level, patient-bootstrap stability,
│   │                         tissue-specific models, lymph-node analysis, calibration detail,
│   │                         frequency ablation, tissue-aware models, healthy-tissue referencing,
│   │                         patient-level errors
│   ├── stage3_physics.py     channel characterisation; complex-conductivity and dispersion baselines
│   ├── stage4_dl.py          evaluates the deep-learning out-of-fold predictions (results/dl)
│   ├── stage5_clinical.py    rule-out / rule-in operating points and decision-curve analysis
│   ├── stage5b_tissue_recal.py  tissue-specific recalibration and its decision curves
│   ├── stage6_overfitting.py  overfitting checks (training/out-of-bag/test gap, number of
│   │                         descriptors, number of training patients); added during revision
│   ├── figures_v3.py         Figures 2-7 and supplementary frequency/stability figures
│   ├── fig8_clinical.py      Figure 8
│   ├── figS_dl_curves.py     supplementary deep-learning learning curves
│   ├── figS_overfitting.py   supplementary overfitting figure (Fig. S3)
│   ├── fig1_workflow.dot     Figure 1 (Graphviz source)
│   └── dl_fair_benchmark.py  deep-learning benchmark (PyTorch)
├── notebooks/
│   └── HNSCC_EBI_DL_fair_benchmark.ipynb   Google Colab version of the deep-learning benchmark
├── results/                  all result tables, fold assignments, and out-of-fold predictions
│   └── dl/                   deep-learning outputs (predictions, learning curves, parameters, run time)
└── figures/                  figures as used in the manuscript
```

## Requirements

Tabular analyses (all results except the deep sequence models):

```bash
pip install -r requirements.txt
```

They were run with Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, and Matplotlib 3.11.2. Graphviz (`dot`) is needed only to redraw Figure 1.

Deep sequence models additionally need PyTorch (the reported run used PyTorch 2.11 in Google Colab, CPU).

## How to reproduce

From the repository root:

```bash
bash run_all.sh
```

or step by step:

| Step | Command | What it produces | Approx. time* |
|---|---|---|---|
| 1 | `python code/stage1_core.py` | primary results, baselines, benchmark, validation protocol, repeated partitions, LOPO | 18 min |
| 2 | `python code/stage2_secondary.py` | ablations, stability, tissue analyses, calibration detail, referencing, patient-level errors | 18 min |
| 3 | `python code/stage3_physics.py` | biophysical baselines | 3 min |
| 4 | `python code/stage4_dl.py` | deep-learning evaluation (needs `results/dl`) | < 1 min |
| 5 | `python code/stage5_clinical.py` | operating points, decision curves | < 1 min |
| 6 | `python code/stage5b_tissue_recal.py` | tissue-specific recalibration | 1–2 min |
| 7 | `python code/stage6_overfitting.py` | overfitting checks (Online Resource 1, S12) | 7 min |
| 8 | `python code/figures_v3.py`, `python code/fig8_clinical.py`, `python code/figS_dl_curves.py`, `python code/figS_overfitting.py` | figures | < 1 min |

*On a 2-core CPU. Steps 5 and 6 depend on `results/oof_primary.csv` from step 1. Steps 4, 5, and 8 can be run directly on the result files provided here without repeating steps 1–3.

Paths default to `data/Dataset_EBI.csv` and `results/`. They can be changed with the environment variables `EBI_DATA` and `EBI_RESULTS`.

### Deep-learning benchmark

Either open `notebooks/HNSCC_EBI_DL_fair_benchmark.ipynb` in Google Colab (*Runtime → Run all*, then upload `data/Dataset_EBI.csv` and `results/folds_primary.csv` when prompted), or run locally:

```bash
cd code
python dl_fair_benchmark.py --data ../data/Dataset_EBI.csv --folds ../results/folds_primary.csv --out ../results/dl
```

For each outer patient-grouped fold, the number of epochs (1–100) is selected by 3-fold inner patient-grouped validation of training patients only; the model is then refit on all training patients, and test predictions are averaged over five seeds. Learning curves, parameter counts, and run time are saved. Step 4 then evaluates the predictions against the same folds.

## Design principles

* **Patient-disjoint evaluation.** All primary estimates use `StratifiedGroupKFold` with patient as group (seed 20261003). Record-level cross-validation is run only to quantify optimism.
* **Training-patient-only fitting.** Scaling, feature ranking and selection, hyperparameters, decision thresholds, and recalibration are all learned inside training folds (inner patient-grouped CV where needed).
* **Patient-level uncertainty.** Confidence intervals use 2,000 patient-cluster bootstrap replicates; paired comparisons use patient-cluster randomization tests with Holm correction.
* **Two estimands.** Measurement-level ROC-AUC and patient-weighted ROC-AUC (each measurement weighted by the inverse of its patient's measurement count), plus within-patient ROC-AUC.
* **Primary representation FE96.** 20 raw values and 76 frequency-response descriptors. The composite norm M_f of an earlier version is excluded because it combines channels with different units; FE106 (with M_f) is kept as a sensitivity analysis.
* **Exploratory analyses are labelled as such.** Tissue-specific recalibration and its decision curves were added post hoc; healthy-tissue referencing is an oracle scenario because references are identified by histopathology.

## Results files and where they appear in the manuscript

| File(s) in `results/` | Manuscript |
|---|---|
| `T_primary.csv`, `T_primary_ci.csv`, `validation_protocol_primary.json` | Table 3, Sect. 3.1–3.2, Online Resource Tables S7–S9 |
| `T_paired_tests.csv`, `T_uncertainty_decomposition.csv`, `T_lopo.csv` | Table 4, Sect. 3.3, Online Resource Tables S11 and S14 |
| `T_repeated_raw.csv`, `T_repeated_summary.csv`, `folds_repeated.csv` | Fig. 2, Online Resource Table S13 |
| `T_family_raw.csv`, `T_family_summary.csv`, `family_sizes.json`, `feature_families.json` | Table 5, Fig. 4, Online Resource Table S15 |
| `T_stability_patient_bootstrap.csv`, `stability_summary.json`, `selected_features_primary.json` | Sect. 3.4, Fig. S2 |
| `T_frequency.csv` | Sect. 3.4, Online Resource Table S16 |
| `T_benchmark.csv`, `mlp_selected_configs.json`, `T_physics_*.csv`, `T_dl_inner.csv`, `T_dl_tests.csv` | Table 6, Sect. 3.5, Online Resource Tables S2–S6, S21–S23, Fig. S1 |
| `calibration_curves.json`, `T_calibration_detail.csv` | Fig. 3, Online Resource Tables S9–S10 |
| `T_patient_errors.csv`, `patient_error_summary.json`, `measurements_per_patient.json` | Fig. 5, Sect. 3.6 |
| `T_tissue.csv`, `T_tissue_aware.csv`, `T_tissue_aware_tests.csv`, `T_lymph_site.csv`, `lymph_node_analysis.json` | Table 7, Fig. 6, Sect. 3.6, Online Resource Tables S12, S17–S18 |
| `T_reference_raw.csv`, `T_reference_summary.csv`, `T_reference_per_tissue.csv`, `reference_selection.json` | Table 8, Fig. 7, Sect. 3.7, Online Resource Tables S19–S20 |
| `T_clinical_ops.csv`, `T_clinical_thresholds.csv`, `T_dca.csv`, `T_dca_tissue_recal.csv`, `tissue_recal_calibration.json` | Fig. 8, Sect. 3.8, Online Resource Tables S24–S26 |
| `T_overfit_train_oob_test.csv`, `T_overfit_topk_*.csv`, `T_overfit_patient_curve_*.csv` | Sect. 3.4 and 4, Online Resource Sect. S12, Tables S29–S30, Fig. S3 |
| `channel_characterisation.json` | Sect. 2.1, Online Resource Sect. S9 |
| `folds_primary.csv` | patient-to-fold assignment of the primary partition |
| `oof_primary.csv`, `oof_benchmark.csv`, `oof_repeat0.csv` … `oof_repeat9.csv`, `dl/dl_oof.csv` | out-of-fold predicted probabilities for every model |

## Reproducibility notes

* Re-running the pipeline in the stated environment reproduces the stored out-of-fold predictions exactly; `stage5_clinical.py` checks this for the primary FE96 model.
* Random Forest results can differ slightly between scikit-learn versions. Single-partition ROC-AUC values differed by up to 0.011 between scikit-learn 1.8 and 1.9.1.
* The deep-learning outputs in `results/dl` come from the Google Colab run described above (Python 3.13, PyTorch 2.11, CPU). <!-- TODO(authors): if the Colab notebook was modified before that run (the output files contain extra columns such as MCC and run_config.json), replace code/dl_fair_benchmark.py and the notebook with the exact version that was executed. -->

## Data source and citation

The dataset is not ours. It was published by the investigators of the source study; see `data/README.md`. Please cite both the dataset and the source study when using it:

* Missale F. *Electric Bioimpedance H&N Dataset*. Mendeley Data, V2, 2022. https://doi.org/10.17632/b9t274zxgz.2
* Carobbio ALC, Cheng Z, Gianiorio T, Missale F, et al. Electric bioimpedance sensing for the detection of head and neck squamous cell carcinoma. *Diagnostics*. 2023;13(14):2453.

If you use this code, please cite the manuscript above (citation details will be added after publication).

## License

The code (`code/`, `notebooks/`, `run_all.sh`) and the derived result tables and figures are released under the MIT License; see `LICENSE`. The dataset in `data/Dataset_EBI.csv` is not covered by the MIT License: it was published by F. Missale on Mendeley Data under the Creative Commons Attribution 4.0 International licence (CC BY 4.0) and is redistributed here unchanged, with attribution.

## Contact

Syaiful Anam, Department of Mathematics, Universitas Brawijaya, Malang, Indonesia — syaiful@ub.ac.id
