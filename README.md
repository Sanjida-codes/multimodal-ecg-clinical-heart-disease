# Duplicate-Safe Multimodal Heart Disease Detection from ECG Images and Clinical Data (CSE 404)

**IMPORTANT: these are NOT real patient pairs.** Every ECG image is paired with a clinical record of the SAME class from a DIFFERENT dataset (label-matched synthetic "virtual pairs"). They are for method comparison only and must not be used clinically.

## Datasets
| Modality | Dataset | Source |
|---|---|---|
| ECG images | ECG Images dataset of Cardiac Patients (Khan & Hussain), Mendeley Data v2 (via Kaggle three-class mirror), DOI 10.17632/gwbz3fsgp8.2 | Data in Brief 34:106762, 2021; 12-lead ECGs from Multan, Pakistan |
| Clinical table | Cardiovascular Disease dataset (Ulianova), Kaggle, `cardio_train.csv` | 70,000 records, 11 features + target |

Class counts used here vs Mendeley v2 (all three classes—including `history of mi`—are retained in the working subset, totaling `295 + 241 + 171 = 707` images across the dataset):

| class | used here | Mendeley v2 | difference |
|---|---|---|---|
| normal person | 295 | 284 | +11 |
| abnormal heartbeat | 241 | 233 | +8 |
| history of mi | 171 | 172 | -1 |

Unique images by MD5: 449 of 707 (258 exact duplicate files; kept in same fold).

## Pipeline and filters
- Labels: folder names (Normal Person = 0; Abnormal heartbeat and History of MI = 1). CNNs are trained with 3 classes and scored as P(abnormal) = 1 - P(normal).
- Duplicates: byte-identical images share an MD5 group id; `StratifiedGroupKFold` (5 folds, shuffled, seed 42) keeps every group in one fold.
- Clinical cleaning: ap_hi 70-250, ap_lo 40-200, ap_hi > ap_lo, height 130-210 cm, weight 35-200 kg; `id` dropped; `age` replaced by `age_years`; 7 engineered features.
- Pairing method: unused clinical row of same binary class via `numpy.random.default_rng(42)` (at most once per record).
- No leakage: scaler/imputer, early stopping, Platt calibration, and Youden threshold fitted on inner split of training part only.

## Results (5-fold duplicate-safe grouped CV, mean +/- std)
| Model | AUC | F1 | Bal. acc. | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Tabular ensemble (XGB+RF+HGB) | 0.781 +/- 0.038 | 0.738 | 0.738 | 0.665 | 0.810 |
| Image only (CNN ensemble) | 0.872 +/- 0.029 | 0.806 | 0.799 | 0.750 | 0.848 |
| Late Fusion NN (Image+Tabular) | 0.907 +/- 0.013 | 0.822 | 0.810 | 0.784 | 0.835 |
| Decision-level (Image ens. + Tabular ens.) | 0.898 +/- 0.019 | 0.805 | 0.815 | 0.731 | 0.899 |
| Dummy baseline (prior) | - | - | - | - | - |

Final hold-out test (used once, 142 images): AUC 0.925, sensitivity 0.720, specificity 0.900.

### Leakage inflation and robustness checks
Leakage-inflation experiment was not run (RUN_INFLATION = False or DEMO_MODE).

(no extra CNN runs were executed)

### LLM / foundation-model baselines
| Tabular baseline | Tabular AUC | Decision-level AUC | Gain over image-only |
|---|---|---|---|
| Text embedding + LR | 0.739 | 0.895 | +0.018 (-0.008 .. +0.047) |

(PULSE-7B was not executed)

## Files
- `pairs.csv`, `folds.csv`, `duplicates.csv`, `thresholds.csv`, `oof_predictions_full.csv`, `extra_results.csv`, `error_cases.csv`, `figures/`

## How to run
1. Put dataset zips in `MyDrive/ECG Dataset` in Google Colab.
2. Run all (or set `DEMO_MODE = True` for demo).
3. `pip install -r requirements.txt`

## Licence
Released for academic research and reproducibility demonstration. Please check and follow the respective terms and licences of the Mendeley ECG dataset (`10.17632/gwbz3fsgp8.2`) and the Kaggle Cardiovascular Disease dataset before any redistribution or commercial use.

## Requirements used
```text
numpy==2.4.6
pandas==2.2.3
scipy==1.16.3
scikit-learn==1.6.1
tensorflow==2.21.0
xgboost==3.4.1
matplotlib==3.10.0
seaborn==0.13.2
Pillow==11.3.0
joblib==1.6.0
sentence-transformers==5.7.0
transformers==5.24.0
torch==2.14.1+cu130
```