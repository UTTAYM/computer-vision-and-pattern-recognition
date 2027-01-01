# Background-image replay for fire and smoke detection with YOLO11n

Code and evidence for the paper "Class-Conditional Hard-Negative Replay for Reliable Fire and Smoke Detection Using YOLO11n: A Leakage-Aware Evaluation" by Uttam Panday, Naimur Rahman Kayes, Shanzida Islam Shopna, H. M. Nawshad and Dipta Justin Gomes (American International University-Bangladesh).

The study trains YOLO11n on D-Fire with a fixed number of training slots and compares ways of choosing which background images get a second slot in each epoch.

## Training arms

| Name in the paper | Name in the files | Training seeds |
|---|---|---|
| Baseline | E1 | 42, 43 |
| Random replay | E2 | 42 |
| Global replay | E3_R | 42, 43 |
| Fire-first replay | E4_v2 | 42, 43 |
| Retained-pool control, no replay | Retained | 43 |

## Folders

| Folder | Content |
|---|---|
| `scripts/` | Programs that recompute the reported numbers |
| `evidence/seed42/`, `evidence/seed43/` | Validation detections matched to the labels, training histories and reported tables |
| `evidence/selection/` | Fire and smoke scores of the 5,166 retained background images, and the first two replay lists |
| `evidence/derived/` | Tables written by the scripts |
| `notebook/` | Python export of the full Kaggle notebook. It is a record of the work and does not run from start to end as one program |

## Recompute the numbers

```
pip install -r requirements.txt
python scripts/reproduce42.py
python scripts/audit_evidence.py
python scripts/audit_two_seeds.py
```

No GPU, images or model weights are needed. `scripts/seed43_validation_inference_kaggle.py` is the Kaggle cell that produced the seed 43 detections. It needs the trained checkpoints, which are not in this repository.

## Data

D-Fire images are not redistributed here. Dataset paper: https://doi.org/10.1007/s00521-022-07467-z. The copy used in this study: https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo

## Scope of the evidence

- All reported results use the validation split.
- Random replay was trained with seed 42 only, and the retained-pool control with seed 43 only.
- Two global-replay models were run on the test split on 11 December 2026, before the fire-first rule was written. No independent test result is reported.
