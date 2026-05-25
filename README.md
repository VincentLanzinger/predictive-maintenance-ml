# Predictive Maintenance with Machine Learning

A structured ML pipeline for Remaining Useful Life (RUL) prediction on industrial sensor data, demonstrated on the NASA C-MAPSS turbofan engine degradation dataset.

![Topic](https://img.shields.io/badge/topic-Predictive_Maintenance-orange)
![Topic](https://img.shields.io/badge/topic-Industry_4.0-blue)
![Topic](https://img.shields.io/badge/topic-Time_Series-lightgrey)
![Lang](https://img.shields.io/badge/python-3.10%2B-3776AB)

## Overview

Unplanned equipment downtime in manufacturing costs — in lost throughput, maintenance overhead, and quality defects. Predictive maintenance shifts maintenance decisions from fixed schedules to data-driven condition monitoring: given sensor measurements from a running machine, estimate when it will fail and act before it does.

This project implements an end-to-end ML pipeline for **Remaining Useful Life (RUL) regression** on multivariate time-series sensor data. The pipeline covers: raw data loading → feature engineering (rolling-window statistics, degradation labeling) → model training (Random Forest, XGBoost) → evaluation with both RMSE and the NASA asymmetric scoring function, which penalises late predictions more severely than early ones, matching the real-world cost asymmetry of missing a failure.

The implementation targets the **NASA C-MAPSS dataset** — a benchmark for run-to-failure degradation data widely used in prognostics research — but the pipeline is structured to accept any multivariate time-series in the same format.

## Problem Formulation

Given a sequence of sensor measurements from engine cycle 1 to cycle *t*, predict the number of cycles remaining before failure:

```
RUL(t) = T_failure − t
```

This is a regression problem. At training time, ground-truth RUL is derived from the run-to-failure trajectories. At inference time, the model predicts RUL from a sliding window of the most recent cycles.

**Why RUL, not binary failure detection?** Binary detection answers "will it fail?" — RUL answers "when?", enabling maintenance scheduling with lead time rather than reactive alerts.

## Dataset — NASA C-MAPSS

The **Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset contains run-to-failure time-series for turbofan engines under varying operating conditions and fault modes.

| Subset | Engines (train) | Operating conditions | Fault modes |
|---|---|---|---|
| FD001 | 100 | 1 | 1 |
| FD002 | 260 | 6 | 1 |
| FD003 | 100 | 1 | 2 |
| FD004 | 249 | 6 | 2 |

Each engine run includes 21 sensor channels and 3 operational setting variables recorded per cycle.

**Download:** [NASA Prognostics Center of Excellence Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) (public domain).  
Place the extracted files under `data/CMAPSS/` — see `data/README.md` for the expected layout.

**Citation:**
> Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)*. Denver, CO.

## Feature Engineering

Raw per-cycle sensor readings are enriched with rolling-window statistics to expose degradation trends:

- **Rolling mean** (window = 5, 10, 20 cycles) per sensor channel
- **Rolling standard deviation** — captures increasing variability near failure
- **Exponentially weighted mean** — down-weights older readings
- **Min/max within window** — captures operating extremes
- **Cycle index** — monotonically increasing; implicitly encodes time-in-service

Sensors with near-zero variance across all training engines are dropped as uninformative. Remaining features are standardised (zero mean, unit variance) fit on the training set only to prevent data leakage.

RUL labels are clipped at a configurable upper bound (default: 125 cycles) — engines early in their life are all equally "healthy" and the clipping removes noise in the flat region.

## Models

| Model | Library | Notes |
|---|---|---|
| **Random Forest** | `scikit-learn` | Baseline; robust to feature scale, handles non-linear degradation curves |
| **XGBoost** | `xgboost` | Gradient-boosted trees; typically strongest on tabular sensor features |
| **LSTM** *(optional)* | `PyTorch` | Sequence model operating on the raw window; add `torch` to requirements to enable |

All models receive the same engineered feature matrix (one row per engine-cycle). The LSTM additionally receives the raw multi-step window as a 3-D tensor.

## Evaluation Metrics

**RMSE** — symmetric, penalises all errors equally:
```
RMSE = sqrt(mean((RUL_pred − RUL_true)²))
```

**NASA Asymmetric Score** — penalises late predictions (underestimating RUL) exponentially more than early predictions, reflecting real maintenance cost:
```
s_i = exp(−d/13) − 1   if d < 0   (early prediction)
s_i = exp( d/10) − 1   if d ≥ 0   (late prediction)
Score = Σ s_i
```
where `d = RUL_pred − RUL_true`.

## Results

```
[FILL: run src/evaluation.py after training — results depend on dataset subset
 and hyperparameter configuration. See configs/config.yaml.]
```

Typical published baselines on FD001 (for reference): RMSE ~13–18, NASA Score ~200–400 for classical ML; deep learning models reach RMSE ~11–14.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── config.yaml          # dataset path, window size, model hyperparameters
├── data/
│   └── README.md            # download instructions for NASA C-MAPSS
├── notebooks/
│   └── README.md            # run after pip install -r requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # load and parse C-MAPSS text files
│   ├── feature_engineering.py # rolling statistics, RUL labels, normalisation
│   ├── models.py            # RF, XGBoost, optional LSTM wrappers
│   └── evaluation.py        # RMSE + NASA scoring function, plots
```

## Installation & Quick Start

```bash
git clone https://github.com/VincentLanzinger/predictive-maintenance-ml.git
cd predictive-maintenance-ml
pip install -r requirements.txt
```

Download and place the NASA C-MAPSS data (see `data/README.md`), then:

```python
from src.data_loader import load_cmapss
from src.feature_engineering import build_features
from src.models import XGBoostRUL
from src.evaluation import evaluate

train_df, test_df, rul_true = load_cmapss(subset="FD001", data_dir="data/CMAPSS")
X_train, y_train, X_test = build_features(train_df, test_df, window=30, rul_clip=125)

model = XGBoostRUL()
model.fit(X_train, y_train)

rul_pred = model.predict(X_test)
evaluate(rul_pred, rul_true)
```

Edit `configs/config.yaml` to switch dataset subsets, window sizes, or model hyperparameters.

## Tech Stack

- **Data:** NumPy, Pandas
- **Models:** scikit-learn, XGBoost
- **Optional:** PyTorch (LSTM baseline)
- **Visualisation:** Matplotlib, Seaborn
- **Config:** PyYAML

## Disclaimer

Academic and research project. The NASA C-MAPSS dataset is publicly available from the NASA Prognostics Center of Excellence under their terms of use. Results reported in publications using C-MAPSS should cite the Saxena et al. (2008) paper above.
