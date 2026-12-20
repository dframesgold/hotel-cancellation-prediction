# Predicting Hotel Booking Cancellations

Can a hotel know **at the moment a booking is made** whether it will be cancelled?
This project builds and evaluates a classifier on ~87,000 real bookings from two hotels in Portugal, with a strong focus on **avoiding the leakage and duplicate traps** that inflate the scores of many public analyses of this dataset.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dframesgold/hotel-cancellation-prediction/blob/main/hotel_cancellation_prediction.ipynb)
[![View in nbviewer](https://img.shields.io/badge/view-nbviewer-orange)](https://nbviewer.org/github/dframesgold/hotel-cancellation-prediction/blob/main/hotel_cancellation_prediction.ipynb)
![Python](https://img.shields.io/badge/python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-f7931e)

## Key results

Final model: **random forest** (200 trees), decision threshold tuned to **0.37**, evaluated **once** on a held-out test set.

| Metric (test set, 17,446 bookings) | Random forest | Baseline ("never cancels") |
|---|---|---|
| ROC-AUC | **0.894** | 0.500 |
| Recall (cancellations detected) | **73.6%** | 0% |
| Precision (flagged bookings that really cancel) | **67.0%** | – |
| F1 | **0.701** | 0.000 |
| Accuracy | 82.7% | 72.5% |

- The test score matches validation (F1 0.701 vs 0.698), so the model generalises to unseen bookings.
- A stricter **chronological** check (train on the past, test on Apr–Aug 2017) gives ROC-AUC **0.825**, the more realistic figure for deployment.

<p>
  <img src="figures/fig2_models.png" width="49%" alt="Validation ROC-AUC of the five models: random forest 0.890, decision tree 0.860, AdaBoost 0.855, KNN 0.828, logistic regression 0.824">
  <img src="figures/fig4_confusion.png" width="49%" alt="Confusion matrix on the test set: 3,532 cancellations detected, 1,270 missed, 1,740 false alarms, 10,904 correct non-cancellations">
</p>

## Why it matters

37% of the bookings in the raw data were cancelled. A room that is cancelled and not re-sold is lost revenue, and hotels compensate by **overbooking**, which is costly when guests do show up. Knowing *which* bookings are likely to cancel lets a hotel overbook more precisely and ask for a deposit or send reminders only to high-risk bookings.

## What makes the approach rigorous

| Step | Decision | Why |
|---|---|---|
| **Duplicates** | Removed **31,994 exact duplicate rows** (26.8%) | With no booking ID, copies could land in both train and test. Removing them changes the cancellation rate from 37.0% to 27.5%. |
| **Target leakage** | Dropped 5 columns not known at booking time: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `required_car_parking_spaces`, `booking_changes` | e.g. bookings with a parking space show 0% cancellations, because parking is recorded on arrival. |
| **Train/test contamination** | Category grouping, one-hot encoding and scaling **fitted on the training set only** | Validation and test data never influence preprocessing. |
| **Missing values** | Treated as information, not noise: empty `agent` → "No agent", `company` (94% empty) → `has_company`, missing `country` → "Unknown" | An empty agent means "booked without an agent". |
| **Validation design** | Stratified 60/20/20 split; hyperparameters tuned with 5-fold CV (`RandomizedSearchCV`, ROC-AUC) | Model and threshold chosen on validation; **test set used once**. |
| **Imbalance** | No resampling; decision threshold tuned on validation to maximise F1 | Raises recall from 0.59 to 0.74 without changing the training data. |
| **Robustness** | Chronological split and feature-sensitivity checks | Measures how much the random-split score overstates real-world performance. |

## Models compared (validation set)

| Model | Validation ROC-AUC | F1 at its best threshold |
|---|---|---|
| **Random forest** | **0.890** | **0.698** |
| Decision tree | 0.860 | 0.653 |
| AdaBoost | 0.855 | 0.655 |
| KNN | 0.828 | 0.624 |
| Logistic regression | 0.824 | 0.618 |
| Baseline | 0.500 | 0.000 |

The random forest has the highest train score (0.973), but its cross-validation score (0.887) matches validation (0.890), so its estimate is reliable.

## Insights

- **Lead time matters:** the cancellation rate rises from **8.5%** for bookings made in the last week to **40%** for bookings made 6–12 months ahead. In the logistic regression, +86 days of lead time multiplies the odds of cancelling by **1.75**.
- **What drives the model** (permutation importance on the test set): `country`, `agent` and `lead_time` are the top 3. `deposit_type` is only 7th: non-refundable bookings cancel 95% of the time, but they are only 1.2% of bookings.
- **Where it fails:** last-minute cancellations (only 18% detected for bookings made 0–7 days ahead) and direct/corporate customers, who rarely cancel and leave few signals.

<p>
  <img src="figures/fig5_importance.png" width="49%" alt="Permutation importance on the test set: country, agent and lead_time are the top 3; deposit_type is 7th">
  <img src="figures/fig6_robustness.png" width="49%" alt="Random split vs chronological split: ROC-AUC 0.894 vs 0.825, F1 0.701 vs 0.610, recall 0.736 vs 0.541">
</p>

## Limitations and next steps

- **Possible remaining leakage:** according to the dataset paper, nationality is often only confirmed at check-in, and the model relies on `country`. The next step is to confirm when `country` and special requests are recorded.
- **Performance drops over time** (0.894 → 0.825 on future bookings): retrain regularly and re-tune the threshold.
- **The threshold maximises F1, not profit:** with real costs (an empty room vs a false alarm), the threshold should minimise the expected cost.
- **Only two Portuguese hotels, 2015–2017.** Next: external data (events, competitor prices) and gradient boosting models (XGBoost, LightGBM, CatBoost).

## Repository structure

```
├── hotel_cancellation_prediction.ipynb   # full analysis, already executed
├── data/hotel_bookings.csv               # local copy of the dataset (offline fallback)
├── figures/                              # summary figures produced by the notebook
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/dframesgold/hotel-cancellation-prediction.git
cd hotel-cancellation-prediction
pip install -r requirements.txt
jupyter notebook hotel_cancellation_prediction.ipynb
```

Run all cells in order (about 5 minutes). The data is downloaded automatically, with `data/hotel_bookings.csv` as an offline fallback. Every random process uses `RANDOM_STATE = 42`, so results are reproducible.

**Tech stack:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Data

Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

The project started as the final project for the *AI – Machine Learning Foundations* course at IE University. The helper functions `Metrics` and `plot_cm` are adapted from the course materials.
