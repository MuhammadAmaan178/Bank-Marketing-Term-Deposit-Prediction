# Bank Marketing Term Deposit Prediction

Supervised classification project on the UCI Bank Marketing dataset (45,211 records) to predict whether a client will subscribe to a term deposit (`yes` / `no`).

## Files

- `Bank_Marketing_Term_Deposit_Prediction.ipynb` — Notebook covering data loading (`ucimlrepo`), preprocessing, EDA, model training, and evaluation.
- `Project Report.pdf` — Report summarizing preprocessing choices, model comparison, and conclusions.

## Summary

- **Preprocessing:** Dropped `duration` (to prevent target leakage) and `poutcome`, filled missing categoricals with `'unknown'`, replaced `pdays = -1` with `0`, one-hot encoded categorical features, and used an 80/20 stratified train-test split with `StandardScaler` for scale-sensitive models.
- **Models Evaluated:** Decision Tree (Tuned), Naïve Bayes (Tuned), SVM (`SVC` with `class_weight='balanced'`), Random Forest (Bagging), and Gradient Boosting.
- **Results:** Random Forest achieved the highest F1-score (`0.4430`, accuracy `0.8315`), while Gradient Boosting achieved the highest recall (`0.6465`).

## Requirements

- Python 3
- `ucimlrepo`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`

## Author

Muhammad Amaan (`24F-AI-030`)
