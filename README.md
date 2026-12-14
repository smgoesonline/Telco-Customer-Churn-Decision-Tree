# Telco Customer Churn Prediction (Decision Tree)

An end-to-end, leakage-free machine learning classification pipeline built in `scikit-learn` to predict customer churn on the IBM Telco Customer Churn dataset (`7,043` records) and optimize retention intervention thresholds using asymmetric business costs.

## Key Highlights
- **Leakage-Free Preprocessing & Validation:** Performed an 80/20 stratified train/test split prior to any imputation, encoding, or hyperparameter tuning. All model selection uses 5-fold Stratified Cross-Validation.
- **Domain Feature Engineering:** Handled non-numeric `TotalCharges` entries for newly onboarded (`tenure == 0`) customers and engineered `n_services` (active add-on count) and `avg_monthly_spend`.
- **Overfitting & Class Imbalance Control (74:26):** Evaluated bias–variance trade-offs across tree depths (`1–20`) and tuned `max_depth`, `min_samples_leaf`, `min_samples_split`, `ccp_alpha` (cost-complexity pruning), `criterion`, and `class_weight` via `GridSearchCV` optimizing **ROC-AUC**.
- **Cost-Driven Threshold Optimization:** Tuned the classification probability cutoff on out-of-fold training predictions (`cross_val_predict`) assuming a **5:1** asymmetric cost ratio between a missed churner (False Negative) and a wasted retention offer (False Positive).
- **Interpretability & Error Analysis:** Extracted top-level visual tree plots, human-readable `export_text` decision rules, impurity vs. raw-column permutation importance (`ΔROC-AUC`), and false-negative profile comparisons.
- **Production Serialization:** Exported the fitted `Pipeline` and optimal cost threshold via `joblib` (`artifacts/decision_tree_churn.joblib`) with automated prediction-parity checks.

## Repository Structure
```text
├── Telco_Churn_Decision_Tree.ipynb        # Full EDA, modeling, tuning, interpretability & persistence
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Dataset (7,043 customer records)
├── artifacts/
│   └── decision_tree_churn.joblib         # Serialized sklearn Pipeline + cost-optimal threshold
└── README.md
