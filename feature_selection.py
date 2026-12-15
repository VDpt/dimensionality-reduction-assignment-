import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    mutual_info_classif,
    RFE,
)

# Dataset
bc = load_breast_cancer()
X  = pd.DataFrame(bc.data, columns=bc.feature_names)
y  = bc.target

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"Dataset: Breast Cancer Wisconsin — {X.shape[0]} samples, {X.shape[1]} features")

# --- Filter: Variance Threshold ---
sel_var = VarianceThreshold(threshold=0.5)
X_var   = sel_var.fit_transform(X_scaled)
kept    = X.columns[sel_var.get_support()].tolist()
removed = X.columns[~sel_var.get_support()].tolist()
print(f"\nVariance Threshold (0.5): kept {len(kept)}, removed {len(removed)}")
print(f"  Removed: {removed}")

# --- Filter: ANOVA F-test ---
sel_f    = SelectKBest(f_classif, k=10)
X_f      = sel_f.fit_transform(X_scaled, y)
f_scores = pd.Series(sel_f.scores_, index=X.columns)
print("\nANOVA F-test — Top 10 features:")
print(f_scores.nlargest(10).to_string())

# --- Filter: Mutual Information ---
mi        = mutual_info_classif(X_scaled, y, random_state=42)
mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)
print("\nMutual Information — Top 10 features:")
print(mi_series.head(10).to_string())

# --- Wrapper: RFE ---
lr  = LogisticRegression(max_iter=1000, random_state=42)
rfe = RFE(estimator=lr, n_features_to_select=10, step=1)
rfe.fit(X_train, y_train)
rfe_features = X.columns[rfe.support_].tolist()
print(f"\nRFE selected: {rfe_features}")

lr_all = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
acc_all = accuracy_score(y_test, lr_all.predict(X_test))

lr_rfe = LogisticRegression(max_iter=1000, random_state=42)
lr_rfe.fit(X_train[:, rfe.support_], y_train)
acc_rfe = accuracy_score(y_test, lr_rfe.predict(X_test[:, rfe.support_]))
print(f"  Accuracy — 30 features: {acc_all*100:.2f}%  |  RFE 10 features: {acc_rfe*100:.2f}%")

# --- Embedded: Random Forest ---
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nRandom Forest — Top 10 features:")
print(rf_imp.head(10).to_string())

# --- Embedded: Lasso ---
lasso = Lasso(alpha=0.005, max_iter=5000)
lasso.fit(X_train, y_train)
lasso_coef = pd.Series(np.abs(lasso.coef_), index=X.columns)
nonzero    = lasso_coef[lasso_coef > 0].sort_values(ascending=False)
print(f"\nLasso kept {len(nonzero)}/{X.shape[1]} features:")
print(nonzero.to_string())

# --- Plots ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

f_scores.sort_values().plot(kind="barh", ax=axes[0, 0], color="steelblue", edgecolor="navy")
axes[0, 0].set_title("ANOVA F-scores (Filter)", fontsize=12)
axes[0, 0].set_xlabel("F-score")

mi_series.sort_values().plot(kind="barh", ax=axes[0, 1], color="darkorange", edgecolor="saddlebrown")
axes[0, 1].set_title("Mutual Information Scores (Filter)", fontsize=12)
axes[0, 1].set_xlabel("MI Score")

rf_imp.sort_values().plot(kind="barh", ax=axes[1, 0], color="mediumseagreen", edgecolor="darkgreen")
axes[1, 0].set_title("Random Forest Importance (Embedded)", fontsize=12)
axes[1, 0].set_xlabel("Importance")

lasso_coef.sort_values().plot(kind="barh", ax=axes[1, 1], color="mediumpurple", edgecolor="indigo")
axes[1, 1].set_title("Lasso |Coefficients| — Zero means removed (Embedded)", fontsize=12)
axes[1, 1].set_xlabel("|Coefficient|")
axes[1, 1].axvline(0, color="red", linestyle="--", linewidth=1)

plt.suptitle("Feature Selection Techniques — Breast Cancer Dataset", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# Summary
summary = pd.DataFrame({
    "Method":            ["Variance Threshold", "ANOVA F-test", "Mutual Information", "RFE", "Random Forest", "Lasso"],
    "Family":            ["Filter", "Filter", "Filter", "Wrapper", "Embedded", "Embedded"],
    "Features Selected": [len(kept), 10, 10, len(rfe_features), 10, len(nonzero)],
    "Model Required":    ["No", "No", "No", "Yes", "Yes", "Yes"],
})
print("\nSummary:")
print(summary.to_string(index=False))
