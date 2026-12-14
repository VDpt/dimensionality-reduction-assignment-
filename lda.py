"""
Assignment 6 — Dimensionality Reduction
Section 4B: LDA — Linear Discriminant Analysis

What it is:
    LDA is a supervised, linear feature extraction method.
    Unlike PCA (which ignores labels), LDA uses class labels to find
    projections that MAXIMISE the separation between classes.

How it works:
    1. Compute the within-class scatter matrix S_W:
       S_W = Σ_c Σ_{x∈c} (x - μ_c)(x - μ_c)ᵀ
    2. Compute the between-class scatter matrix S_B:
       S_B = Σ_c n_c (μ_c - μ)(μ_c - μ)ᵀ
    3. Solve the generalised eigenvalue problem: S_W⁻¹ S_B v = λ v
    4. Select the top-k eigenvectors as discriminant axes.
    5. Project data onto these axes.

Key properties:
    - Supervised: requires class labels.
    - Maximum components = (number of classes − 1).
    - Assumes Gaussian class distributions with equal covariance.
    - Better than PCA when the goal is classification preprocessing.

Dataset: Iris (150 samples × 4 features, 3 classes)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("outputs", exist_ok=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
iris   = load_iris()
X, y   = iris.data, iris.target
names  = iris.target_names          # setosa, versicolor, virginica

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("=" * 60)
print("LDA — Linear Discriminant Analysis")
print(f"  Dataset : Iris ({X.shape[0]} samples, {X.shape[1]} features)")
print(f"  Classes : {list(names)}")
print("=" * 60)


# ── Apply LDA ─────────────────────────────────────────────────────────────────
lda   = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

print("\n--- LDA Results ---")
print(f"  Input  dimensions : {X_scaled.shape[1]}")
print(f"  Output dimensions : {X_lda.shape[1]}  (max = C−1 = {len(names)−1})")
print(f"  LD1 explains      : {lda.explained_variance_ratio_[0]*100:.2f}%")
print(f"  LD2 explains      : {lda.explained_variance_ratio_[1]*100:.2f}%")
print(f"  Total             : {lda.explained_variance_ratio_.sum()*100:.2f}%")


# ── LDA vs PCA comparison ─────────────────────────────────────────────────────
pca_2d = PCA(n_components=2).fit(X_scaled)
X_pca  = pca_2d.transform(X_scaled)

colors  = ["royalblue", "tomato", "forestgreen"]
markers = ["o", "s", "^"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for cls, color, marker in zip(range(3), colors, markers):
    m = y == cls
    axes[0].scatter(X_pca[m, 0], X_pca[m, 1],
                    c=color, label=names[cls], marker=marker,
                    alpha=0.75, s=60, edgecolors="black", linewidths=0.5)
    axes[1].scatter(X_lda[m, 0], X_lda[m, 1],
                    c=color, label=names[cls], marker=marker,
                    alpha=0.75, s=60, edgecolors="black", linewidths=0.5)

axes[0].set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11)
axes[0].set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11)
axes[0].set_title("PCA — Iris\n(Maximises Variance)", fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel(f"LD1 ({lda.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11)
axes[1].set_ylabel(f"LD2 ({lda.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11)
axes[1].set_title("LDA — Iris\n(Maximises Class Separation)", fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.suptitle("PCA vs LDA — Notice tighter, better-separated clusters in LDA",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/lda_vs_pca.png", dpi=150, bbox_inches="tight")
plt.show()


# ── Plot 2: 1D projection histogram (LD1 alone) ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
for cls, color in zip(range(3), colors):
    ax.hist(X_lda[y == cls, 0], bins=20, alpha=0.6,
            color=color, label=names[cls], edgecolor="white")
ax.set_xlabel("LD1 value", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title("LDA — Class Distributions Along LD1\n(LD1 alone separates the three species)",
             fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/lda_histogram.png", dpi=150, bbox_inches="tight")
plt.show()


# ── Classification accuracy comparison ───────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_tr_lda = lda.transform(X_tr)
X_te_lda = lda.transform(X_te)

lr_full = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
lr_lda  = LogisticRegression(max_iter=500).fit(X_tr_lda, y_tr)

acc_full = accuracy_score(y_te, lr_full.predict(X_te))
acc_lda  = accuracy_score(y_te, lr_lda.predict(X_te_lda))

print("\n--- Classification Accuracy ---")
print(f"  Logistic Regression on 4 features   : {acc_full*100:.2f}%")
print(f"  Logistic Regression on 2 LDA dims   : {acc_lda*100:.2f}%")
print("  → LDA preserves classification performance using fewer dimensions.")

print("\n--- Detailed Report (LDA) ---")
print(classification_report(y_te, lr_lda.predict(X_te_lda), target_names=names))

print("\nPlots saved:")
print("  outputs/lda_vs_pca.png")
print("  outputs/lda_histogram.png")
