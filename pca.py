import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Dataset
digits   = load_digits()
X, y     = digits.data, digits.target
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Dataset: Digits — {X.shape[0]} samples, {X.shape[1]} features, 10 classes")

# Manual PCA to show the steps
X_c             = X_scaled - X_scaled.mean(axis=0)
cov             = np.cov(X_c, rowvar=False)
evals, evecs    = np.linalg.eigh(cov)
idx             = np.argsort(evals)[::-1]
evals, evecs    = evals[idx], evecs[:, idx]
exp_ratio       = evals / evals.sum()
cumulative      = np.cumsum(exp_ratio)
k_95            = int(np.searchsorted(cumulative, 0.95)) + 1

print(f"Components needed for 95% variance: {k_95}  (compression {X.shape[1]/k_95:.1f}x)")
print(f"PC1: {exp_ratio[0]*100:.2f}%  |  PC2: {exp_ratio[1]*100:.2f}%  |  PC1+PC2: {cumulative[1]*100:.2f}%")

# Sklearn PCA
pca_full = PCA().fit(X_scaled)
pca_2d   = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

# Plot 1: Scree + Cumulative variance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(range(1, 21), pca_full.explained_variance_ratio_[:20] * 100,
            color="steelblue", edgecolor="navy", alpha=0.85)
axes[0].set_xlabel("Principal Component", fontsize=12)
axes[0].set_ylabel("Explained Variance (%)", fontsize=12)
axes[0].set_title("Scree Plot — Top 20 Components", fontsize=12)
axes[0].grid(True, alpha=0.3, axis="y")

cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100
axes[1].plot(range(1, X.shape[1] + 1), cumvar, color="crimson", linewidth=2)
axes[1].axhline(95, color="darkorange", linestyle="--", linewidth=1.5, label="95% threshold")
axes[1].axvline(k_95, color="darkorange", linestyle="--", linewidth=1.5)
axes[1].fill_between(range(1, X.shape[1] + 1), cumvar, alpha=0.15, color="crimson")
axes[1].annotate(f"k={k_95}", xy=(k_95, 95), xytext=(k_95 + 3, 88),
                 fontsize=10, color="darkorange",
                 arrowprops=dict(arrowstyle="->", color="darkorange"))
axes[1].set_xlabel("Number of Components", fontsize=12)
axes[1].set_ylabel("Cumulative Explained Variance (%)", fontsize=12)
axes[1].set_title(f"Cumulative Variance ({k_95} components = 95%)", fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.suptitle("PCA — Explained Variance Analysis (Digits Dataset)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# Plot 2: 2D projection
palette = plt.get_cmap("tab10", 10)
plt.figure(figsize=(10, 7))
for digit in range(10):
    m = y == digit
    plt.scatter(pca_2d[m, 0], pca_2d[m, 1], c=[palette(digit)], label=str(digit), alpha=0.6, s=15)

plt.xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}% variance)", fontsize=12)
plt.ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}% variance)", fontsize=12)
plt.title("PCA — Digits Dataset Projected to 2D (64 features → 2 components)", fontsize=13)
plt.legend(title="Digit", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 3: Reconstruction quality at different k
n_show   = 5
k_values = [2, k_95, 64]
k_labels = [
    f"k=2  ({pca_full.explained_variance_ratio_[:2].sum()*100:.0f}% var)",
    f"k={k_95}  (95% var)",
    "k=64  (original)",
]

fig, axes = plt.subplots(3, n_show, figsize=(12, 7))
for row, (k, label) in enumerate(zip(k_values, k_labels)):
    pca_k = PCA(n_components=k)
    recon = pca_k.inverse_transform(pca_k.fit_transform(X_scaled))
    for col in range(n_show):
        axes[row, col].imshow(recon[col].reshape(8, 8), cmap="gray_r")
        axes[row, col].axis("off")
    axes[row, 0].set_ylabel(label, fontsize=9, rotation=90, labelpad=5)

plt.suptitle("PCA Reconstruction Quality at Different k (Digits)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
