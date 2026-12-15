import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Dataset
iris     = load_iris()
X, y     = iris.data, iris.target
names    = iris.target_names
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Dataset: Iris — {X.shape[0]} samples, {X.shape[1]} features, classes: {list(names)}")

# Apply LDA
lda   = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

print(f"\nLDA: {X_scaled.shape[1]} → {X_lda.shape[1]} dimensions  (max = C-1 = {len(names)-1})")
print(f"LD1: {lda.explained_variance_ratio_[0]*100:.2f}%  |  LD2: {lda.explained_variance_ratio_[1]*100:.2f}%")

# PCA for comparison
pca_2d = PCA(n_components=2).fit(X_scaled)
X_pca  = pca_2d.transform(X_scaled)

colors  = ["royalblue", "tomato", "forestgreen"]
markers = ["o", "s", "^"]

# Plot 1: PCA vs LDA scatter
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for cls, color, marker in zip(range(3), colors, markers):
    m = y == cls
    axes[0].scatter(X_pca[m, 0], X_pca[m, 1], c=color, label=names[cls],
                    marker=marker, alpha=0.75, s=60, edgecolors="black", linewidths=0.5)
    axes[1].scatter(X_lda[m, 0], X_lda[m, 1], c=color, label=names[cls],
                    marker=marker, alpha=0.75, s=60, edgecolors="black", linewidths=0.5)

axes[0].set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11)
axes[0].set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11)
axes[0].set_title("PCA — Iris (Maximises Variance)", fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel(f"LD1 ({lda.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11)
axes[1].set_ylabel(f"LD2 ({lda.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11)
axes[1].set_title("LDA — Iris (Maximises Class Separation)", fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.suptitle("PCA vs LDA — LDA gives tighter, better-separated clusters", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# Plot 2: LD1 histogram per class
fig, ax = plt.subplots(figsize=(10, 4))
for cls, color in zip(range(3), colors):
    ax.hist(X_lda[y == cls, 0], bins=20, alpha=0.6, color=color, label=names[cls], edgecolor="white")
ax.set_xlabel("LD1 value", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title("LDA — Class Distributions Along LD1", fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.show()

# Classification accuracy comparison
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_tr_lda = lda.transform(X_tr)
X_te_lda = lda.transform(X_te)

acc_full = accuracy_score(y_te, LogisticRegression(max_iter=500).fit(X_tr, y_tr).predict(X_te))
acc_lda  = accuracy_score(y_te, LogisticRegression(max_iter=500).fit(X_tr_lda, y_tr).predict(X_te_lda))

print(f"\nAccuracy — 4 features: {acc_full*100:.2f}%  |  2 LDA dims: {acc_lda*100:.2f}%")
print("\nClassification Report (LDA):")
print(classification_report(y_te, LogisticRegression(max_iter=500).fit(X_tr_lda, y_tr).predict(X_te_lda), target_names=names))
