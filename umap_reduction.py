import time
import matplotlib.pyplot as plt
import umap

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Dataset
digits   = load_digits()
X, y     = digits.data, digits.target
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Dataset: Digits — {X.shape[0]} samples, {X.shape[1]} features")

# Run UMAP
print("\nRunning UMAP (n_neighbors=15, min_dist=0.1)...")
t0      = time.time()
reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
X_umap  = reducer.fit_transform(X_scaled)
print(f"Done in {time.time()-t0:.1f}s")

# Run t-SNE for comparison
print("\nRunning t-SNE for comparison...")
t0     = time.time()
X_tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42).fit_transform(X_scaled)
print(f"Done in {time.time()-t0:.1f}s")

palette = plt.get_cmap("tab10", 10)

# Plot 1: UMAP 2D
plt.figure(figsize=(10, 7))
for digit in range(10):
    m = y == digit
    plt.scatter(X_umap[m, 0], X_umap[m, 1], c=[palette(digit)], label=str(digit), alpha=0.7, s=15)
plt.xlabel("UMAP Component 1", fontsize=12)
plt.ylabel("UMAP Component 2", fontsize=12)
plt.title("UMAP — Digits Dataset (64D → 2D)  |  n_neighbors=15, min_dist=0.1", fontsize=13)
plt.legend(title="Digit", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: UMAP vs t-SNE
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for digit in range(10):
    m = y == digit
    axes[0].scatter(X_tsne[m, 0], X_tsne[m, 1], c=[palette(digit)], alpha=0.6, s=12)
    axes[1].scatter(X_umap[m, 0], X_umap[m, 1], c=[palette(digit)], alpha=0.6, s=12)

axes[0].set_title("t-SNE (Perplexity=30)", fontsize=12)
axes[0].set_xlabel("Component 1"); axes[0].set_ylabel("Component 2")
axes[0].grid(True, alpha=0.3)

axes[1].set_title("UMAP (n_neighbors=15, min_dist=0.1)", fontsize=12)
axes[1].set_xlabel("Component 1"); axes[1].set_ylabel("Component 2")
axes[1].grid(True, alpha=0.3)

handles = [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=palette(d), markersize=8, label=str(d))
           for d in range(10)]
fig.legend(handles=handles, title="Digit", loc="lower center",
           ncol=10, fontsize=9, bbox_to_anchor=(0.5, -0.04))
plt.suptitle("t-SNE vs UMAP — Digits Dataset", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.show()

# Plot 3: UMAP hyperparameter effects
configs = [
    {"n_neighbors": 5,  "min_dist": 0.01, "label": "n_neighbors=5\nmin_dist=0.01 (tight)"},
    {"n_neighbors": 15, "min_dist": 0.10, "label": "n_neighbors=15\nmin_dist=0.1 (balanced)"},
    {"n_neighbors": 50, "min_dist": 0.50, "label": "n_neighbors=50\nmin_dist=0.5 (global)"},
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, cfg in zip(axes, configs):
    u   = umap.UMAP(n_neighbors=cfg["n_neighbors"], min_dist=cfg["min_dist"],
                    n_components=2, random_state=42)
    X_u = u.fit_transform(X_scaled)
    for digit in range(10):
        m = y == digit
        ax.scatter(X_u[m, 0], X_u[m, 1], c=[palette(digit)], alpha=0.6, s=10)
    ax.set_title(cfg["label"], fontsize=11)
    ax.grid(True, alpha=0.3)

fig.legend(handles=handles, title="Digit", loc="lower center",
           ncol=10, fontsize=9, bbox_to_anchor=(0.5, -0.04))
plt.suptitle("UMAP Hyperparameter Effects", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.show()
