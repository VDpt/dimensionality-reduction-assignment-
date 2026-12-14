"""
Assignment 6 — Dimensionality Reduction
Section 4C: t-SNE — t-distributed Stochastic Neighbour Embedding

What it is:
    t-SNE is a non-linear, unsupervised technique designed specifically
    for VISUALISING high-dimensional data in 2D or 3D. It excels at
    revealing local cluster structure.

How it works:
    1. For each pair of points in high-dimensional space, compute
       similarity using a Gaussian kernel:
           p_{j|i} = exp(-||x_i - x_j||² / 2σ_i²) / Σ_{k≠i} (...)
    2. Symmetrise: p_ij = (p_{j|i} + p_{i|j}) / 2n
    3. Randomly initialise points in 2D.
    4. In 2D, compute similarities using a Student t-distribution
       (heavier tails → avoids the "crowding problem"):
           q_ij = (1 + ||y_i - y_j||²)⁻¹ / Σ_{k≠l} (...)
    5. Minimise KL divergence between P and Q via gradient descent.

Key properties:
    - Preserves LOCAL structure (nearby points stay close).
    - Global structure is NOT reliably preserved.
    - Non-deterministic (fix random_state for reproducibility).
    - Perplexity controls local vs global balance (~5–50 is typical).
    - Not suitable for new data points; visualisation only.

Dataset: Digits (1797 samples × 64 features, 10 classes)
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

os.makedirs("outputs", exist_ok=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
digits   = load_digits()
X, y     = digits.data, digits.target

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("=" * 60)
print("t-SNE — t-distributed Stochastic Neighbour Embedding")
print(f"  Dataset : Digits ({X.shape[0]} samples, {X.shape[1]} features)")
print(f"  Task    : Reduce 64D → 2D for visualisation")
print("=" * 60)


# ── Run t-SNE (perplexity=30) ─────────────────────────────────────────────────
print("\n--- Running t-SNE (perplexity=30, n_iter=1000) ---")
t0   = time.time()
tsne = TSNE(n_components=2, perplexity=30, learning_rate=200,
            n_iter=1000, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)
print(f"  Done in {time.time()-t0:.1f}s  |  Output shape: {X_tsne.shape}")
print(f"  KL divergence: {tsne.kl_divergence_:.4f}")


# ── Plot 1: t-SNE 2D visualisation ────────────────────────────────────────────
palette = plt.cm.get_cmap("tab10", 10)
plt.figure(figsize=(10, 7))
for digit in range(10):
    m = y == digit
    plt.scatter(X_tsne[m, 0], X_tsne[m, 1],
                c=[palette(digit)], label=str(digit), alpha=0.7, s=15)

plt.xlabel("t-SNE Component 1", fontsize=12)
plt.ylabel("t-SNE Component 2", fontsize=12)
plt.title("t-SNE — Digits Dataset (64D → 2D)\nPerplexity=30, Iterations=1000",
          fontsize=13)
plt.legend(title="Digit", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/tsne_2d.png", dpi=150, bbox_inches="tight")
plt.show()


# ── Plot 2: Effect of perplexity ──────────────────────────────────────────────
print("\n--- Testing perplexity effect (5, 30, 50) ---")
perplexities = [5, 30, 50]
fig, axes    = plt.subplots(1, 3, figsize=(18, 6))

for ax, perp in zip(axes, perplexities):
    t_p = TSNE(n_components=2, perplexity=perp, n_iter=800, random_state=42)
    X_p = t_p.fit_transform(X_scaled)
    for digit in range(10):
        m = y == digit
        ax.scatter(X_p[m, 0], X_p[m, 1],
                   c=[palette(digit)], alpha=0.6, s=10)
    ax.set_title(f"Perplexity = {perp}", fontsize=12)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.3)
    print(f"  Perplexity={perp}  KL={t_p.kl_divergence_:.4f}")

handles = [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=palette(d), markersize=8, label=str(d))
           for d in range(10)]
fig.legend(handles=handles, title="Digit", loc="lower center",
           ncol=10, fontsize=9, bbox_to_anchor=(0.5, -0.04))

plt.suptitle("Effect of Perplexity on t-SNE Layout\n"
             "Low perplexity = tight clusters | High perplexity = more global view",
             fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig("outputs/tsne_perplexity.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nPlots saved:")
print("  outputs/tsne_2d.png")
print("  outputs/tsne_perplexity.png")
