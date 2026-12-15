import time
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Dataset
digits   = load_digits()
X, y     = digits.data, digits.target
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Dataset: Digits — {X.shape[0]} samples, {X.shape[1]} features")

# Run t-SNE
print("\nRunning t-SNE (perplexity=30, max_iter=1000)...")
t0     = time.time()
tsne   = TSNE(n_components=2, perplexity=30, learning_rate=200, max_iter=1000, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)
print(f"Done in {time.time()-t0:.1f}s  |  KL divergence: {tsne.kl_divergence_:.4f}")

# Plot 1: 2D visualisation
palette = plt.get_cmap("tab10", 10)
plt.figure(figsize=(10, 7))
for digit in range(10):
    m = y == digit
    plt.scatter(X_tsne[m, 0], X_tsne[m, 1], c=[palette(digit)], label=str(digit), alpha=0.7, s=15)

plt.xlabel("t-SNE Component 1", fontsize=12)
plt.ylabel("t-SNE Component 2", fontsize=12)
plt.title("t-SNE — Digits Dataset (64D → 2D)  |  Perplexity=30", fontsize=13)
plt.legend(title="Digit", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: Effect of perplexity
print("\nTesting perplexity effect (5, 30, 50)...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, perp in zip(axes, [5, 30, 50]):
    t_p = TSNE(n_components=2, perplexity=perp, max_iter=800, random_state=42)
    X_p = t_p.fit_transform(X_scaled)
    for digit in range(10):
        m = y == digit
        ax.scatter(X_p[m, 0], X_p[m, 1], c=[palette(digit)], alpha=0.6, s=10)
    ax.set_title(f"Perplexity = {perp}", fontsize=12)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.3)
    print(f"  perplexity={perp}  KL={t_p.kl_divergence_:.4f}")

handles = [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=palette(d), markersize=8, label=str(d))
           for d in range(10)]
fig.legend(handles=handles, title="Digit", loc="lower center",
           ncol=10, fontsize=9, bbox_to_anchor=(0.5, -0.04))
plt.suptitle("Effect of Perplexity on t-SNE Layout", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.show()
