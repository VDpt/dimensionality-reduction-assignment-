"""
Assignment 6 — Dimensionality Reduction
Section 4F: ICA — Independent Component Analysis

What it is:
    ICA separates a multivariate signal into statistically INDEPENDENT
    components. The classic application is the Cocktail Party Problem:
    multiple microphones record overlapping conversations — ICA recovers
    the individual speakers from the mixed recordings.

How it works:
    Generative model: observed data X is a linear mixture of sources S:
        X = A · S
    ICA finds the unmixing matrix W = A⁻¹ such that:
        S = W · X

    FastICA algorithm:
    1. Pre-whiten the data (remove correlations, normalise variance).
    2. Iteratively find directions that MAXIMISE NON-GAUSSIANITY
       (measured by negentropy or kurtosis).
    3. Each direction = one independent component.

    Why non-Gaussianity?
    By the Central Limit Theorem, a mixture of independent signals is
    MORE Gaussian than the originals. So maximising non-Gaussianity
    recovers the original sources.

ICA vs PCA:
    Property         PCA                      ICA
    Goal             Maximise variance         Maximise independence
    Components       Uncorrelated              Statistically independent
    Statistics       2nd order (variance)      Higher order (kurtosis)
    Application      General compression       Signal separation

Demo 1: Cocktail Party Problem (synthetic mixed signals)
Demo 2: ICA applied to Digits dataset (compare with PCA)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FastICA, PCA

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("ICA — Independent Component Analysis")
print("=" * 60)


# ══════════════════════════════════════════════════════════════
# DEMO 1 — Cocktail Party Problem
# ══════════════════════════════════════════════════════════════
print("\n--- Demo 1: Cocktail Party Problem ---")

np.random.seed(42)
n_samples = 2000
time_axis = np.linspace(0, 8, n_samples)

# Three independent source signals
s1 = np.sin(2 * time_axis)              # Sine wave
s2 = np.sign(np.sin(3 * time_axis))     # Square wave
s3 = (time_axis % 1.0) - 0.5           # Sawtooth wave

S = np.column_stack([s1, s2, s3])
S /= S.std(axis=0)                      # normalise

# Random mixing matrix (simulates microphone positions)
A = np.array([
    [1.0, 1.0, 1.0],
    [0.5, 2.0, 1.0],
    [1.5, 1.0, 2.0],
])

X_mixed = S @ A.T                       # mixed observations

print(f"  Source signals  S: {S.shape}  (3 independent sources)")
print(f"  Mixing matrix   A: {A.shape}")
print(f"  Mixed signals   X: {X_mixed.shape}")

# Apply ICA
ica_cocktail = FastICA(n_components=3, random_state=42, max_iter=1000)
X_recovered  = ica_cocktail.fit_transform(X_mixed)
X_recovered /= X_recovered.std(axis=0)  # normalise for display

print("  ICA recovered 3 independent components.")

# Plot: Sources → Mixed → Recovered
source_colors   = ["steelblue", "darkorange", "mediumseagreen"]
mix_colors      = ["crimson", "purple", "saddlebrown"]
source_names    = ["Sine Wave", "Square Wave", "Sawtooth Wave"]
t_show          = slice(0, 400)

fig, axes = plt.subplots(3, 3, figsize=(16, 10))
col_titles = ["ORIGINAL SOURCES", "MIXED SIGNALS", "ICA RECOVERED"]

for i in range(3):
    axes[i, 0].plot(time_axis[t_show], S[t_show, i],
                    color=source_colors[i], linewidth=1.2)
    axes[i, 1].plot(time_axis[t_show], X_mixed[t_show, i],
                    color=mix_colors[i], linewidth=1.2)
    axes[i, 2].plot(time_axis[t_show], X_recovered[t_show, i],
                    color=source_colors[i], linewidth=1.2, linestyle="--")

    for j in range(3):
        axes[i, j].set_ylabel("Amplitude", fontsize=8)
        axes[i, j].grid(True, alpha=0.3)
        if i == 2:
            axes[i, j].set_xlabel("Time", fontsize=9)

    axes[i, 0].set_title(f"Source {i+1}: {source_names[i]}", fontsize=10)
    axes[i, 1].set_title(f"Mixed Signal {i+1}", fontsize=10)
    axes[i, 2].set_title(f"Recovered Component {i+1}", fontsize=10)

for j, title in enumerate(col_titles):
    axes[0, j].set_title(f"{title}\n{axes[0, j].get_title()}", fontweight="bold", fontsize=10)

plt.suptitle("ICA — Cocktail Party Problem\nSeparating Mixed Signals into Independent Sources",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/ica_cocktail_party.png", dpi=150, bbox_inches="tight")
plt.show()


# ══════════════════════════════════════════════════════════════
# DEMO 2 — ICA on Digits (compare with PCA)
# ══════════════════════════════════════════════════════════════
print("\n--- Demo 2: ICA on Digits Dataset ---")

digits   = load_digits()
X_dig, y_dig = digits.data, digits.target

scaler      = StandardScaler()
X_dig_sc    = scaler.fit_transform(X_dig)

ica_dig = FastICA(n_components=2, random_state=42, max_iter=2000)
X_ica2d = ica_dig.fit_transform(X_dig_sc)

pca_dig = PCA(n_components=2)
X_pca2d = pca_dig.fit_transform(X_dig_sc)

palette = plt.cm.get_cmap("tab10", 10)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for digit in range(10):
    m = y_dig == digit
    axes[0].scatter(X_pca2d[m, 0], X_pca2d[m, 1],
                    c=[palette(digit)], alpha=0.5, s=10)
    axes[1].scatter(X_ica2d[m, 0], X_ica2d[m, 1],
                    c=[palette(digit)], alpha=0.5, s=10)

axes[0].set_title("PCA (2D)\nMaximises variance", fontsize=12)
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
axes[0].grid(True, alpha=0.3)

axes[1].set_title("ICA (2D)\nMaximises statistical independence", fontsize=12)
axes[1].set_xlabel("IC1"); axes[1].set_ylabel("IC2")
axes[1].grid(True, alpha=0.3)

handles = [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=palette(d), markersize=8, label=str(d))
           for d in range(10)]
fig.legend(handles=handles, title="Digit", loc="lower center",
           ncol=10, fontsize=9, bbox_to_anchor=(0.5, -0.04))

plt.suptitle("PCA vs ICA on Digits Dataset", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig("outputs/ica_vs_pca_digits.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nPlots saved:")
print("  outputs/ica_cocktail_party.png")
print("  outputs/ica_vs_pca_digits.png")
