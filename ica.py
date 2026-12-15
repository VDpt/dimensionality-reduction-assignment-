import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FastICA, PCA

# ── Demo 1: Cocktail Party Problem ───────────────────────────────────────────
print("Demo 1: Cocktail Party Problem")

np.random.seed(42)
n_samples = 2000
t         = np.linspace(0, 8, n_samples)

s1 = np.sin(2 * t)              # sine wave
s2 = np.sign(np.sin(3 * t))     # square wave
s3 = (t % 1.0) - 0.5           # sawtooth wave

S  = np.column_stack([s1, s2, s3])
S /= S.std(axis=0)

A       = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0], [1.5, 1.0, 2.0]])
X_mixed = S @ A.T

print(f"  Sources S: {S.shape}  |  Mixed X: {X_mixed.shape}")

ica_cocktail = FastICA(n_components=3, random_state=42, max_iter=1000)
X_recovered  = ica_cocktail.fit_transform(X_mixed)
X_recovered /= X_recovered.std(axis=0)

source_colors = ["steelblue", "darkorange", "mediumseagreen"]
mix_colors    = ["crimson", "purple", "saddlebrown"]
source_names  = ["Sine Wave", "Square Wave", "Sawtooth Wave"]
t_show        = slice(0, 400)

fig, axes = plt.subplots(3, 3, figsize=(16, 10))
for i in range(3):
    axes[i, 0].plot(t[t_show], S[t_show, i],           color=source_colors[i], linewidth=1.2)
    axes[i, 1].plot(t[t_show], X_mixed[t_show, i],     color=mix_colors[i],    linewidth=1.2)
    axes[i, 2].plot(t[t_show], X_recovered[t_show, i], color=source_colors[i], linewidth=1.2, linestyle="--")
    for j in range(3):
        axes[i, j].set_ylabel("Amplitude", fontsize=8)
        axes[i, j].grid(True, alpha=0.3)
        if i == 2:
            axes[i, j].set_xlabel("Time", fontsize=9)
    axes[i, 0].set_title(f"Source {i+1}: {source_names[i]}", fontsize=10)
    axes[i, 1].set_title(f"Mixed Signal {i+1}",              fontsize=10)
    axes[i, 2].set_title(f"Recovered Component {i+1}",       fontsize=10)

for j, title in enumerate(["ORIGINAL SOURCES", "MIXED SIGNALS", "ICA RECOVERED"]):
    axes[0, j].set_title(f"{title}\n{axes[0, j].get_title()}", fontweight="bold", fontsize=10)

plt.suptitle("ICA — Cocktail Party Problem", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# ── Demo 2: ICA vs PCA on Digits ─────────────────────────────────────────────
print("\nDemo 2: ICA vs PCA on Digits")

digits      = load_digits()
X_dig, y_dig = digits.data, digits.target
X_dig_sc    = StandardScaler().fit_transform(X_dig)

X_ica2d = FastICA(n_components=2, random_state=42, max_iter=2000).fit_transform(X_dig_sc)
X_pca2d = PCA(n_components=2).fit_transform(X_dig_sc)

palette   = plt.get_cmap("tab10", 10)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for digit in range(10):
    m = y_dig == digit
    axes[0].scatter(X_pca2d[m, 0], X_pca2d[m, 1], c=[palette(digit)], alpha=0.5, s=10)
    axes[1].scatter(X_ica2d[m, 0], X_ica2d[m, 1], c=[palette(digit)], alpha=0.5, s=10)

axes[0].set_title("PCA (2D)", fontsize=12)
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
axes[0].grid(True, alpha=0.3)

axes[1].set_title("ICA (2D)", fontsize=12)
axes[1].set_xlabel("IC1"); axes[1].set_ylabel("IC2")
axes[1].grid(True, alpha=0.3)

handles = [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=palette(d), markersize=8, label=str(d))
           for d in range(10)]
fig.legend(handles=handles, title="Digit", loc="lower center",
           ncol=10, fontsize=9, bbox_to_anchor=(0.5, -0.04))
plt.suptitle("PCA vs ICA — Digits Dataset", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.show()
