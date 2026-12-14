"""
Assignment 6 — Dimensionality Reduction
Section 4E: Autoencoder

What it is:
    An Autoencoder is an unsupervised neural network trained to reconstruct
    its own input through a bottleneck (latent) layer. The bottleneck forces
    the network to learn a compressed representation of the data.

Architecture:
    Input (64)
       ↓  Encoder
    Hidden (128) → ReLU
       ↓
    Hidden (64)  → ReLU
       ↓
    Latent Code (16)   ← this IS the dimensionality reduction (4× compression)
       ↑  Decoder
    Hidden (64)  → ReLU
       ↑
    Hidden (128) → ReLU
       ↑
    Output (64) ≈ Input

How it works:
    1. Encoder maps input x to latent vector z:   z = f_θ(x)
    2. Decoder maps z back to reconstruction x̂:  x̂ = g_φ(z)
    3. Trained by minimising reconstruction loss: L = ||x - x̂||²
    4. After training, the encoder alone is used for dimensionality reduction.

Key properties:
    - Learns NON-LINEAR compression (more powerful than PCA for complex data).
    - Task-specific: the latent space captures what matters for reconstruction.
    - Variants: Sparse AE, Denoising AE, Variational AE (VAE).

Dataset: Digits (1797 samples × 64 features, 10 classes)
         64 → 16 → 64  (4× compression)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

os.makedirs("outputs", exist_ok=True)
tf.random.set_seed(42)
np.random.seed(42)

# ── Dataset ───────────────────────────────────────────────────────────────────
digits = load_digits()
X, y   = digits.data / 16.0, digits.target    # normalise to [0, 1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

INPUT_DIM  = 64
LATENT_DIM = 16

print("=" * 60)
print("Autoencoder — Neural Dimensionality Reduction")
print(f"  Dataset      : Digits ({X.shape[0]} samples, {INPUT_DIM} features)")
print(f"  Architecture : {INPUT_DIM} → 128 → 64 → {LATENT_DIM} → 64 → 128 → {INPUT_DIM}")
print(f"  Compression  : {INPUT_DIM // LATENT_DIM}×  ({INPUT_DIM}D → {LATENT_DIM}D)")
print("=" * 60)


# ── Build Encoder ──────────────────────────────────────────────────────────────
enc_in  = keras.Input(shape=(INPUT_DIM,), name="encoder_input")
x       = layers.Dense(128, activation="relu", name="enc_h1")(enc_in)
x       = layers.Dense(64,  activation="relu", name="enc_h2")(x)
latent  = layers.Dense(LATENT_DIM, activation="linear", name="latent")(x)
encoder = Model(enc_in, latent, name="Encoder")

# ── Build Decoder ──────────────────────────────────────────────────────────────
dec_in  = keras.Input(shape=(LATENT_DIM,), name="decoder_input")
x       = layers.Dense(64,       activation="relu",    name="dec_h1")(dec_in)
x       = layers.Dense(128,      activation="relu",    name="dec_h2")(x)
out     = layers.Dense(INPUT_DIM, activation="sigmoid", name="decoder_output")(x)
decoder = Model(dec_in, out, name="Decoder")

# ── Full Autoencoder ───────────────────────────────────────────────────────────
ae_in       = keras.Input(shape=(INPUT_DIM,))
ae_out      = decoder(encoder(ae_in))
autoencoder = Model(ae_in, ae_out, name="Autoencoder")

autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

print("\n--- Model Summary ---")
encoder.summary()
print(f"\nTotal parameters: {autoencoder.count_params():,}")


# ── Train ─────────────────────────────────────────────────────────────────────
print("\n--- Training (100 epochs) ---")
history = autoencoder.fit(
    X_train, X_train,
    epochs=100,
    batch_size=64,
    validation_data=(X_test, X_test),
    verbose=0,
)
print(f"  Final train MSE : {history.history['loss'][-1]:.5f}")
print(f"  Final val   MSE : {history.history['val_loss'][-1]:.5f}")


# ── Encode and Decode ─────────────────────────────────────────────────────────
X_encoded = encoder.predict(X_test, verbose=0)
X_decoded = autoencoder.predict(X_test, verbose=0)

print(f"\n  Latent space shape : {X_encoded.shape}")


# ── Plot 1: Training Loss ──────────────────────────────────────────────────────
plt.figure(figsize=(10, 4))
plt.plot(history.history["loss"],     label="Train Loss", color="steelblue", linewidth=2)
plt.plot(history.history["val_loss"], label="Val Loss",   color="tomato",    linewidth=2)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("MSE Loss", fontsize=12)
plt.title(f"Autoencoder Training Loss ({INPUT_DIM}D → {LATENT_DIM}D → {INPUT_DIM}D)",
          fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/autoencoder_loss.png", dpi=150, bbox_inches="tight")
plt.show()


# ── Plot 2: Original vs Reconstructed ─────────────────────────────────────────
n_show = 8
fig, axes = plt.subplots(2, n_show, figsize=(16, 4))

for i in range(n_show):
    axes[0, i].imshow(X_test[i].reshape(8, 8), cmap="gray_r")
    axes[0, i].axis("off")
    axes[1, i].imshow(X_decoded[i].reshape(8, 8), cmap="gray_r")
    axes[1, i].axis("off")

axes[0, 0].set_ylabel("Original",      fontsize=10, rotation=90)
axes[1, 0].set_ylabel("Reconstructed", fontsize=10, rotation=90)

plt.suptitle(
    f"Autoencoder — Original vs Reconstructed Digits\n"
    f"({INPUT_DIM}D → {LATENT_DIM}D → {INPUT_DIM}D, {INPUT_DIM//LATENT_DIM}× compression)",
    fontsize=12, fontweight="bold",
)
plt.tight_layout()
plt.savefig("outputs/autoencoder_reconstruction.png", dpi=150, bbox_inches="tight")
plt.show()


# ── Plot 3: Latent Space (PCA on 16D → 2D for display) ────────────────────────
pca_latent  = PCA(n_components=2)
X_latent_2d = pca_latent.fit_transform(X_encoded)

palette = plt.cm.get_cmap("tab10", 10)
plt.figure(figsize=(9, 7))
for digit in range(10):
    m = y_test == digit
    plt.scatter(X_latent_2d[m, 0], X_latent_2d[m, 1],
                c=[palette(digit)], label=str(digit), alpha=0.7, s=25)

plt.xlabel(f"PC1 of Latent ({pca_latent.explained_variance_ratio_[0]*100:.1f}%)",
           fontsize=12)
plt.ylabel(f"PC2 of Latent ({pca_latent.explained_variance_ratio_[1]*100:.1f}%)",
           fontsize=12)
plt.title(
    f"Autoencoder Latent Space ({LATENT_DIM}D → PCA 2D)\nColoured by Digit Class",
    fontsize=13,
)
plt.legend(title="Digit", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/autoencoder_latent.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nPlots saved:")
print("  outputs/autoencoder_loss.png")
print("  outputs/autoencoder_reconstruction.png")
print("  outputs/autoencoder_latent.png")
