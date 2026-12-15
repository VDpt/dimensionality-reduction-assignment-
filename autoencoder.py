import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

tf.random.set_seed(42)
np.random.seed(42)

# Dataset
digits = load_digits()
X, y   = digits.data / 16.0, digits.target   # normalise to [0, 1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

INPUT_DIM  = 64
LATENT_DIM = 16

print(f"Dataset: Digits — {X.shape[0]} samples")
print(f"Architecture: {INPUT_DIM} → 128 → 64 → {LATENT_DIM} → 64 → 128 → {INPUT_DIM}  ({INPUT_DIM//LATENT_DIM}x compression)")

# Encoder
enc_in  = keras.Input(shape=(INPUT_DIM,), name="encoder_input")
x       = layers.Dense(128, activation="relu")(enc_in)
x       = layers.Dense(64,  activation="relu")(x)
latent  = layers.Dense(LATENT_DIM, activation="linear", name="latent")(x)
encoder = Model(enc_in, latent, name="Encoder")

# Decoder
dec_in  = keras.Input(shape=(LATENT_DIM,), name="decoder_input")
x       = layers.Dense(64,        activation="relu")(dec_in)
x       = layers.Dense(128,       activation="relu")(x)
out     = layers.Dense(INPUT_DIM, activation="sigmoid")(x)
decoder = Model(dec_in, out, name="Decoder")

# Full autoencoder
ae_in       = keras.Input(shape=(INPUT_DIM,))
autoencoder = Model(ae_in, decoder(encoder(ae_in)), name="Autoencoder")
autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

encoder.summary()

# Train
print("\nTraining...")
history = autoencoder.fit(
    X_train, X_train,
    epochs=100,
    batch_size=64,
    validation_data=(X_test, X_test),
    verbose=0,
)
print(f"Train MSE: {history.history['loss'][-1]:.5f}  |  Val MSE: {history.history['val_loss'][-1]:.5f}")

# Encode and decode test set
X_encoded = encoder.predict(X_test, verbose=0)
X_decoded = autoencoder.predict(X_test, verbose=0)

# Plot 1: Training loss
plt.figure(figsize=(10, 4))
plt.plot(history.history["loss"],     label="Train Loss", color="steelblue", linewidth=2)
plt.plot(history.history["val_loss"], label="Val Loss",   color="tomato",    linewidth=2)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("MSE Loss", fontsize=12)
plt.title(f"Autoencoder Training Loss ({INPUT_DIM}D → {LATENT_DIM}D → {INPUT_DIM}D)", fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: Original vs reconstructed
n_show = 8
fig, axes = plt.subplots(2, n_show, figsize=(16, 4))
for i in range(n_show):
    axes[0, i].imshow(X_test[i].reshape(8, 8), cmap="gray_r")
    axes[0, i].axis("off")
    axes[1, i].imshow(X_decoded[i].reshape(8, 8), cmap="gray_r")
    axes[1, i].axis("off")
axes[0, 0].set_ylabel("Original",      fontsize=10, rotation=90)
axes[1, 0].set_ylabel("Reconstructed", fontsize=10, rotation=90)
plt.suptitle(f"Autoencoder Reconstruction — {INPUT_DIM}D → {LATENT_DIM}D → {INPUT_DIM}D  ({INPUT_DIM//LATENT_DIM}x compression)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()

# Plot 3: Latent space (project 16D → 2D via PCA for display)
pca_latent  = PCA(n_components=2)
X_latent_2d = pca_latent.fit_transform(X_encoded)

palette = plt.get_cmap("tab10", 10)
plt.figure(figsize=(9, 7))
for digit in range(10):
    m = y_test == digit
    plt.scatter(X_latent_2d[m, 0], X_latent_2d[m, 1],
                c=[palette(digit)], label=str(digit), alpha=0.7, s=25)
plt.xlabel(f"PC1 ({pca_latent.explained_variance_ratio_[0]*100:.1f}%)", fontsize=12)
plt.ylabel(f"PC2 ({pca_latent.explained_variance_ratio_[1]*100:.1f}%)", fontsize=12)
plt.title(f"Autoencoder Latent Space ({LATENT_DIM}D → PCA 2D)", fontsize=13)
plt.legend(title="Digit", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
