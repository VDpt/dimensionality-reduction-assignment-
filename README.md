# Assignment 6: Dimensionality Reduction

| | |
|---|---|
| **Name** | Mubarek Ali |
| **ID** | 1447/16 |
| **Course** | Machine Learning — Chapter 4 |
| **Assignment** | Individual Assignment 6 |

---

## Table of Contents

1. [What is Dimensionality Reduction?](#1-what-is-dimensionality-reduction)
2. [How It Works](#2-how-it-works)
3. [Feature Selection Techniques](#3-feature-selection-techniques)
4. Feature Extraction Algorithms
   - [A. PCA](#a-pca--principal-component-analysis)
   - [B. LDA](#b-lda--linear-discriminant-analysis)
   - [C. t-SNE](#c-t-sne)
   - [D. UMAP](#d-umap)
   - [E. Autoencoder](#e-autoencoder)
   - [F. ICA](#f-ica--independent-component-analysis)

---

## Repository Structure

```
assignment-6-dimensionality-reduction/
│
├── README.md                ← This file (full written assignment)
├── feature_selection.py     ← Section 3 : Filter, Wrapper, Embedded methods
├── pca.py                   ← Section 4A: Principal Component Analysis
├── lda.py                   ← Section 4B: Linear Discriminant Analysis
├── tsne.py                  ← Section 4C: t-SNE
├── umap_reduction.py        ← Section 4D: UMAP
├── autoencoder.py           ← Section 4E: Autoencoder (TensorFlow/Keras)
└── ica.py                   ← Section 4F: Independent Component Analysis
```

Run any file with `python <filename>.py`. Each file is self-contained and shows its plots directly.

---

## 1. What is Dimensionality Reduction?

Dimensionality Reduction is a machine learning technique that reduces the number of features (variables) in a dataset while retaining as much important information as possible.

A dataset with many features is called **high-dimensional**. High-dimensional data introduces problems known as the **Curse of Dimensionality**:

| Problem | Description |
|---|---|
| Computational cost | More features → slower training |
| Overfitting | Models learn noise from irrelevant features |
| Sparsity | Distance metrics lose meaning as dimensions grow |
| Visualisation | Humans cannot visualise more than 3 dimensions |
| Redundancy | Correlated features carry duplicate information |

**Two main strategies:**
- **Feature Selection** — Picks a subset of the original features without transforming them. Keeps interpretability.
- **Feature Extraction** — Creates new, more compact features by transforming the originals (linear or non-linear).

---

## 2. How It Works

The core idea is to find a **lower-dimensional representation** that preserves the most important properties of the data.

```
Raw Data (n features)
        ↓
  Apply Reduction Method
        ↓
Reduced Data (k features,  k << n)
        ↓
  Train ML Model  /  Visualise
```

### Key Concepts

| Concept | Meaning |
|---|---|
| **Variance** | How spread data is — high-variance dimensions carry more information |
| **Covariance Matrix** | Captures relationships between features — used by PCA and LDA |
| **Manifold Hypothesis** | High-dimensional real-world data often lies on a lower-dimensional manifold |
| **Information Loss** | Some information is always discarded — the goal is to discard noise, not signal |

### Choosing a Method

| Goal | Preferred Method |
|---|---|
| General-purpose compression | PCA |
| Classification preprocessing | LDA |
| 2D/3D visualisation | t-SNE, UMAP |
| Non-linear patterns | Autoencoder, UMAP |
| Signal separation | ICA |
| Interpretable feature ranking | Feature Selection |

---

## 3. Feature Selection Techniques

Feature Selection keeps a subset of the **original features** without transforming them.
**File:** [`feature_selection.py`](feature_selection.py)

Three families exist:

### Filter Methods
Score each feature independently using a statistical test. No model is needed, so they are fast.

| Technique | Measure | Use Case |
|---|---|---|
| Variance Threshold | Feature variance | Remove constant or near-constant columns |
| ANOVA F-test | Variance between class means | Continuous features, classification |
| Mutual Information | Non-linear dependency between feature and target | Both classification and regression |

**Example — ANOVA F-test:**
```python
from sklearn.feature_selection import SelectKBest, f_classif
selector = SelectKBest(f_classif, k=10)
X_reduced = selector.fit_transform(X, y)
```

### Wrapper Methods
Try subsets of features by actually training a model and measuring performance. More accurate but slower.

| Technique | Strategy |
|---|---|
| RFE (Recursive Feature Elimination) | Train model → rank features by importance → prune the weakest → repeat |

**Example — RFE:**
```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
rfe = RFE(LogisticRegression(), n_features_to_select=10)
rfe.fit(X_train, y_train)
```

### Embedded Methods
Feature selection is built into the model's training process.

| Technique | Mechanism |
|---|---|
| Lasso (L1 regularisation) | Pushes coefficients of irrelevant features to exactly zero |
| Random Forest Importance | Ranks features by how much they reduce impurity across all trees |

**Example — Lasso:**
```python
from sklearn.linear_model import Lasso
model = Lasso(alpha=0.01)
model.fit(X_train, y_train)
# features with non-zero coefficients are selected
```

### Comparison

| Family | Speed | Considers Feature Interactions | Model Required |
|---|---|---|---|
| Filter | Fast | No | No |
| Wrapper | Slow | Yes | Yes |
| Embedded | Medium | Partial | Yes |

---

## 4. Feature Extraction Algorithms

Feature Extraction **creates new features** by transforming the originals. The new features are combinations (linear or non-linear) of the original ones.

---

### A. PCA — Principal Component Analysis
**File:** [`pca.py`](pca.py)

**What it is:**
PCA is a linear, unsupervised feature extraction algorithm. It finds new orthogonal axes called **principal components** that maximise the variance in the projected data.

**How it works:**
1. Standardise the data (zero mean, unit variance).
2. Compute the covariance matrix: Σ = (1/n−1) · XᵀX
3. Eigendecompose Σ → eigenvectors (directions) and eigenvalues (variance explained).
4. Sort eigenvectors by eigenvalue, descending. PC1 captures the most variance.
5. Project data onto the top-k eigenvectors: Z = X · W_k

**Key properties:**
- Components are orthogonal (uncorrelated).
- Choose k so the cumulative explained variance reaches at least 95%.
- Linear — cannot capture non-linear structure.

---

### B. LDA — Linear Discriminant Analysis
**File:** [`lda.py`](lda.py)

**What it is:**
LDA is a supervised, linear feature extraction method. Unlike PCA, it uses class labels to find projections that **maximise class separation**.

**How it works:**
1. Compute the within-class scatter matrix S_W.
2. Compute the between-class scatter matrix S_B.
3. Solve the generalised eigenvalue problem: S_W⁻¹ · S_B · v = λv
4. Select the top-k eigenvectors as discriminant axes.
5. Project data onto those axes.

**Key properties:**
- Supervised — requires class labels.
- Maximum number of components = C − 1, where C is the number of classes.
- Assumes Gaussian class distributions with equal covariance.
- Better than PCA when the goal is classification preprocessing.

---

### C. t-SNE
**File:** [`tsne.py`](tsne.py)

**What it is:**
t-SNE is a non-linear, unsupervised technique designed specifically for **visualising** high-dimensional data in 2D or 3D. It excels at revealing cluster structure.

**How it works:**
1. Compute pairwise similarities in high-D space using a Gaussian kernel.
2. Initialise points randomly in 2D.
3. Compute pairwise similarities in 2D using a Student t-distribution (heavier tails prevent the crowding problem).
4. Minimise the KL divergence between the two similarity distributions using gradient descent.

**Key properties:**
- Preserves **local** structure — nearby points stay close.
- Global structure is not reliably preserved.
- Non-deterministic (fix `random_state` for reproducibility).
- **Perplexity** controls the local vs. global balance (typical range: 5–50).
- Cannot embed new points — for visualisation only.

---

### D. UMAP
**File:** [`umap_reduction.py`](umap_reduction.py)

**What it is:**
UMAP is a modern non-linear dimensionality reduction technique grounded in Riemannian geometry and algebraic topology. It is significantly faster than t-SNE and better preserves **global structure** alongside local structure.

**How it works:**
1. Build a fuzzy k-nearest-neighbour graph in high-dimensional space with weighted edges.
2. Initialise a low-dimensional layout.
3. Optimise the layout using stochastic gradient descent to minimise cross-entropy between the high-D and low-D fuzzy graphs.

**Key properties:**
- Preserves both local and global structure.
- Much faster than t-SNE on large datasets.
- Supports `.transform()` — can embed new unseen points.
- Deterministic with a fixed `random_state`.

**UMAP vs t-SNE:**

| Property | t-SNE | UMAP |
|---|---|---|
| Speed | Slow | Much faster |
| Global structure | Poor | Good |
| New point projection | No | Yes |
| Deterministic | No | Yes (with `random_state`) |

---

### E. Autoencoder
**File:** [`autoencoder.py`](autoencoder.py)

**What it is:**
An Autoencoder is an unsupervised neural network trained to reconstruct its own input through a **bottleneck (latent) layer**. The bottleneck forces the network to learn a compressed representation.

**Architecture:**
```
Input (64)
    ↓  Encoder
Hidden (128) → ReLU
    ↓
Hidden (64)  → ReLU
    ↓
Latent Code (16)   ← dimensionality reduction happens here (4× compression)
    ↑  Decoder
Hidden (64)  → ReLU
    ↑
Hidden (128) → ReLU
    ↑
Output (64) ≈ Input
```

**How it works:**
1. The **encoder** compresses input x into a latent vector z: z = f(x)
2. The **decoder** reconstructs the input from z: x̂ = g(z)
3. Trained by minimising reconstruction loss: L = ‖x − x̂‖²
4. After training, the encoder alone is used for dimensionality reduction.

**Key properties:**
- Learns **non-linear** compression — more powerful than PCA for complex data.
- Task-specific: the latent space learns what matters for reconstruction.
- Variants: Sparse Autoencoder, Denoising Autoencoder, Variational Autoencoder (VAE).

---

### F. ICA — Independent Component Analysis
**File:** [`ica.py`](ica.py)

**What it is:**
ICA separates a multivariate signal into **statistically independent** components. The classic motivating example is the **Cocktail Party Problem**: multiple microphones record overlapping conversations — ICA recovers each individual speaker from the mixed recordings.

**How it works:**

The generative model assumes observed data X is a linear mixture of independent sources S:

> X = A · S

ICA finds the unmixing matrix W = A⁻¹ such that S = W · X.

The **FastICA** algorithm does this by iteratively maximising **non-Gaussianity** (negentropy or kurtosis). The Central Limit Theorem tells us that a mixture of independent signals is more Gaussian than the originals — so maximising non-Gaussianity recovers the sources.

**Key properties:**
- Finds **statistically independent** components (stronger condition than PCA's uncorrelated components).
- Uses higher-order statistics (kurtosis, negentropy), unlike PCA which uses only variance.
- Best suited for signal separation and feature disentanglement.

**ICA vs PCA:**

| Property | PCA | ICA |
|---|---|---|
| Goal | Maximise variance | Maximise statistical independence |
| Components | Uncorrelated | Independent |
| Statistics used | 2nd order (variance) | Higher order (kurtosis) |
| Main application | General compression | Signal separation |

---

## Running the Code

```bash
# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow umap-learn

# Run each file individually
python feature_selection.py
python pca.py
python lda.py
python tsne.py
python umap_reduction.py
python autoencoder.py
python ica.py
```

---

## Summary Table

| Algorithm | File | Type | Supervision | Linear | Best Use Case |
|---|---|---|---|---|---|
| Feature Selection | `feature_selection.py` | Selection | Supervised | — | Interpretable feature ranking |
| PCA | `pca.py` | Extraction | Unsupervised | ✓ | General compression, noise removal |
| LDA | `lda.py` | Extraction | Supervised | ✓ | Classification preprocessing |
| t-SNE | `tsne.py` | Extraction | Unsupervised | ✗ | 2D/3D cluster visualisation |
| UMAP | `umap_reduction.py` | Extraction | Unsupervised | ✗ | Visualisation, faster than t-SNE |
| Autoencoder | `autoencoder.py` | Extraction | Unsupervised | ✗ | Non-linear compression |
| ICA | `ica.py` | Extraction | Unsupervised | ✓ | Signal separation |

---

*Submitted by **Mubarek Ali** (ID: 1447/16)*
