# Assignment 6: Dimensionality Reduction

**Course:** Machine Learning — Chapter 4  
**Topic:** Dimensionality Reduction  
**Type:** Individual Assignment  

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
├── requirements.txt         ← Python dependencies
├── .gitignore
│
├── feature_selection.py     ← Section 3: Filter, Wrapper, Embedded methods
├── pca.py                   ← Section 4A: Principal Component Analysis
├── lda.py                   ← Section 4B: Linear Discriminant Analysis
├── tsne.py                  ← Section 4C: t-SNE
├── umap_reduction.py        ← Section 4D: UMAP
├── autoencoder.py           ← Section 4E: Autoencoder (TensorFlow/Keras)
└── ica.py                   ← Section 4F: Independent Component Analysis
```

Each file is self-contained: it explains the algorithm, runs the demo, and saves plots to `outputs/`.

---

## 1. What is Dimensionality Reduction?

Dimensionality Reduction reduces the number of features in a dataset while retaining as much important information as possible.

High-dimensional data introduces problems known as the **Curse of Dimensionality**:

| Problem | Description |
|---|---|
| Computational cost | More features → slower training |
| Overfitting | Models learn noise from irrelevant features |
| Sparsity | Distance metrics lose meaning as dimensions grow |
| Visualisation | Humans cannot visualise more than 3 dimensions |
| Redundancy | Correlated features carry duplicate information |

**Two main strategies:**
- **Feature Selection** — Picks a subset of the original features (keeps interpretability).
- **Feature Extraction** — Creates new, more compact features by transforming the originals.

---

## 2. How It Works

The core idea: find a **lower-dimensional representation** that preserves the most important properties of the data.

```
Raw Data (n features)
      ↓
  Apply Reduction Method
      ↓
Reduced Data (k features, k << n)
      ↓
  Train ML Model / Visualise
```

### Key Concepts

| Concept | Meaning |
|---|---|
| **Variance** | How spread data is — high-variance dimensions carry more information |
| **Covariance Matrix** | Captures feature relationships — used by PCA, LDA |
| **Manifold Hypothesis** | High-dimensional data often lies on a lower-dimensional manifold |
| **Information Loss** | Some information is always discarded — the goal is to discard noise, not signal |

---

## 3. Feature Selection Techniques

Feature Selection keeps a subset of the **original features** without transforming them.  
See → [`feature_selection.py`](feature_selection.py)

### Filter Methods
Score each feature independently using a statistical test — no model needed.

| Technique | Measure | Use Case |
|---|---|---|
| Variance Threshold | Feature variance | Remove constant/near-constant columns |
| ANOVA F-test | Variance between class means | Continuous features, classification |
| Mutual Information | Non-linear dependency | Both tasks |

### Wrapper Methods
Try feature subsets by training a model — select the subset with best performance.

| Technique | Strategy |
|---|---|
| RFE (Recursive Feature Elimination) | Train model, rank by importance, prune weakest repeatedly |

### Embedded Methods
Feature selection happens during model training.

| Technique | Mechanism |
|---|---|
| Lasso (L1) | Pushes coefficients of irrelevant features to exactly zero |
| Random Forest | Assigns importance by impurity reduction during tree splits |

**Comparison:**

| Family | Speed | Considers Interactions | Model Required |
|---|---|---|---|
| Filter | Fast | No | No |
| Wrapper | Slow | Yes | Yes |
| Embedded | Medium | Partial | Yes |

---

## 4. Feature Extraction Algorithms

Unlike Feature Selection, Feature Extraction **creates new features** by transforming the originals (linear or non-linear).

---

### A. PCA — Principal Component Analysis
**File:** [`pca.py`](pca.py)

**What it is:** Unsupervised, linear. Finds new orthogonal axes (principal components) that maximise variance.

**How it works:**
1. Standardise data.
2. Compute covariance matrix Σ = (1/n−1) XᵀX.
3. Eigendecompose: Σv = λv.
4. Sort eigenvectors by eigenvalue (descending).
5. Project: Z = X · W_k (top-k eigenvectors).

**Key properties:** Components are orthogonal. PC1 captures maximum variance. Choose k so cumulative explained variance ≥ 95%. Linear only.

---

### B. LDA — Linear Discriminant Analysis
**File:** [`lda.py`](lda.py)

**What it is:** Supervised, linear. Uses class labels to find projections that maximise class separation.

**How it works:**
1. Compute within-class scatter S_W.
2. Compute between-class scatter S_B.
3. Solve: S_W⁻¹ S_B v = λv.
4. Select top-k eigenvectors.
5. Project data onto them.

**Key properties:** Supervised (needs labels). Max components = C−1 (C = classes). Better than PCA for classification tasks.

---

### C. t-SNE
**File:** [`tsne.py`](tsne.py)

**What it is:** Non-linear, unsupervised. Designed specifically for 2D/3D visualisation.

**How it works:**
1. Compute pairwise similarities in high-D using a Gaussian kernel.
2. Initialise points randomly in 2D.
3. Compute similarities in 2D using a Student t-distribution (heavier tails prevent crowding).
4. Minimise KL divergence between the two distributions via gradient descent.

**Key properties:** Excellent at preserving local clusters. Global structure unreliable. Non-deterministic. Perplexity controls local/global balance.

---

### D. UMAP
**File:** [`umap_reduction.py`](umap_reduction.py)

**What it is:** Non-linear, unsupervised. Faster than t-SNE, preserves both local and global structure.

**How it works:**
1. Build a fuzzy k-nearest-neighbour graph in high-D space.
2. Initialise a low-D layout.
3. Optimise layout via stochastic gradient descent to match the topology.

**Key properties:** Faster than t-SNE. Preserves global structure better. Supports `.transform()` on new points. Deterministic with `random_state`.

---

### E. Autoencoder
**File:** [`autoencoder.py`](autoencoder.py)

**What it is:** Unsupervised neural network trained to reconstruct its input through a bottleneck layer, forcing a compressed representation.

**Architecture:**
```
Input (64) → Encoder → Latent (16) → Decoder → Output (64) ≈ Input
```

**How it works:**
1. Encoder compresses input to latent vector z.
2. Decoder reconstructs input from z.
3. Train by minimising reconstruction loss: L = ||x − x̂||².
4. Use encoder alone for dimensionality reduction.

**Key properties:** Learns non-linear compression. More powerful than PCA for complex data. Variants: Sparse AE, Denoising AE, Variational AE.

---

### F. ICA — Independent Component Analysis
**File:** [`ica.py`](ica.py)

**What it is:** Separates a multivariate signal into statistically independent components. Classic problem: the Cocktail Party Problem (recovering individual voices from microphone mixtures).

**How it works:**
- Model: X = A · S (observed = mixing matrix × sources).
- ICA finds W = A⁻¹ so that S = W · X.
- FastICA maximises non-Gaussianity (negentropy) iteratively to recover the sources.

**Key properties:** Finds statistically independent components (stronger than PCA's uncorrelated). Uses higher-order statistics. Best for signal separation tasks.

---

## Running the Code

```bash
# 1. Clone
git clone <your-repo-url>
cd assignment-6-dimensionality-reduction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run any file individually
python feature_selection.py
python pca.py
python lda.py
python tsne.py
python umap_reduction.py
python autoencoder.py
python ica.py
```

All plots are saved automatically to `outputs/`.

---

## Summary Table

| Algorithm | File | Type | Supervision | Linear | Best Use Case |
|---|---|---|---|---|---|
| Feature Selection | `feature_selection.py` | Selection | Supervised | — | Interpretable feature ranking |
| PCA | `pca.py` | Extraction | Unsupervised | ✓ | General compression, noise removal |
| LDA | `lda.py` | Extraction | Supervised | ✓ | Classification preprocessing |
| t-SNE | `tsne.py` | Extraction | Unsupervised | ✗ | 2D/3D cluster visualisation |
| UMAP | `umap_reduction.py` | Extraction | Unsupervised | ✗ | Visualisation + faster than t-SNE |
| Autoencoder | `autoencoder.py` | Extraction | Unsupervised | ✗ | Non-linear compression |
| ICA | `ica.py` | Extraction | Unsupervised | ✓ | Signal separation |

---

*Assignment submitted as part of Machine Learning coursework.*
