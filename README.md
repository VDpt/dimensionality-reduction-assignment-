# Assignment 6: Dimensionality Reduction

**Course:** Machine Learning — Chapter 4  
**Topic:** Dimensionality Reduction  
**Type:** Individual Assignment  

---

## 📋 Table of Contents

1. [What is Dimensionality Reduction?](#1-what-is-dimensionality-reduction)
2. [How It Works](#2-how-it-works)
3. [Feature Selection Techniques](#3-feature-selection-techniques)
4. [Feature Extraction Algorithms](#4-feature-extraction-algorithms)
   - [A. PCA — Principal Component Analysis](#a-pca)
   - [B. LDA — Linear Discriminant Analysis](#b-lda)
   - [C. t-SNE](#c-t-sne)
   - [D. UMAP](#d-umap)
   - [E. Autoencoder](#e-autoencoder)
   - [F. ICA — Independent Component Analysis](#f-ica)

---

## Repository Structure

```
assignment-6-dimensionality-reduction/
│
├── README.md                          ← This file (full written assignment)
├── dimensionality_reduction.ipynb     ← Main Jupyter Notebook with all code
├── requirements.txt                   ← Python dependencies
└── images/                            ← Generated plots (auto-created by notebook)
```

---

## 1. What is Dimensionality Reduction?

Dimensionality Reduction is a technique — used in both unsupervised and supervised machine learning — that reduces the number of features (variables/attributes) in a dataset while retaining as much important information as possible.

A dataset with many features is called **high-dimensional**. High-dimensional data introduces several problems collectively called the **Curse of Dimensionality**:

| Problem | Description |
|---|---|
| Computational cost | More features → slower training |
| Overfitting | Models memorise noise in irrelevant features |
| Sparsity | Data points become far apart; distance metrics lose meaning |
| Visualisation | Humans cannot visualise more than 3 dimensions |
| Storage | More features → more memory |

Dimensionality Reduction solves these problems by transforming a dataset from high-dimensional space into a lower-dimensional space that still captures the essential structure of the data.

**Two main approaches:**

- **Feature Selection** — Selects a subset of the original features and discards the rest.  
- **Feature Extraction** — Creates new features (combinations/transformations) that are more compact and informative.

---

## 2. How It Works

The core idea is to find a **lower-dimensional representation** of the data that preserves the most important properties.

### General Pipeline

```
Raw Data (n features)
      ↓
  Apply Reduction Method
      ↓
Reduced Data (k features, where k << n)
      ↓
  Train ML Model / Visualise
```

### Key Concepts

**Variance:** How spread out data is across a dimension. High-variance dimensions carry more information.

**Covariance Matrix:** Captures how features relate to each other. Used by PCA and LDA to find directions of maximum spread.

**Manifold Hypothesis:** High-dimensional real-world data (images, text, audio) often lies on a lower-dimensional manifold embedded in the high-dimensional space. Reduction algorithms find this manifold.

**Information Loss vs. Compression Trade-off:** Reducing dimensions always discards *some* information. The goal is to discard noise and redundancy while keeping signal.

### Decision Criteria

| Goal | Preferred Method |
|---|---|
| Maximum variance | PCA |
| Class separability | LDA |
| 2D/3D visualisation | t-SNE, UMAP |
| Non-linear patterns | Autoencoder, UMAP |
| Signal separation | ICA |
| Interpretability | Feature Selection |

---

## 3. Feature Selection Techniques

Feature Selection keeps a subset of the **original features** without transforming them. This keeps interpretability — you can still see which raw features matter.

### 3.1 Filter Methods

Evaluate each feature **independently** of the model using statistical scores.

| Technique | Measure | Use Case |
|---|---|---|
| Variance Threshold | Removes low-variance features | Removes constant or near-constant columns |
| Pearson Correlation | Linear correlation with target | Regression tasks |
| Chi-Squared Test | Dependency between categorical features and target | Classification with categorical features |
| ANOVA F-test | Variance between class means | Classification with continuous features |
| Mutual Information | Non-linear dependency | Both classification and regression |

**Example — Variance Threshold:**
```python
from sklearn.feature_selection import VarianceThreshold
selector = VarianceThreshold(threshold=0.1)
X_reduced = selector.fit_transform(X)
```
Features with variance below 0.1 are removed — they add near-zero information.

**Example — Chi-Squared:**
```python
from sklearn.feature_selection import SelectKBest, chi2
selector = SelectKBest(chi2, k=5)
X_reduced = selector.fit_transform(X, y)
```
Selects the 5 features most statistically dependent on the target label.

---

### 3.2 Wrapper Methods

Evaluate **subsets of features** by actually training a model and measuring performance. Computationally expensive but more accurate.

| Technique | How |
|---|---|
| Forward Selection | Start empty, add one best feature at a time |
| Backward Elimination | Start with all features, remove worst one at a time |
| Recursive Feature Elimination (RFE) | Train model, rank features by importance, prune weakest |

**Example — RFE with Logistic Regression:**
```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
rfe = RFE(model, n_features_to_select=5)
rfe.fit(X_train, y_train)
selected_features = X.columns[rfe.support_]
```

---

### 3.3 Embedded Methods

Feature selection happens **during model training**. The model learns which features matter as part of its optimisation.

| Technique | Mechanism |
|---|---|
| L1 Regularisation (Lasso) | Pushes coefficients of irrelevant features to exactly zero |
| Tree-based Importance | Decision trees assign importance based on how much each feature reduces impurity |
| ElasticNet | Combines L1 and L2 penalties |

**Example — Lasso for Feature Selection:**
```python
from sklearn.linear_model import Lasso
model = Lasso(alpha=0.01)
model.fit(X_train, y_train)
# Features with non-zero coefficients are selected
important = X.columns[model.coef_ != 0]
```

**Example — Random Forest Feature Importance:**
```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).plot(kind='bar')
```

---

### Comparison of Feature Selection Methods

| Method | Speed | Considers Interactions | Model-Independent | Overfitting Risk |
|---|---|---|---|---|
| Filter | Fast | ✗ | ✓ | Low |
| Wrapper | Slow | ✓ | ✓ | Medium |
| Embedded | Medium | Partial | ✗ | Low |

---

## 4. Feature Extraction Algorithms

Unlike Feature Selection, Feature Extraction **creates new features** by transforming the original ones. The new features are combinations (linear or non-linear) of the originals.

---

### A. PCA

See notebook Section A for full Python demonstration.

**What it is:** Principal Component Analysis finds new orthogonal axes (principal components) that maximise the variance of the projected data.

**How it works:**
1. Standardise the data (zero mean, unit variance).
2. Compute the covariance matrix of the features.
3. Perform eigendecomposition to find eigenvectors (directions) and eigenvalues (variance explained).
4. Sort eigenvectors by their eigenvalues (descending).
5. Project data onto the top-k eigenvectors.

**Key property:** Components are orthogonal (uncorrelated) and ordered by the amount of variance they explain.

---

### B. LDA

See notebook Section B for full Python demonstration.

**What it is:** Linear Discriminant Analysis finds a projection that maximises the ratio of between-class variance to within-class variance. It is supervised (requires class labels).

**How it works:**
1. Compute the within-class scatter matrix **S_W**.
2. Compute the between-class scatter matrix **S_B**.
3. Solve the generalised eigenvalue problem: **S_W⁻¹ S_B v = λv**.
4. Select top-k eigenvectors as discriminant axes.
5. Project data onto these axes.

**Key property:** Maximum number of components = (number of classes − 1).

---

### C. t-SNE

See notebook Section C for full Python demonstration.

**What it is:** t-distributed Stochastic Neighbour Embedding is a non-linear technique primarily used for 2D/3D visualisation of high-dimensional data.

**How it works:**
1. Compute pairwise similarities between points in high-dimensional space using a Gaussian distribution.
2. Initialise points randomly in 2D space.
3. Compute pairwise similarities in 2D space using a t-distribution (heavier tails prevent crowding).
4. Minimise the KL divergence between the two distributions using gradient descent.

**Key property:** Preserves local structure (nearby points stay close). Global structure is not reliably preserved.

---

### D. UMAP

See notebook Section D for full Python demonstration.

**What it is:** Uniform Manifold Approximation and Projection is a modern non-linear reduction technique that is faster than t-SNE and better preserves global structure.

**How it works:**
1. Constructs a weighted k-nearest-neighbour graph in high-dimensional space.
2. Converts it to a fuzzy topological representation.
3. Optimises a low-dimensional layout to match this topology using stochastic gradient descent.

**Key property:** Preserves both local and some global structure. Much faster than t-SNE on large datasets.

---

### E. Autoencoder

See notebook Section E for full Python demonstration.

**What it is:** An Autoencoder is a neural network trained to reconstruct its input, with a bottleneck (encoding) layer that forces the network to learn a compressed representation.

**Architecture:**
```
Input → [Encoder] → Latent Space (bottleneck) → [Decoder] → Reconstructed Input
```

**How it works:**
1. Encoder compresses input into a low-dimensional latent vector.
2. Decoder reconstructs the original input from the latent vector.
3. Trained by minimising reconstruction loss (MSE or binary cross-entropy).
4. After training, the encoder alone is used for dimensionality reduction.

**Key property:** Learns non-linear, task-specific compression. More powerful than PCA for complex data.

---

### F. ICA

See notebook Section F for full Python demonstration.

**What it is:** Independent Component Analysis separates a multivariate signal into statistically independent components. Classic application: the **Cocktail Party Problem** (separating mixed audio signals).

**How it works:**
1. Assumes observed data is a linear mixture of independent source signals.
2. Uses higher-order statistics (non-Gaussianity) to find a de-mixing matrix.
3. FastICA iteratively maximises non-Gaussianity (negentropy) to recover independent components.

**Key property:** Unlike PCA (which finds uncorrelated components), ICA finds statistically **independent** components. Uncorrelated ≠ independent for non-Gaussian data.

---

## Running the Notebook

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd assignment-6-dimensionality-reduction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter notebook dimensionality_reduction.ipynb
```

---

## Dependencies

See `requirements.txt` for the full list. Core libraries: `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `tensorflow`, `umap-learn`.

---

*Assignment submitted as part of Machine Learning coursework.*
