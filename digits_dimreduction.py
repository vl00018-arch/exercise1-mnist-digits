"""
EXERCISE 1.2 - Dimensionality reduction on the digits dataset
DSCI 101 Final Exam

Each image is 8x8 = 64 pixels, so every image is one point in 64-dimensional
space. We cannot draw 64 dimensions, so we map the points down to 2 dimensions
and colour each point by its true digit.

Six UNSUPERVISED methods are used (the exam asks for at least four):
    PCA, t-SNE, Isomap, LLE, MDS, Spectral Embedding
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import (
    TSNE,
    Isomap,
    LocallyLinearEmbedding,
    MDS,
    SpectralEmbedding,
)

RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. Load and scale
# ---------------------------------------------------------------
digits = load_digits()
X, y = digits.data, digits.target
print(f"Original data: {X.shape[0]} images, {X.shape[1]} dimensions each")

# Scaling matters for distance-based methods. PCA on unscaled data is
# dominated by whichever pixels happen to have the largest variance.
X_scaled = StandardScaler().fit_transform(X)

# ---------------------------------------------------------------
# 2. Define the six methods
#    NOTE: none of them is given `y`. They are all unsupervised.
# ---------------------------------------------------------------
methods = {
    "PCA": PCA(
        n_components=2,              # keep 2 dimensions
        random_state=RANDOM_STATE,
    ),
    "t-SNE": TSNE(
        n_components=2,
        perplexity=30,               # ~how many neighbours each point considers
        learning_rate="auto",
        init="pca",                  # start from the PCA layout: more stable
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
    "Isomap": Isomap(
        n_components=2,
        n_neighbors=10,              # neighbours used to build the graph
    ),
    "LLE": LocallyLinearEmbedding(
        n_components=2,
        n_neighbors=12,
        method="standard",
        random_state=RANDOM_STATE,
    ),
    "MDS": MDS(
        n_components=2,
        n_init=1,                    # 1 restart (4 is the default and is slow)
        max_iter=120,
        normalized_stress="auto",
        random_state=RANDOM_STATE,
    ),
    "Spectral Embedding": SpectralEmbedding(
        n_components=2,
        n_neighbors=10,
        random_state=RANDOM_STATE,
    ),
}

# ---------------------------------------------------------------
# 3. Run every method, store the result, and plot it
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
embeddings = {}
timings = {}

for ax, (name, model) in zip(axes.ravel(), methods.items()):
    print(f"Running {name} ...", end=" ", flush=True)
    t0 = time.time()
    emb = model.fit_transform(X_scaled)
    elapsed = time.time() - t0

    embeddings[name] = emb
    timings[name] = elapsed
    print(f"done in {elapsed:.1f}s")

    scatter = ax.scatter(
        emb[:, 0], emb[:, 1],
        c=y,                         # colour = the true digit
        cmap="tab10", s=8, alpha=0.75,
    )
    ax.set_title(f"{name}  ({elapsed:.1f}s)", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])

cbar = fig.colorbar(scatter, ax=axes, ticks=range(10), shrink=0.8, pad=0.02)
cbar.set_label("true digit", fontsize=11)

fig.suptitle(
    "Digits dataset: 64 dimensions reduced to 2 by six unsupervised methods",
    fontsize=15,
)
fig.savefig("fig2_dimensionality_reduction.png", dpi=150, bbox_inches="tight")
print("\nSaved fig2_dimensionality_reduction.png")

# ---------------------------------------------------------------
# 4. How much variance does PCA actually keep?
# ---------------------------------------------------------------
pca_full = PCA().fit(X_scaled)
cum = np.cumsum(pca_full.explained_variance_ratio_)
print(f"\nPCA: the first 2 components keep {cum[1]*100:.1f}% of the variance")
print(f"PCA: {np.argmax(cum >= 0.95) + 1} components are needed to keep 95%")
print("--> that is exactly why the 2-D PCA picture looks blurry.")

# ---------------------------------------------------------------
# 5. TRUST BUT VERIFY - score how well separated the digits are
#    The silhouette score uses the true labels only to GRADE the layout,
#    never to build it. Higher = same-digit points sit together.
# ---------------------------------------------------------------
from sklearn.metrics import silhouette_score

print("\n" + "=" * 52)
print(f"{'Method':<22}{'Silhouette':>12}{'Time (s)':>12}")
print("=" * 52)

scores = {}
for name, emb in embeddings.items():
    scores[name] = silhouette_score(emb, y)
    print(f"{name:<22}{scores[name]:>12.4f}{timings[name]:>12.1f}")
print("=" * 52)

best = max(scores, key=scores.get)
worst = min(scores, key=scores.get)
print(f"\nBest separation : {best:<20} (silhouette {scores[best]:.4f})")
print(f"Worst separation: {worst:<20} (silhouette {scores[worst]:.4f})")

plt.close("all")