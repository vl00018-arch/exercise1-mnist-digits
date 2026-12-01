# DSCI 101 Final — Exercise 1: MNIST Handwritten Digits

Vi Hoai Le Nguyen · DSCI 101-0001 · Fall 2026

## Files

| File | What it does |
|---|---|
| `digits_mlp.py` | 1.1 Replicability — digit recognition with an MLP neural network |
| `digits_dimreduction.py` | 1.2 — reduces 64 dimensions to 2 with six unsupervised methods |

## How to run

```
uv add scikit-learn matplotlib numpy pandas
uv run digits_mlp.py
uv run digits_dimreduction.py
```

## Results

- Average accuracy of MLPClassifier over 30 runs: **0.97**
- Dimensionality reduction methods used: PCA, t-SNE, Isomap, LLE, MDS, Spectral Embedding
- Best separation: t-SNE. Worst: MDS.
- The first 2 PCA components keep only 21.6% of the variance, which is why the PCA plot looks blurry.
