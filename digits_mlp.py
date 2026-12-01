"""
EXERCISE 1.1 - Replicability: digit recognition with a neural network
DSCI 101 Final Exam

Source replicated:
https://python-course.eu/machine-learning/neural-network-digits-dataset.php
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------
digits = load_digits()
X = digits.data          # (1797, 64)  -> each row is an 8x8 image flattened
y = digits.target        # (1797,)     -> the true digit 0-9

print("Shape of the data  :", X.shape)
print("Shape of the labels:", y.shape)
print("Pixel value range  :", X.min(), "to", X.max())
print("Classes            :", np.unique(y))

# ---------------------------------------------------------------
# 2. Look at a few images (proof the data is what we think it is)
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 5, figsize=(8, 3.5))
for ax, image, label in zip(axes.ravel(), digits.images, digits.target):
    ax.imshow(image, cmap="gray_r", interpolation="nearest")
    ax.set_title(f"label: {label}", fontsize=9)
    ax.axis("off")
fig.suptitle("Ten samples from the digits dataset (8x8 pixels each)")
fig.tight_layout()
fig.savefig("fig1_sample_digits.png", dpi=150)
print("\nSaved fig1_sample_digits.png")

# ---------------------------------------------------------------
# 3. Split into training and test sets
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\nTraining samples: {len(X_train)}   Test samples: {len(X_test)}")

# ---------------------------------------------------------------
# 4. Train ONE network and inspect it
# ---------------------------------------------------------------
mlp = MLPClassifier(
    hidden_layer_sizes=(100,),   # one hidden layer of 100 neurons
    activation="relu",           # rectified linear unit
    solver="adam",               # stochastic gradient-based optimiser
    alpha=1e-4,                  # L2 regularisation strength
    learning_rate_init=0.001,    # step size at the start
    max_iter=500,                # max passes over the training data
    random_state=RANDOM_STATE,
)
mlp.fit(X_train, y_train)

y_pred = mlp.predict(X_test)
single_accuracy = accuracy_score(y_test, y_pred)

print(f"\nSingle-run test accuracy: {single_accuracy:.4f}")
print(f"Iterations actually used: {mlp.n_iter_}")
print(f"Final training loss     : {mlp.loss_:.6f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=3))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------------------
# 5. Run it 30 times and average  <-- the exam asks for this number
# ---------------------------------------------------------------
print("\nRunning the classifier 30 times with different random seeds...")
scores = []
for run in range(30):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=run)
    clf = MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=500,
        random_state=run,
    )
    clf.fit(Xtr, ytr)
    s = accuracy_score(yte, clf.predict(Xte))
    scores.append(s)
    print(f"  run {run+1:2d}: {s:.4f}")

scores = np.array(scores)
print("\n" + "=" * 46)
print(f"AVERAGE ACCURACY over 30 runs : {scores.mean():.4f}")
print(f"Standard deviation            : {scores.std(ddof=1):.4f}")
print(f"Minimum / Maximum             : {scores.min():.4f} / {scores.max():.4f}")
print("=" * 46)

# ---------------------------------------------------------------
# 6. TRUST BUT VERIFY - check the accuracy by hand
# ---------------------------------------------------------------
manual = np.sum(y_pred == y_test) / len(y_test)
print(f"\nVerification: sklearn accuracy_score = {single_accuracy:.6f}")
print(f"              counted by hand         = {manual:.6f}")
print(f"              identical               = {np.isclose(manual, single_accuracy)}")

plt.close("all")