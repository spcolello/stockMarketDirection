"""
Plotting helpers for the stock ML project:
- Confusion matrix
- PCA explained variance
- Logistic regression coefficients
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Default directories (used by run_all_models.py)
RESULTS_DIR = "results"
FIGURES_DIR = "figures"


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_confusion_matrix(cm, class_names, title, filename):
    """
    Plot and save a confusion matrix.

    cm: 2x2 numpy array
    class_names: list like ["Down", "Up"]
    filename: file name within FIGURES_DIR
    """
    _ensure_dir(FIGURES_DIR)
    fig, ax = plt.subplots(figsize=(4, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix plot to {out_path}")


def plot_pca_variance(pca, filename="pca_explained_variance.png"):
    """
    Plot cumulative explained variance of a fitted PCA object.
    """
    _ensure_dir(FIGURES_DIR)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(cum_var) + 1), cum_var, marker="o")
    ax.axhline(0.95, color="red", linestyle="--", label="95% variance")
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA Explained Variance")
    ax.legend()
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved PCA variance plot to {out_path}")


def plot_logistic_coefficients(model, feature_names, title, filename):
    """
    Plot logistic regression coefficients as a horizontal bar chart.

    model: trained sklearn LogisticRegression
    feature_names: list of feature names (len must match coef length)
    """
    from sklearn.linear_model import LogisticRegression

    if not isinstance(model, LogisticRegression):
        print("plot_logistic_coefficients: model is not LogisticRegression, skipping.")
        return

    _ensure_dir(FIGURES_DIR)

    coefs = model.coef_[0]
    coef_df = list(zip(feature_names, coefs))
    # Sort by absolute value of coefficient
    coef_df.sort(key=lambda x: abs(x[1]), reverse=True)

    top_k = min(20, len(coef_df))
    top_features = coef_df[:top_k]

    names = [f[0] for f in top_features][::-1]
    values = [f[1] for f in top_features][::-1]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, values)
    ax.set_xlabel("Coefficient")
    ax.set_title(title)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved logistic coefficient plot to {out_path}")
