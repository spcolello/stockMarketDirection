import os
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from data.data_utils import load_and_prepare, CSV_PATH
from plots import (
    FIGURES_DIR,
    RESULTS_DIR,
    plot_confusion_matrix,
    plot_pca_variance,
    plot_logistic_coefficients,
)


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def evaluate_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test,
                   tune_type=None):
    """
    Generic model evaluation with simple hyperparameter tuning.

    tune_type:
        - "logreg": tune C
        - "knn": tune k
        - None: no tuning
    """
    if tune_type == "knn":
        best_k = None
        best_val_acc = -np.inf
        for k in [3, 5, 7, 11]:
            temp = KNeighborsClassifier(n_neighbors=k)
            temp.fit(X_train, y_train)
            val_pred = temp.predict(X_val)
            val_acc = accuracy_score(y_val, val_pred)
            print(f"[{name}] k={k}: val accuracy = {val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_k = k
        print(f"[{name}] Best k={best_k} (val acc={best_val_acc:.4f})")
        model = KNeighborsClassifier(n_neighbors=best_k)
        X_train_full = np.vstack([X_train, X_val])
        y_train_full = np.concatenate([y_train, y_val])
        model.fit(X_train_full, y_train_full)

    elif tune_type == "logreg":
        best_C = None
        best_val_acc = -np.inf
        for C in [0.01, 0.1, 1.0, 10.0]:
            temp = LogisticRegression(C=C, max_iter=1000)
            temp.fit(X_train, y_train)
            val_pred = temp.predict(X_val)
            val_acc = accuracy_score(y_val, val_pred)
            print(f"[{name}] C={C}: val accuracy = {val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_C = C
        print(f"[{name}] Best C={best_C} (val acc={best_val_acc:.4f})")
        model = LogisticRegression(C=best_C, max_iter=1000)
        X_train_full = np.vstack([X_train, X_val])
        y_train_full = np.concatenate([y_train, y_val])
        model.fit(X_train_full, y_train_full)

    else:
        # No tuning (e.g., GaussianNB)
        model.fit(X_train, y_train)

    # Evaluate on test
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n[{name}] Test performance")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(y_test, y_pred, digits=4))

    metrics = {
        "model": name,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    return model, metrics, cm


def main():
    ensure_dirs()

    # 1. Load and scale data once
    (X_train, y_train,
     X_val, y_val,
     X_test, y_test,
     feature_names) = load_and_prepare(CSV_PATH)

    # 2. Fit PCA on training data and transform
    print("\n=== Fitting PCA on training data ===")
    pca_full = PCA()
    pca_full.fit(X_train)

    # Plot explained variance curve
    plot_pca_variance(pca_full, filename="pca_explained_variance.png")

    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    # Select number of components to reach 95% variance
    n_components = np.searchsorted(cum_var, 0.95) + 1
    total_var = cum_var[n_components - 1]

    print(f"PCA: selected {n_components} components explaining "
          f"{total_var * 100:.2f}% variance.")

    pca = PCA(n_components=n_components)
    pca.fit(X_train)
    X_train_pca = pca.transform(X_train)
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test)

    # 3. Define models
    results = []
    cms = {}

    # --- Non-PCA models ---
    print("\n=== Training NON-PCA models ===")

    # Logistic Regression
    logreg = LogisticRegression()
    logreg, metrics, cm = evaluate_model(
        "Logistic Regression",
        logreg,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        tune_type="logreg",
    )
    metrics["pca"] = False
    metrics["n_components"] = None
    results.append(metrics)
    cms["Logistic Regression"] = cm
    # Logistic coefficient plot (original feature space)
    plot_logistic_coefficients(
        logreg,
        feature_names,
        title="Logistic Regression Coefficients (No PCA)",
        filename="logreg_coefs_no_pca.png",
    )

    # KNN
    knn = KNeighborsClassifier()
    knn, metrics, cm = evaluate_model(
        "KNN",
        knn,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        tune_type="knn",
    )
    metrics["pca"] = False
    metrics["n_components"] = None
    results.append(metrics)
    cms["KNN"] = cm

    # Gaussian NB
    gnb = GaussianNB()
    gnb, metrics, cm = evaluate_model(
        "Gaussian NB",
        gnb,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        tune_type=None,
    )
    metrics["pca"] = False
    metrics["n_components"] = None
    results.append(metrics)
    cms["Gaussian NB"] = cm

    # --- PCA models ---
    print("\n=== Training PCA models ===")

    # Logistic Regression (PCA)
    logreg_pca = LogisticRegression()
    logreg_pca, metrics, cm = evaluate_model(
        "Logistic Regression (PCA)",
        logreg_pca,
        X_train_pca, y_train,
        X_val_pca, y_val,
        X_test_pca, y_test,
        tune_type="logreg",
    )
    metrics["pca"] = True
    metrics["n_components"] = n_components
    results.append(metrics)
    cms["Logistic Regression (PCA)"] = cm
    # Coefficients in PCA space
    pca_feature_names = [f"PC{i+1}" for i in range(n_components)]
    plot_logistic_coefficients(
        logreg_pca,
        pca_feature_names,
        title="Logistic Regression Coefficients (PCA space)",
        filename="logreg_coefs_pca.png",
    )

    # KNN (PCA)
    knn_pca = KNeighborsClassifier()
    knn_pca, metrics, cm = evaluate_model(
        "KNN (PCA)",
        knn_pca,
        X_train_pca, y_train,
        X_val_pca, y_val,
        X_test_pca, y_test,
        tune_type="knn",
    )
    metrics["pca"] = True
    metrics["n_components"] = n_components
    results.append(metrics)
    cms["KNN (PCA)"] = cm

    # Gaussian NB (PCA)
    gnb_pca = GaussianNB()
    gnb_pca, metrics, cm = evaluate_model(
        "Gaussian NB (PCA)",
        gnb_pca,
        X_train_pca, y_train,
        X_val_pca, y_val,
        X_test_pca, y_test,
        tune_type=None,
    )
    metrics["pca"] = True
    metrics["n_components"] = n_components
    results.append(metrics)
    cms["Gaussian NB (PCA)"] = cm

    # 4. Plot confusion matrices for all models
    class_names = ["Down", "Up"]
    for name, cm in cms.items():
        fname = f"cm_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png"
        plot_confusion_matrix(
            cm,
            class_names=class_names,
            title=f"Confusion Matrix - {name}",
            filename=fname,
        )

    # 5. Save results summary
    df_results = pd.DataFrame(results)
    csv_path = os.path.join(RESULTS_DIR, "results_all_models.csv")
    df_results.to_csv(csv_path, index=False)
    print("\n=== Summary of all models ===")
    print(df_results)
    print(f"\nSaved summary to {csv_path}")


if __name__ == "__main__":
    main()
