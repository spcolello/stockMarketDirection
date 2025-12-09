import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from data.data_utils import load_and_prepare, CSV_PATH


def apply_pca(X_train, X_val, X_test, var_threshold=0.95):
    pca = PCA()
    pca.fit(X_train)

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.searchsorted(cum_var, var_threshold) + 1
    total_var = cum_var[n_components - 1]

    print(f"PCA: selected {n_components} components "
          f"to explain {total_var * 100:.2f}% variance.")

    pca_final = PCA(n_components=n_components)
    pca_final.fit(X_train)

    X_train_pca = pca_final.transform(X_train)
    X_val_pca = pca_final.transform(X_val)
    X_test_pca = pca_final.transform(X_test)

    return X_train_pca, X_val_pca, X_test_pca, pca_final, n_components, total_var


def main():
    # 1. Load scaled data
    X_train, y_train, X_val, y_val, X_test, y_test, feature_names = load_and_prepare(CSV_PATH)

    # 2. Apply PCA
    X_train_pca, X_val_pca, X_test_pca, pca_model, n_components, total_var = apply_pca(
        X_train, X_val, X_test, var_threshold=0.95
    )

    # 3. Hyperparameter search over k (on PCA features)
    best_k = None
    best_val_acc = -1.0

    for k in [3, 5, 7, 11]:
        temp = KNeighborsClassifier(n_neighbors=k)
        temp.fit(X_train_pca, y_train)
        val_pred = temp.predict(X_val_pca)
        val_acc = accuracy_score(y_val, val_pred)
        print(f"k={k}: val accuracy = {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_k = k

    print(f"\n[KNN (PCA)] Best k selected: {best_k} (val acc={best_val_acc:.4f})")

    # 4. Retrain on train + val PCA features
    X_train_full = np.vstack([X_train_pca, X_val_pca])
    y_train_full = np.concatenate([y_train, y_val])

    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train_full, y_train_full)

    # 5. Evaluate on test
    y_pred = model.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    print("\n[KNN with PCA] Test performance")
    print(f"PCA components: {n_components} "
          f"(explained variance: {total_var * 100:.2f}%)")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
