import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

from data.data_utils import load_and_prepare, CSV_PATH


def main():
    # Load and prepare data (scaled)
    X_train, y_train, X_val, y_val, X_test, y_test, feature_names = load_and_prepare(CSV_PATH)

    best_k = None
    best_val_acc = -1.0

    for k in [3, 5, 7, 11]:
        temp = KNeighborsClassifier(n_neighbors=k)
        temp.fit(X_train, y_train)
        val_pred = temp.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)
        print(f"k={k}: val accuracy = {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_k = k

    print(f"\nBest k selected: {best_k} (val acc={best_val_acc:.4f})")

    # Retrain on train + val with best k
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])

    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train_full, y_train_full)

    # Evaluate on test
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    print("\n[KNN] Test performance")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
