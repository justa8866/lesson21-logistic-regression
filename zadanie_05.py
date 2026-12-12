"""Lekcja 21, zadanie 5: krzywa ROC i AUC dla binarnego Iris."""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    iris = load_iris()
    mask = iris.target < 2
    X, y = iris.data[mask], iris.target[mask]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_value = roc_auc_score(y_test, proba)
    print(f"ZADANIE 5 - ROC, AUC = {auc_value:.4f}")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"Regresja logistyczna (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Losowy klasyfikator")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Krzywa ROC - Iris")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("zadanie_05_roc.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
