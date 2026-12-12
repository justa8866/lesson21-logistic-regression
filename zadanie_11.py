"""Lekcja 21, zadanie 11: niezbalansowany dataset 90:10 i trzy strategie."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def evaluate(X_train, y_train, X_test, y_test, class_weight=None):
    model = LogisticRegression(
        max_iter=1000, class_weight=class_weight, random_state=42
    ).fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "F1": f1_score(y_test, pred, pos_label=1, zero_division=0),
        "Precision": precision_score(y_test, pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_test, pred, pos_label=1, zero_division=0),
    }


def main() -> None:
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=10, n_redundant=5,
        weights=[0.90, 0.10], random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    results = {
        "Bez korekcji": evaluate(X_train, y_train, X_test, y_test),
        "Wagi balanced": evaluate(X_train, y_train, X_test, y_test, class_weight="balanced"),
    }
    # Undersampling stosujemy WYŁĄCZNIE do treningu (zbiór testowy bez zmian).
    rng = np.random.default_rng(42)
    majority = np.flatnonzero(y_train == 0)
    minority = np.flatnonzero(y_train == 1)
    selected_majority = rng.choice(majority, size=len(minority), replace=False)
    selected = np.concatenate([selected_majority, minority])
    results["Undersampling"] = evaluate(X_train[selected], y_train[selected], X_test, y_test)

    print("ZADANIE 11 - STRATEGIE DLA 90:10")
    print(f"Liczebności pełnego zbioru: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"{'Strategia':<17} {'F1':>9} {'Precision':>11} {'Recall':>9}")
    for name, metrics in results.items():
        print(f"{name:<17} {metrics['F1']:9.4f} {metrics['Precision']:11.4f} {metrics['Recall']:9.4f}")
    winner = max(results, key=lambda name: results[name]["F1"])
    print(f"\nNajwyższy F1 klasy 1 w tej próbie: {winner}.")
    print("Wagi klas i undersampling mogą poprawić recall kosztem precision.")
    print("Accuracy nie jest tu dobrym jedynym kryterium - ważna jest klasa mniejszościowa.")

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = list(results)
    vals = [results[name]["F1"] for name in labels]
    bars = ax.bar(labels, vals)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(ylim=(0, 1.05), ylabel="F1 klasy 1", title="90:10 - porównanie strategii")
    fig.tight_layout()
    fig.savefig("zadanie_11_imbalance.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
