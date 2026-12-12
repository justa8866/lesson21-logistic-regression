"""Lekcja 21, zadanie 4: predykcja prawdopodobieństw dla Iris."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    iris = load_iris()
    mask = iris.target < 2
    X, y = iris.data[mask], iris.target[mask]
    indices = np.flatnonzero(mask)
    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        X, y, indices, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    print("ZADANIE 4 - PRAWDOPODOBIENSTWA")
    print("5 obserwacji najbliższych granicy P(klasa 1) = 0.5:")
    for i in np.argsort(abs(proba - 0.5))[:5]:
        print(f"Indeks Iris={idx_test[i]:3d}, P(1)={proba[i]:.5f}, klasa={y_test[i]}")
    uncertain = np.flatnonzero(np.abs(proba - 0.5) <= 0.1)
    print(f"Próbek z 0.4 <= P(1) <= 0.6: {len(uncertain)}")
    if len(uncertain) == 0:
        print("Brak próbek w tym przedziale - model jest dość pewny na zbiorze testowym.")

    fig, ax = plt.subplots(figsize=(8, 5))
    for c, name in [(0, "Prawdziwa klasa 0"), (1, "Prawdziwa klasa 1")]:
        ax.hist(proba[y_test == c], bins=np.linspace(0, 1, 21), alpha=0.65, label=name)
    ax.axvline(0.5, linestyle="--", color="black", label="Próg 0.5")
    ax.set(xlabel="P(klasa 1)", ylabel="Liczba obserwacji", title="Iris: rozkład prawdopodobieństw")
    ax.legend()
    fig.tight_layout()
    fig.savefig("zadanie_04_prawdopodobienstwa.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
