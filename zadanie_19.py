"""Lekcja 21, zadanie 19: uproszczony SMOTE napisany w NumPy."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def manual_smote(
    X_min: np.ndarray, k: int = 5, *, n_synthetic: int, rng: np.random.Generator
) -> np.ndarray:
    """Generuje nowe punkty między przykładami mniejszości i k sąsiadami.

    Funkcja używa tylko NumPy: odległości euklidesowe, argsort i interpolacja.
    """
    X_min = np.asarray(X_min, dtype=float)
    if X_min.ndim != 2 or len(X_min) < 2:
        raise ValueError("Potrzeba co najmniej dwóch przykładów klasy mniejszościowej.")
    if k < 1 or n_synthetic < 0:
        raise ValueError("k musi być >= 1, n_synthetic musi być >= 0.")
    if n_synthetic == 0:
        return np.empty((0, X_min.shape[1]))

    distances = np.linalg.norm(X_min[:, None, :] - X_min[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)  # nie uznajemy punktu za własnego sąsiada
    neighbors = np.argsort(distances, axis=1)[:, :min(k, len(X_min) - 1)]

    base_idx = rng.integers(0, len(X_min), size=n_synthetic)
    neighbor_choice = rng.integers(0, neighbors.shape[1], size=n_synthetic)
    neighbor_idx = neighbors[base_idx, neighbor_choice]
    alpha = rng.random((n_synthetic, 1))
    return X_min[base_idx] + alpha * (X_min[neighbor_idx] - X_min[base_idx])


def evaluate(X_train, y_train, X_test, y_test):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "F1": f1_score(y_test, pred, pos_label=1, zero_division=0),
        "Precision": precision_score(y_test, pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_test, pred, pos_label=1, zero_division=0),
    }


def main() -> None:
    X, y = make_classification(
        n_samples=1000, n_features=2, n_informative=2, n_redundant=0,
        n_clusters_per_class=1, weights=[0.99, 0.01], flip_y=0,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    majority = X_train[y_train == 0]
    minority = X_train[y_train == 1]
    n_synthetic = len(majority) - len(minority)
    rng = np.random.default_rng(42)

    # Strategia 1: oryginalny zbiór niezbalansowany.
    original_X, original_y = X_train, y_train
    # Strategia 2: losowe duplikowanie mniejszości TYLKO na train.
    random_extra = minority[rng.integers(0, len(minority), size=n_synthetic)]
    random_X = np.vstack([original_X, random_extra])
    random_y = np.r_[original_y, np.ones(n_synthetic, dtype=int)]
    # Strategia 3: syntetyczne punkty między sąsiadami TYLKO na train.
    generated = manual_smote(minority, k=5, n_synthetic=n_synthetic, rng=rng)
    smote_X = np.vstack([original_X, generated])
    smote_y = np.r_[original_y, np.ones(n_synthetic, dtype=int)]

    variants = {
        "Bez oversampling": (original_X, original_y),
        "Random oversampling": (random_X, random_y),
        "Ręczny SMOTE": (smote_X, smote_y),
    }
    rows = []
    for name, (X_variant, y_variant) in variants.items():
        metrics = evaluate(X_variant, y_variant, X_test, y_test)
        rows.append({"Strategia": name, **metrics})

    table = pd.DataFrame(rows)
    print("ZADANIE 19 - RĘCZNY SMOTE (99:1)")
    print(f"Przed balansowaniem train: klasa 0={len(majority)}, klasa 1={len(minority)}")
    print(f"Wygenerowano {n_synthetic} próbek, test zawiera {(y_test == 1).sum()} pozytywnych.")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nWNIOSKI")
    print("Random oversampling powiela punkty; SMOTE interpoluje między sąsiadami.")
    print("SMOTE może poprawiać generalizację, lecz nie gwarantuje wyższego F1.")
    print("Przy zaledwie kilku pozytywnych w teście wyniki są bardzo niestabilne.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for ax, (name, (X_variant, y_variant)) in zip(axes, variants.items()):
        ax.scatter(X_variant[y_variant == 0, 0], X_variant[y_variant == 0, 1],
                   s=9, alpha=0.35, label="Klasa 0")
        ax.scatter(X_variant[y_variant == 1, 0], X_variant[y_variant == 1, 1],
                   s=13, alpha=0.45, label="Klasa 1")
        ax.set(title=name, xlabel="Cecha 1 po standaryzacji")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Cecha 2 po standaryzacji")
    axes[-1].legend(loc="best")
    fig.suptitle("Klasa mniejszościowa: oryginał vs duplikaty vs SMOTE")
    fig.tight_layout()
    fig.savefig("zadanie_19_smote.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
