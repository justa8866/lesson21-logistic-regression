"""Lekcja 21, zadanie 16: StratifiedKFold oraz cross_val_score/cross_validate."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data = load_breast_cancer()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = Pipeline([
        ("scaler", StandardScaler()),  # fit odbywa się osobno w każdym foldzie
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1"}
    cv_scores = cross_validate(model, data.data, data.target, cv=cv, scoring=scoring)
    accuracy_only = cross_val_score(model, data.data, data.target, cv=cv, scoring="accuracy")
    assert np.allclose(accuracy_only, cv_scores["test_accuracy"])

    table = pd.DataFrame([
        {
            "Metryka": name,
            "Średnia": np.mean(cv_scores[f"test_{name}"]),
            "Std": np.std(cv_scores[f"test_{name}"]),
            "Wynik (mean ± std)": f"{np.mean(cv_scores[f'test_{name}']):.4f} ± "
                                   f"{np.std(cv_scores[f'test_{name}']):.4f}",
        }
        for name in scoring
    ])
    print("ZADANIE 16 - 5-FOLD STRATIFIED CROSS-VALIDATION")
    print(table[["Metryka", "Wynik (mean ± std)"]].to_string(index=False))
    print("\nAccuracy z cross_val_score:", np.round(accuracy_only, 4))
    print("Scaling jest wewnątrz Pipeline i nie powoduje data leakage.")

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(scoring)
    ax.boxplot([cv_scores[f"test_{name}"] for name in names], tick_labels=names)
    ax.set(xlabel="Metryka", ylabel="Wynik", title="Breast Cancer - rozkład metryk z 5-fold CV")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("zadanie_16_cross_validation.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
