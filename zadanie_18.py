"""Lekcja 21, zadanie 18: krzywe uczenia i diagnoza bias/variance."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data = load_breast_cancer()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    sizes, train_scores, val_scores = learning_curve(
        model, data.data, data.target,
        train_sizes=np.linspace(0.2, 1.0, 5),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy", n_jobs=1, shuffle=True, random_state=42,
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    print("ZADANIE 18 - LEARNING CURVES (BREAST CANCER)")
    for n, tr, va in zip(sizes, train_mean, val_mean):
        print(f"Próbek treningowych={n:3d} | train={tr:.4f} | validation={va:.4f}")
    gap = float(train_mean[-1] - val_mean[-1])
    print(f"\nKońcowa różnica train - validation: {gap:.4f}")
    if gap > 0.05:
        print("Możliwy problem wysokiej wariancji (overfitting): duża luka między krzywymi.")
    elif train_mean[-1] < 0.85 and val_mean[-1] < 0.85:
        print("Możliwy problem wysokiego bias (underfitting): obie krzywe na niskim poziomie.")
    else:
        print("Brak wyraźnego problemu bias/variance na podstawie tych krzywych.")
    print("Interpretacja jest heurystyczna; zależy też od poziomu trudności danych.")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, train_mean, "o-", label="Train accuracy")
    ax.plot(sizes, val_mean, "o-", label="CV validation accuracy")
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)
    ax.set(xlabel="Liczba próbek treningowych", ylabel="Accuracy", title="Breast Cancer - learning curves")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("zadanie_18_learning_curves.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
