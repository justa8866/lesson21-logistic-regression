"""Lekcja 21, zadanie 9: próg decyzyjny maksymalizujący F1."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data = load_breast_cancer()
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42
    )  # 60% train, 20% validation, 20% test
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
    val_proba = model.predict_proba(X_val)[:, 1]

    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    scores = [f1_score(y_val, val_proba >= t, zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(scores))
    best_threshold = float(thresholds[best_idx])
    test_proba = model.predict_proba(X_test)[:, 1]
    test_f1 = f1_score(y_test, test_proba >= best_threshold, zero_division=0)
    baseline_f1 = f1_score(y_test, test_proba >= 0.5, zero_division=0)

    print("ZADANIE 9 - OPTYMALIZACJA PROGU")
    for threshold, score in zip(thresholds, scores):
        print(f"Próg={threshold:.2f} | F1 na validation={score:.4f}")
    print(f"\nNajlepszy próg z walidacji: {best_threshold:.2f} (F1={scores[best_idx]:.4f})")
    print(f"Test: F1 (próg optymalny) = {test_f1:.4f}")
    print(f"Test: F1 (próg domyślny 0.50) = {baseline_f1:.4f}")
    print("Próg wybieramy na validation, a nie na test - unikamy wycieku informacji.")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, scores, "o-", label="F1 na zbiorze walidacyjnym")
    ax.axvline(best_threshold, linestyle="--", color="red", label=f"Najlepszy próg: {best_threshold:.2f}")
    ax.set(xlabel="Próg decyzyjny", ylabel="F1-score", title="Breast Cancer - wpływ progu na F1")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("zadanie_09_prog_f1.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
