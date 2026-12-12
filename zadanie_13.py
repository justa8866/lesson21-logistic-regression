"""Lekcja 21, zadanie 13: precision-recall trade-off na danych 95:5."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def scores_at_threshold(y_true, proba, threshold):
    prediction = proba >= threshold
    return (
        precision_score(y_true, prediction, zero_division=0),
        recall_score(y_true, prediction, zero_division=0),
        f1_score(y_true, prediction, zero_division=0),
    )


def main() -> None:
    X, y = make_classification(
        n_samples=2500, n_features=20, n_informative=10, n_redundant=5,
        weights=[0.95, 0.05], random_state=42
    )
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
    proba = model.predict_proba(X_val)[:, 1]

    thresholds = np.round(np.arange(0.1, 0.901, 0.05), 2)
    metrics = np.array([scores_at_threshold(y_val, proba, t) for t in thresholds])
    precision, recall, f1 = metrics.T
    best_idx = int(np.argmax(f1))
    candidates = np.flatnonzero(precision > 0.5)
    high_recall_idx = int(candidates[np.argmax(recall[candidates])]) if len(candidates) else None

    print("ZADANIE 13 - PRECISION VS RECALL (95:5)")
    print(f"{'Próg':>6} {'Precision':>11} {'Recall':>9} {'F1':>9}")
    for t, (p, r, f) in zip(thresholds, metrics):
        print(f"{t:6.2f} {p:11.4f} {r:9.4f} {f:9.4f}")
    best_threshold = float(thresholds[best_idx])
    print(f"\nNajlepszy balans F1: próg {best_threshold:.2f}, F1={f1[best_idx]:.4f}")
    if high_recall_idx is not None:
        t_recall = float(thresholds[high_recall_idx])
        print(
            f"Najwyższy recall przy precision > 0.5: próg={t_recall:.2f}, "
            f"precision={precision[high_recall_idx]:.4f}, recall={recall[high_recall_idx]:.4f}"
        )
    else:
        print("Żaden badany próg nie osiąga Precision > 0.5.")
    p_test, r_test, f_test = scores_at_threshold(
        y_test, model.predict_proba(X_test)[:, 1], best_threshold
    )
    print(f"Weryfikacja na test przy progu F1: P={p_test:.4f}, R={r_test:.4f}, F1={f_test:.4f}")
    print("Niższy próg zwykle zwiększa recall, ale może generować więcej false positives.")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, precision, "o-", label="Precision")
    ax.plot(thresholds, recall, "s-", label="Recall")
    ax.plot(thresholds, f1, "^-", label="F1")
    ax.axvline(best_threshold, linestyle="--", color="gray", label=f"Maks. F1: {best_threshold:.2f}")
    ax.set(xlabel="Próg decyzyjny", ylabel="Wartość metryki", ylim=(-0.03, 1.05))
    ax.set_title("95:5 - kompromis Precision i Recall")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("zadanie_13_precision_recall.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
