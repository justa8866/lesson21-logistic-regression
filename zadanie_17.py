"""Lekcja 21, zadanie 17: porównanie czterech klasyfikatorów."""

import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    models = {
        "LogisticRegression": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        "KNeighbors": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }

    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        y_pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "AUC": roc_auc_score(y_test, proba),
            "Czas [s]": elapsed,
        })

    table = pd.DataFrame(rows).sort_values(
        ["F1", "AUC", "Accuracy"], ascending=[False, False, False]
    ).reset_index(drop=True)
    table.insert(0, "Ranking", np.arange(1, len(table) + 1))
    print("ZADANIE 17 - PORÓWNANIE KLASYFIKATORÓW (BREAST CANCER)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nNajwyższy F1: {table.iloc[0]['Model']}.")
    print("Wnioski dotyczące zastosowań:")
    print("- LogisticRegression: szybka i łatwa do interpretacji baza porównawcza.")
    print("- DecisionTree: czytelne reguły, ale możliwe przeuczenie.")
    print("- RandomForest: zwykle stabilniejszy niż pojedyncze drzewo, ale mniej przejrzysty.")
    print("- KNeighbors: prosty model, wrażliwy na skalę cech i rozmiar danych.")
    print("Ranking opiera się na jednym podziale; dla wiarygodności użyj też CV.")

    names = table["Model"].tolist()
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, metric in enumerate(["Accuracy", "F1", "AUC"]):
        ax.bar(x + (i - 1) * width, table[metric], width, label=metric)
    ax.set_xticks(x, names, rotation=15)
    ax.set(ylim=(0, 1.05), ylabel="Wynik", title="Porównanie modeli - Breast Cancer")
    ax.legend()
    fig.tight_layout()
    fig.savefig("zadanie_17_modele.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
