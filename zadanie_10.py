"""Lekcja 21, zadanie 10: porównanie solverów regresji logistycznej."""

import time
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    results = []
    for solver in ["lbfgs", "liblinear", "saga"]:
        model = LogisticRegression(
            solver=solver, max_iter=3000, tol=1e-3, random_state=42
        )
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        results.append({
            "Solver": solver,
            "Czas [s]": seconds,
            "Accuracy": accuracy_score(y_test, model.predict(X_test)),
            "Iteracje": model.n_iter_[0],
        })

    table = pd.DataFrame(results).sort_values(["Accuracy", "Czas [s]"], ascending=[False, True])
    print("ZADANIE 10 - PORÓWNANIE SOLVERÓW (BREAST CANCER)")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    fastest = min(results, key=lambda row: row["Czas [s]"])
    best = max(results, key=lambda row: (row["Accuracy"], -row["Czas [s]"]))
    print(f"\nNajszybszy w tym uruchomieniu: {fastest['Solver']}")
    print(f"Najwyższa accuracy (przy remisie szybszy): {best['Solver']}")
    print("\nWnioski ogólne:")
    print("- lbfgs: dobry domyślny wybór dla niewielkich i średnich zbiorów.")
    print("- liblinear: szczególnie wygodny do klasyfikacji binarnej i małych zbiorów.")
    print("- saga: użyteczny przy dużych zbiorach oraz regularyzacji L1/elastic-net.")
    print("Czasy są zależne od sprzętu; warto wykonać kilka powtórzeń.")


if __name__ == "__main__":
    main()
