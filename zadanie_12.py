"""Lekcja 21, zadanie 12: Titanic - kodowanie danych i interpretacja wag.

Dane: plik titanic.csv obok skryptu lub adres URL podany w Lekcji 21.
Pierwsze pobranie z URL wymaga dostępu do internetu.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Sex", "Embarked"]


def read_titanic() -> pd.DataFrame:
    path = Path(__file__).with_name("titanic.csv")
    if path.exists():
        return pd.read_csv(path)
    try:
        return pd.read_csv(URL)
    except Exception as exc:
        raise RuntimeError(
            "Nie udało się pobrać Titanic. Pobierz titanic.csv z URL w kodzie "
            "i umieść go obok zadanie_12.py."
        ) from exc


def main() -> None:
    df = read_titanic()
    X, y = df[NUMERIC + CATEGORICAL], df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("missing", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("cat", Pipeline([
                ("missing", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(drop="first", handle_unknown="ignore")),
            ]), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    # Wypełnianie Age i kodowanie Sex/Embarked uczymy tylko na danych train.
    pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print("ZADANIE 12 - TITANIC")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred, target_names=["Nie przeżył", "Przeżył"]))

    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipe.named_steps["model"].coef_[0]
    table = pd.DataFrame({
        "Cecha": names,
        "Współczynnik": coefficients,
        "Odds ratio": np.exp(coefficients),
    })
    table = table.reindex(table["Współczynnik"].abs().sort_values(ascending=False).index)
    print("Współczynniki od największego |wpływu|:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nINTERPRETACJA")
    for row in table.itertuples(index=False):
        effect = "ZWIĘKSZA" if row[1] > 0 else "ZMNIEJSZA"
        print(f"{row[0]}: {effect} log-szanse przeżycia (przy pozostałych cechach stałych).")
    print("Zmienne liczbowe zostały wystandaryzowane; kategorie porównujemy do bazowych.")
    print("Dla Sex kategorią bazową jest female, dla Embarked pierwsza alfabetyczna.")
    print("To zależności statystyczne, nie dowód przyczynowości.")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(table["Cecha"], table["Współczynnik"])
    ax.axvline(0, color="black", linewidth=1)
    ax.invert_yaxis()
    ax.set(xlabel="Współczynnik (log-odds)", title="Titanic - współczynniki regresji logistycznej")
    fig.tight_layout()
    fig.savefig("zadanie_12_titanic_wspolczynniki.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
