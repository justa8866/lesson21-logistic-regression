"""Lekcja 21, zadanie 20: Titanic, Pipeline + GridSearchCV + test.

Jeśli titanic.csv nie leży obok tego pliku, skrypt używa URL z Lekcji 21.
Pierwsze pobranie z URL wymaga dostępu do internetu.
"""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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
            "i umieść go obok zadanie_20.py."
        ) from exc


def main() -> None:
    df = read_titanic()
    X = df[NUMERIC + CATEGORICAL]
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Uzupełnianie braków i one-hot encoding są wewnątrz CV, bez data leakage.
    preprocessing = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("missing", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ], sparse_threshold=0)

    pipe = Pipeline([
        ("preprocess", preprocessing),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42, tol=1e-3)),
    ])
    param_grid = {
        "classifier__solver": ["lbfgs", "liblinear", "saga"],
        "classifier__max_iter": [200, 500, 1000],
        "classifier__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    grid.fit(X_train, y_train)

    pred = grid.best_estimator_.predict(X_test)
    proba = grid.best_estimator_.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print("ZADANIE 20 - TITANIC: PEŁNY PIPELINE")
    print(f"Liczba konfiguracji: {len(grid.cv_results_['params'])}")
    print(f"Najlepsze hiperparametry: {grid.best_params_}")
    print(f"Średni F1-score z 5-fold CV: {grid.best_score_:.4f}")
    print("\nWYNIKI NA NIEZALEŻNYM ZBIORZE TESTOWYM")
    print(classification_report(y_test, pred, target_names=["Nie przeżył", "Przeżył"]))
    print(f"AUC-ROC test: {auc:.4f}")
    print("Parametry wybrano wyłącznie w treningu przez CV; test był odłożony.")
    print("Regularyzacja C / penalty nie była dostrajana, zgodnie z poleceniem.")


if __name__ == "__main__":
    main()
