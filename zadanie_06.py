"""Lekcja 21, zadanie 6: metryki ręcznie i porównanie ze sklearn."""

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def safe_div(a: int | float, b: int | float) -> float:
    return a / b if b else 0.0


def main() -> None:
    data = load_iris()
    mask = data.target < 2
    X, y = data.data[mask], data.target[mask]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
    prediction = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
    accuracy = safe_div(tp + tn, tp + tn + fp + fn)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    manual = [accuracy, precision, recall, f1]
    sklearn_results = [
        accuracy_score(y_test, prediction),
        precision_score(y_test, prediction, zero_division=0),
        recall_score(y_test, prediction, zero_division=0),
        f1_score(y_test, prediction, zero_division=0),
    ]
    print("ZADANIE 6 - METRYKI LICZONE RĘCZNIE")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"{'Metryka':12s} {'Ręcznie':>10s} {'sklearn':>10s}")
    for name, a, b in zip(["Accuracy", "Precision", "Recall", "F1-score"], manual, sklearn_results):
        print(f"{name:12s} {a:10.4f} {b:10.4f}")
        assert abs(a - b) < 1e-12
    print("Wszystkie wyniki są zgodne.")


if __name__ == "__main__":
    main()
