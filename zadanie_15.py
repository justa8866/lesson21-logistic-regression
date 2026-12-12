"""Lekcja 21, zadanie 15: wieloklasowa regresja logistyczna - Iris."""

import inspect
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data = load_iris()  # wszystkie 3 klasy
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    kwargs = {"solver": "lbfgs", "max_iter": 1000, "random_state": 42}
    # Sklearn do 1.7: multi_class='multinomial'. Od wersji 1.8 parametr
    # usunięto; solver lbfgs i 3 klasy automatycznie wykonują softmax.
    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        kwargs["multi_class"] = "multinomial"
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(**kwargs)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    print("ZADANIE 15 - WIELOKLASOWY IRIS (3 KLASY)")
    print(f"Accuracy ogółem: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=data.target_names))
    print("Accuracy per klasa (prawidłowe predykcje / liczba przykładów tej klasy):")
    for i, name in enumerate(data.target_names):
        per_class = cm[i, i] / cm[i].sum()  # ten wskaźnik to też recall danej klasy
        print(f"  {name:<12}: {per_class:.4f} ({cm[i, i]}/{cm[i].sum()})")

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for row in range(3):
        for col in range(3):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", fontsize=14)
    ax.set_xticks(np.arange(3), data.target_names)
    ax.set_yticks(np.arange(3), data.target_names)
    ax.set(xlabel="Predykcja", ylabel="Prawdziwa klasa", title="Iris: Confusion Matrix 3x3")
    fig.tight_layout()
    fig.savefig("zadanie_15_iris_3x3.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
