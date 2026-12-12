"""Lekcja 21, zadanie 3: macierz pomyłek dla Iris (klasy 0 i 1)."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    iris = load_iris()
    mask = iris.target < 2
    X, y = iris.data[mask], iris.target[mask]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    cm = confusion_matrix(y_test, model.predict(X_test), labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print("ZADANIE 3 - CONFUSION MATRIX")
    print(cm)
    print(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")
    assert tn + fp + fn + tp == len(y_test)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Liczba przypadków")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", fontsize=16)
    ax.set_xticks(np.arange(2), ["Klasa 0", "Klasa 1"])
    ax.set_yticks(np.arange(2), ["Klasa 0", "Klasa 1"])
    ax.set(xlabel="Przewidziana klasa", ylabel="Prawdziwa klasa", title="Confusion Matrix - Iris")
    fig.tight_layout()
    fig.savefig("zadanie_03_confusion_matrix.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
