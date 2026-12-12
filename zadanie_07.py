"""Lekcja 21, zadanie 7: Breast Cancer, classification report i heatmapa."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data = load_breast_cancer()  # 0 = złośliwy, 1 = łagodny
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("ZADANIE 7 - BREAST CANCER")
    print(classification_report(y_test, y_pred, target_names=["Złośliwy", "Łagodny"]))
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), va="center", ha="center", fontsize=16)
    ax.set_xticks(np.arange(2), ["Złośliwy", "Łagodny"])
    ax.set_yticks(np.arange(2), ["Złośliwy", "Łagodny"])
    ax.set(xlabel="Predykcja", ylabel="Prawdziwa klasa", title="Breast Cancer - Confusion Matrix")
    fig.tight_layout()
    fig.savefig("zadanie_07_confusion_matrix.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
