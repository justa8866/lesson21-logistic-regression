"""Lekcja 21, zadanie 8: wpływ standaryzacji na LogisticRegression."""

import time
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def train_and_measure(X_train, X_test, y_train, y_test):
    model = LogisticRegression(solver="liblinear", max_iter=3000, random_state=42)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, seconds, accuracy


def main() -> None:
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    model_raw, time_raw, acc_raw = train_and_measure(X_train, X_test, y_train, y_test)
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(X_train)
    scaled_test = scaler.transform(X_test)
    model_scaled, time_scaled, acc_scaled = train_and_measure(
        scaled_train, scaled_test, y_train, y_test
    )

    print("ZADANIE 8 - WPŁYW STANDARYZACJI")
    print(f"{'Wariant':<22} {'Accuracy':>9} {'Czas [s]':>10} {'Iteracje':>9}")
    for label, model, secs, acc in [
        ("Surowe dane", model_raw, time_raw, acc_raw),
        ("StandardScaler", model_scaled, time_scaled, acc_scaled),
    ]:
        print(f"{label:<22} {acc:9.4f} {secs:10.5f} {model.n_iter_[0]:9d}")

    # Współczynniki na surowych i znormalizowanych cechach nie są bezpośrednio porównywalne.
    # Przeliczenie współczynników modelu skalowanego do jednostek oryginalnych:
    scaled_in_original_units = model_scaled.coef_[0] / scaler.scale_
    order = np.argsort(np.abs(model_scaled.coef_[0]))[::-1][:8]
    print("\n8 najsilniejszych cech wg |współczynnika standaryzowanego|:")
    print(f"{'Cecha':<29} {'Surowy':>11} {'Skalowany':>11} {'Skal. w j. orig.':>18}")
    for index in order:
        print(
            f"{data.feature_names[index]:<29} {model_raw.coef_[0, index]:11.4f} "
            f"{model_scaled.coef_[0, index]:11.4f} {scaled_in_original_units[index]:18.6f}"
        )
    print("\nUwaga: standaryzacja zmienia też wpływ regularyzacji na poszczególne cechy.")
    print("Czasy są orientacyjne i zależą od sprzętu oraz obciążenia systemu.")


if __name__ == "__main__":
    main()
