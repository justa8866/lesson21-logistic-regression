"""Lekcja 21, zadanie 14: regresja logistyczna od zera (NumPy).

W udostępnionej Lekcji 21 brak kodu make_synthetic_medical() z Lekcji 16.
Poniżej jest jawnie zastępczy, odtwarzalny generator danych 500 x 30.
Sama sigmoida, log loss i optymalizacja są zaimplementowane bez sklearn.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression  # tylko model porównawczy
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler  # dopuszczony w poleceniu


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerycznie stabilna funkcja sigmoidalna."""
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Pochodna sigma(z) * (1 - sigma(z))."""
    p = sigmoid(z)
    return p * (1.0 - p)


def binary_cross_entropy(y: np.ndarray, proba: np.ndarray) -> float:
    """-(1/n) * sum(y*log(p) + (1-y)*log(1-p))."""
    p = np.clip(proba, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def make_synthetic_medical() -> tuple[np.ndarray, np.ndarray]:
    """Przykładowy zamiennik danych z Lekcji 16: 500 pacjentów, 30 cech."""
    rng = np.random.default_rng(71)
    X = rng.normal(size=(500, 30))
    real_coefficients = np.zeros(30)
    real_coefficients[:6] = [0.10, -0.10, 0.07, -0.07, 0.04, -0.04]
    probability = sigmoid(X @ real_coefficients)
    y = rng.binomial(1, probability).astype(int)
    return X, y


def train_gradient_descent(
    X: np.ndarray, y: np.ndarray, n_iter: int = 500, learning_rate: float = 0.01
) -> tuple[np.ndarray, list[float]]:
    """Batch GD bez sklearn, z biasem w pierwszej kolumnie X."""
    X_with_bias = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X_with_bias.shape[1], dtype=float)
    losses = []
    for _ in range(n_iter):
        p = sigmoid(X_with_bias @ w)
        losses.append(binary_cross_entropy(y, p))
        # L = -mean(y log(p) + (1-y) log(1-p)), p = sigmoid(Xw).
        # dL/d(Xw) = p-y. Z reguły łańcuchowej:
        # gradient = (X.T @ (sigmoid(Xw) - y)) / n.
        gradient = X_with_bias.T @ (p - y) / len(y)
        w -= learning_rate * gradient
    losses.append(binary_cross_entropy(y, sigmoid(X_with_bias @ w)))
    return w, losses


def predict_custom(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    X_with_bias = np.column_stack([np.ones(len(X)), X])
    return (sigmoid(X_with_bias @ w) >= 0.5).astype(int)


def main() -> None:
    X, y = make_synthetic_medical()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    w_custom, losses = train_gradient_descent(X_train, y_train, n_iter=500, learning_rate=0.01)
    # Model referencyjny jest dopasowany niezależnie; jego L2 (domyślne)
    # sprawia, że wagi nie będą matematycznie identyczne jak bez regularyzacji.
    sklearn_model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=42)
    sklearn_model.fit(X_train, y_train)
    w_sklearn = np.r_[sklearn_model.intercept_, sklearn_model.coef_[0]]

    custom_accuracy = accuracy_score(y_test, predict_custom(X_test, w_custom))
    sklearn_accuracy = accuracy_score(y_test, sklearn_model.predict(X_test))
    weights_diff = np.abs(w_custom - w_sklearn)
    acc_diff = abs(custom_accuracy - sklearn_accuracy)

    names = ["Bias"] + [f"Cecha {i:02d}" for i in range(1, 31)]
    result = pd.DataFrame({
        "Parametr": names,
        "NumPy": w_custom,
        "sklearn": w_sklearn,
        "|Różnica|": weights_diff,
    })
    print("ZADANIE 14 - REGRESJA LOGISTYCZNA OD ZERA")
    print("Dane: 500 obserwacji, 30 cech, 2 klasy (generator zastępczy).")
    print("GD: 500 iteracji, learning rate = 0.01, gradient z Binary Cross-Entropy.")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nNajwiększa różnica wag: {weights_diff.max():.5f} (cel: < 0.1)")
    print(f"Accuracy własna: {custom_accuracy:.4f}")
    print(f"Accuracy sklearn: {sklearn_accuracy:.4f}")
    print(f"Różnica accuracy: {acc_diff:.4f} (cel: < 0.02)")
    print(f"Log Loss na początku: {losses[0]:.5f}; na końcu: {losses[-1]:.5f}")
    assert weights_diff.max() < 0.1, "Nie osiągnięto celu dla różnicy wag."
    assert acc_diff < 0.02, "Nie osiągnięto celu dla różnicy accuracy."

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(losses)), losses)
    ax.set(xlabel="Iteracja", ylabel="Binary Cross-Entropy", title="Batch Gradient Descent - Log Loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("zadanie_14_log_loss.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
