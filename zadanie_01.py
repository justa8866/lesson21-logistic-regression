"""Lekcja 21, zadanie 1: funkcja sigmoidalna bez bibliotek zewnętrznych."""

import math


def sigmoid(z: float) -> float:
    """Stabilna numerycznie sigmoida, zwracająca liczbę od 0 do 1."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def main() -> None:
    values = [-10, -5, -2, 0, 2, 5, 10]
    print("ZADANIE 1 - FUNKCJA SIGMOIDALNA")
    print(f"{'z':>5} | {'sigmoid(z)':>12}")
    print("-" * 23)
    for z in values:
        print(f"{z:>5} | {sigmoid(z):>12.8f}")

    assert math.isclose(sigmoid(0), 0.5, abs_tol=1e-12)
    for z in values:
        assert math.isclose(sigmoid(z) + sigmoid(-z), 1.0, abs_tol=1e-12)
    print("\nSprawdzono: sigma(0) = 0.5 oraz sigma(z) + sigma(-z) = 1.")


if __name__ == "__main__":
    main()
