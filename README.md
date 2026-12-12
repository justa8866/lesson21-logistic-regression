# Lekcja 21 - regresja logistyczna i klasyfikacja



## Uruchamianie

W terminalu (Python 3.10+):

```bash
python -m pip install -r requirements.txt
python zadanie_01.py
python zadanie_02.py
# ... analogicznie do zadanie_20.py
```

Możesz od razu przesłać zawartość ZIP do repozytorium GitHub: pliki są ułożone płasko.

## Dane Titanic: zadania 12 i 20

Źródło danych wskazane w Lekcji 21:
`https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv`

Skrypty spróbują pobrać plik przez internet. Możesz też pobrać `titanic.csv`
i położyć go **obok** `zadanie_12.py` oraz `zadanie_20.py`; wtedy oba działają offline.
CSV nie został dołączony, aby ZIP zawierał wyłącznie kod i dokumentację.

## Uwaga do zadania 14

Lekcja 21 odwołuje się do funkcji `make_synthetic_medical()` z **Lekcji 16**,
ale jej kodu nie ma w przekazanym materiale. `zadanie_14.py` zawiera więc
jawnie opisany, odtwarzalny generator zastępczy danych o tym samym rozmiarze
(500 próbek, 30 cech, klasyfikacja binarna). Wszystkie kroki regresji
logistycznej (sigmoida, pochodna, Binary Cross-Entropy, Batch GD) są
zrealizowane w NumPy. Wyniki porównano ze `sklearn`.

## Uwaga do zadania 15

W nowych wersjach scikit-learn (od 1.8) parametr `multi_class` został usunięty.
Skrypt obsługuje obie wersje: starszą z `multi_class='multinomial'` i nowszą,
w której solver `lbfgs` automatycznie wykonuje klasyfikację wieloklasową.

## Ocena modeli

Skalowanie, imputacja oraz tuning są wykonywane bez uczenia się na danych
testowych. Ponieważ dane są niewielkie, niektóre wyniki i czasy treningu
zależą od wersji bibliotek oraz sprzętu. Zadania 9 i 13 korzystają dodatkowo
z oddzielnego zbioru walidacyjnego do doboru progu.
