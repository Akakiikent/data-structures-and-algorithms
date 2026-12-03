#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск.

Каждая функция поиска работает с отсортированным по неубыванию массивом
и возвращает пару (индекс найденного элемента или -1, число сравнений ключей).

python3 lab06-search-starter.py --variant 52
"""
from __future__ import annotations
import argparse
import bisect
import random
import statistics
import time

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную, без in/index/bisect в основной части)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число сравнений ключей).
    Сложность O(n): в худшем случае проверяем все элементы.
    Считаем каждое сравнение ключа с элементом массива.
    """
    comparisons = 0
    for i in range(len(a)):
        comparisons += 1
        if a[i] == key:
            return i, comparisons
    return -1, comparisons


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.
    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Аккуратно поддерживайте инвариант обеих границ lo и hi: искомый элемент,
    если он есть, всегда лежит в текущем отрезке; цикл обязан завершаться.
    Сложность O(log n): каждый шаг уменьшает отрезок примерно вдвое.
    Инвариант: если key есть в массиве, то он лежит в a[lo..hi] (обе границы
    включительно). Цикл идёт, пока lo <= hi, и на каждом шаге отрезок
    строго уменьшается (lo = mid + 1 или hi = mid - 1), поэтому зависнуть он не может.
    """
    comparisons = 0
    lo = 0
    hi = len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        comparisons += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Позиция зонда: mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Обязательно защититься от деления на ноль при a[hi] == a[lo] и от выхода
    key за пределы [a[lo], a[hi]]. Средняя сложность на равномерных данных:
    O(log log n); в худшем случае (сильно неравномерные данные) O(n).
    """
    comparisons = 0
    lo = 0
    hi = len(a) - 1
    while lo <= hi:
        comparisons += 1
        if key < a[lo]:
            break
        comparisons += 1
        if key > a[hi]:
            break
        if a[lo] == a[hi]:
            return lo, comparisons
        mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        comparisons += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей: 'uniform' — равномерное распределение,
    'exponential' — неравномерное (экспоненциальное, значения сгущаются у нуля)."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
    """count ключей для серии поисков: присутствующие берутся из массива,
    отсутствующие подбираются вне множества его значений."""
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


def self_check() -> None:
    """Граничные случаи + сверка с эталоном (оператор in, list.index, bisect)."""
    for name, fn in ALGORITHMS:
        assert fn([], 1) == (-1, 0), f"{name}: пустой массив"
        # Один элемент: найден / не найден.
        assert fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден"
        assert fn([7], 3)[0] == -1, f"{name}: один элемент, ключ отсутствует"
        a = [1, 3, 3, 5, 8, 13, 21]
        assert fn(a, 1)[0] == 0, f"{name}: первый элемент"
        assert fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент"
        assert fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона"
        assert fn(a, 100)[0] == -1, f"{name}: ключ вне диапазона"

    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        assert present == (key in a)
        for name, fn in ALGORITHMS:
            idx, cmp_count = fn(a, key)
            assert cmp_count >= 1, f"{name}: счётчик сравнений не ведётся"
            if present:
                assert idx != -1 and a[idx] == key, f"{name}: ключ не найден"
            else:
                assert idx == -1, f"{name}: найден отсутствующий ключ"
        if present:
            assert linear_search(a, key)[0] == a.index(key)
    check_extra()
    print("self_check: OK")


def check_extra() -> None:
    """Собственные проверки: счётчики, одинаковые элементы, экспоненциальные данные."""
    a = [2, 4, 4, 9, 11]
    assert linear_search(a, 9) == (3, 4), "linear: счётчик для найденного ключа"
    assert linear_search(a, 5) == (-1, 5), "linear: счётчик для отсутствующего ключа"
    assert linear_search(a, 4)[0] == 1, "linear: первое вхождение при дубликатах"

    for n in (1, 2, 5, 50):
        a = [7] * n
        for name, fn in ALGORITHMS:
            assert a[fn(a, 7)[0]] == 7, f"{name}: массив из одинаковых элементов, ключ есть"
            assert fn(a, 6)[0] == -1, f"{name}: одинаковые элементы, ключ меньше"
            assert fn(a, 8)[0] == -1, f"{name}: одинаковые элементы, ключ больше"

    for n in (1, 2, 3, 10, 1000, 4096):
        a = list(range(0, 2 * n, 2))
        limit = 2 * (n.bit_length() + 1)
        for key in (-1, 0, 1, n, 2 * n - 2, 2 * n):
            assert binary_search(a, key)[1] <= limit, f"binary: слишком много сравнений, n={n}"

    rng = random.Random(1)
    for distribution in ("uniform", "exponential"):
        a = make_dataset(300, distribution, rng)
        for name, fn in ALGORITHMS:
            for x in a:
                assert a[fn(a, x)[0]] == x, f"{name}: не найден существующий ключ {x} ({distribution})"
            for x in pick_keys(a, rng, 100, present=False):
                assert fn(a, x)[0] == -1, f"{name}: найден отсутствующий ключ {x} ({distribution})"

    for _ in range(500):
        a = sorted(rng.randint(-3, 3) for _ in range(rng.randint(0, 15)))
        key = rng.randint(-5, 5)
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        for name, fn in ALGORITHMS:
            idx = fn(a, key)[0]
            assert (idx != -1) == present, f"{name}: неверный результат для {a}, ключ {key}"
            if present:
                assert a[idx] == key, f"{name}: неверный индекс для {a}, ключ {key}"


# ---------------------------------------------------------------------------
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
N_KEYS = 200


def bench(fn, a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам, с прогревом."""
    for k in keys:
        fn(a, k)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def run_benchmarks(seed: int) -> list:
    rng = random.Random(seed)
    rows = []
    for distribution in ("uniform", "exponential"):
        print(f"\nРаспределение: {distribution}")
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in ALGORITHMS:
                    if name == "linear" and n > 30_000:
                        continue
                    cmp_mean = mean_comparisons(fn, a, keys)
                    t = bench(fn, a, keys)
                    rows.append((distribution, n, present, name, cmp_mean, t))
                    print(f"  n={n:>7}  ключ {label:<4}  {name:<13}"
                          f"  сравнений={cmp_mean:>10.1f}"
                          f"  t={t:.6f} c")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()