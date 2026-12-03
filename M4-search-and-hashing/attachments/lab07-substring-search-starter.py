#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура.

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07_substring_search.py --variant N
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Сложность: в худшем случае O(n * m) (например, текст aaaa...a и шаблон aaa...ab),
    на случайном тексте с большим алфавитом в среднем около O(n).
    Считаем каждое сравнение символа текста с символом шаблона.
    """
    occurrences: list[int] = []
    comparisons = 0
    n = len(text)
    m = len(pattern)
    if m == 0:
        return [], 0
    for i in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(i)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Сложность построения O(m): переменная k в сумме увеличивается не больше
    m раз, а каждый переход k = pi[k - 1] её уменьшает, поэтому всего
    переходов тоже не больше m.
    """
    m = len(pattern)
    pi = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[i] != pattern[k]:
            k = pi[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта.

    Сложность O(n + m) в любом случае: указатель по тексту (i) никогда не
    возвращается назад, а k суммарно уменьшается не больше, чем увеличивается.
    После найденного вхождения продолжаем по префикс-функции (k = pi[m - 1]),
    поэтому перекрывающиеся вхождения не теряются.
    Считаются только сравнения символов при самом поиске (без построения pi).
    """
    occurrences: list[int] = []
    comparisons = 0
    m = len(pattern)
    if m == 0:
        return [], 0
    pi = prefix_function(pattern)
    k = 0
    for i in range(len(text)):
        while True:
            comparisons += 1
            if text[i] == pattern[k]:
                k += 1
                break
            if k == 0:
                break
            k = pi[k - 1]
        if k == m:
            occurrences.append(i - m + 1)
            k = pi[k - 1]
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей не гарантирует равенства строк (коллизии).
    Сложность: в среднем O(n + m), в худшем случае O(n * m) (если хеши
    совпадают слишком часто, например при очень маленьком mod, и каждый раз
    нужна полная проверка окна).
    Считаются только посимвольные сравнения при проверке окна.
    """
    occurrences: list[int] = []
    comparisons = 0
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0
    power = pow(base, m - 1, mod)
    pattern_hash = 0
    window_hash = 0
    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod
    for i in range(n - m + 1):
        if pattern_hash == window_hash:
            same = True
            for j in range(m):
                comparisons += 1
                if text[i + j] != pattern[j]:
                    same = False
                    break
            if same:
                occurrences.append(i)
        if i < n - m:
            window_hash = ((window_hash - ord(text[i]) * power) * base + ord(text[i + m])) % mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Используется Бойером–Муром для сдвига.
    """
    table: dict[str, int] = {}
    for i in range(len(pattern)):
        table[pattern[i]] = i
    return table


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица хорошего суффикса. shift[j] - на сколько сдвигать шаблон, если
    совпал суффикс pattern[j:], а символ pattern[j - 1] не совпал.
    shift[0] - сдвиг после полного совпадения шаблона.
    Строится за O(m) через массив границ (border)."""
    m = len(pattern)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    i = m
    j = m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore_search(text: str, pattern: str,
                       good_suffix: bool = True) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по эвристике
    плохого символа (сдвиг всегда не меньше 1).

    Реализованы обе эвристики; сдвиг берётся как максимум из них.
    Сложность: в среднем (большой алфавит, случайный текст) около O(n / m),
    то есть меньше длины текста; в худшем случае с одной эвристикой плохого
    символа O(n * m), а с обеими эвристиками (плохой символ + хороший суффикс)
    O(n + m) при поиске без вхождений.
    Параметр good_suffix=False оставляет только плохой символ (для сравнения).
    Сравнения идут справа налево, считаются только сравнения символов.
    """
    occurrences: list[int] = []
    comparisons = 0
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0
    last = bad_char_table(pattern)
    good = good_suffix_table(pattern)
    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[s + j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(s)
            if good_suffix:
                s += good[0]
            else:
                s += 1
        else:
            bad_shift = j - last.get(text[s + j], -1)
            shift = max(1, bad_shift)
            if good_suffix:
                shift = max(shift, good[j + 1])
            s += shift
    return occurrences, comparisons


def boyer_moore_bad_char_only(text: str, pattern: str) -> tuple[list[int], int]:
    """Бойер–Мур только с эвристикой плохого символа (для сравнения)."""
    return boyer_moore_search(text, pattern, good_suffix=False)


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном."""
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search,
                  boyer_moore_bad_char_only]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон (инвариант заготовки)"

    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0
    check_extra(algorithms)
    print("self_check: OK")


def check_extra(algorithms) -> None:
    """Собственные проверки: счётчики, перекрытия, Юникод, коллизии хеша, границы."""
    assert naive_search("aaaa", "aa") == ([0, 1, 2], 6), "naive: счётчик сравнений"
    assert naive_search("abcd", "cd") == ([2], 4), "naive: счётчик (1+1+2)"
    assert kmp_search("abcabcabd", "abcabd") == ([3], 10), "kmp: счётчик (разобран вручную)"
    assert prefix_function("a") == [0]
    assert prefix_function("aaaa") == [0, 1, 2, 3]
    assert prefix_function("abab") == [0, 0, 1, 2]
    assert prefix_function("abacaba") == [0, 0, 1, 0, 1, 2, 3]
    assert bad_char_table("abcab") == {"a": 3, "b": 4, "c": 2}
    assert good_suffix_table("abab")[0] == 2

    for search in algorithms:
        name = search.__name__
        assert search("a", "a")[0] == [0], f"{name}: один символ"
        assert search("a", "b")[0] == [], f"{name}: один символ, нет вхождений"
        assert search("ab", "b")[0] == [1], f"{name}: вхождение в конце"
        assert search("ab", "a")[0] == [0], f"{name}: вхождение в начале"
        assert search("aaaaaaaa", "aaaa")[0] == [0, 1, 2, 3, 4], f"{name}: плотные перекрытия"
        assert search("abababab", "abab")[0] == [0, 2, 4], f"{name}: перекрытие через один"
        assert search("", "")[0] == [], f"{name}: оба пустые"
        assert search("xyz", "xyz!")[0] == [], f"{name}: шаблон длиннее текста"

    rng = random.Random(1)
    alphabets = ["ab", "abc", "abcdefgh", "аб😀"]
    for _ in range(2000):
        alphabet = rng.choice(alphabets)
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
        pattern = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        if rng.random() < 0.5 and len(text) >= 3:
            a = rng.randrange(len(text))
            pattern = text[a:a + rng.randint(1, 8)]
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            assert search(text, pattern)[0] == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}")

    for mod in (1, 2, 3, 7):
        for _ in range(300):
            text = "".join(rng.choice("abc") for _ in range(rng.randint(0, 50)))
            pattern = "".join(rng.choice("abc") for _ in range(rng.randint(1, 5)))
            got = rabin_karp_search(text, pattern, base=3, mod=mod)[0]

    text = "ab" * 200
    few = rabin_karp_search(text, "ba", mod=1_000_000_007)[1]
    many = rabin_karp_search(text, "ba", mod=1)[1]
    assert many > few, "rabin_karp: при mod=1 сравнений должно быть больше"

    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 100)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 8)))
        assert kmp_search(text, pattern)[1] <= 2 * len(text), "kmp: больше 2n сравнений"

    got = boyer_moore_search("a" * 1000, "b" * 10)
    assert got[0] == [] and got[1] <= 100, "boyer_moore: нет пропусков"


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5


LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


ALGORITHMS_FOR_BENCH = [
    ("наивный", naive_search),
    ("КМП", kmp_search),
    ("Рабин–Карп", rabin_karp_search),
    ("Бойер–Мур", boyer_moore_search),
    ("БМ (плох. символ)", boyer_moore_bad_char_only),
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> list:
    rng = random.Random(seed)
    rows = []
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
        ("БМ (плох. символ)", boyer_moore_bad_char_only),
    ]
    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                rows.append((text_name, m, name, len(occurrences), comparisons, t))
                print(f"  {name:<18} вхождений = {len(occurrences):>5}  "
                      f"сравнений = {comparisons:>10}  t = {t:.6f} c")
    return rows


ALPHABET_SIZES = [2, 4, 16, 64]


def run_alphabet_experiment(seed: int) -> list:
    """Дополнительно: как размер алфавита влияет на число сравнений (|P| = 16)."""
    rng = random.Random(seed + 1000)
    rows = []
    print("\nВлияние размера алфавита (|T| = 100000, |P| = 16):")
    for size in ALPHABET_SIZES:
        alphabet = [chr(0x430 + i) for i in range(size)]
        text = "".join(rng.choice(alphabet) for _ in range(TEXT_SIZE))
        start = rng.randrange(0, len(text) - 16 + 1)
        pattern = text[start:start + 16]
        for name, search in ALGORITHMS_FOR_BENCH:
            occurrences, comparisons = search(text, pattern)
            t = bench(search, text, pattern)
            rows.append((size, name, len(occurrences), comparisons, t))
            print(f"  алфавит {size:>3}  {name:<18} вхождений = {len(occurrences):>3}  "
                  f"сравнений = {comparisons:>8}  t = {t:.6f} c")
    return rows


def run_worst_case_experiment() -> list:
    """Дополнительно: худшие случаи (|T| = 20000, |P| = 16)."""
    n = 20_000
    cases = [
        ("a^n, шаблон a^15 b", "a" * n, "a" * 15 + "b"),
        ("a^n, шаблон b a^15", "a" * n, "b" + "a" * 15),
    ]
    rows = []
    print("\nХудшие случаи (|T| = 20000, |P| = 16):")
    for label, text, pattern in cases:
        for name, search in ALGORITHMS_FOR_BENCH:
            occurrences, comparisons = search(text, pattern)
            rows.append((label, name, len(occurrences), comparisons))
            print(f"  {label:<20} {name:<18} вхождений = {len(occurrences):>3}  "
                  f"сравнений = {comparisons:>8}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    rows = run_benchmarks(seed)
    alphabet_rows = run_alphabet_experiment(seed)
    worst_rows = run_worst_case_experiment()
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump({"main": rows, "alphabet": alphabet_rows, "worst": worst_rows}, f,
                  ensure_ascii=False)


if __name__ == "__main__":
    main()
