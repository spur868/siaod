from __future__ import annotations

import argparse
import bisect
import csv
import os
import random
import statistics
import time

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    plt = None


# 1. Алгоритмы поиска

def linear_search(a: list[int], key: int) -> tuple[int, int]:
    cmps = 0
    for i, v in enumerate(a):
        cmps += 1
        if v == key:
            return i, cmps
    return -1, cmps


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    lo, hi = 0, len(a) - 1
    cmps = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cmps += 1
        if a[mid] == key:
            return mid, cmps
        cmps += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, cmps


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    if not a:
        return -1, 0
    lo, hi = 0, len(a) - 1
    cmps = 0
    while lo <= hi:
        cmps += 1
        if key < a[lo]:
            return -1, cmps
        cmps += 1
        if key > a[hi]:
            return -1, cmps
        if a[lo] == a[hi]:            # все элементы отрезка равны
            return lo, cmps           # key == a[lo], иначе вышли бы выше
        mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        if mid < lo:
            mid = lo
        elif mid > hi:
            mid = hi
        cmps += 1
        if a[mid] == key:
            return mid, cmps
        cmps += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, cmps


ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]

# 2. Данные по варианту

def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(distribution)


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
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

# 3. Верификация 

def self_check() -> None:
    """Шаги 1–3: инварианты, граничные случаи, сверка с эталоном."""
    for name, fn in ALGORITHMS:
        # шаг 2: граничные
        assert fn([], 1) == (-1, 0), f"{name}: пустой массив"
        assert fn([7], 7)[0] == 0, f"{name}: один элемент, найден"
        assert fn([7], 3)[0] == -1, f"{name}: один элемент, нет"
        a = [1, 3, 3, 5, 8, 13, 21]
        assert fn(a, 1)[0] == 0,     f"{name}: первый"
        assert fn(a, 21)[0] == 6,    f"{name}: последний"
        assert fn(a, 4)[0] == -1,    f"{name}: нет внутри"
        assert fn(a, 100)[0] == -1,  f"{name}: нет вне"
        # вырожденные: все равны
        b = [5] * 10
        assert fn(b, 5)[0] != -1,    f"{name}: все равны, найден"
        assert fn(b, 4)[0] == -1,    f"{name}: все равны, нет"

    # шаг 3: сверка с bisect / in / list.index
    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        assert present == (key in a)
        for name, fn in ALGORITHMS:
            idx, cmps = fn(a, key)
            assert cmps >= 1, f"{name}: счётчик не ведётся"
            if present:
                assert idx != -1 and a[idx] == key, f"{name}: не найден"
            else:
                assert idx == -1, f"{name}: ложное срабатывание"
        if present:
            assert linear_search(a, key)[0] == a.index(key)
    print("self_check: OK")

# 4. Бенчмарк

SIZES = [1000, 3000, 10000, 30000, 100000]
REPEATS = 5
N_KEYS = 200


def bench(fn, a, keys) -> float:
    for k in keys:                 # прогрев
        fn(a, k)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a, keys) -> float:
    return statistics.mean(fn(a, k)[1] for k in keys)


def collect(seed: int) -> dict:
    rng = random.Random(seed)
    data = {}
    for dist in ("uniform", "exponential"):
        print(f"\n=== Распределение: {dist} ===")
        for n in SIZES:
            a = make_dataset(n, dist, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in ALGORITHMS:
                    if name == "linear" and n > 30_000:
                        continue
                    c = mean_comparisons(fn, a, keys)
                    t = bench(fn, a, keys)
                    print(f"  n={n:>7}  {label:<4}  {name:<14}"
                          f"cmp={c:>10.2f}  t={t*1e6:>9.2f} мкс")
                    data.setdefault((dist, present, name), []).append((n, c, t))
    return data


def save_csv(data, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["distribution", "present", "algorithm",
                    "n", "comparisons", "time_s"])
        for (dist, present, name), rows in data.items():
            for n, c, t in rows:
                w.writerow([dist, "yes" if present else "no", name, n, c, t])


def plot_all(data, out_dir: str) -> None:
    if not HAS_MPL:
        print("matplotlib недоступен, графики не строятся")
        return
    os.makedirs(out_dir, exist_ok=True)
    style = {"linear": ("o", "tab:blue"),
             "binary": ("s", "tab:orange"),
             "interpolation": ("^", "tab:green")}
    for dist in ("uniform", "exponential"):
        for metric, idx in (("cmp", 1), ("time", 2)):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
            for ax, present in zip(axes, (True, False)):
                for name, _ in ALGORITHMS:
                    rows = data.get((dist, present, name))
                    if not rows:
                        continue
                    ns = [r[0] for r in rows]
                    ys = [r[idx] for r in rows]
                    m, color = style[name]
                    ax.loglog(ns, ys, marker=m, color=color, label=name)
                ax.set_xlabel("n")
                ax.set_ylabel("сравнения" if metric == "cmp"
                              else "время серии, с")
                ax.set_title(f"{dist}, ключи {'есть' if present else 'нет'}")
                ax.grid(True, which="both", alpha=0.3)
                ax.legend()
            fig.tight_layout()
            fig.savefig(f"{out_dir}/{metric}_{dist}.png", dpi=120)
            plt.close(fig)
    print(f"графики -> {out_dir}/")

# 5. main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plots")
    args = ap.parse_args()
    seed = 45
    random.seed(seed)

    self_check()
    data = collect(seed)
    os.makedirs(args.out, exist_ok=True)
    save_csv(data, os.path.join(args.out, "results.csv"))
    plot_all(data, args.out)


if __name__ == "__main__":
    main()
