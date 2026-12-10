
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# инфраструктура
# --------------------------------------------------------------------------
def find_file(name: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    for p in (
        HERE / name,
        HERE / "attachments" / name,
        Path.cwd() / name,
        Path.cwd() / "Cases" / "attachments" / name,
        Path.cwd() / "attachments" / name,
    ):
        if p.is_file():
            return p
    raise SystemExit(f"не найден файл {name}: укажите путь явно")


def load_quicksort(path: Path, modname: str):
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"не удалось загрузить модуль из {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod.quicksort


def resolve_variant(cli_variant: int | None):
    if cli_variant is not None:
        return cli_variant, "аргумент --variant"
    for base in [Path.cwd(), *Path.cwd().parents, HERE, *HERE.parents]:
        p = base / "data" / "generated" / "manifest.json"
        if p.is_file():
            try:
                return int(json.loads(p.read_text(encoding="utf-8"))["variant"]), str(p)
            except (KeyError, ValueError, json.JSONDecodeError):
                break
    raise SystemExit("не найден data/generated/manifest.json — укажите --variant N")


# --------------------------------------------------------------------------
# Шаг 1. Инварианты
# --------------------------------------------------------------------------
def is_sorted(a) -> bool:
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def check_invariants(inp, out) -> list[str]:
    """Возвращает список нарушенных инвариантов (пусто = все выполнены)."""
    problems = []
    if len(out) != len(inp):
        problems.append(f"длина выхода {len(out)} != длине входа {len(inp)}")
    if not is_sorted(out):
        problems.append("выход не упорядочен по неубыванию")
    if Counter(out) != Counter(inp):
        lost = Counter(inp) - Counter(out)
        extra = Counter(out) - Counter(inp)
        if lost:
            problems.append(f"потеряны элементы {dict(lost)}")
        if extra:
            problems.append(f"появились лишние элементы {dict(extra)}")
    return problems


# --------------------------------------------------------------------------
# Шаг 2. Репрезентативные тесты
# --------------------------------------------------------------------------
def representative_cases(rng: random.Random):
    return [
        ("граничный: пустой", []),
        ("граничный: один элемент", [42]),
        ("граничный: два элемента (обратный порядок)", [2, 1]),
        ("вырожденный: все элементы равны", [7] * 16),
        ("вырожденный: уже отсортирован", list(range(16))),
        ("вырожденный: обратно отсортирован", list(range(16, 0, -1))),
        ("типовой: случайные, дубликаты и отрицательные",
         [rng.randint(-50, 50) for _ in range(50)]),
        ("специфичный: много дубликатов", [3, 1, 3, 2, 3, 1, 2, 1]),
        ("специфичный: отрицательные числа", [-5, 0, -1, 3, -5, 2, -1]),
        ("специфичный: минимальный контрпример дубликатов", [2, 2]),
    ]


def run_representative(fn, rng: random.Random):
    rows = []
    for name, data in representative_cases(rng):
        try:
            out = fn(list(data))
            problems = check_invariants(data, out)
        except Exception as exc:                      # noqa: BLE001
            out, problems = None, [f"исключение {type(exc).__name__}: {exc}"]
        rows.append((name, data, out, problems))
    return rows


# --------------------------------------------------------------------------
# Шаг 3. Сравнение с эталоном
# --------------------------------------------------------------------------
def step3(fn, rng: random.Random, n_cases: int = 300, distinct: bool = False):
    failures = []
    for _ in range(n_cases):
        n = rng.randint(0, 60)
        data = (rng.sample(range(-10_000, 10_000), n) if distinct
                else [rng.randint(-20, 20) for _ in range(n)])
        try:
            got = fn(list(data))
        except Exception as exc:                      # noqa: BLE001
            failures.append((data, f"{type(exc).__name__}: {exc}"))
            continue
        if got != sorted(data):
            failures.append((data, got))
    return failures


# --------------------------------------------------------------------------
# Шаг 4. Производительность
# --------------------------------------------------------------------------
def time_median(fn, data, repeats: int) -> float:
    fn(data)                                          # прогрев, не учитывается
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def make_input(kind: str, n: int, rng: random.Random):
    if kind == "random":
        return [rng.randrange(1_000_000) for _ in range(n)]
    if kind == "sorted":
        return list(range(n))
    if kind == "reversed":
        return list(range(n, 0, -1))
    raise ValueError(kind)


def benchmark(fn, kinds, sizes, rng: random.Random, repeats: int):
    rows = []
    for kind in kinds:
        for n in sizes:
            data = make_input(kind, n, rng)
            try:
                rows.append({"kind": kind, "n": n,
                             "time": time_median(fn, data, repeats), "status": "ok"})
            except RecursionError:
                rows.append({"kind": kind, "n": n, "time": None, "status": "RecursionError"})
            except Exception as exc:                  # noqa: BLE001
                rows.append({"kind": kind, "n": n, "time": None,
                             "status": type(exc).__name__})
    return rows


def quadratic_experiment(fn, sizes, repeats: int = 3):
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 20_000))
    rows = []
    try:
        for n in sizes:
            data = list(range(n))
            try:
                rows.append((n, time_median(fn, data, repeats)))
            except Exception as exc:                  # noqa: BLE001
                print(f"# n={n}: {type(exc).__name__}")
                rows.append((n, None))
    finally:
        sys.setrecursionlimit(old)
    return rows


def loglog_slope(rows, kind):
    pts = [(r["n"], r["time"]) for r in rows if r["kind"] == kind and r["time"]]
    if len(pts) < 2:
        return None
    (n1, t1), (n2, t2) = pts[-2], pts[-1]
    return math.log(t2 / t1) / math.log(n2 / n1)


# --------------------------------------------------------------------------
# печать
# --------------------------------------------------------------------------
def short(a, limit: int = 10) -> str:
    if a is None:
        return "—"
    if len(a) <= limit:
        return str(a)
    return "[" + ", ".join(map(str, a[:limit])) + ", …]"


def print_cases(rows):
    print("| Класс входа | Вход | Выход | Нарушенные инварианты |")
    print("| --- | --- | --- | --- |")
    for name, data, out, problems in rows:
        status = "OK" if not problems else "; ".join(problems)
        print(f"| {name} | {short(data)} | {short(out)} | {status} |")


def print_bench(title: str, rows):
    print(f"\n{title}\n")
    print("| Класс входа | n | Медиана, с | Статус |")
    print("| --- | --- | --- | --- |")
    for r in rows:
        t = "—" if r["time"] is None else f"{r['time']:.6f}"
        print(f"| {r['kind']} | {r['n']} | {t} | {r['status']} |")
    slopes = {k: loglog_slope(rows, k) for k in ("random", "sorted", "reversed")}
    got = ", ".join(f"{k}: {v:.2f}" for k, v in slopes.items() if v is not None)
    if got:
        print(f"\nНаклон log-log по последним двум точкам — {got}.")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--ai-code", type=Path, default=None)
    ap.add_argument("--fixed-code", type=Path, default=None)
    args = ap.parse_args()
    seed = 45
    random.seed(seed)
    print(f"Python {sys.version.split()[0]}, платформа {sys.platform}, "
          f"предел рекурсии {sys.getrecursionlimit()}, повторов на точку {args.repeats}")

    ai_sort = load_quicksort(find_file("dz01-ai-code.py", args.ai_code), "dz01_ai_code")
    fixed_sort = load_quicksort(find_file("dz01-ai-code-fixed.py", args.fixed_code),
                                "dz01_ai_code_fixed")

    results: dict = {"python": sys.version,
                     "platform": sys.platform,
                     "recursion_limit": sys.getrecursionlimit()}

    # ==================== Часть 1: исходный код ====================
    print("\n\n# Часть 1. Исходный код «от ИИ-ассистента»\n")

    rep = run_representative(ai_sort, random.Random(seed))
    print("## Шаг 2. Репрезентативные тесты (инварианты шага 1 — на каждом входе)\n")
    print_cases(rep)
    results["ai_representative"] = [
        {"case": name, "input": data, "output": out, "problems": problems}
        for name, data, out, problems in rep
    ]

    print("\n## Шаг 3. Сравнение с эталоном sorted()\n")
    f_dup = step3(ai_sort, random.Random(seed + 1), 300, distinct=False)
    f_dist = step3(ai_sort, random.Random(seed + 2), 300, distinct=True)
    print(f"- входы с дубликатами (300 шт.): расхождений **{len(f_dup)}**")
    print(f"- входы без дубликатов (300 шт.): расхождений **{len(f_dist)}**")
    if f_dup:
        data, got = min(f_dup, key=lambda x: len(x[0]))
        print(f"- минимальный контрпример: `{data} → {got}`, эталон `{sorted(data)}`")
    results["ai_step3"] = {"with_duplicates": len(f_dup), "distinct": len(f_dist)}

    print("\n## Шаг 4. Сложность и производительность\n")
    kinds = ["random", "sorted", "reversed"]
    bench_ai = benchmark(ai_sort, kinds, [125, 250, 500, 1000, 2000, 4000],
                         random.Random(seed + 3), args.repeats)
    print_bench("Исходный код: медиана времени, с (прогрев + медиана из "
                f"{args.repeats} повторов)", bench_ai)
    results["ai_bench"] = bench_ai

    print("\n### Контролируемый эксперимент: рост на упорядоченном входе\n")
    print("Предел рекурсии временно поднят до 20000 — только чтобы увидеть рост "
          "там, где штатно происходит RecursionError.\n")
    quad = quadratic_experiment(ai_sort, [250, 500, 1000, 2000], repeats=3)
    print("| n | Медиана, с | Отношение к предыдущей точке |")
    print("| --- | --- | --- |")
    prev = None
    for n, t in quad:
        ratio = "—" if (prev is None or t is None) else f"×{t / prev:.2f}"
        print(f"| {n} | {'—' if t is None else f'{t:.6f}'} | {ratio} |")
        prev = t
    results["ai_quadratic_sorted"] = quad

    # ==================== Часть 2: исправленный код ====================
    print("\n\n# Часть 2. Повторная верификация исправленной версии\n")

    rep_f = run_representative(fixed_sort, random.Random(seed))
    print("## Шаг 2 (повторно)\n")
    print_cases(rep_f)
    results["fixed_representative"] = [
        {"case": name, "input": data, "output": out, "problems": problems}
        for name, data, out, problems in rep_f
    ]

    print("\n## Шаг 3 (повторно)\n")
    g_dup = step3(fixed_sort, random.Random(seed + 1), 300, distinct=False)
    g_dist = step3(fixed_sort, random.Random(seed + 2), 300, distinct=True)
    print(f"- входы с дубликатами (300 шт.): расхождений **{len(g_dup)}**")
    print(f"- входы без дубликатов (300 шт.): расхождений **{len(g_dist)}**")
    results["fixed_step3"] = {"with_duplicates": len(g_dup), "distinct": len(g_dist)}

    print("\n## Шаг 4 (повторно)\n")
    bench_f = benchmark(fixed_sort, kinds, [1000, 3000, 10000, 30000, 100000],
                        random.Random(seed + 3), args.repeats)
    print_bench("Исправленный код: медиана времени, с", bench_f)
    results["fixed_bench"] = bench_f

    out = HERE / "dz01-results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСырые результаты сохранены: {out}")


if __name__ == "__main__":
    main()
