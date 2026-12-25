from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Узел и итеративная вставка
# ---------------------------------------------------------------------------

class Node:
    """Узел BST: ключ и ссылки на поддеревья."""
    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


def insert_iter(root: Node | None, key: int) -> Node | None:
    """Итеративная вставка (дубликаты игнорируются)."""
    new_node = Node(key)
    if root is None:
        return new_node
    node = root
    while True:
        if key < node.key:
            if node.left is None:
                node.left = new_node
                return root
            node = node.left
        elif key > node.key:
            if node.right is None:
                node.right = new_node
                return root
            node = node.right
        else:
            return root


def build_bst(keys: list[int]) -> Node | None:
    root: Node | None = None
    for k in keys:
        root = insert_iter(root, k)
    return root


# ---------------------------------------------------------------------------
# 2. Измеряемые величины (всё итеративно)
# ---------------------------------------------------------------------------

def _iter_nodes(root: Node | None):
    """Генератор (node, depth) — обход DFS с явным стеком."""
    if root is None:
        return
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        yield node, depth
        if node.right is not None:
            stack.append((node.right, depth + 1))
        if node.left is not None:
            stack.append((node.left, depth + 1))


def tree_height(root: Node | None) -> int:
    """Высота: число рёбер на самом длинном пути. Пустое = -1, один узел = 0."""
    if root is None:
        return -1
    max_d = 0
    for _, d in _iter_nodes(root):
        if d > max_d:
            max_d = d
    return max_d


def sum_depths(root: Node | None) -> int:
    return sum(d for _, d in _iter_nodes(root))


def count_nodes(root: Node | None) -> int:
    return sum(1 for _ in _iter_nodes(root))


def avg_depth(root: Node | None) -> float:
    n = count_nodes(root)
    if n == 0:
        return 0.0
    return sum_depths(root) / n


def inorder_keys(root: Node | None) -> list[int]:
    """Итеративный in-order обход — для верификации инварианта BST."""
    result: list[int] = []
    stack: list[Node] = []
    node = root
    while stack or node is not None:
        while node is not None:
            stack.append(node)
            node = node.left
        node = stack.pop()
        result.append(node.key)
        node = node.right
    return result


# ---------------------------------------------------------------------------
# 3. Верификация
# ---------------------------------------------------------------------------

def self_check() -> None:
    # Граничные деревья
    assert tree_height(None) == -1
    assert avg_depth(None) == 0.0
    assert count_nodes(None) == 0

    single = build_bst([42])
    assert tree_height(single) == 0
    assert count_nodes(single) == 1
    assert avg_depth(single) == 0.0

    # Идеально сбалансированное [2,1,3]
    small = build_bst([2, 1, 3])
    assert tree_height(small) == 1
    assert sum_depths(small) == 2          # 0 + 1 + 1

    # Вырожденное: 1..n
    n = 100
    degenerate = build_bst(list(range(1, n + 1)))
    assert tree_height(degenerate) == n - 1
    assert avg_depth(degenerate) == (n - 1) / 2

    # Инвариант BST: in-order == sorted
    rng = random.Random(0)
    for _ in range(200):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        root = build_bst(keys)
        assert inorder_keys(root) == sorted(keys)
        assert count_nodes(root) == len(keys)

    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]  # геометрический шаг
REPEATS = 5


def random_keys(n: int, rng: random.Random) -> list[int]:
    return rng.sample(range(10 * n), n)


def ordered_keys(n: int) -> list[int]:
    return list(range(1, n + 1))


def bench_search(root: Node | None, queries: list[int]) -> float:
    """Медиана времени (с) поиска по списку queries за REPEATS запусков."""
    def run() -> None:
        for q in queries:
            node = root
            while node is not None and node.key != q:
                node = node.left if q < node.key else node.right

    run()  # прогрев
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_experiment(seed: int, outdir: str = "results") -> list[dict]:
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)

    rows: list[dict] = []
    print(f"{'n':>7} {'h_rnd':>7} {'d_rnd':>7} {'h_ord':>7} "
          f"{'d_ord':>7} {'log2n':>7} {'t_rnd_ms':>9} {'t_ord_ms':>9}")

    for n in SIZES:
        keys_r = random_keys(n, rng)
        keys_o = ordered_keys(n)
        root_r = build_bst(keys_r)
        root_o = build_bst(keys_o)

        hr, dr = tree_height(root_r), avg_depth(root_r)
        ho, do = tree_height(root_o), avg_depth(root_o)

        # Поиск: 500 запросов из существующих ключей дерева (одинаковый объём)
        q_n = min(n, 500)
        queries_r = rng.sample(keys_r, q_n)
        queries_o = rng.sample(keys_o, q_n)
        tr_ms = bench_search(root_r, queries_r) * 1000
        to_ms = bench_search(root_o, queries_o) * 1000

        lg = math.log2(n)
        rows.append({
            "n": n,
            "h_random": hr, "d_random": round(dr, 2),
            "h_ordered": ho, "d_ordered": round(do, 2),
            "log2_n": round(lg, 2),
            "t_search_random_ms": round(tr_ms, 3),
            "t_search_ordered_ms": round(to_ms, 3),
        })
        print(f"{n:>7} {hr:>7} {dr:>7.2f} {ho:>7} {do:>7.2f} "
              f"{lg:>7.2f} {tr_ms:>9.2f} {to_ms:>9.2f}")

    # CSV
    csv_path = os.path.join(outdir, f"bst_results_seed{seed}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Графики
    ns = [r["n"] for r in rows]
    hr = [r["h_random"] for r in rows]
    ho = [r["h_ordered"] for r in rows]
    dr = [r["d_random"] for r in rows]
    do = [r["d_ordered"] for r in rows]
    lg = [r["log2_n"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Высота
    ax1.plot(ns, hr, "o-", label="случайный поток")
    ax1.plot(ns, ho, "s-", label="упорядоченный поток")
    ax1.plot(ns, lg, "--", label="log₂(n)")
    ax1.plot(ns, ns, ":", label="n")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("n (размер дерева)")
    ax1.set_ylabel("высота h(n)")
    ax1.set_title("Высота BST: h(n) на фоне log₂(n) и n")
    ax1.legend(); ax1.grid(True, which="both", alpha=0.3)

    # Средняя глубина
    ax2.plot(ns, dr, "o-", label="случайный поток")
    ax2.plot(ns, do, "s-", label="упорядоченный поток")
    ax2.plot(ns, lg, "--", label="log₂(n)")
    ax2.plot(ns, [x / 2 for x in ns], ":", label="n/2")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("n")
    ax2.set_ylabel("средняя глубина узла")
    ax2.set_title("Средняя глубина узла")
    ax2.legend(); ax2.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig_path = os.path.join(outdir, f"bst_height_seed{seed}.png")
    fig.savefig(fig_path, dpi=150)
    print(f"\nГрафик:  {fig_path}")
    print(f"Таблица: {csv_path}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    seed = 30 + 15
    random.seed(seed)
    self_check()
    run_experiment(seed, args.outdir)


if __name__ == "__main__":
    main()
