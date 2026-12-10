#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 5. Бинарное дерево поиска: обходы, вставка и удаление — решение.

Заполнены все TODO стартовой заготовки в соответствии с КИМ-05.
Класс BST пригоден для повторного применения в ДЗ 2
(Cases/kim-02-bst-height-experiment.md).

Запуск: python lab05-bst.py --variant N
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from collections import deque

# 1. Бинарное дерево поиска (реализуется вручную, без сторонних библиотек)

class Node:
    #Узел BST: ключ и ссылки на левое и правое поддеревья

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


class BST:
    #Бинарное дерево поиска без дубликатов ключей.

    #Инвариант: для каждого узла все ключи левого поддерева меньше key,
    #все ключи правого — больше.

    #Сложность операций в худшем случае:
    #insert — O(h), search — O(h), delete — O(h),
    #где h — высота дерева. Для случайных ключей h ≈ O(log n),
    #для упорядоченных — h = Θ(n) (дерево вырождается в список).

    def __init__(self) -> None:
        self.root: Node | None = None

    # Основные операции

    def insert(self, key: int) -> None:
        #Вставка ключа; повторная вставка существующего ключа игнорируется
        new_node = Node(key)
        if self.root is None:
            self.root = new_node
            return
        node = self.root
        while True:
            if key < node.key:
                if node.left is None:
                    node.left = new_node
                    return
                node = node.left
            elif key > node.key:
                if node.right is None:
                    node.right = new_node
                    return
                node = node.right
            else:
                return  # дубликат — игнорируем (ключи уникальны)

    def search(self, key: int) -> bool:
        #Возвращает True, если ключ есть в дереве
        node = self.root
        while node is not None:
            if key < node.key:
                node = node.left
            elif key > node.key:
                node = node.right
            else:
                return True
        return False

    def delete(self, key: int) -> None:
        #Удаление ключа. Три случая:

        #1) лист — отцепляется от родителя;
        #2) один ребёнок — узел заменяется своим ребёнком;
        #3) два ребёнка — ключ узла заменяется ключом преемника
        #   (минимум правого поддерева), затем преемник удаляется
        #   как узел с не более чем одним ребёнком.

        #Отсутствующий ключ игнорируется.

        # Итеративно ищем узел и его родителя.
        parent: Node | None = None
        node: Node | None = self.root
        while node is not None and node.key != key:
            parent = node
            node = node.left if key < node.key else node.right
        if node is None:
            return

        # Случай 3: два ребёнка — сводим к случаям 1/2 через преемника.
        if node.left is not None and node.right is not None:
            succ_parent = node
            succ = node.right
            while succ.left is not None:
                succ_parent = succ
                succ = succ.left
            node.key = succ.key   # копируем ключ преемника
            parent = succ_parent
            node = succ           # теперь удаляем преемника (≤1 ребёнок)

        # Случаи 1 и 2: у node не более одного ребёнка.
        child = node.left if node.left is not None else node.right
        if parent is None:
            self.root = child
        elif parent.left is node:
            parent.left = child
        else:
            parent.right = child

    #Обходы

    def in_order(self) -> list[int]:
        #Симметричный обход (лево — узел — право): рекурсивно.

        #Для корректного BST результат — строго возрастающая последовательность.

        result: list[int] = []

        def _walk(node: Node | None) -> None:
            if node is None:
                return
            _walk(node.left)
            result.append(node.key)
            _walk(node.right)

        _walk(self.root)
        return result

    def pre_order(self) -> list[int]:
        #Прямой обход (узел — лево — право): рекурсивно
        result: list[int] = []

        def _walk(node: Node | None) -> None:
            if node is None:
                return
            result.append(node.key)
            _walk(node.left)
            _walk(node.right)

        _walk(self.root)
        return result

    def post_order(self) -> list[int]:
        #Обратный обход (лево — право — узел): рекурсивно
        result: list[int] = []

        def _walk(node: Node | None) -> None:
            if node is None:
                return
            _walk(node.left)
            _walk(node.right)
            result.append(node.key)

        _walk(self.root)
        return result

    def level_order(self) -> list[int]:
        #Обход в ширину по уровням: итеративно через очередь (deque)
        if self.root is None:
            return []
        result: list[int] = []
        q: deque[Node] = deque([self.root])
        while q:
            node = q.popleft()
            result.append(node.key)
            if node.left is not None:
                q.append(node.left)
            if node.right is not None:
                q.append(node.right)
        return result

    #Характеристики дерева

    def height(self) -> int:
        #Высота дерева: число рёбер на самом длинном пути от корня.

        #Пустое дерево — -1, дерево из одного узла — 0.
        #Итеративная реализация, чтобы корректно работать на вырожденных
        #(очень высоких) деревьях, где рекурсия превысила бы лимит.

        if self.root is None:
            return -1
        max_depth = 0
        stack: list[tuple[Node, int]] = [(self.root, 0)]
        while stack:
            node, depth = stack.pop()
            if depth > max_depth:
                max_depth = depth
            if node.left is not None:
                stack.append((node.left, depth + 1))
            if node.right is not None:
                stack.append((node.right, depth + 1))
        return max_depth

    def size(self) -> int:
        #Число узлов в дереве (итеративно)
        if self.root is None:
            return 0
        count = 0
        stack: list[Node] = [self.root]
        while stack:
            node = stack.pop()
            count += 1
            if node.left is not None:
                stack.append(node.left)
            if node.right is not None:
                stack.append(node.right)
        return count


# 2. Верификация

def self_check() -> None:
    # Пустое дерево
    t = BST()
    assert t.search(1) is False
    assert t.in_order() == []
    assert t.height() == -1 and t.size() == 0
    t.delete(1)  # удаление из пустого дерева не должно падать

    # Один узел
    t.insert(5)
    assert t.search(5) and not t.search(4)
    assert t.height() == 0 and t.size() == 1

    # Три случая удаления на маленьком дереве: 5, 2, 8, 1, 3
    for k in (2, 8, 1, 3):
        t.insert(k)
    t.delete(1)                       # лист
    assert t.in_order() == [2, 3, 5, 8]
    t.delete(2)                       # узел с одним ребёнком
    assert t.in_order() == [3, 5, 8]
    t.delete(5)                       # корень с двумя детьми (через преемника)
    assert t.in_order() == [3, 8]

    # Обходы на известном дереве 4-2-6-1-3-5-7 (вставка по уровням)
    t2 = BST()
    for k in (4, 2, 6, 1, 3, 5, 7):
        t2.insert(k)
    assert t2.in_order() == [1, 2, 3, 4, 5, 6, 7]
    assert t2.pre_order() == [4, 2, 1, 3, 6, 5, 7]
    assert t2.post_order() == [1, 3, 2, 5, 7, 6, 4]
    assert t2.level_order() == [4, 2, 6, 1, 3, 5, 7]
    assert t2.height() == 2 and t2.size() == 7

    # Случайные последовательности команд: сверка с эталоном из stdlib
    rng = random.Random(0)
    for _ in range(100):
        t3 = BST()
        etalon: set[int] = set()
        for _ in range(rng.randint(1, 80)):
            k = rng.randint(-30, 30)
            if rng.random() < 0.6:
                t3.insert(k)
                etalon.add(k)
            else:
                t3.delete(k)
                etalon.discard(k)
            # Инвариант BST: in-order даёт отсортированную последовательность
            assert t3.in_order() == sorted(etalon)
        for k in range(-30, 31):
            assert t3.search(k) == (k in etalon)
        assert t3.size() == len(etalon)
    print("self_check: OK")

# 3. Бенчмарк

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
QUERIES = 1_000


def bench(fn) -> float:
    #Медиана времени выполнения fn() по REPEATS запускам, с прогревом
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    #Сравнение времени QUERIES поисков в BST и в списке (оператор in)
    rng = random.Random(seed)
    print(f"{'n':>8} {'h(BST)':>7} {'t_bst, c':>10} {'t_list, c':>10}")
    for n in SIZES:
        keys = rng.sample(range(10 * n), n)   # случайные ключи без повторов
        queries = [rng.randint(0, 10 * n) for _ in range(QUERIES)]
        tree = BST()
        for k in keys:
            tree.insert(k)

        def search_bst() -> None:
            for q in queries:
                tree.search(q)

        def search_list() -> None:
            for q in queries:
                q in keys  # линейный поиск для сравнения

        print(f"{n:>8} {tree.height():>7} "
              f"{bench(search_bst):>10.6f} {bench(search_list):>10.6f}")


def demonstrate_degradation(seed: int) -> None:
    #Показать деградацию BST на упорядоченных ключах
    print()
    print("Деградация высоты BST: случайные vs упорядоченные ключи")
    print(f"{'n':>8} {'h(random)':>10} {'h(sorted)':>10} {'log2(n)':>8}")
    rng = random.Random(seed)
    for n in (100, 500, 1_000, 5_000, 10_000):
        random_tree = BST()
        for k in rng.sample(range(10 * n), n):
            random_tree.insert(k)
        sorted_tree = BST()
        for k in range(n):
            sorted_tree.insert(k)
        print(f"{n:>8} {random_tree.height():>10} "
              f"{sorted_tree.height():>10} {math.log2(n):>8.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    args = ap.parse_args()
    seed = 45
    random.seed(seed)
    self_check()
    run_benchmarks(seed)
    demonstrate_degradation(seed)


if __name__ == "__main__":
    main()
