#!/usr/bin/env python3
from __future__ import annotations

import random


def quicksort(data: list[int], rng=None) -> list[int]:
    #"""Отсортированная копия списка (исходный список не изменяется)."""
    arr = list(data)
    _rng = rng if rng is not None else random
    _quicksort_range(arr, 0, len(arr) - 1, _rng)
    return arr


def _quicksort_range(arr: list[int], lo: int, hi: int, rng) -> None:
    while lo < hi:
        pivot = arr[rng.randint(lo, hi)]
        lt, gt = _partition3(arr, lo, hi, pivot)
        # рекурсия — в меньшую часть, бо́льшая обрабатывается циклом
        if lt - lo < hi - gt:
            _quicksort_range(arr, lo, lt - 1, rng)
            lo = gt + 1
        else:
            _quicksort_range(arr, gt + 1, hi, rng)
            hi = lt - 1


def _partition3(arr: list[int], lo: int, hi: int, pivot: int) -> tuple[int, int]:
    #"""Разбиение на [<pivot][==pivot][>pivot]; возвращает границы средней части."""
    lt, i, gt = lo, lo, hi
    while i <= gt:
        if arr[i] < pivot:
            arr[lt], arr[i] = arr[i], arr[lt]
            lt += 1
            i += 1
        elif arr[i] > pivot:
            arr[gt], arr[i] = arr[i], arr[gt]
            gt -= 1
        else:
            i += 1
    return lt, gt


if __name__ == "__main__":
    example = [5, 2, 9, 1, 7, 2, 5]
    print("Input :", example)
    print("Sorted:", quicksort(example))
