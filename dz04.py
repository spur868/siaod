from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

Vector = list[float]

DIM = 24
N_CLUSTERS = 8
K = 10
M_BITS = [4, 8, 12, 16]
REPEATS = 5
N_SLOTS = 4096


# ---------------------------------------------------------------------------
# 0. Синтетические данные с разделяемой кластерной структурой «профессий»
# ---------------------------------------------------------------------------

def make_semantic_data(seed: int, n_vacancies: int = 5000,
                       n_resumes: int = 100, dim: int = DIM,
                       n_clusters: int = N_CLUSTERS,
                       noise: float = 0.35):
    """Синтетические псевдо-эмбеддинги с общими центрами «профессий».

    Резюме и вакансии порождаются из одних и тех же кластерных центров,
    что обеспечивает семантическое соответствие «резюме → вакансии».
    Возвращает (vacancies, resumes, ground_truth, dim).
    """
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_clusters)]

    vacancies: list[Vector] = []
    vacancy_clusters: list[int] = []
    for _ in range(n_vacancies):
        c = rng.randrange(n_clusters)
        vacancy_clusters.append(c)
        vacancies.append([x + rng.gauss(0.0, noise) for x in centers[c]])

    resumes: list[Vector] = []
    resume_clusters: list[int] = []
    for _ in range(n_resumes):
        c = rng.randrange(n_clusters)
        resume_clusters.append(c)
        resumes.append([x + rng.gauss(0.0, noise) for x in centers[c]])

    ground_truth: dict[int, list[int]] = {}
    for i, c in enumerate(resume_clusters):
        ground_truth[i] = [j for j, vc in enumerate(vacancy_clusters) if vc == c]

    return vacancies, resumes, ground_truth, dim


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
# ---------------------------------------------------------------------------

def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость ненулевых векторов u и v.

    Сложность: O(d), где d — размерность вектора.
    Нулевые векторы дают близость 0.0 по соглашению.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    nu = np.linalg.norm(u_arr)
    nv = np.linalg.norm(v_arr)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(np.dot(u_arr, v_arr) / (nu * nv))


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов base.

    Порядок — по убыванию косинусной близости; при равенстве — меньший индекс.
    Если k больше размера базы — вернуть все индексы.

    Сложность: O(N·d) на вычисление близостей + O(N·log N) на сортировку
    (в реализации — numpy.lexsort). При использовании кучи можно достичь
    O(N·d + N·log k), но на практике при k ≪ N выигрыш невелик.
    """
    n = len(base)
    if n == 0 or k <= 0:
        return []

    q = np.asarray(query, dtype=np.float64)
    q_norm = np.linalg.norm(q)
    if q_norm == 0.0:
        return list(range(min(k, n)))

    base_arr = np.asarray(base, dtype=np.float64)
    base_norms = np.linalg.norm(base_arr, axis=1)
    dots = base_arr @ q

    denom = base_norms * q_norm
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = dots / denom
    sims = np.where(denom > 0, sims, 0.0)

    k_eff = min(k, n)
    # Первичный ключ: -sims (убывание близости); вторичный: индекс (возрастание).
    order = np.lexsort((np.arange(n), -sims))
    return [int(i) for i in order[:k_eff]]


# ---------------------------------------------------------------------------
# 2. LSH: подпись случайными гиперплоскостями + собственная хеш-таблица
# ---------------------------------------------------------------------------

def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """m случайных гиперплоскостей: нормали размерности dim (гауссовы координаты).

    Сложность: O(m·d).
    """
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: list[Vector]) -> int:
    """LSH-подпись вектора: целое из m бит.

    Бит i равен 1, если скалярное произведение v с i-й гиперплоскостью
    неотрицательно, иначе 0. Подпись не зависит от положительного масштаба
    (умножение на положительный скаляр сохраняет знаки).

    Сложность: O(m·d).
    """
    v_arr = np.asarray(v, dtype=np.float64)
    sig = 0
    for i, p in enumerate(planes):
        p_arr = np.asarray(p, dtype=np.float64)
        if float(np.dot(v_arr, p_arr)) >= 0.0:
            sig |= (1 << i)
    return sig


class BucketHashTable:
    """Хеш-таблица «подпись → список индексов векторов», метод цепочек.

    Собственная реализация по образцу ЛР 8. Готовые ассоциативные контейнеры
    для хранения бакетов не используются.
    """

    def __init__(self, n_slots: int = N_SLOTS) -> None:
        self._n_slots = n_slots
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        """Номер слота: остаток от деления подписи на число слотов.

        Сложность: O(1).
        """
        return signature % self._n_slots

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс в бакет подписи.

        Сложность: O(L) в худшем случае, где L — длина цепочки слота;
        ожидаемо O(1) при равномерном хешировании.
        """
        slot = self._slots[self._slot_index(signature)]
        for sig, indices in slot:
            if sig == signature:
                indices.append(index)
                return
        slot.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        """Список индексов бакета; пустой список, если бакета нет.

        Возвращается копия для защиты внутреннего состояния.
        Сложность: O(L + |bucket|).
        """
        slot = self._slots[self._slot_index(signature)]
        for sig, indices in slot:
            if sig == signature:
                return list(indices)
        return []


def lsh_top_k(query: Vector, base: list[Vector], k: int,
              planes: list[Vector], table: BucketHashTable) -> list[int]:
    """Приближённый поиск: кандидаты — бакет подписи запроса, далее точный отбор.

    Если кандидатов меньше k — вернуть всех найденных (recall@k это учтёт).

    Сложность запроса: O(m·d) на подпись + O(L + |bucket|) на поиск в
    хеш-таблице + O(|bucket|·d) на точный отбор внутри бакета. Ожидаемый
    размер бакета: E[|bucket|] = N / 2^m (при равномерном распределении).
    """
    sig = lsh_signature(query, planes)
    candidates = table.get(sig)
    if not candidates:
        return []
    candidate_vectors = [base[i] for i in candidates]
    local_top = exact_top_k(query, candidate_vectors, k)
    return [candidates[i] for i in local_top]


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском (0.0–1.0)."""
    if not exact_ids:
        return 1.0
    exact_set = set(exact_ids)
    return len(exact_set & set(approx_ids)) / len(exact_set)


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном
# ---------------------------------------------------------------------------

def _reference_cosine(u: Vector, v: Vector) -> float:
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    order = sorted(range(len(base)),
                   key=lambda i: (-_reference_cosine(query, base[i]), i))
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- косинусная близость ---
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    # --- точный поиск: граничные случаи ---
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]

    # --- точный поиск: сверка с эталоном на случайных входах ---
    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)]
                for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # --- LSH-подпись ---
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    # --- хеш-таблица против эталона dict ---
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    # --- recall@k ---
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент
# ---------------------------------------------------------------------------

def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def run_experiment(vacancies, resumes, ground_truth, dim, seed):
    n_base = len(vacancies)
    print(f"\nБаза: {n_base} вакансий (dim={dim}); запросов: {len(resumes)}; k={K}\n")

    # --- Точный поиск ---
    exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)

    # Верификация точного поиска на эталонных соответствиях
    if ground_truth:
        precisions = []
        for i, ans in enumerate(exact_answers):
            gt = set(ground_truth.get(i, []))
            if gt and ans:
                precisions.append(sum(1 for a in ans if a in gt) / len(ans))
        if precisions:
            print(f"Верификация: precision@k точного поиска по эталону = "
                  f"{statistics.fmean(precisions):.3f}")

    print(f"\n{'Метод':<16}{'t запроса, мс':>16}{'t индекса, мс':>16}{'recall@k':>12}")
    print("-" * 60)
    print(f"{'Точный скан':<16}{t_exact*1e3:>16.3f}{'—':>16}{'1.000':>12}")

    results = []
    for m in M_BITS:
        rng_planes = random.Random(seed * 1000 + m)
        planes = random_hyperplanes(m, dim, rng_planes)

        # Построение индекса
        t0 = time.perf_counter()
        table = BucketHashTable(n_slots=N_SLOTS)
        for j, v in enumerate(vacancies):
            table.add(lsh_signature(v, planes), j)
        t_build = time.perf_counter() - t0

        # Запросы
        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), resumes)

        # recall@k
        recalls = [recall_at_k(exact_answers[i],
                               lsh_top_k(q, vacancies, K, planes, table))
                   for i, q in enumerate(resumes)]
        recall = statistics.fmean(recalls)

        print(f"{'LSH m=' + str(m):<16}{t_lsh*1e3:>16.3f}"
              f"{t_build*1e3:>16.3f}{recall:>12.3f}")
        results.append({
            "m": m, "t_query_ms": t_lsh * 1e3,
            "t_build_ms": t_build * 1e3, "recall": recall,
        })

    _save_results(results, t_exact)
    return results


def _save_results(results, t_exact):
    out = Path(__file__).resolve().parent
    data = {
        "exact": {"t_query_ms": t_exact * 1e3, "recall": 1.0},
        "lsh": results,
    }
    (out / "dz04-results.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["method,m,t_query_ms,t_build_ms,recall"]
    lines.append(f"exact,,{t_exact*1e3:.3f},,1.000")
    for r in results:
        lines.append(
            f"lsh,{r['m']},{r['t_query_ms']:.3f},"
            f"{r['t_build_ms']:.3f},{r['recall']:.3f}")
    (out / "dz04-results.csv").write_text("\n".join(lines), encoding="utf-8")
    print("\nСохранено: dz04-results.json, dz04-results.csv")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        recalls = [r["recall"] for r in results]
        times = [r["t_query_ms"] for r in results]
        ax.plot(recalls, times, "o-", label="LSH")
        ax.scatter([1.0], [t_exact * 1e3], color="red", zorder=5,
                   label="Точный скан")
        for r in results:
            ax.annotate(f"m={r['m']}", (r["recall"], r["t_query_ms"]),
                        textcoords="offset points", xytext=(5, 5))
        ax.set_xlabel("recall@k")
        ax.set_ylabel("Время запроса, мс")
        ax.set_title("Компромисс «скорость — полнота»")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "dz04-tradeoff.png", dpi=150)
        plt.close(fig)
        print("График: dz04-tradeoff.png")
    except ImportError:
        print("matplotlib не установлен — график не построен (см. CSV).")


# ---------------------------------------------------------------------------
# 5. Загрузка данных варианта (при наличии)
# ---------------------------------------------------------------------------

def load_variant_data(variant: int):
    """Попытаться загрузить данные варианта из JSON-файлов.

    Ожидаемый формат:
        {"dim": d, "resumes": [...], "vacancies": [...],
         "ground_truth": {"<resume_idx>": [vacancy_idx, ...]}}
    При отсутствии файлов возвращает None.
    """
    search_dirs = [
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent / "scripts",
        Path(__file__).resolve().parent.parent / "data",
        Path(__file__).resolve().parent.parent / "scripts" / "data",
        Path.cwd(),
        Path.cwd() / "data",
    ]
    patterns = [
        f"variant-{variant}*.json", f"variant_{variant}*.json",
        f"v{variant}*.json", f"embeddings*{variant}*.json",
    ]
    for base in search_dirs:
        for pat in patterns:
            for path in base.glob(pat):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                if "resumes" in data and "vacancies" in data:
                    resumes = data["resumes"]
                    vacancies = data["vacancies"]
                    gt_raw = data.get("ground_truth", {})
                    ground_truth = {int(k): v for k, v in gt_raw.items()}
                    dim = data.get("dim", len(vacancies[0]))
                    print(f"Загружены данные варианта {variant} из {path}")
                    return vacancies, resumes, ground_truth, int(dim)
    return None


# ---------------------------------------------------------------------------
# 6. Точка входа
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true",
                    help="использовать синтетические данные")
    ap.add_argument("--n-vacancies", type=int, default=5000)
    ap.add_argument("--n-resumes", type=int, default=100)
    args = ap.parse_args()

    seed = 45
    random.seed(seed)

    self_check()

    loaded = None if args.synthetic else load_variant_data(args.variant)
    if loaded is not None:
        vacancies, resumes, ground_truth, dim = loaded
    else:
        print(f"Данные варианта {args.variant} не найдены — "
              f"используются синтетические (seed={seed}).")
        vacancies, resumes, ground_truth, dim = make_semantic_data(
            seed, args.n_vacancies, args.n_resumes)

    run_experiment(vacancies, resumes, ground_truth, dim, seed)


if __name__ == "__main__":
    main()
