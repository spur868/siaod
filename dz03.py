from __future__ import annotations

import argparse
import random
import statistics
import time
from bisect import bisect_left
from collections import Counter

# Запись журнала: (timestamp, process, event_type, details)
Record = tuple[float, str, str, str]

WINDOW = 10.0  # ширина скользящего окна, секунд (фиксирована КИМ-03)


# ---------------------------------------------------------------------------
# 1. Хеш-таблица с цепочечным хешированием (переносится из ЛР 8)
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица «ключ → значение» с цепочками (собственная, из ЛР 8).

    Инварианты (проверяются в self_check): каждый ключ лежит в цепочке
    своего бакета; число элементов равно сумме длин цепочек.
    """

    def __init__(self, capacity: int = 8) -> None:
        self.capacity = capacity
        self.size = 0
        self.buckets: list[list[tuple[object, object]]] = [[] for _ in range(capacity)]

    def _index(self, key: object) -> int:
        """Индекс бакета для ключа (ключи — кортежи строк).

        Полиномиальный хеш по всем символам всех компонент ключа:
        h = Σ c_i · 131^i (mod 2^64), затем h mod capacity.
        Сложность: O(L), где L — суммарная длина строк в ключе; для
        ключа (process, event_type) это O(1) при фиксированной длине
        полей журнала. Хеш-функция от capacity не зависит, поэтому
        рехеширование корректно переиспользует её.
        """
        h = 0
        if isinstance(key, tuple):
            for part in key:
                for ch in str(part):
                    h = (h * 131 + ord(ch)) & 0xFFFFFFFFFFFFFFFF
                h = (h * 131 + 7) & 0xFFFFFFFFFFFFFFFF  # разделитель компонент
        else:
            for ch in str(key):
                h = (h * 131 + ord(ch)) & 0xFFFFFFFFFFFFFFFF
        return h % self.capacity

    def _rehash(self) -> None:
        """Удвоение ёмкости с перераспределением всех элементов.

        Стоимость одной рехеш-операции O(size); амортизированно по
        последовательности вставок — O(1) на операцию.
        """
        old_buckets = self.buckets
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        for bucket in old_buckets:
            for k, v in bucket:
                idx = self._index(k)
                self.buckets[idx].append((k, v))
                self.size += 1

    def put(self, key: object, value: object) -> None:
        """Вставка или обновление; при переполнении — рехеширование.

        Амортизированная сложность: O(1) на операцию (коэффициент
        загрузки ≤ 2, удвоение ёмкости даёт геометрическую серию
        рехеширований суммарной стоимости O(n)).
        """
        idx = self._index(key)
        bucket = self.buckets[idx]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1
        if self.size > self.capacity * 2:  # порог загрузки
            self._rehash()

    def get(self, key: object, default: object = None) -> object:
        """Значение по ключу либо default.

        Средняя сложность: O(1 + α), где α = size/capacity — средняя
        длина цепочки; при α ≤ 2 это O(1).
        """
        idx = self._index(key)
        for k, v in self.buckets[idx]:
            if k == key:
                return v
        return default

    def items(self) -> list[tuple[object, object]]:
        """Все пары (ключ, значение) — для сверки с эталоном (dict/Counter)."""
        result: list[tuple[object, object]] = []
        for bucket in self.buckets:
            for kv in bucket:
                result.append(kv)
        return result


# ---------------------------------------------------------------------------
# 2. Этапы детектора аномалий
# ---------------------------------------------------------------------------


def parse_log(path: str) -> list[Record]:
    """Чтение журнала CSV «timestamp;process;event_type;details».

    Возвращает список записей (float, str, str, str) в порядке файла.
    Поле details может содержать любые символы, кроме «;» и перевода строки.
    Строка-заголовок (если есть) распознаётся по нечисловому полю timestamp
    и пропускается.
    """
    records: list[Record] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            parts = line.split(";", 3)
            if len(parts) != 4:
                continue
            try:
                ts = float(parts[0])
            except ValueError:
                continue  # заголовок или битая строка
            records.append((ts, parts[1], parts[2], parts[3]))
    return records


def event_frequencies(records: list[Record]) -> HashTable:
    """Частоты типов событий по процессам: ключ (process, event_type) → счётчик.

    Реализуется ТОЛЬКО на собственной HashTable.
    Сложность подсчёта по журналу из n записей: O(n) амортизированно
    (одна операция get + put на запись, каждая — O(1) в среднем).
    """
    ht = HashTable()
    for _t, process, event_type, _d in records:
        key = (process, event_type)
        current = ht.get(key, 0)
        ht.put(key, current + 1)  # type: ignore[operator]
    return ht


def burst_windows(records: list[Record], event_type: str,
                  window: float, threshold: int) -> list[tuple[float, float, int]]:
    """Всплесковые аномалии: окна [t; t + window), где событий заданного типа
    больше threshold.

    Контракт (ему же следует наивный эталон _naive_burst_windows): левой
    границей окна поочерёдно берётся каждое событие типа event_type; если
    число таких событий в окне превышает threshold, в результат добавляется
    (t_начала, t_конца, счётчик). Журнал упорядочен по времени.

    Реализация за ОДИН проход методом двух указателей.
    Сложность: O(n) на фильтрацию по типу события + O(k) на проход двумя
    указателями по k отфильтрованным событиям (указатель right монотонно
    движется от 0 до k), итого O(n). Наивный пересчёт каждого окна даёт
    O(k²), что для больших журналов неприемлемо.
    """
    times = [t for (t, _p, e, _d) in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    n = len(times)
    right = 0
    for left in range(n):
        if right < left:
            right = left
        limit = times[left] + window
        while right < n and times[right] < limit:
            right += 1
        cnt = right - left
        if cnt > threshold:
            result.append((times[left], limit, cnt))
    return result


def find_all(text: str, pattern: str) -> list[int]:
    """Все вхождения pattern в text, включая перекрывающиеся.

    Алгоритм КМП (Кнута–Морриса–Пратта). Выбор обоснован аналитически:
      * сигнатуры короткие (≈10–20 символов), поэтому предобработка
        Бойера–Мура (таблицы плохих символов и хороших суффиксов) не
        окупается на коротких текстах details (≈20–80 символов);
      * алфавит большой (печатный ASCII + кириллица), поэтому эвристика
        плохого символа БМ даёт минимальный сдвиг для коротких сигнатур;
      * КМП гарантирует O(|text| + |pattern|) в худшем случае и
        естественно обрабатывает перекрытия (после совпадения
        j ← π[j−1]), что требуется контрактом.
    Сложность: O(|pattern|) на префикс-функцию + O(|text|) на проход.
    """
    if not pattern:
        # согласовано с _naive_substring_positions: пустая строка входит
        # в каждую позицию 0..len(text)
        return list(range(len(text) + 1))
    m = len(pattern)
    # префикс-функция
    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    # проход по тексту
    result: list[int] = []
    j = 0
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = pi[j - 1]
        if ch == pattern[j]:
            j += 1
        if j == m:
            result.append(i - m + 1)
            j = pi[j - 1]  # учитываем перекрывающиеся вхождения
    return result


def find_signatures(records: list[Record],
                    signatures: list[str]) -> list[tuple[int, str, int]]:
    """Сигнатурные аномалии: вхождения сигнатур в поле details.

    Возвращает список (номер строки журнала с нуля, сигнатура, позиция
    вхождения в details) в порядке просмотра журнала: сначала по записям,
    затем по сигнатурам, затем по позициям в details.
    Сложность: O(Σ_i |details_i| · S) при наивной подстановке; с КМП
    на каждую пару (запись, сигнатура) — O(Σ_i (|details_i| + |sig|)),
    то есть O(n · max_len) при фиксированном наборе сигнатур.
    """
    result: list[tuple[int, str, int]] = []
    for line_no, (_t, _p, _e, details) in enumerate(records):
        for sig in signatures:
            for pos in find_all(details, sig):
                result.append((line_no, sig, pos))
    return result


def load_answer_positions(path: str) -> set[int]:
    """Чтение файла-ответа генератора: номера строк журнала с внедрёнными
    аномалиями (для итоговой верификации детектора, не для разработки!).

    Поддерживаются форматы:
      * одна целая строка на строку файла (plain text);
      * CSV с заголовком, где есть колонка line / row / line_no / lineno /
        index / idx / n (разделитель «;» или «,»).
    """
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    positions: set[int] = set()
    if not lines:
        return positions

    def is_int(s: str) -> bool:
        try:
            int(s)
            return True
        except ValueError:
            return False

    first = lines[0]
    sep = ";" if ";" in first else ","
    first_fields = [p.strip() for p in first.split(sep)]
    if any(not is_int(p) for p in first_fields):
        # CSV с заголовком
        header = [p.lower() for p in first_fields]
        col = None
        for cand in ("line", "row", "line_no", "lineno", "index", "idx", "n"):
            if cand in header:
                col = header.index(cand)
                break
        if col is None:
            col = 0
        body = lines[1:]
        for ln in body:
            fields = [p.strip() for p in ln.split(sep)]
            if col < len(fields) and is_int(fields[col]):
                positions.add(int(fields[col]))
    else:
        # plain-список целых чисел
        for ln in lines:
            if is_int(ln):
                positions.add(int(ln))
    return positions


def detector_metrics(found_lines: set[int],
                     answer_lines: set[int]) -> tuple[float, float]:
    """Точность и полнота детектора по файлу-ответу.

    precision = TP / (TP + FP), recall = TP / (TP + FN); при пустом
    множестве found_lines точность считается равной 0.0 (аналогично
    полнота при пустом answer_lines). Возвращает (precision, recall).
    """
    if not found_lines:
        return (0.0, 0.0)
    tp = len(found_lines & answer_lines)
    precision = tp / len(found_lines)
    if not answer_lines:
        recall = 0.0
    else:
        recall = tp / len(answer_lines)
    return (precision, recall)


def detect_anomalies(records: list[Record], event_type: str,
                     threshold: int, signatures: list[str]
                     ) -> tuple[list[tuple[float, float, int]],
                                list[tuple[int, str, int]],
                                set[int]]:
    """Полный конвейер детектора.

    Возвращает (burst_windows_list, signature_matches_list, found_lines_set).
    В found_lines_set включаются:
      * все строки событий типа event_type, чей timestamp попадает в
        найденное всплесковое окно;
      * все строки, в details которых найдена хотя бы одна сигнатура.
    Такой выбор согласован с идеей «позиция аномалии = строка журнала».
    """
    windows = burst_windows(records, event_type, WINDOW, threshold)
    matches = find_signatures(records, signatures)

    found_lines: set[int] = set()
    # строки, попавшие в всплесковые окна (только события нужного типа)
    event_data = [(t, i) for i, (t, _p, e, _d) in enumerate(records)
                  if e == event_type]
    times = [t for t, _ in event_data]
    for (t0, t1, _cnt) in windows:
        lo = bisect_left(times, t0)
        hi = bisect_left(times, t1)
        for j in range(lo, hi):
            found_lines.add(event_data[j][1])
    # строки с сигнатурами
    for (line_no, _sig, _pos) in matches:
        found_lines.add(line_no)
    return windows, matches, found_lines


# ---------------------------------------------------------------------------
# 3. Наивные эталоны для сверки (шаг 3 методики верификации)
# ---------------------------------------------------------------------------


def _naive_substring_positions(text: str, pattern: str) -> list[int]:
    """Эталон для поиска сигнатур: все вхождения через str.find (с перекрытиями)."""
    positions: list[int] = []
    start = 0
    while True:
        i = text.find(pattern, start)
        if i == -1:
            return positions
        positions.append(i)
        start = i + 1


def _naive_burst_windows(records: list[Record], event_type: str,
                         window: float, threshold: int) -> list[tuple[float, float, int]]:
    """Наивный эталон окон: двойной цикл O(k²) — только для сверки на малых данных."""
    times = [t for (t, _p, e, _d) in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    for t0 in times:
        cnt = sum(1 for t in times if t0 <= t < t0 + window)
        if cnt > threshold:
            result.append((t0, t0 + window, cnt))
    return result


# ---------------------------------------------------------------------------
# 4. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- хеш-таблица: граничные случаи и сверка с dict ---
    ht = HashTable()
    assert ht.get(("sshd", "AUTH_FAIL")) is None      # отсутствующий ключ
    ht.put(("sshd", "AUTH_FAIL"), 1)
    ht.put(("sshd", "AUTH_FAIL"), 2)                  # обновление, а не дубль
    assert ht.get(("sshd", "AUTH_FAIL")) == 2
    assert len(ht.items()) == 1
    rng = random.Random(0)
    reference: dict = {}
    ht2 = HashTable()
    for _ in range(500):                              # сверка с эталоном dict
        key = (f"proc{rng.randint(0, 9)}", f"ev{rng.randint(0, 4)}")
        value = rng.randint(0, 100)
        reference[key] = value
        ht2.put(key, value)
    assert sorted(ht2.items()) == sorted(reference.items())

    # --- частоты: пустой журнал и сверка с collections.Counter ---
    assert event_frequencies([]).items() == []
    demo: list[Record] = [
        (0.0, "init", "START", "boot sequence"),
        (1.5, "sshd", "AUTH_FAIL", "invalid password for root"),
        (2.0, "sshd", "AUTH_FAIL", "invalid password for admin"),
        (3.2, "cron", "EXEC", "job=backup"),
    ]
    ref = Counter((p, e) for (_t, p, e, _d) in demo)
    assert sorted(event_frequencies(demo).items()) == sorted(ref.items())

    # --- скользящее окно: граничные случаи и сверка с наивным эталоном ---
    assert burst_windows([], "AUTH_FAIL", WINDOW, 3) == []
    burst = [(float(i), "sshd", "AUTH_FAIL", "x") for i in range(6)]      # всплеск
    quiet = [(100.0 + 20.0 * i, "sshd", "AUTH_FAIL", "x") for i in range(4)]  # редкие
    events = burst + quiet
    assert burst_windows(events, "AUTH_FAIL", WINDOW, 4) == \
        _naive_burst_windows(events, "AUTH_FAIL", WINDOW, 4)
    assert burst_windows(quiet, "AUTH_FAIL", WINDOW, 1) == []             # не всплеск

    # --- поиск сигнатур: перекрытия, отсутствие вхождений, сверка с str.find ---
    text = "abababa segfault at 0xdead segfault"
    for pattern in ("aba", "segfault", "нет такой строки", "a"):
        assert find_all(text, pattern) == _naive_substring_positions(text, pattern)
    rec: list[Record] = [(0.0, "kernel", "MSG", text)]
    assert [(0, "segfault", 8), (0, "segfault", 27)] == find_signatures(rec, ["segfault"])

    # --- метрики детектора: типовой случай и пустые множества ---
    precision, recall = detector_metrics({1, 2, 3}, {2, 3, 4})
    assert abs(precision - 2 / 3) < 1e-9 and abs(recall - 2 / 3) < 1e-9
    assert detector_metrics(set(), {1}) == (0.0, 0.0)  # детектор ничего не нашёл
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 5. Бенчмарк этапов детектора (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

REPEATS = 5


def bench(fn, *args) -> float:
    """Медиана времени выполнения fn(*args) по REPEATS запускам, с прогревом."""
    fn(*args)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(records: list[Record],
                   event_type: str = "AUTH_FAIL",
                   threshold: int = 5,
                   signatures: list[str] | None = None) -> None:
    """Замеры этапов детектора на префиксах журнала разного размера."""
    if signatures is None:
        signatures = ["segfault"]
    sizes = [n for n in (1_000, 3_000, 10_000, 30_000, 100_000)
             if n <= len(records)]
    for n in sizes:
        prefix = records[:n]
        print(f"\nn={n}:")
        print(f"  частоты:    t={bench(event_frequencies, prefix):.6f} c")
        print(f"  окно {WINDOW:.0f} c:   t="
              f"{bench(burst_windows, prefix, event_type, WINDOW, threshold):.6f} c")
        print(f"  сигнатуры:  t="
              f"{bench(find_signatures, prefix, signatures):.6f} c")


# ---------------------------------------------------------------------------
# 6. Точка входа
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", help="путь к CSV-журналу (generate_data.py --only logs)")
    ap.add_argument("--answers", help="путь к файлу-ответу с позициями аномалий")
    ap.add_argument("--event-type", default="AUTH_FAIL",
                    help="контролируемый тип события (по варианту)")
    ap.add_argument("--threshold", type=int, default=5,
                    help="порог всплеска (по варианту)")
    ap.add_argument("--signatures", default="segfault,invalid password",
                    help="сигнатуры через запятую (по варианту)")
    args = ap.parse_args()
    seed = 45
    random.seed(seed)
    self_check()

    signatures = [s for s in args.signatures.split(",") if s]
    if not args.log:
        return

    records = parse_log(args.log)
    print(f"\nПрочитано записей: {len(records)}")
    print(f"Параметры варианта: event_type={args.event_type!r}, "
          f"threshold={args.threshold}, signatures={signatures}")

    run_benchmarks(records, args.event_type, args.threshold, signatures)

    windows, matches, found_lines = detect_anomalies(
        records, args.event_type, args.threshold, signatures)

    print("\n=== Найденные аномалии ===")
    print(f"Всплесковых окон (тип {args.event_type}, порог {args.threshold}, "
          f"окно {WINDOW:.0f} с): {len(windows)}")
    for i, (t0, t1, cnt) in enumerate(windows, 1):
        print(f"  [{i}] окно [{t0:.2f}; {t1:.2f}), событий: {cnt}")
    print(f"\nСигнатурных вхождений: {len(matches)}")
    for i, (line_no, sig, pos) in enumerate(matches, 1):
        print(f"  [{i}] строка {line_no}, сигнатура «{sig}», позиция {pos}")
    print(f"\nУникальных аномальных строк: {len(found_lines)}")

    if args.answers:
        answer_lines = load_answer_positions(args.answers)
        precision, recall = detector_metrics(found_lines, answer_lines)
        tp = len(found_lines & answer_lines)
        fp = len(found_lines - answer_lines)
        fn = len(answer_lines - found_lines)
        print("\n=== Верификация по файлу-ответу ===")
        print(f"Эталонных строк: {len(answer_lines)}")
        print(f"Найдено строк:   {len(found_lines)}")
        print(f"TP = {tp}, FP = {fp}, FN = {fn}")
        print(f"Precision = {precision:.4f}")
        print(f"Recall    = {recall:.4f}")


if __name__ == "__main__":
    main()
