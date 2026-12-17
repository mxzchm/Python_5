"""Задача 8. Modin - drop-in замена pandas.

Запуск:  python task_8.py            # 8.1-8.2 и 8.3
         python task_8.py compare    # только 8.1-8.2 (сравнение с pandas)
         python task_8.py ooc        # только 8.3 (данные больше памяти)
"""
import os
import sys
import time

# Движок Modin выбираем ДО импорта modin.pandas
os.environ.setdefault("MODIN_ENGINE", "dask")

import dask
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from distributed import Client

from utils import DATA_DIR, mb

N_ROWS = 3_000_000
PATH = DATA_DIR / "modin_data.parquet"

# Параметры out-of-core (можно менять переменными окружения)
OOC_ROWS = int(os.environ.get("OOC_ROWS", 30_000_000))   # 30 млн x 5 столбцов x 8 байт ~ 1.2 ГБ
OOC_WORKER_MEM = os.environ.get("OOC_WORKER_MEM", "1GiB")  # лимит памяти воркера Dask
OOC_PATH = DATA_DIR / "modin_ooc.parquet"


def prepare_small():
    if PATH.exists():
        return
    rng = np.random.default_rng(1)
    pd.DataFrame(
        {
            "id": np.arange(N_ROWS),
            "region": rng.choice(["North", "South", "West", "East", "Center"], N_ROWS),
            "amount": rng.gamma(2.0, 300.0, N_ROWS),
            "quantity": rng.integers(1, 100, N_ROWS),
        }
    ).to_parquet(PATH, index=False)


def prepare_big():
    """Большой файл пишется порциями по 1 млн строк - в памяти он целиком не нужен."""
    if OOC_PATH.exists():
        return
    rng = np.random.default_rng(2)
    writer = None
    for start in range(0, OOC_ROWS, 1_000_000):
        n = min(1_000_000, OOC_ROWS - start)
        tbl = pa.table(
            {
                "id": np.arange(start, start + n),
                "key": rng.integers(0, 10, n),
                "a": rng.random(n),
                "b": rng.random(n),
                "c": rng.random(n),
            }
        )
        writer = writer or pq.ParquetWriter(OOC_PATH, tbl.schema)
        writer.write_table(tbl)
    writer.close()


def run(pd_module, label):
    """ОДИН И ТОТ ЖЕ код для pandas и Modin - меняется только pd_module."""
    t0 = time.perf_counter()
    df = pd_module.read_parquet(PATH)
    t_read = time.perf_counter() - t0

    t0 = time.perf_counter()
    df["revenue"] = df["amount"] * df["quantity"]
    res = (
        df[df["amount"] > 300]
        .groupby("region")
        .agg(revenue=("revenue", "sum"), avg=("amount", "mean"), n=("id", "count"))
    )
    res = res._to_pandas() if hasattr(res, "_to_pandas") else res   # Modin -> pandas
    t_op = time.perf_counter() - t0
    print(f"  {label:7s}: чтение {t_read:6.2f} с | операции {t_op:6.2f} с | всего {t_read + t_op:6.2f} с")
    return res.sort_index(), t_read + t_op


def part_compare():
    prepare_small()
    # ------------------------------------------------------------ 8.1
    print(f"8.1 Одна и та же операция в pandas и Modin ({N_ROWS:,} строк, ядер: {os.cpu_count()})")
    res_pd, t_pd = run(pd, "pandas")

    client = Client(n_workers=os.cpu_count() or 1, threads_per_worker=1, memory_limit="1GiB")
    import modin.pandas as mpd        # <- единственное отличие: import modin.pandas as pd

    run(mpd, "modin")                 # прогрев (запуск воркеров, импорты)
    res_mo, t_mo = run(mpd, "modin")
    pd.testing.assert_frame_equal(res_pd, res_mo, check_dtype=False, check_exact=False)
    print("  Результаты pandas и Modin совпадают: OK")

    # ------------------------------------------------------------ 8.2
    kind = "ускорение" if t_pd > t_mo else "замедление"
    print(f"\n8.2 Время: pandas {t_pd:.2f} с, modin {t_mo:.2f} с -> "
          f"{kind} {max(t_pd / t_mo, t_mo / t_pd):.2f}x")
    print("    Modin даёт выигрыш на многоядерных машинах и больших данных; на 1 ядре и "
          "небольших данных\n    накладные расходы на распараллеливание его съедают.")
    client.close()


def part_ooc():
    prepare_big()
    in_mem = OOC_ROWS * 5 * 8
    limit = int(OOC_WORKER_MEM.replace("GiB", "")) * 1024 ** 3
    print(f"8.3 Out-of-core: данные в памяти ~{mb(in_mem):.0f} МБ, лимит памяти воркера "
          f"{mb(limit):.0f} МБ\n    -> данные в {in_mem / limit:.1f}x больше лимита, "
          "лишние партиции Dask сбрасывает (spill) на диск")

    # terminate=False: nanny не убивает воркер при пике, а Dask сбрасывает данные на диск
    dask.config.set({"distributed.worker.memory.terminate": False})
    client = Client(n_workers=1, threads_per_worker=1, memory_limit=OOC_WORKER_MEM)
    import modin.config as cfg
    import modin.pandas as mpd

    cfg.NPartitions.put(24)          # много небольших партиций -> их можно сбрасывать по одной
    t0 = time.perf_counter()
    big = mpd.read_parquet(OOC_PATH)
    print(f"    read_parquet: {time.perf_counter() - t0:.1f} с")

    t0 = time.perf_counter()
    stats = big[["a", "b", "c"]].agg(["mean", "sum", "max"])._to_pandas()
    print(f"    agg(mean/sum/max) за {time.perf_counter() - t0:.1f} с:")
    print(stats)
    t0 = time.perf_counter()
    cnt = int((big["a"] > 0.9).sum())
    print(f"    строк с a > 0.9: {cnt:,} (за {time.perf_counter() - t0:.1f} с)")
    client.close()

    # Проверка: считаем то же самое обычным pandas, столбец за столбцом
    ref = pd.DataFrame(
        {c: pd.read_parquet(OOC_PATH, columns=[c])[c].agg(["mean", "sum", "max"]) for c in "abc"}
    )
    pd.testing.assert_frame_equal(ref, stats, check_exact=False, rtol=1e-9)
    ref_cnt = int((pd.read_parquet(OOC_PATH, columns=["a"])["a"] > 0.9).sum())
    assert ref_cnt == cnt
    print("    Результаты совпадают с обычным pandas: OK")
    print("    Примечание: тяжёлые операции с перемешиванием (groupby по многим партициям, "
          "join, sort)\n    требуют заметно больше RAM, чем лёгкие редукции.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "compare"):
        part_compare()
    if what in ("all", "ooc"):
        if what == "all":
            print()
        part_ooc()
