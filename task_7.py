"""Задача 7. Dask DataFrame: данные, не помещающиеся в RAM."""
import time

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils import DATA_DIR, mb

N_ROWS = 5_000_000
CHUNK = 500_000                      # строк в одной row group / партиции
PATH = DATA_DIR / "big_data.parquet"

# ---------------------------------------------------------------- 7.1
# Пишем файл порциями, чтобы не держать все 5 млн строк в памяти сразу
if not PATH.exists():
    rng = np.random.default_rng(42)
    writer = None
    t0 = time.perf_counter()
    for start in range(0, N_ROWS, CHUNK):
        part = pd.DataFrame(
            {
                "id": np.arange(start, start + CHUNK),
                "region": rng.choice(["North", "South", "West", "East", "Center"], CHUNK),
                "category": rng.choice([f"cat_{i:02d}" for i in range(20)], CHUNK),
                "amount": rng.gamma(2.0, 300.0, CHUNK),
                "quantity": rng.integers(1, 100, CHUNK),
            }
        )
        tbl = pa.Table.from_pandas(part, preserve_index=False)
        writer = writer or pq.ParquetWriter(PATH, tbl.schema)
        writer.write_table(tbl)               # одна порция = одна row group
    writer.close()
    print(f"7.1 Записан {PATH.name}: {N_ROWS:,} строк за {time.perf_counter() - t0:.1f} с")
print(f"7.1 Файл {PATH.name}: {mb(PATH.stat().st_size):.1f} МБ, "
      f"row groups = {pq.ParquetFile(PATH).num_row_groups}\n")


def pandas_job():
    df = pd.read_parquet(PATH)
    res = (
        df[df["amount"] > 500]
        .groupby("region")
        .agg(total=("amount", "sum"), avg=("amount", "mean"), orders=("id", "count"))
    )
    return res.sort_index()


# ---------------------------------------------------------------- 7.2
# Каждая row group -> отдельная партиция Dask
ddf = dd.read_parquet(PATH, split_row_groups=True)
print("7.2 Dask DataFrame:")
print(f"    партиций: {ddf.npartitions}")
print(f"    столбцы/типы: {dict(ddf.dtypes.astype(str))}")
print("    (данные ещё не загружены - читаются лениво)\n")

# ---------------------------------------------------------------- 7.3
lazy = (
    ddf[ddf["amount"] > 500]
    .groupby("region")
    .agg({"amount": ["sum", "mean"], "id": "count"})
)
print("7.3 Ленивое вычисление - тип результата до compute():", type(lazy).__name__)
print(lazy)                       # только метаданные
t0 = time.perf_counter()
dask_res = lazy.compute()
print(f"    после .compute() ({time.perf_counter() - t0:.2f} с):")
dask_res.columns = ["total", "avg", "orders"]
dask_res = dask_res.sort_index()
print(dask_res, "\n")

# ---------------------------------------------------------------- 7.4
print("7.4 Сравнение времени (чтение с диска + фильтр + groupby), лучшее из 3:")
def dask_job():
    r = (
        dd.read_parquet(PATH, split_row_groups=True)
        .pipe(lambda d: d[d["amount"] > 500])
        .groupby("region")
        .agg({"amount": ["sum", "mean"], "id": "count"})
        .compute()
    )
    r.columns = ["total", "avg", "orders"]
    return r.sort_index()

times = {}
for name, job in (("pandas", pandas_job), ("dask", dask_job)):
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        res = job()
        best = min(best, time.perf_counter() - t0)
    times[name] = (best, res)
    print(f"    {name:7s}: {best:.2f} с")

pd.testing.assert_frame_equal(
    times["pandas"][1], times["dask"][1], check_dtype=False, check_index_type=False, check_exact=False
)
print("    Результаты pandas и Dask совпадают: OK")
print(f"    Ускорение Dask: {times['pandas'][0] / times['dask'][0]:.2f}x "
      f"(доступно ядер: {__import__('os').cpu_count()})")
print(
    "\nВывод: Dask выигрывает за счёт параллелизма по ядрам и, главное, потому что "
    "обрабатывает партиции по очереди и не требует загружать весь файл в RAM. "
    "На 1 ядре и данных, помещающихся в память, выигрыша по времени может не быть."
)
