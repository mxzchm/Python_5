"""Задача 9. Комплексный сценарий: Arrow + Dask + оптимизация."""
import os
import time

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils import DATA_DIR, mb

N_ROWS = 4_000_000
CHUNK = 500_000
PATH = DATA_DIR / "big_arrow.parquet"

# ---------------------------------------------------------------- 9.1
# Большой Parquet-файл с явной Arrow-схемой (nullable int/bool/timestamp, строки)
schema = pa.schema(
    [
        ("id", pa.int64()),
        ("region", pa.string()),
        ("product", pa.string()),
        ("amount", pa.float64()),
        ("quantity", pa.int32()),
        ("created", pa.timestamp("ms")),
        ("is_returned", pa.bool_()),
    ]
)
if not PATH.exists():
    rng = np.random.default_rng(7)
    regions = np.array(["North", "South", "West", "East", "Center"])
    products = np.array([f"product_{i:03d}" for i in range(200)])
    with pq.ParquetWriter(PATH, schema) as writer:
        for start in range(0, N_ROWS, CHUNK):
            n = CHUNK
            quantity = pa.array(rng.integers(1, 50, n), type=pa.int32(),
                                mask=rng.random(n) < 0.05)           # 5% пропусков
            returned = pa.array(rng.random(n) < 0.1, type=pa.bool_(),
                                mask=rng.random(n) < 0.02)
            created = pa.array(
                (np.datetime64("2023-01-01", "ms")
                 + rng.integers(0, 730 * 86_400_000, n).astype("timedelta64[ms]")),
                type=pa.timestamp("ms"),
            )
            writer.write_table(
                pa.table(
                    {
                        "id": pa.array(np.arange(start, start + n), type=pa.int64()),
                        "region": pa.array(rng.choice(regions, n), type=pa.string()),
                        "product": pa.array(rng.choice(products, n), type=pa.string()),
                        "amount": pa.array(rng.gamma(2.0, 300.0, n), type=pa.float64()),
                        "quantity": quantity,
                        "created": created,
                        "is_returned": returned,
                    },
                    schema=schema,
                )
            )
print(f"9.1 Файл {PATH.name}: {N_ROWS:,} строк, {mb(PATH.stat().st_size):.0f} МБ, "
      f"row groups = {pq.ParquetFile(PATH).num_row_groups}\n")


def chain(df):
    """Цепочка: фильтрация -> группировка -> агрегация (одинакова для всех вариантов)."""
    f = df[(df["amount"] > 400) & (df["quantity"] > 10)]
    return f.groupby(["region", "product"]).agg(
        total=("amount", "sum"), avg_qty=("quantity", "mean"), orders=("id", "count")
    )


def normalize(res):
    """Приводим результаты трёх вариантов к одному виду для сравнения."""
    res = res.reset_index()
    res[["region", "product"]] = res[["region", "product"]].astype(str)
    num = ["total", "avg_qty", "orders"]
    res[num] = res[num].astype("float64")
    return res.sort_values(["region", "product"]).set_index(["region", "product"])


results, rows = {}, []

# ---------------------------------------------------------------- классический pandas
t0 = time.perf_counter()
df_np = pd.read_parquet(PATH)                       # NumPy-backed (object / float64 / ...)
t_load = time.perf_counter() - t0
mem = mb(df_np.memory_usage(deep=True).sum())
t0 = time.perf_counter()
res = chain(df_np)
t_op = time.perf_counter() - t0
rows.append(("pandas (NumPy)", t_load, t_op, mem))
results["pandas (NumPy)"] = res
print("pandas (NumPy) dtypes:", dict(df_np.dtypes.astype(str)))
del df_np

# ---------------------------------------------------------------- pandas + Arrow
t0 = time.perf_counter()
df_pa = pd.read_parquet(PATH, dtype_backend="pyarrow")
t_load = time.perf_counter() - t0
mem = mb(df_pa.memory_usage(deep=True).sum())
t0 = time.perf_counter()
res = chain(df_pa)
t_op = time.perf_counter() - t0
rows.append(("pandas (Arrow)", t_load, t_op, mem))
results["pandas (Arrow)"] = res
print("pandas (Arrow) dtypes:", dict(df_pa.dtypes.astype(str)))
del df_pa

# ---------------------------------------------------------------- 9.2 + 9.3 Dask + Arrow
t0 = time.perf_counter()
ddf = dd.read_parquet(PATH, dtype_backend="pyarrow", split_row_groups=True)
t_load = time.perf_counter() - t0                    # только построение графа (ленивая загрузка)
print(f"\n9.2 Dask (Arrow): партиций = {ddf.npartitions}, "
      f"dtypes = {dict(ddf.dtypes.astype(str))}")
lazy = chain(ddf)
t0 = time.perf_counter()
res = lazy.compute()
t_op = time.perf_counter() - t0
parts_mem = mb(ddf.get_partition(0).compute().memory_usage(deep=True).sum())
rows.append(("Dask (Arrow)", t_load, t_op, parts_mem))   # память = 1 партиция
results["Dask (Arrow)"] = res

# ---------------------------------------------------------------- 9.4 сравнение
print("\n9.4 Сравнение трёх вариантов "
      f"(ядер: {os.cpu_count()}, {N_ROWS:,} строк):")
print(f"{'вариант':18s}{'загрузка, с':>13s}{'операции, с':>13s}{'всего, с':>11s}{'память, МБ':>13s}")
for name, tl, to, m in rows:
    print(f"{name:18s}{tl:13.2f}{to:13.2f}{tl + to:11.2f}{m:13.1f}")
print("(для Dask память - одна партиция, т.е. пиковая нагрузка на воркер, "
      "а не весь датасет; загрузка Dask - только построение графа)")

# результаты должны совпадать
ref = normalize(results["pandas (NumPy)"])
for name in ("pandas (Arrow)", "Dask (Arrow)"):
    other = normalize(results[name])
    pd.testing.assert_frame_equal(ref, other, check_exact=False, rtol=1e-6)
print("\nРезультаты всех трёх вариантов совпадают: OK")
print(ref.head(5))
