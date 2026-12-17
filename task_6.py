"""Задача 6. Parquet-датасет: партиционирование и pushdown-фильтрация."""
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from utils import DATA_DIR

N = 300_000
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 6.1
df = pd.DataFrame(
    {
        "order_id": np.arange(N),
        "region": rng.choice(["North", "South", "West", "East"], size=N),
        "order_date": pd.Timestamp("2023-01-01")
        + pd.to_timedelta(rng.integers(0, 731, size=N), unit="D"),   # 2023-01-01 .. 2024-12-31
        "amount": rng.gamma(shape=2.0, scale=300.0, size=N) + 0.01,   # всегда > 0
        "customer": [f"cust_{i}" for i in rng.integers(1, 50_000, size=N)],
    }
)
print("6.1 Сгенерировано:", df.shape)
print(df.head(), "\n")

# ---------------------------------------------------------------- 6.2
df["year"] = df["order_date"].dt.year
print("6.2 Добавлен year:", df["year"].value_counts().sort_index().to_dict(), "\n")

# ---------------------------------------------------------------- 6.3
root = DATA_DIR / "sales_parquet"
if root.exists():
    shutil.rmtree(root)
pq.write_to_dataset(
    pa.Table.from_pandas(df, preserve_index=False),
    root_path=str(root),
    partition_cols=["region", "year"],
)
print("6.3 Структура датасета:")
for p in sorted(root.rglob("*.parquet")):
    print("   ", p.relative_to(root))
print()

# ---------------------------------------------------------------- 6.4
# способ 1: pandas + filters (pushdown в pyarrow)
filters = [("region", "==", "North"), ("amount", ">", 500)]
df_pd = pd.read_parquet(root, filters=filters)
print(f"6.4 pd.read_parquet(filters=...): {len(df_pd)} строк")

# способ 2: pyarrow.dataset
dataset = ds.dataset(root, format="parquet", partitioning="hive")
expr = (ds.field("region") == "North") & (ds.field("amount") > 500)

# ---------------------------------------------------------------- 6.5
n_before = len(list(dataset.get_fragments()))
n_after = len(list(dataset.get_fragments(filter=ds.field("region") == "North")))
print(f"\n6.5 Фрагментов (файлов) до фильтра: {n_before}, "
      f"после фильтра region == 'North': {n_after}")
print("    (партиции других регионов вообще не читаются - partition pruning)")

table_f = dataset.to_table(filter=expr)
df_ds = table_f.to_pandas(types_mapper=pd.ArrowDtype)
print(f"    pyarrow.dataset.to_table(filter=...): {len(df_ds)} строк")
print(df_ds.dtypes.to_string())

# ---------------------------------------------------------------- 6.6
print("\n6.6 Сравнение:")
print(f"    pandas filters : {len(df_pd)}")
print(f"    arrow dataset  : {len(df_ds)}")
print(f"    исходный df    : {len(df[(df.region == 'North') & (df.amount > 500)])}")
assert len(df_pd) == len(df_ds) == len(df[(df.region == "North") & (df.amount > 500)])
assert set(df_pd["order_id"]) == set(df_ds["order_id"].astype("int64"))
print("    Количество строк и набор order_id совпадают: OK")
