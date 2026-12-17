"""Задача 1. Потребление памяти: NumPy object vs Arrow."""
import numpy as np
import pandas as pd
import pyarrow as pa

from utils import best_time, mb

N = 1_000_000
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 1.1
# 3 строковых столбца, по 1000 различных значений в каждом
cities = np.array([f"city_{i:04d}" for i in range(1000)])
products = np.array([f"product_name_{i:04d}" for i in range(1000)])
categories = np.array([f"category_{i:03d}" for i in range(100)])

df_np = pd.DataFrame(
    {
        # astype(object) -> каждая строка - отдельный Python-объект (как в классическом pandas)
        "city": rng.choice(cities, N).astype(object),
        "product": rng.choice(products, N).astype(object),
        "category": rng.choice(categories, N).astype(object),
    }
)
print(f"1.1 Создан DataFrame: {df_np.shape[0]:,} строк, {df_np.shape[1]} столбца")
print(df_np.dtypes.to_string(), end="\n\n")

# ---------------------------------------------------------------- 1.2
mem_np = df_np.memory_usage(deep=True)
print("1.2 Память, NumPy object (МБ):")
print((mem_np / 1024 ** 2).round(2).to_string())
print(f"    ИТОГО: {mb(mem_np.sum()):.2f} МБ\n")

# ---------------------------------------------------------------- 1.3
df_arrow = df_np.astype(pd.ArrowDtype(pa.string()))
mem_ar = df_arrow.memory_usage(deep=True)
print("1.3 Память, Arrow string (МБ):")
print((mem_ar / 1024 ** 2).round(2).to_string())
print(f"    ИТОГО: {mb(mem_ar.sum()):.2f} МБ")
saving = 100 * (1 - mem_ar.sum() / mem_np.sum())
print(f"    Экономия: {saving:.1f}% ({mem_np.sum() / mem_ar.sum():.1f}x меньше)\n")

# ---------------------------------------------------------------- 1.4
print("1.4 Скорость groupby (лучшее из 3 запусков):")
tests = {
    "groupby('city')['product'].nunique()": lambda d: d.groupby("city")["product"].nunique(),
    "groupby(['city','category']).size()": lambda d: d.groupby(["city", "category"]).size(),
    "groupby('category')['city'].count()": lambda d: d.groupby("category")["city"].count(),
}
print(f"{'операция':42s}{'object, c':>12s}{'arrow, c':>12s}{'ускорение':>12s}")
for name, op in tests.items():
    t_np, r_np = best_time(lambda: op(df_np))
    t_ar, r_ar = best_time(lambda: op(df_arrow))
    # проверка, что результаты совпадают
    assert (r_np.to_numpy().astype("int64") == r_ar.to_numpy().astype("int64")).all()
    print(f"{name:42s}{t_np:12.3f}{t_ar:12.3f}{t_np / t_ar:11.2f}x")

print(
    "\nВывод: Arrow заметно экономит память на строках; скорость groupby зависит "
    "от версии pandas/pyarrow и типа операции - всегда измеряйте на своих данных."
)
