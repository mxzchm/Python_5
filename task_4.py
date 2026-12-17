"""Задача 4. PyArrow-бэкенд при чтении CSV и оценка памяти."""
import pandas as pd

from utils import DATA_DIR, make_lab_data, mb

# ---------------------------------------------------------------- 4.1
df = make_lab_data(200_000)
print("4.1 Сгенерирован DataFrame:", df.shape)
print(df.head(), "\n")
print(f"    Доля None в description: {df['description'].isna().mean():.1%}")
lens = df["description"].dropna().str.len()
print(f"    Длина description: min={lens.min()}, max={lens.max()}\n")

# ---------------------------------------------------------------- 4.2
csv_path = DATA_DIR / "lab_data.csv"
df.to_csv(csv_path, index=False)
print(f"4.2 Сохранено в {csv_path.name}: {csv_path.stat().st_size / 1024 ** 2:.1f} МБ на диске\n")

# ---------------------------------------------------------------- 4.3
df_std = pd.read_csv(csv_path)
df_pa = pd.read_csv(csv_path, dtype_backend="pyarrow")

for title, d in (("Стандартно: pd.read_csv()", df_std),
                 ("PyArrow:    pd.read_csv(dtype_backend='pyarrow')", df_pa)):
    print(f"4.3 {title}")
    print(d.dtypes.to_string())
    print(f"    memory_usage(deep=True).sum() = {mb(d.memory_usage(deep=True).sum()):.2f} МБ\n")

m_std = df_std.memory_usage(deep=True).sum()
m_pa = df_pa.memory_usage(deep=True).sum()
print(f"Итого: {mb(m_std):.2f} МБ -> {mb(m_pa):.2f} МБ, "
      f"экономия {100 * (1 - m_pa / m_std):.1f}% ({m_std / m_pa:.1f}x)")
print("Пропусков в description: стандартно =", df_std["description"].isna().sum(),
      "| pyarrow =", df_pa["description"].isna().sum())
