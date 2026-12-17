"""Задача 2. Явное управление Arrow-типами."""
import numpy as np
import pandas as pd
import pyarrow as pa

from utils import DATA_DIR, make_lab_data

# ---------------------------------------------------------------- 2.1
print("=== 2.1 Series int64[pyarrow] с пропусками ===")
s_int = pd.Series([1, None, 3, None, 5], dtype="int64[pyarrow]")
print(s_int)
print("dtype:", s_int.dtype, "| isna:", s_int.isna().tolist())
print("sum:", s_int.sum(), "| s + 10 ->", (s_int + 10).tolist())
# для сравнения: обычный NumPy-int с пропусками превращается в float64 и NaN
s_np = pd.Series([1, None, 3, None, 5])
print("Без Arrow:", s_np.dtype, "->", s_np.tolist(), "\n")

# ---------------------------------------------------------------- 2.2
print("=== 2.2 pd.ArrowDtype(pa.string()) vs 'string[pyarrow]' ===")
data = ["apple", None, "banana", "cherry"]
s_a = pd.Series(data, dtype=pd.ArrowDtype(pa.string()))
s_b = pd.Series(data, dtype="string[pyarrow]")

print(f"{'':28s}{'ArrowDtype(pa.string())':28s}{'string[pyarrow]':28s}")
rows = {
    "dtype": (s_a.dtype, s_b.dtype),
    "класс dtype": (type(s_a.dtype).__name__, type(s_b.dtype).__name__),
    "класс массива": (type(s_a.array).__name__, type(s_b.array).__name__),
    "s == 'apple' даёт": ((s_a == "apple").dtype, (s_b == "apple").dtype),
    "s.str.len() даёт": (s_a.str.len().dtype, s_b.str.len().dtype),
    "пропуск": (s_a[1], s_b[1]),
}
for k, (a, b) in rows.items():
    print(f"{k:28s}{str(a):28s}{str(b):28s}")
print("dtype равны:", s_a.dtype == s_b.dtype)
print("Значения равны:", s_a.astype(object).equals(s_b.astype(object)), "\n")

# ---------------------------------------------------------------- 2.3
print("=== 2.3 Чтение Parquet с dtype_backend='pyarrow' ===")
path = DATA_DIR / "lab_data.parquet"
make_lab_data(100_000).to_parquet(path, index=False)

df_default = pd.read_parquet(path)
df_pa = pd.read_parquet(path, dtype_backend="pyarrow")
print("По умолчанию:\n", df_default.dtypes.to_string())
print("dtype_backend='pyarrow':\n", df_pa.dtypes.to_string(), "\n")

# ---------------------------------------------------------------- 2.4
print("=== 2.4 Round-trip: DataFrame -> Parquet -> pandas ===")
df = pd.DataFrame(
    {
        "int_arrow": pd.array([1, None, 3], dtype=pd.ArrowDtype(pa.int64())),
        "str_arrow": pd.array(["x", None, "z"], dtype=pd.ArrowDtype(pa.string())),
        "str_string_pyarrow": pd.array(["x", None, "z"], dtype="string[pyarrow]"),
        "ts_arrow": pd.array(
            pd.to_datetime(["2024-01-01", None, "2024-03-01"]),
            dtype=pd.ArrowDtype(pa.timestamp("ms")),
        ),
        "bool_arrow": pd.array([True, None, False], dtype=pd.ArrowDtype(pa.bool_())),
    }
)
rt_path = DATA_DIR / "roundtrip.parquet"
df.to_parquet(rt_path, index=False)

back_plain = pd.read_parquet(rt_path)
back_arrow = pd.read_parquet(rt_path, dtype_backend="pyarrow")

cmp = pd.DataFrame(
    {
        "исходный": df.dtypes.astype(str),
        "read_parquet()": back_plain.dtypes.astype(str),
        "dtype_backend='pyarrow'": back_arrow.dtypes.astype(str),
    }
)
print(cmp.to_string())
all_arrow = all(isinstance(t, pd.ArrowDtype) for t in back_arrow.dtypes)
print("\nВсе столбцы ArrowDtype после dtype_backend='pyarrow':", all_arrow)
print("Данные совпали:", back_arrow.astype(object).equals(df.astype(object)))
print(
    "\nВывод: надёжный способ сохранить Arrow-типы после Parquet - "
    "read_parquet(..., dtype_backend='pyarrow'); string[pyarrow] - это StringDtype, "
    "а не ArrowDtype, и по пути может превратиться в другой тип."
)
