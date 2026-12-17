"""Задача 5. DataFrame -> Arrow Table, фильтрация и агрегация."""
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from utils import ensure_lab_csv

csv_path = ensure_lab_csv()
# DataFrame из предыдущей задачи (PyArrow-бэкенд)
df_arrow = pd.read_csv(csv_path, dtype_backend="pyarrow")

# ---------------------------------------------------------------- 5.1
table = pa.Table.from_pandas(df_arrow)
print("5.1 Создана pa.Table из pandas DataFrame")

# ---------------------------------------------------------------- 5.2
print("\n5.2 Схема:")
print(table.schema)
print("Строк:", table.num_rows)

# ---------------------------------------------------------------- 5.3
mask = pc.and_(
    pc.greater(table["value"], 0),
    pc.not_equal(table["category"], "D"),
)
filtered_table = table.filter(mask)
print(f"\n5.3 После фильтра value > 0 и category != 'D': {filtered_table.num_rows} строк "
      f"({filtered_table.num_rows / table.num_rows:.1%})")
print("Категории в результате:", sorted(pc.unique(filtered_table["category"]).to_pylist()))

# ---------------------------------------------------------------- 5.4
agg_table = filtered_table.group_by("category").aggregate([("value", "mean")]).sort_by("category")
print("\n5.4 Среднее value по категориям (pyarrow.Table.group_by):")
print(agg_table.to_pandas())

# проверка тем же результатом через pandas
check = (
    filtered_table.to_pandas(types_mapper=pd.ArrowDtype)
    .groupby("category")["value"].mean()
    .astype("float64")
)
diff = (agg_table.to_pandas().set_index("category")["value_mean"] - check).abs().max()
print(f"Совпадение с pandas groupby: max |diff| = {diff:.2e}")

# ---------------------------------------------------------------- 5.5
result = agg_table.to_pandas(types_mapper=pd.ArrowDtype)
filtered_df = filtered_table.to_pandas(types_mapper=pd.ArrowDtype)
print("\n5.5 Результат агрегации в pandas (types_mapper=pd.ArrowDtype):")
print(result)

# ---------------------------------------------------------------- 5.6
print("\n5.6 Проверка типов:")
for name, frame in (("агрегат", result), ("отфильтрованная таблица", filtered_df)):
    print(f"  {name}:")
    for col, dtype in frame.dtypes.items():
        print(f"    {col:12s} {str(dtype):20s} ArrowDtype? {isinstance(dtype, pd.ArrowDtype)}")
    assert all(isinstance(t, pd.ArrowDtype) for t in frame.dtypes)
print("Все столбцы - ArrowDtype, а не NumPy-типы: OK")
