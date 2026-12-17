"""Задача 3. types_mapper=pd.ArrowDtype при конвертации PyArrow -> pandas."""
import datetime as dt

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

# ---------------------------------------------------------------- 3.1
table = pa.table(
    {
        "id": pa.array([1, 2, None, 4, 5], type=pa.int64()),
        "name": pa.array(["Анна", "Борис", None, "Дмитрий", "Елена"], type=pa.string()),
        "created": pa.array(
            [dt.datetime(2024, 1, d) if d != 3 else None for d in range(1, 6)],
            type=pa.timestamp("ms"),
        ),
        "active": pa.array([True, False, None, True, False], type=pa.bool_()),
    }
)
print("=== 3.1 PyArrow Table ===")
print(table.schema, "\n")

# ---------------------------------------------------------------- 3.2
df_arrow = table.to_pandas(types_mapper=pd.ArrowDtype)
print("=== 3.2 to_pandas(types_mapper=pd.ArrowDtype) ===")
print(df_arrow, "\n")
print(df_arrow.dtypes.to_string(), "\n")

# ---------------------------------------------------------------- 3.3
df_plain = table.to_pandas()
print("=== 3.3 Обычный to_pandas() ===")
print(df_plain, "\n")
cmp = pd.DataFrame(
    {
        "обычный to_pandas()": df_plain.dtypes.astype(str),
        "types_mapper=ArrowDtype": df_arrow.dtypes.astype(str),
    }
)
print(cmp.to_string(), "\n")
print("Пропуски в 'id':  plain ->", df_plain["id"].tolist())
print("                  arrow ->", df_arrow["id"].tolist())
print("Память (deep, байт):  plain =", df_plain.memory_usage(deep=True).sum(),
      "| arrow =", df_arrow.memory_usage(deep=True).sum(), "\n")

# ---------------------------------------------------------------- 3.4
print("=== 3.4 Сценарий: данные приходят из внешнего источника в формате Arrow ===")


def external_source() -> bytes:
    """Имитация внешней системы (DuckDB/Spark/Flight): отдаёт Arrow IPC stream."""
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


payload = external_source()
print(f"Получено {len(payload)} байт Arrow IPC")
received = ipc.open_stream(pa.py_buffer(payload)).read_all()
df_ext = received.to_pandas(types_mapper=pd.ArrowDtype)
print(df_ext.dtypes.to_string())
assert all(isinstance(t, pd.ArrowDtype) for t in df_ext.dtypes)
print("Все столбцы - ArrowDtype: OK")

# бонус: выборочный маппинг - только строки в Arrow, остальное как обычно
df_mixed = received.to_pandas(
    types_mapper=lambda t: pd.ArrowDtype(t) if pa.types.is_string(t) else None
)
print("\nБонус - только строки в Arrow:")
print(df_mixed.dtypes.to_string())
