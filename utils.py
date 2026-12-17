"""Общие вспомогательные функции для лабораторной работы (pandas + Apache Arrow)."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Все генерируемые файлы лежат в папке data/ (она в .gitignore)
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

LETTERS = np.frombuffer(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", dtype=np.uint8
)


def mb(n_bytes: float) -> float:
    """Байты -> мегабайты."""
    return n_bytes / 1024 ** 2


def best_time(func, repeat: int = 3):
    """Запускает func() repeat раз, возвращает (лучшее время в сек., результат)."""
    best, result = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = func()
        best = min(best, time.perf_counter() - t0)
    return best, result


def random_letters(rng, n: int, min_len: int, max_len: int) -> list:
    """n случайных строк из латинских букв длиной [min_len, max_len]."""
    idx = rng.integers(0, len(LETTERS), size=(n, max_len))
    chars = LETTERS[idx]
    lengths = rng.integers(min_len, max_len + 1, size=n)
    return [chars[i, : lengths[i]].tobytes().decode("ascii") for i in range(n)]


def make_lab_data(n: int = 200_000, seed: int = 42) -> pd.DataFrame:
    """DataFrame из задачи 4: id, category, description (15% None), value."""
    rng = np.random.default_rng(seed)
    description = np.array(random_letters(rng, n, 20, 50), dtype=object)
    description[rng.random(n) < 0.15] = None
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "category": rng.choice(["A", "B", "C", "D"], size=n),
            "description": description,
            # нормальное распределение, чтобы были и отрицательные значения
            "value": rng.normal(loc=0.0, scale=100.0, size=n),
        }
    )


def ensure_lab_csv(n: int = 200_000) -> Path:
    """Создаёт lab_data.csv, если его ещё нет (нужен задачам 4 и 5)."""
    path = DATA_DIR / "lab_data.csv"
    if not path.exists():
        make_lab_data(n).to_csv(path, index=False)
    return path
