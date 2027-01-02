"""Загрузка и проверка датасета Fake News."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from avo_deep1 import config


class DataLoadError(Exception):
    """Ошибка загрузки или проверки датасета."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_in_kaggle_input() -> Path | None:
    """Ищет fake_or_real_news.csv в /kaggle/input/."""
    root = config.KAGGLE_INPUT_ROOT
    if not root.is_dir():
        return None
    raw = list(root.rglob(config.DATASET_FILENAME))
    seen: dict[str, Path] = {}
    for p in raw:
        seen[str(p.resolve())] = p
    matches = list(seen.values())
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    preferred = [p for p in matches if "textdb3" in str(p).lower()]
    if len(preferred) == 1:
        return preferred[0]
    raise DataLoadError(
        "Найдено несколько файлов fake_or_real_news.csv в /kaggle/input/: "
        + ", ".join(str(p.resolve()) for p in matches)
    )


def locate_dataset(
    dev_data_dir: Path | None = None,
    explicit_path: Path | None = None,
) -> Path:
    """
    Определяет путь к CSV: явный путь, Kaggle input или data/ (разработка).

    Returns:
        Path к файлу fake_or_real_news.csv.
    """
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p.resolve()
        raise DataLoadError(f"Указанный файл не найден: {p}")

    kaggle = _find_in_kaggle_input()
    if kaggle is not None:
        return kaggle.resolve()

    dev = dev_data_dir or config.DEV_DATA_DIR
    local = dev / config.DATASET_FILENAME
    if local.is_file():
        return local.resolve()

    raise DataLoadError(
        "Файл fake_or_real_news.csv не найден. "
        f"На Kaggle подключите датасет {config.DATASET_NAME} к ноутбуку; "
        f"для локальной разработки положите CSV в каталог {dev}/."
    )


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет схему и метки; переименовывает первый столбец в row_id."""
    out = df.copy()
    if "Unnamed: 0" in out.columns:
        out = out.rename(columns={"Unnamed: 0": "row_id"})
    elif out.columns[0] not in config.REQUIRED_COLUMNS:
        out = out.rename(columns={out.columns[0]: "row_id"})

    missing = [c for c in config.REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise DataLoadError(f"Отсутствуют столбцы: {missing}")

    if len(out) != config.EXPECTED_ROWS:
        raise DataLoadError(
            f"Ожидалось {config.EXPECTED_ROWS} строк, получено {len(out)}."
        )

    labels = set(out["label"].dropna().unique())
    bad = labels - config.VALID_LABELS
    if bad:
        raise DataLoadError(f"Недопустимые метки: {bad}")

    return out


def load_data(path: Path | None = None, **locate_kw) -> pd.DataFrame:
    """
    Загружает CSV с проверкой SHA-256 и схемы.

    Args:
        path: если задан — читать этот файл; иначе locate_dataset().
    """
    if path is None:
        path = locate_dataset(**locate_kw)
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"Файл не найден: {path}")

    digest = _sha256_file(path)
    if digest != config.EXPECTED_SHA256:
        raise DataLoadError(
            f"SHA-256 не совпадает: ожидалось {config.EXPECTED_SHA256}, "
            f"получено {digest}."
        )

    df = pd.read_csv(path, encoding="utf-8")
    return validate_dataframe(df)