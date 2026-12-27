"""Загрузка и проверка датасета Fake News."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import time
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


def _read_token() -> str | None:
    """Читает токен из окружения; не выводит значение."""
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return token.strip()
    return None


def _find_in_kaggle_input() -> Path | None:
    """Ищет fake_or_real_news.csv в /kaggle/input/."""
    root = config.KAGGLE_INPUT_ROOT
    if not root.is_dir():
        return None
    matches = list(root.rglob(config.DATASET_FILENAME))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    preferred = [p for p in matches if "textdb3" in str(p).lower()]
    if len(preferred) == 1:
        return preferred[0]
    raise DataLoadError(
        "Найдено несколько файлов fake_or_real_news.csv в /kaggle/input/: "
        + ", ".join(str(p) for p in matches)
    )


def _download_via_kaggle_api(dest_dir: Path) -> Path:
    """Скачивает датасет через Kaggle API (до 3 попыток)."""
    token = _read_token()
    if not token:
        raise DataLoadError(
            "Файл fake_or_real_news.csv не найден в /kaggle/input/. "
            "Подключите датасет hassanamin/textdb3 к ноутбуку Kaggle "
            "или задайте секрет KAGGLE_API_TOKEN для запасной загрузки."
        )
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "kaggle", "datasets", "download",
                f"{config.DATASET_NAME}/{config.DATASET_VERSION}",
                "-p", str(dest_dir),
                "--unzip",
            ]
            subprocess.run(
                cmd, check=True, env=env,
                capture_output=True, text=True, timeout=600,
            )
            path = dest_dir / config.DATASET_FILENAME
            if path.is_file():
                return path
            raise DataLoadError(
                f"После загрузки файл {config.DATASET_FILENAME} не найден."
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise DataLoadError(
        "Не удалось скачать датасет через Kaggle API после 3 попыток."
    ) from last_err


def locate_dataset(
    dev_data_dir: Path | None = None,
    explicit_path: Path | None = None,
) -> Path:
    """
    Определяет путь к CSV: явный путь, Kaggle input, data/, API.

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

    tmp = Path(tempfile.mkdtemp(prefix="avo_deep1_dl_"))
    return _download_via_kaggle_api(tmp)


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