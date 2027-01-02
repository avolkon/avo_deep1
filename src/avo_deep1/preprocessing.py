"""Очистка данных и предобработка текстов."""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
from nltk.stem import PorterStemmer

from avo_deep1 import config

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z]+")

_stemmer = PorterStemmer()
_STOP = config.get_stop_words()


def format_display_text(text: str, max_len: int) -> str:
    """Одна строка без переводов строки; многоточие только при усечении."""
    raw = str(text)
    flat = " ".join(raw.replace("\r", " ").replace("\n", " ").split())
    if len(flat) <= max_len:
        return flat
    return flat[:max_len] + "..."


def normalization_key(text: str) -> str:
    """Ключ для поиска дубликатов: нижний регистр, только буквы и цифры."""
    s = str(text).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def _is_blank_text(text) -> bool:
    if pd.isna(text):
        return True
    return str(text).strip() == ""


@lru_cache(maxsize=100_000)
def _stem_word(word: str) -> str:
    return _stemmer.stem(word)


def preprocess(text: str) -> list[str]:
    """
    Предобработка одного текста: регистр, URL, HTML, токены, стоп-слова, стемминг.

    Returns:
        Список токенов после обработки.
    """
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    s = text.lower()
    s = _URL_RE.sub(" ", s)
    s = _HTML_RE.sub(" ", s)
    tokens = _TOKEN_RE.findall(s)
    out: list[str] = []
    for t in tokens:
        if t in _STOP:
            continue
        out.append(_stem_word(t))
    return out


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Удаляет пустые тексты и дубликаты по нормализованному text.

    Returns:
        Очищенный DataFrame и словарь статистики до/после.
    """
    n_start = len(df)
    work = df.copy()
    work["_norm_key"] = work["text"].map(normalization_key)

    stats: dict = {
        "rows_initial": n_start,
        "removed_missing_label": 0,
        "removed_blank_text": 0,
        "removed_duplicate_text": 0,
        "removed_label_conflict": 0,
    }

    before = len(work)
    work = work.dropna(subset=["label"])
    stats["removed_missing_label"] = before - len(work)

    blank_mask = work["text"].map(_is_blank_text)
    stats["removed_blank_text"] = int(blank_mask.sum())
    work = work.loc[~blank_mask].copy()

    dup_mask = work.duplicated(subset=["text"], keep="first")
    stats["removed_duplicate_text"] = int(dup_mask.sum())
    work = work.loc[~dup_mask].copy()

    conflict_keys: set[str] = set()
    for key, grp in work.groupby("_norm_key"):
        if grp["label"].nunique() > 1:
            conflict_keys.add(key)
    if conflict_keys:
        conflict_mask = work["_norm_key"].isin(conflict_keys)
        stats["removed_label_conflict"] = int(conflict_mask.sum())
        work = work.loc[~conflict_mask].copy()

    norm_dup = work.duplicated(subset=["_norm_key"], keep="first")
    stats["removed_duplicate_normalized"] = int(norm_dup.sum())
    work = work.loc[~norm_dup].copy()
    work = work.drop(columns=["_norm_key"]).reset_index(drop=True)
    stats["rows_after_clean"] = len(work)
    return work, stats


def cleaning_summary_table(stats: dict) -> pd.DataFrame:
    """Таблица шагов очистки с русскими названиями."""
    rows = [
        ("исходных строк", stats["rows_initial"]),
        (
            "удалено: пустая метка",
            stats.get("removed_missing_label", 0),
        ),
        (
            "удалено: пустой text",
            stats["removed_blank_text"],
        ),
        (
            "удалено: дубликат text",
            stats["removed_duplicate_text"],
        ),
        (
            "удалено: конфликт меток (норм. ключ)",
            stats.get("removed_label_conflict", 0),
        ),
        (
            "удалено: дубликат по норм. ключу",
            stats.get("removed_duplicate_normalized", 0),
        ),
        ("строк после очистки", stats["rows_after_clean"]),
    ]
    return pd.DataFrame(
        rows,
        columns=["этап", "число строк"],
    )


def preprocess_series(series: pd.Series) -> list[list[str]]:
    """Применяет preprocess к каждой строке."""
    return [preprocess(t) for t in series]