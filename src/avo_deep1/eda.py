"""Разведочный анализ данных."""

from __future__ import annotations

import pandas as pd

from avo_deep1.preprocessing import normalization_key, _is_blank_text


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Обзор: размер, классы, баланс, средняя длина text."""
    n_rows, n_cols = df.shape
    class_counts = df["label"].value_counts()
    text_lens_char = df["text"].astype(str).str.len()
    text_lens_word = df["text"].astype(str).str.split().str.len()
    share_real = class_counts.get("REAL", 0) / max(n_rows, 1)
    rows = [
        {
            "показатель": "число строк",
            "значение": str(n_rows),
        },
        {
            "показатель": "число столбцов",
            "значение": str(n_cols),
        },
        {
            "показатель": "число классов",
            "значение": str(df["label"].nunique()),
        },
        {
            "показатель": "REAL (шт.)",
            "значение": str(int(class_counts.get("REAL", 0))),
        },
        {
            "показатель": "FAKE (шт.)",
            "значение": str(int(class_counts.get("FAKE", 0))),
        },
        {
            "показатель": "доля REAL",
            "значение": f"{share_real:.4f}",
        },
        {
            "показатель": "средняя длина text (симв.)",
            "значение": f"{float(text_lens_char.mean()):.1f}",
        },
        {
            "показатель": "средняя длина text (слов)",
            "значение": f"{float(text_lens_word.mean()):.1f}",
        },
    ]
    return pd.DataFrame(rows)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Пропуски, пустые/пробельные тексты, дубликаты."""
    rows = []
    for col in df.columns:
        rows.append({
            "проверка": f"пропуски в {col}",
            "значение": int(df[col].isna().sum()),
        })
    blank = df["text"].map(_is_blank_text).sum()
    rows.append({"проверка": "пустые/пробельные text", "значение": int(blank)})
    rows.append({
        "проверка": "полные дубликаты строк",
        "значение": int(df.duplicated().sum()),
    })
    rows.append({
        "проверка": "дубликаты text",
        "значение": int(df.duplicated(subset=["text"]).sum()),
    })
    norm_keys = df["text"].map(normalization_key)
    rows.append({
        "проверка": "дубликаты после нормализации",
        "значение": int(norm_keys.duplicated().sum()),
    })
    return pd.DataFrame(rows)


def sample_by_class(
    df: pd.DataFrame,
    n: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Случайная выборка по n текстов из каждого класса."""
    parts = []
    for label in sorted(df["label"].unique()):
        sub = df.loc[df["label"] == label]
        k = min(n, len(sub))
        parts.append(sub.sample(k, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    cols = [c for c in ("row_id", "title", "text", "label") if c in out.columns]
    return out[cols]


def text_lengths(df: pd.DataFrame) -> pd.Series:
    """Длины text в символах для гистограммы."""
    return df["text"].astype(str).str.len()


def plot_lengths(df: pd.DataFrame):
    """Гистограмма длин text по классам."""
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(figsize=(8, 4))
    for label in sorted(df["label"].unique()):
        sub = df.loc[df["label"] == label]
        lens = text_lengths(sub)
        ax.hist(lens, bins=50, alpha=0.5, label=label, density=True)
    ax.set_xlabel("длина text (символы)")
    ax.set_ylabel("плотность")
    ax.legend()
    ax.set_title("Распределение длин текстов")
    return ax