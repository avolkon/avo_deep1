"""Оценка качества классификации."""

from __future__ import annotations

import numpy as np
import pandas as pd
from avo_deep1.preprocessing import format_display_text
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)


LABEL_TO_INT = {"REAL": 0, "FAKE": 1}
INT_TO_LABEL = {0: "REAL", 1: "FAKE"}


def encode_labels(series: pd.Series) -> np.ndarray:
    """Кодирует REAL=0, FAKE=1."""
    return series.map(LABEL_TO_INT).to_numpy(dtype=np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Считает macro-F1, accuracy и матрицу ошибок (порог 0.5)."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    acc = float(accuracy_score(y_true, y_pred))
    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1],
        ).tolist(),
    }


def prediction_examples(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_fake: np.ndarray,
    seed: int = 42,
    n_per_class: int = 3,
) -> pd.DataFrame:
    """
    Примеры: до n_per_class верных предсказаний на класс и уверенные ошибки.

    Ошибки REAL→FAKE: наибольшая prob_FAKE; FAKE→REAL: наименьшая prob_FAKE.
    """
    work = df.copy().reset_index(drop=True)
    work["y_true"] = [INT_TO_LABEL[int(y)] for y in y_true]
    work["y_pred"] = [INT_TO_LABEL[int(y)] for y in y_pred]
    work["prob_FAKE"] = np.round(y_prob_fake, 4)
    work["correct"] = work["y_true"] == work["y_pred"]
    work["snippet"] = work["text"].astype(str).str.slice(0, 200)

    parts: list[pd.DataFrame] = []
    for label in ("REAL", "FAKE"):
        sub = work.loc[(work["y_true"] == label) & work["correct"]]
        k = min(n_per_class, len(sub))
        if k:
            parts.append(sub.sample(k, random_state=seed))

    wrong = work.loc[~work["correct"]]
    fn_real = wrong.loc[wrong["y_true"] == "REAL"].nlargest(2, "prob_FAKE")
    fn_fake = wrong.loc[wrong["y_true"] == "FAKE"].nsmallest(2, "prob_FAKE")
    parts.extend([fn_real, fn_fake])

    out = pd.concat(parts).drop_duplicates()
    cols = [
        c for c in ("title", "snippet", "y_true", "y_pred", "prob_FAKE")
        if c in out.columns or c == "snippet"
    ]
    return out[cols].reset_index(drop=True)


def prob_to_pred(prob_fake: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Бинарные метки FAKE=1 по порогу на вероятности класса FAKE."""
    return (prob_fake >= threshold).astype(np.int64)


def plot_confusion_matrix_ru(
    cm: np.ndarray | list,
    *,
    title: str = "Матрица ошибок на test (лучшая MLP)",
) -> None:
    """Рисует матрицу ошибок: оси REAL/FAKE, подписи на русском."""
    import matplotlib.pyplot as plt

    arr = np.asarray(cm, dtype=int)
    labels = ["REAL", "FAKE"]
    _, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(title)
    peak = int(arr.max()) if arr.size else 0
    for i in range(2):
        for j in range(2):
            val = int(arr[i, j])
            text_color = "white" if peak and val > peak / 2 else "black"
            ax.text(
                j, i, str(val),
                ha="center", va="center", color=text_color,
            )
    plt.tight_layout()
    plt.show()


def print_prediction_examples(
    examples: pd.DataFrame,
    *,
    title_width: int = 72,
    snippet_width: int = 72,
) -> None:
    """Печатает примеры блоками с усечённым текстом."""
    for n, (_, row) in enumerate(examples.iterrows(), start=1):
        title = format_display_text(row.get("title", ""), title_width)
        snippet = format_display_text(
            row.get("snippet", row.get("text", "")),
            snippet_width,
        )
        print(f"--- пример {n} ---")
        print("Заголовок:", title)
        print("Фрагмент:", snippet)
        prob = round(float(row["prob_FAKE"]), 4)
        print(
            "Истина:", row["y_true"],
            "| Предсказание:", row["y_pred"],
            "| Вероятность FAKE:", f"{prob:.4f}",
        )
        print()