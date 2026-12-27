"""Оценка качества классификации."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABEL_TO_INT = {"REAL": 0, "FAKE": 1}
INT_TO_LABEL = {0: "REAL", 1: "FAKE"}


def encode_labels(series: pd.Series) -> np.ndarray:
    """Кодирует REAL=0, FAKE=1."""
    return series.map(LABEL_TO_INT).to_numpy(dtype=np.int64)


def decode_labels(arr: np.ndarray) -> list[str]:
    return [INT_TO_LABEL[int(x)] for x in arr]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_fake: np.ndarray | None = None,
) -> dict:
    """
    Считает macro-F1, accuracy и метрики по классам.

    Порог для вероятности FAKE фиксирован: 0.5.
    """
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0,
    )
    out = {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "precision_REAL": round(float(prec[0]), 4),
        "recall_REAL": round(float(rec[0]), 4),
        "f1_REAL": round(float(f1[0]), 4),
        "precision_FAKE": round(float(prec[1]), 4),
        "recall_FAKE": round(float(rec[1]), 4),
        "f1_FAKE": round(float(f1[1]), 4),
    }
    out["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=[0, 1],
    ).tolist()
    out["classification_report"] = classification_report(
        y_true, y_pred, target_names=["REAL", "FAKE"], zero_division=0,
    )
    return out


def metrics_row(name: str, metrics: dict, split: str) -> dict:
    row = {"model": name, "split": split}
    for k in (
        "macro_f1", "accuracy",
        "precision_REAL", "recall_REAL", "f1_REAL",
        "precision_FAKE", "recall_FAKE", "f1_FAKE",
    ):
        row[k] = metrics.get(k)
    return row


def prediction_examples(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_fake: np.ndarray,
    seed: int = 42,
    n_per_class: int = 3,
    max_errors: int = 3,
) -> pd.DataFrame:
    """Таблица примеров: по классам и ошибки модели."""
    work = df.copy().reset_index(drop=True)
    work["y_true"] = [INT_TO_LABEL[int(y)] for y in y_true]
    work["y_pred"] = [INT_TO_LABEL[int(y)] for y in y_pred]
    work["prob_FAKE"] = np.round(y_prob_fake, 4)
    work["snippet"] = work["text"].astype(str).str.slice(0, 200)

    parts: list[pd.DataFrame] = []
    for label in ("REAL", "FAKE"):
        sub = work.loc[work["y_true"] == label]
        k = min(n_per_class, len(sub))
        parts.append(sub.sample(k, random_state=seed))

    wrong = work.loc[work["y_true"] != work["y_pred"]]
    if len(wrong):
        k = min(max_errors, len(wrong))
        parts.append(wrong.sample(k, random_state=seed + 1))

    out = pd.concat(parts).drop_duplicates()
    cols = [c for c in ("title", "snippet", "y_true", "y_pred", "prob_FAKE")
            if c in out.columns or c == "snippet"]
    return out[cols].reset_index(drop=True)


def prob_to_pred(prob_fake: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (prob_fake >= threshold).astype(np.int64)