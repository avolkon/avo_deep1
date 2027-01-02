"""Разбиение данных на train, validation и test."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from avo_deep1 import config


def split_data(
    df: pd.DataFrame,
    seed: int | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Стратифицированное разбиение 70/15/15 по label.

    Returns:
        Словарь с ключами train, validation, test.
    """
    seed = config.SEED if seed is None else seed
    rest, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df["label"],
        random_state=seed,
    )
    train, validation = train_test_split(
        rest,
        test_size=config.VAL_SIZE_OF_REMAINDER,
        stratify=rest["label"],
        random_state=seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def split_summary_table(
    splits: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Таблица размеров выборок и доли класса FAKE."""
    rows = []
    for name in ("train", "validation", "test"):
        part = splits[name]
        n = len(part)
        n_fake = int((part["label"] == "FAKE").sum())
        share_fake = n_fake / n if n else 0.0
        rows.append({
            "выборка": name,
            "число строк": n,
            "доля FAKE": f"{share_fake:.4f}",
        })
    return pd.DataFrame(rows)


def check_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Проверяет отсутствие пересечений и наличие обоих классов."""
    keys = ("train", "validation", "test")
    for name in keys:
        labels = set(splits[name]["label"].unique())
        if labels != config.VALID_LABELS:
            raise ValueError(
                f"В выборке {name} не оба класса: {labels}"
            )

    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if _row_id_overlap(splits[a], splits[b]):
                raise ValueError(f"Пересечение row_id между {a} и {b}")
            if _text_overlap(splits[a], splits[b]):
                raise ValueError(f"Пересечение text между {a} и {b}")


def _row_id_overlap(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if "row_id" not in a.columns:
        return False
    return bool(set(a["row_id"]) & set(b["row_id"]))


def _text_overlap(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return bool(set(a["text"]) & set(b["text"]))


def dedupe_after_preprocess(
    splits: dict[str, pd.DataFrame],
    token_lists: dict[str, list[list[str]]],
) -> tuple[dict[str, pd.DataFrame], dict[str, list[list[str]]], int]:
    """
    Удаляет строки с одинаковыми токенами между выборками.

    Приоритет: train > validation > test.
    """
    removed = 0
    train_keys = {tuple(t) for t in token_lists["train"]}

    for split_name in ("validation", "test"):
        keep_idx: list[int] = []
        drop_count = 0
        for i, toks in enumerate(token_lists[split_name]):
            key = tuple(toks)
            if key in train_keys:
                drop_count += 1
                continue
            keep_idx.append(i)
        if drop_count:
            splits[split_name] = (
                splits[split_name].iloc[keep_idx].reset_index(drop=True)
            )
            token_lists[split_name] = [
                token_lists[split_name][i] for i in keep_idx
            ]
            removed += drop_count

    val_keys = {tuple(t) for t in token_lists["validation"]}
    keep_idx = []
    drop_count = 0
    for i, toks in enumerate(token_lists["test"]):
        if tuple(toks) in val_keys:
            drop_count += 1
            continue
        keep_idx.append(i)
    if drop_count:
        splits["test"] = splits["test"].iloc[keep_idx].reset_index(drop=True)
        token_lists["test"] = [token_lists["test"][i] for i in keep_idx]
        removed += drop_count

    return splits, token_lists, removed