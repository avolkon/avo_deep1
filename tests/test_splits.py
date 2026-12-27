"""Тесты разбиения."""

import pandas as pd

from avo_deep1.preprocessing import preprocess
from avo_deep1.splits import check_splits, dedupe_after_preprocess, split_data


def _mini_df():
    rows = []
    for i in range(100):
        lab = "REAL" if i % 2 == 0 else "FAKE"
        rows.append({
            "row_id": i,
            "title": f"t{i}",
            "text": f"unique article body number {i} with words",
            "label": lab,
        })
    return pd.DataFrame(rows)


def test_split_no_overlap_and_reproducible():
    df = _mini_df()
    s1 = split_data(df, seed=42)
    s2 = split_data(df, seed=42)
    check_splits(s1)
    assert len(s1["train"]) == len(s2["train"])
    assert s1["train"]["text"].tolist() == s2["train"]["text"].tolist()


def test_dedupe_after_preprocess():
    df = _mini_df()
    splits = split_data(df, seed=0)
    tokens = {k: [preprocess(t) for t in splits[k]["text"]] for k in splits}
    splits2, tokens2, n = dedupe_after_preprocess(splits, tokens)
    assert n >= 0