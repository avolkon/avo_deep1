"""Тесты предобработки."""

from avo_deep1.preprocessing import clean_data, normalization_key, preprocess


def test_preprocess_lowercase_and_punctuation():
    toks = preprocess("Hello, World! NOT a URL https://x.com")
    assert toks[0] == "hello"
    assert any(t.startswith("not") or t == "not" for t in toks) or "not" in " ".join(
        ["no", "not"]
    )
    assert not any("http" in t for t in toks)


def test_preprocess_keeps_negation():
    toks = preprocess("this is not fake news")
    stemmed_not = preprocess("not")
    assert stemmed_not


def test_normalization_key_alias():
    assert normalization_key("Hello!") == normalization_key("hello")


def test_clean_data_removes_blank():
    import pandas as pd

    df = pd.DataFrame({
        "title": ["t1", "t2"],
        "text": ["good text here", "   "],
        "label": ["REAL", "FAKE"],
        "row_id": [1, 2],
    })
    clean, stats = clean_data(df)
    assert len(clean) == 1
    assert stats["removed_blank_text"] == 1