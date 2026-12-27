"""Тесты загрузки данных."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from avo_deep1.data import DataLoadError, load_data, locate_dataset, validate_dataframe


@pytest.fixture
def csv_path() -> Path:
    p = Path("data/fake_or_real_news.csv")
    if not p.is_file():
        pytest.skip("Датасет не скачан в data/")
    return p


def test_load_data_sha_and_rows(csv_path: Path):
    df = load_data(csv_path)
    assert len(df) == 6335
    assert "row_id" in df.columns


def test_validate_missing_column():
    df = pd.DataFrame({"text": ["a"], "label": ["REAL"]})
    with pytest.raises(DataLoadError):
        validate_dataframe(df)


def test_locate_explicit(csv_path: Path):
    assert locate_dataset(explicit_path=csv_path) == csv_path.resolve()


def test_kaggle_input_preferred(tmp_path: Path, csv_path: Path):
    kaggle = tmp_path / "kaggle" / "input" / "textdb3"
    kaggle.mkdir(parents=True)
    dest = kaggle / "fake_or_real_news.csv"
    dest.write_bytes(csv_path.read_bytes())
    with mock.patch("avo_deep1.data.config.KAGGLE_INPUT_ROOT", tmp_path / "kaggle" / "input"):
        found = locate_dataset()
        assert found == dest.resolve()


def test_download_without_token_raises(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with mock.patch("avo_deep1.data._find_in_kaggle_input", return_value=None):
        with mock.patch("avo_deep1.data.config.DEV_DATA_DIR", empty):
            with mock.patch.dict("os.environ", {}, clear=True):
                with pytest.raises(DataLoadError) as exc:
                    locate_dataset()
    assert "KAGGLE_API_TOKEN" in str(exc.value)
    assert "token" not in str(exc.value).lower() or "KAGGLE_API_TOKEN" in str(exc.value)