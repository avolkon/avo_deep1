"""Единая конфигурация проекта avo_deep1."""

from dataclasses import dataclass, field
from pathlib import Path

# ПУСТОЕ МЕСТО ДЛЯ ТОКЕНА KAGGLE API.
# Токен будет предоставлен позднее. Не вписывать значение в этот файл.
# Значение читается во время выполнения из переменной окружения
# KAGGLE_API_TOKEN или из одноимённого секрета Kaggle / Google Colab.
KAGGLE_API_TOKEN_PLACEHOLDER: str | None = None

SEED: int = 42
DATASET_NAME: str = "hassanamin/textdb3"
DATASET_VERSION: int = 1
DATASET_FILENAME: str = "fake_or_real_news.csv"
EXPECTED_ROWS: int = 6335
EXPECTED_SHA256: str = (
    "bb7fa746dd7148b63b0a10e47b329f4b4825afc85b206d3fea18ecfce28ee731"
)
REQUIRED_COLUMNS: tuple[str, ...] = ("title", "text", "label")
VALID_LABELS: frozenset[str] = frozenset({"REAL", "FAKE"})

TEST_SIZE: float = 0.15
VAL_SIZE_OF_REMAINDER: float = 0.17647058823529413  # 0.15 / 0.85

NEGATION_WORDS: frozenset[str] = frozenset({
    "no", "not", "nor", "never", "none", "neither",
    "nothing", "nobody", "cannot",
})

TFIDF_MIN_DF: int = 2
TFIDF_MAX_FEATURES: int = 20000

W2V_VECTOR_SIZE: int = 100
W2V_WINDOW: int = 5
W2V_MIN_COUNT: int = 2
W2V_EPOCHS: int = 10
FASTTEXT_BUCKET: int = 200_000

PCA_N_COMPONENTS: int = 100
PCA_VIZ_SAMPLE: int = 1500

MLP_BATCH_SIZE: int = 64
MLP_MAX_EPOCHS: int = 30
MLP_LR: float = 0.001
MLP_WEIGHT_DECAY: float = 1e-4
MLP_PATIENCE: int = 3
OVERFIT_F1_GAP: float = 0.10

LOGISTIC_MAX_ITER: int = 1000

KAGGLE_INPUT_ROOT: Path = Path("/kaggle/input")
DEV_DATA_DIR: Path = Path("data")


@dataclass
class PipelineConfig:
    """Параметры полного конвейера."""

    seed: int = SEED
    data_path: Path | None = None
    dev_data_dir: Path = field(default_factory=lambda: DEV_DATA_DIR)
    output_dir: Path = field(default_factory=lambda: Path("artifacts"))
    skip_plots: bool = False


def get_stop_words() -> frozenset[str]:
    """Стоп-слова scikit-learn без отрицаний [проектное решение]."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS) - NEGATION_WORDS