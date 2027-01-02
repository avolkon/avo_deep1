#!/usr/bin/env python3
"""Собирает notebooks/avo_deep1.ipynb: md из v7, код по стандарту ipynb."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = Path("/cursor/stores/bot/handoff/avo-deep1_tokenfix.ipynb")
OUT = ROOT / "notebooks" / "avo_deep1.ipynb"
HANDOFF = Path("/cursor/stores/bot/handoff/avo-deep1_v11_run.ipynb")
HANDOFF_ALT = Path(
    "/cursor/stores/store-31d09400-fe3e-4758-b573-7357d1fcae1e/handoff/"
    "avo-deep1_v11_run.ipynb"
)
SRC = ROOT / "src" / "avo_deep1"


def _strip_module(text: str) -> str:
    """Убирает импорты и ссылки config.; оставляет тело модуля."""
    lines_out: list[str] = []
    skip_mod_doc = True
    in_paren_import = False
    for line in text.splitlines():
        if skip_mod_doc:
            if line.startswith('"""') and line.count('"""') == 2:
                continue
            if line.startswith('"""'):
                skip_mod_doc = "end" in line
                continue
            if line.startswith("from __future__"):
                continue
            if re.match(r"^(import |from )", line):
                if "(" in line and ")" not in line:
                    in_paren_import = True
                continue
            if line.strip() == "":
                continue
            skip_mod_doc = False
        if in_paren_import:
            if ")" in line:
                in_paren_import = False
            continue
        if re.match(r"^(import |from )", line):
            if "(" in line and ")" not in line:
                in_paren_import = True
            continue
        if re.match(r"^\s+(import |from )", line):
            continue
        lines_out.append(re.sub(r"\bconfig\.", "", line))
    return "\n".join(lines_out).strip()


DOCSTRING_DEFAULTS: dict[str, str] = {
    "_sha256_file": "Вычисляет SHA-256 файла.",
    "_stem_word": "Стемминг одного слова с кэшем.",
    "_is_blank_text": "Проверяет, что текст пустой или пробельный.",
    "_row_id_overlap": "Пересечение строк по id между двумя таблицами.",
    "_text_overlap": "Пересечение текстов между двумя таблицами.",
    "_tokens_to_strings": "Склеивает токены в строки для TF-IDF.",
    "transform_tfidf": "Применяет обученный TF-IDF к токенам.",
    "fit_word2vec": "Обучает Word2Vec на токенах train.",
    "fit_fasttext": "Обучает FastText на токенах train.",
    "embed_corpus": "Строит усреднённые эмбеддинги документов.",
    "oov_rate": "Доля OOV-токенов относительно словаря Word2Vec.",
    "fit_pca_sparse": "TruncatedSVD для разреженных матриц.",
    "fit_viz_pca_2d": "PCA до 2 компонент только для графика.",
    "plot_mlp_histories": "Графики loss и macro-F1 по эпохам MLP.",
    "apply_pca": "Применяет обученное сжатие признаков.",
    "plot_embeddings_2d": "Scatter 2D проекции с цветом по классу.",
    "get_feature_matrix": "Возвращает матрицу признаков сплита.",
    "variant_name": "Имя варианта представления с/без PCA.",
    "set_seeds": "Фиксирует сиды NumPy и PyTorch.",
    "get_device": "Возвращает CPU или CUDA для PyTorch.",
    "_to_dense_batch": "Извлекает плотный батч по индексам.",
    "__init__": "Собирает слои сети.",
    "forward": "Прямой проход сети.",
    "count_params": "Число обучаемых параметров.",
    "predict_logistic": "Вероятности FAKE для логрегрессии.",
}


def _ensure_docstrings(code: str) -> str:
    """Добавляет русские docstring отсутствующим функциям и методам."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    inserts: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if ast.get_docstring(node):
            continue
        default = f"Вспомогательная функция {node.name}."
        doc = DOCSTRING_DEFAULTS.get(node.name, default)
        body_line = node.body[0].lineno if node.body else node.lineno + 1
        indent = " " * (getattr(node, "col_offset", 0) + 4)
        inserts.append((body_line, f'{indent}"""{doc}"""\n'))
    if not inserts:
        return code
    raw_lines = code.splitlines(keepends=True)
    for lineno, snippet in sorted(inserts, key=lambda x: -x[0]):
        raw_lines.insert(lineno - 1, snippet)
    return "".join(raw_lines)


def _prepare_module(code: str) -> str:
    """Готовит фрагмент модуля для ячейки ноутбука."""
    return _ensure_docstrings(_strip_module(code))


def _read_stripped(name: str) -> str:
    return _prepare_module((SRC / f"{name}.py").read_text(encoding="utf-8"))


def _split_at(text: str, marker: str) -> tuple[str, str]:
    idx = text.find(marker)
    if idx < 0:
        raise ValueError(f"marker not found: {marker}")
    return text[:idx].rstrip(), text[idx:].lstrip()


def code_cell(title: str, body: str) -> dict:
    body = body.strip()
    src = f"# @title {title}\n\n{body}\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [ln + "\n" for ln in src.splitlines()],
        "outputs": [],
        "execution_count": None,
    }


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [text.rstrip() + "\n"],
    }


def load_title_md() -> str:
    nb = json.loads(REF.read_text(encoding="utf-8"))
    return "".join(nb["cells"][0]["source"])


def notebook_markdown_cells() -> list[str]:
    """Вводные md без аналитических выводов (заполнит после прогона)."""
    title = load_title_md()
    return [
        title,
        (
            "Фиксируем **`SEED=42`**, разбиение **70 % / 15 % / 15 %**.\n\n"
            "Датасет должен быть подключён к ноутбуку Kaggle "
            "(hassanamin/textdb3).\n"
        ),
        "## 1. EDA\n\n"
        "Разведочный анализ **исходного** датасета до очистки.\n",
        "Загружаем CSV, смотрим сводную таблицу и отчёт качества.\n",
        "Гистограмма длин `text` по классам (плотность, в символах).\n",
        "Ручной просмотр нескольких текстов из train после "
        "предварительной очистки.\n",
        "### Выводы EDA\n\n"
        "Краткие выводы по обзору данных до предобработки.\n",
        "## 2. Предобработка\n\n"
        "Удаляем пустые тексты и дубликаты, токенизируем, "
        "делим на train, validation и test.\n",
        "Очистка, стратифицированное разбиение, токенизация "
        "и удаление пересечений между выборками.\n",
        "Пары «до/после» предобработки для наглядности.\n",
        "### Выводы по этапу предобработки\n\n"
        "Итоги очистки и разбиения (заполняется после прогона).\n",
        "## 3. Векторизация\n\n"
        "TF-IDF, Word2Vec, FastText; SVD 100D для TF-IDF; "
        "2D-проекции для графиков.\n",
        "Строим представления и печатаем время каждого шага.\n",
        "Три scatter-графика (2 главные компоненты, подвыборка train).\n",
        "Сравнение четырёх вариантов представления логрегом на validation.\n",
        "### Выводы по этапу векторизации\n\n"
        "Какое представление выбрано и почему (после прогона).\n",
        "## 4. Классификация\n\n"
        "Macro-F1 (основная метрика), accuracy, отчёт по классам, "
        "матрица ошибок.\n",
        "Обучение логрегрессии и трёх MLP; графики ранней остановки.\n",
        "Оценка на test, матрица ошибок, примеры уверенных ошибок.\n",
        "Сводная таблица моделей на train, validation и test.\n",
        "### Выводы по этапу классификации\n\n"
        "Сравнение моделей и переобучение (после прогона).\n",
        "### Итог работы\n\n"
        "Итоговая таблица и выводы — заполнить после Kaggle-прогона.\n",
    ]


def pip_cell() -> dict:
    nb = json.loads(REF.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            if s.startswith("# @title §0.0"):
                return {
                    **c,
                    "outputs": [],
                    "execution_count": None,
                }
    raise RuntimeError("pip cell not found")


def imports_cell() -> dict:
    body = """from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import FastText, Word2Vec
from IPython.display import display
from nltk.stem import PorterStemmer
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

%matplotlib inline
plt.rcParams["figure.dpi"] = 100"""
    return code_cell("§0.1: импорты", body)


def config_cell() -> dict:
    cfg = _read_stripped("config")
    cfg = re.sub(
        r"from dataclasses import dataclass, field\n",
        "",
        cfg,
    )
    cfg = re.sub(r"from pathlib import Path\n", "", cfg)
    cfg = re.sub(
        r"def get_stop_words\(\)[\s\S]*?return frozenset\(ENGLISH_STOP_WORDS\)"
        r" - NEGATION_WORDS",
        (
            "def get_stop_words() -> frozenset[str]:\n"
            '    """Стоп-слова без отрицаний."""\n'
            "    return frozenset(ENGLISH_STOP_WORDS) - NEGATION_WORDS"
        ),
        cfg,
    )
    tail = """


RUN_TIMES: dict[str, float] = {}

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

"""
    tail = tail.rstrip() + "\n"
    cfg = re.sub(r"\nDEV_DATA_DIR:.*\n", "\n", cfg)
    cfg = re.sub(r"DATASET_VERSION: int = \d+\n", "", cfg)
    return code_cell("§0.2: константы и seed", cfg + tail)


def _notebook_data_module() -> str:
    """Код загрузки данных для сдачи: только /kaggle/input."""
    data = _read_stripped("data")
    d1, rest = _split_at(data, "def locate_dataset(")
    after = rest.split("def validate_dataframe(", 1)[1]
    d1 = re.sub(r"\nimport os\n", "\n", d1)
    d1 = re.sub(r"\nimport subprocess\n", "\n", d1)
    d1 = re.sub(r"\nimport tempfile\n", "\n", d1)
    d1 = re.sub(r"\nimport time\n", "\n", d1)
    locate = (
        "def locate_dataset() -> Path:\n"
        '    """Путь к CSV в подключённых данных Kaggle."""\n'
        "    kaggle = _find_in_kaggle_input()\n"
        "    if kaggle is not None:\n"
        "        return kaggle.resolve()\n"
        "    raise DataLoadError(\n"
        '        "Файл fake_or_real_news.csv не найден в /kaggle/input/. "\n'
        '        f"Подключите к ноутбуку датасет {DATASET_NAME}."\n'
        "    )\n\n\n"
        "def validate_dataframe(" + after
    )
    locate = re.sub(
        r"def load_data\(path: Path \| None = None, \*\*locate_kw\)",
        "def load_data(path: Path | None = None)",
        locate,
    )
    locate = locate.replace(
        "path = locate_dataset(**locate_kw)",
        "path = locate_dataset()",
    )
    locate = re.sub(
        r"def load_data\(path: Path \| None = None[^)]*\)[\s\S]*?return validate_dataframe\(df\)",
        (
            "def load_data() -> pd.DataFrame:\n"
            '    """Загружает CSV из locate_dataset с проверкой SHA-256."""\n'
            "    path = locate_dataset()\n"
            "    print('Путь:', path.resolve())\n"
            "    digest = _sha256_file(path)\n"
            "    ok = digest == EXPECTED_SHA256\n"
            "    print(\n"
            "        'SHA-256:', digest,\n"
            "        '(ожидается', EXPECTED_SHA256 + ')',\n"
            "        ok,\n"
            "    )\n"
            "    if not ok:\n"
            "        raise DataLoadError(\n"
            '            f"SHA-256 не совпадает: ожидалось {EXPECTED_SHA256}, "\n'
            '            f"получено {digest}."\n'
            "        )\n"
            "    df = pd.read_csv(path, encoding='utf-8')\n"
            "    return validate_dataframe(df)"
        ),
        locate,
        count=1,
    )
    return d1, locate


def lib_cells() -> list[dict]:
    d1, d2 = _notebook_data_module()

    vec = _read_stripped("vectorization")
    vec = re.sub(
        r"\n    import matplotlib\.pyplot as plt\n",
        "\n",
        vec,
    )
    v1, rest = _split_at(vec, "def fit_word2vec(")
    v2, v3 = _split_at(rest, "def plot_embeddings_2d(")

    mdl = _read_stripped("models")
    mdl = re.sub(
        r"    from avo_deep1\.evaluation import compute_metrics, prob_to_pred\n",
        "",
        mdl,
    )
    m1, m_rest = _split_at(mdl, "def train_mlp(")
    m2, m3 = _split_at(m_rest, "def plot_mlp_histories(")

    pipe_body = _read_stripped("pipeline")
    start = pipe_body.find("def _pick_vector_variant(")
    end = pipe_body.find("\ndef run(", start)
    pick = pipe_body[start:end].strip()

    eda = re.sub(
        r"\n    import matplotlib\.pyplot as plt\n",
        "\n",
        _read_stripped("eda"),
    )
    return [
        code_cell("§0.3: загрузка данных — проверки", d1),
        code_cell("§0.3b: загрузка данных — чтение CSV", d2),
        code_cell("§1.1: EDA (функции)", eda),
        code_cell("§2.1: предобработка (функции)", _read_stripped("preprocessing")),
        code_cell("§2.2: разбиение (функции)", _read_stripped("splits")),
        code_cell("§3.1: векторизация — TF-IDF", v1),
        code_cell("§3.1b: векторизация — эмбеддинги и PCA", v2),
        code_cell("§3.1c: векторизация — визуализация и сборка", v3),
        code_cell("§3.1d: сравнение представлений", pick),
        code_cell("§4.1: метрики (функции)", _read_stripped("evaluation")),
        code_cell("§4.2: модели — логрегрессия", m1),
        code_cell("§4.2b: модели — обучение MLP", m2),
        code_cell("§4.2c: модели — графики и предсказание", m3),
    ]


def exec_cells() -> list[dict]:
    """Кодовые ячейки прогона (без повторного SEED)."""
    return [
        code_cell(
            "§1.2: загрузка и обзор",
            """t0 = time.perf_counter()
df_raw = load_data()
RUN_TIMES['load'] = time.perf_counter() - t0
print('Файл загружен, строк:', len(df_raw))
display(summarize(df_raw))
display(quality_report(df_raw))""",
        ),
        code_cell(
            "§1.3: гистограмма длин текстов",
            "plot_lengths(df_raw)\nplt.show()",
        ),
        code_cell(
            "§1.4: ручной просмотр текстов (train)",
            """df_clean_tmp, _ = clean_data(df_raw)
splits_preview = split_data(df_clean_tmp, SEED)
train_preview = splits_preview['train']
samples = sample_by_class(train_preview, n=5, seed=SEED)
for _, row in samples.iterrows():
    print('---', row['label'], '---')
    print('Title:', row['title'][:120])
    print(row['text'][:400].replace('\\n', ' '), '...\\n')""",
        ),
        code_cell(
            "§2.3: очистка, разбиение, токенизация",
            """df_clean, clean_stats = clean_data(df_raw)
print(
    'Статистика очистки:',
    json.dumps(clean_stats, ensure_ascii=False),
)
splits = split_data(df_clean, SEED)
check_splits(splits)
tokens = {k: preprocess_series(splits[k]['text']) for k in splits}
splits, tokens, dedupe_n = dedupe_after_preprocess(splits, tokens)
print('Удалено пересечений после токенизации:', dedupe_n)
print('Размеры:', {k: len(v) for k, v in splits.items()})
check_splits(splits)""",
        ),
        code_cell(
            "§2.4: примеры до и после предобработки",
            """ex_idx = splits['train'].sample(2, random_state=SEED).index
for i in ex_idx:
    raw = splits['train'].loc[i, 'text'][:200]
    toks = preprocess(splits['train'].loc[i, 'text'])
    print('ДО:', raw, '\\nПОСЛЕ:', ' '.join(toks[:30]), '...\\n')""",
        ),
        code_cell(
            "§3.2: TF-IDF, Word2Vec, FastText и PCA",
            """y_train = encode_labels(splits['train']['label'])
y_val = encode_labels(splits['validation']['label'])
y_test = encode_labels(splits['test']['label'])
t0 = time.perf_counter()
bundles = build_all_representations(tokens, SEED)
RUN_TIMES['vectorization_total'] = time.perf_counter() - t0
for name, b in bundles.items():
    RUN_TIMES[f'vec_{name}'] = b.fit_time_sec
    msg = (
        f'{name}: {b.fit_time_sec:.1f} с, '
        f'train shape {b.train.shape}'
    )
    if b.explained_variance_ratio is not None:
        msg += f', SVD дисперсия {b.explained_variance_ratio:.1%}'
    print(msg)""",
        ),
        code_cell(
            "§3.3: визуализация PCA (2D)",
            """rng = np.random.RandomState(SEED)
n_viz = min(PCA_VIZ_SAMPLE, len(splits['train']))
idx = rng.choice(len(splits['train']), size=n_viz, replace=False)
labels_viz = splits['train']['label'].iloc[idx].tolist()
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, rep in zip(axes, ['tfidf', 'word2vec', 'fasttext']):
    b = bundles[rep]
    if rep == 'tfidf':
        coords = b.pca_train[idx, :2]
        expl = b.extra['svd_ratios'][:2]
    else:
        coords = b.extra['viz_2d'][idx]
        expl = b.extra['viz_explained']
    plot_embeddings_2d(coords, labels_viz, rep, expl, ax=ax)
plt.tight_layout()
plt.show()""",
        ),
        code_cell(
            "§3.4: выбор представления (validation)",
            """best_rep, use_pca, vec_table = _pick_vector_variant(
    bundles, y_train, y_val, SEED,
)
display(vec_table.sort_values('macro_f1_val', ascending=False))
chosen = variant_name(best_rep, use_pca)
print('Выбрано:', chosen)
print(
    'Лучший macro-F1 на validation:',
    vec_table['macro_f1_val'].max(),
)""",
        ),
        code_cell(
            "§4.3: разбиение, логрег и MLP A/B/C",
            """bundle = bundles[best_rep]
X_train = get_feature_matrix(bundle, 'train', use_pca)
X_val = get_feature_matrix(bundle, 'validation', use_pca)
X_test = get_feature_matrix(bundle, 'test', use_pca)
print('Размеры:', {
    'train': len(y_train),
    'validation': len(y_val),
    'test': len(y_test),
})
t0 = time.perf_counter()
log_res = train_logistic(X_train, y_train, X_val, y_val, SEED)
RUN_TIMES['train_logistic'] = time.perf_counter() - t0
mlp_results = []
for arch in sorted(ARCHITECTURES.keys()):
    t0 = time.perf_counter()
    r = train_mlp(X_train, y_train, X_val, y_val, arch, SEED)
    RUN_TIMES[f'train_{r.name}'] = time.perf_counter() - t0
    mlp_results.append(r)
val_rows = [{
    'model': 'logistic_regression',
    'params': None,
    'macro_f1_train': log_res.train_metrics['macro_f1'],
    'macro_f1_val': log_res.val_metrics['macro_f1'],
    'accuracy_val': log_res.val_metrics['accuracy'],
}]
for r in mlp_results:
    val_rows.append({
        'model': r.name,
        'params': r.n_params,
        'macro_f1_train': r.train_metrics['macro_f1'],
        'macro_f1_val': r.val_metrics['macro_f1'],
        'accuracy_val': r.val_metrics['accuracy'],
    })
display(pd.DataFrame(val_rows))
plot_mlp_histories(mlp_results)
plt.show()
best_mlp = max(
    mlp_results,
    key=lambda x: (x.val_metrics['macro_f1'], -x.n_params),
)
print('Выбрана сеть по validation:', best_mlp.name)
print('macro-F1 val:', best_mlp.val_metrics['macro_f1'])""",
        ),
        code_cell(
            "§4.4: оценка на test и примеры",
            """prob_log = predict_logistic(log_res, X_test)
pred_log = prob_to_pred(prob_log)
m_log = compute_metrics(y_test, pred_log)
prob_mlp = predict_mlp(best_mlp, X_test)
pred_mlp = prob_to_pred(prob_mlp)
m_mlp = compute_metrics(y_test, pred_mlp)
print('Логрег test macro-F1:', m_log['macro_f1'])
print('Логрег test accuracy:', m_log['accuracy'])
print(best_mlp.name, 'test macro-F1:', m_mlp['macro_f1'])
print(best_mlp.name, 'test accuracy:', m_mlp['accuracy'])
print(classification_report(
    y_test, pred_mlp, target_names=['REAL', 'FAKE'],
))
cm = np.array(m_mlp['confusion_matrix'])
print('Confusion matrix (лучшая MLP):\\n', cm)
display(prediction_examples(
    splits['test'], y_test, pred_mlp, prob_mlp, SEED,
))""",
        ),
        code_cell(
            "§4.5: сводная таблица моделей (validation и test)",
            """def _test_metrics(model_kind, result):
    \"\"\"Метрики модели на test для сводной таблицы.\"\"\"
    if model_kind == 'logistic':
        p = predict_logistic(result, X_test)
    else:
        p = predict_mlp(result, X_test)
    pred = prob_to_pred(p)
    return compute_metrics(y_test, pred)


cmp_rows = []
cmp_rows.append({
    'model': 'logistic_regression',
    'params': '—',
    'macro_f1_train': log_res.train_metrics['macro_f1'],
    'macro_f1_val': log_res.val_metrics['macro_f1'],
    'accuracy_val': log_res.val_metrics['accuracy'],
    'macro_f1_test': m_log['macro_f1'],
    'accuracy_test': m_log['accuracy'],
})
for r in mlp_results:
    mt = _test_metrics('mlp', r)
    cmp_rows.append({
        'model': r.name,
        'params': r.n_params,
        'macro_f1_train': r.train_metrics['macro_f1'],
        'macro_f1_val': r.val_metrics['macro_f1'],
        'accuracy_val': r.val_metrics['accuracy'],
        'macro_f1_test': mt['macro_f1'],
        'accuracy_test': mt['accuracy'],
    })
cmp_df = pd.DataFrame(cmp_rows).sort_values(
    'macro_f1_test', ascending=False,
)
display(cmp_df)
best_row = cmp_df.iloc[0]
print(
    'Лидер по test macro-F1:',
    best_row['model'],
    best_row['macro_f1_test'],
)""",
        ),
        code_cell(
            "§5.1: сводка времени прогона",
            """device = get_device()
total_sec = sum(RUN_TIMES.values())
rows = [{'этап': k, 'сек': round(v, 2)} for k, v in sorted(RUN_TIMES.items())]
rows.append({'этап': 'сумма этапов', 'сек': round(total_sec, 2)})
display(pd.DataFrame(rows))
print('Устройство PyTorch:', device)
print('Сумма этапов (с):', round(total_sec, 1))""",
        ),
    ]


def build() -> dict:
    md = notebook_markdown_cells()
    mi = iter(md)
    cells: list[dict] = []

    def take_md():
        return md_cell(next(mi))

    cells.append(take_md())
    cells.append(pip_cell())
    cells.append(imports_cell())
    cells.append(config_cell())
    cells.append(take_md())
    cells.extend(lib_cells())
    ex = exec_cells()
    cells.append(take_md())
    cells.append(ex[0])
    cells.append(take_md())
    cells.append(ex[1])
    cells.append(take_md())
    cells.append(ex[2])
    cells.append(take_md())
    cells.append(take_md())
    cells.append(take_md())
    cells.append(ex[3])
    cells.append(take_md())
    cells.append(ex[4])
    cells.append(take_md())
    cells.append(take_md())
    cells.append(take_md())
    cells.append(ex[5])
    cells.append(take_md())
    cells.append(ex[6])
    cells.append(take_md())
    cells.append(ex[7])
    cells.append(take_md())
    cells.append(take_md())
    cells.append(take_md())
    cells.append(ex[8])
    cells.append(take_md())
    cells.append(ex[9])
    cells.append(take_md())
    cells.append(ex[10])
    cells.append(take_md())
    cells.append(take_md())
    cells.append(ex[11])
    cells.append(take_md())

    try:
        next(mi)
        raise RuntimeError("не все md-ячейки эталона использованы")
    except StopIteration:
        pass

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }


def _polish_cell_source(src: str) -> str:
    """Укорачивает строки под flake8 (79 символов)."""
    repls = [
        (
            "Предобработка одного текста: регистр, URL, HTML, токены, "
            "стоп-слова, стемминг.",
            "Предобработка текста: регистр, URL, HTML, токены, стем, стоп.",
        ),
        (
            'cols = [c for c in ("row_id", "title", "text", "label") '
            "if c in out.columns]",
            (
                "cols = [\n"
                '        c for c in ("row_id", "title", "text", "label")\n'
                "        if c in out.columns\n"
                "    ]"
            ),
        ),
        (
            "def __init__(self, in_dim: int, hidden_layers: tuple[int, ...], "
            "dropout: float):",
            (
                "def __init__(\n"
                "        self,\n"
                "        in_dim: int,\n"
                "        hidden_layers: tuple[int, ...],\n"
                "        dropout: float,\n"
                "    ):"
            ),
        ),
        (
            "best_state = {k: v.cpu().clone() for k, v in "
            "net.state_dict().items()}",
            (
                "best_state = {\n"
                "                k: v.cpu().clone()\n"
                "                for k, v in net.state_dict().items()\n"
                "            }"
            ),
        ),
    ]
    for old, new in repls:
        src = src.replace(old, new)
    return src


def _write_notebook(nb: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def main():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from notebook_layout_v9 import build_v9_notebook

    nb = build_v9_notebook()
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"])
            text = _polish_cell_source(text)
            cell["source"] = [ln + "\n" for ln in text.splitlines()]
            if cell["source"] and not cell["source"][-1].endswith("\n"):
                cell["source"][-1] += "\n"
    _write_notebook(nb, OUT)
    handoff = HANDOFF if HANDOFF.parent.is_dir() else HANDOFF_ALT
    _write_notebook(nb, handoff)
    code_n = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    from notebook_def_order import check_notebook_path

    def_errors = check_notebook_path(OUT)
    if def_errors:
        raise SystemExit(
            "notebook def-order check failed:\n" + "\n".join(def_errors)
        )
    print("Wrote", OUT, handoff, "cells", len(nb["cells"]), "code", code_n)


if __name__ == "__main__":
    main()