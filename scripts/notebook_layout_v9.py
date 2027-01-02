"""Сборка avo_deep1.ipynb v9: определения по разделам, md из v8_notes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import build_submission_notebook as bsn

SRC = bsn.SRC
_notebook_data_module = bsn._notebook_data_module
_polish_cell_source = bsn._polish_cell_source
_prepare_module = bsn._prepare_module
_read_stripped = bsn._read_stripped
_split_at = bsn._split_at
code_cell = bsn.code_cell
md_cell = bsn.md_cell

NOTES_PATH = Path("/cursor/stores/bot/handoff/avo-deep1_v8_notes.ipynb")
REWRITE_NOTE_IDX = {25, 29, 31, 34, 40, 46, 49, 52, 55, 58}


def _load_notes() -> list[dict]:
    return json.loads(NOTES_PATH.read_text(encoding="utf-8"))["cells"]


def note(idx: int, *, rewrite: bool = False) -> str:
    text = "".join(_load_notes()[idx]["source"])
    if rewrite or idx in REWRITE_NOTE_IDX:
        prefix = (
            "ПЕРЕПИСАТЬ ПОСЛЕ ПРОГОНА: сверить формулировки и числа "
            "с выводом ячейки ниже.\n\n"
        )
        if not text.startswith("ПЕРЕПИСАТЬ"):
            text = prefix + text
    return text


def pip_cell_v9() -> dict:
    return code_cell(
        "§0.0: установка недостающих пакетов",
        "%pip install -q gensim nltk\n"
        "None  # ячейка установки gensim/nltk (магия %pip выше)",
    )


def imports_cell_v9() -> dict:
    body = """from __future__ import annotations

import hashlib
import re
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
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

%matplotlib inline
plt.rcParams["figure.dpi"] = 100


def show_table(df: pd.DataFrame) -> None:
    \"\"\"Печатает таблицу с завершающим переводом строки.\"\"\"
    print(df.to_string(index=False))
    print()"""
    return code_cell("§0.1: импорты", body)


def config_cell_v9() -> dict:
    raw = bsn.config_cell()
    src = "".join(raw["source"])
    return {**raw, "source": [ln + "\n" for ln in src.splitlines()] + ["\n"]}


def _preprocess_s1() -> str:
    pre = _read_stripped("preprocessing")
    pre = _split_at(pre, "def preprocess(")[0].rstrip()
    return pre


def _preprocess_s2() -> str:
    pre = _read_stripped("preprocessing")
    _, rest = _split_at(pre, "def preprocess(")
    return rest


def section_code_cells() -> list[dict]:
    d1, d2 = _notebook_data_module()
    eda = re.sub(
        r"\n    import matplotlib\.pyplot as plt\n",
        "\n",
        _read_stripped("eda"),
    )
    eda = eda.replace(
        "from avo_deep1.preprocessing import normalization_key, _is_blank_text\n",
        "",
    )
    pre1 = _preprocess_s1()
    pre2 = _preprocess_s2()

    vec = _read_stripped("vectorization")
    vec = re.sub(r"\n    import matplotlib\.pyplot as plt\n", "\n", vec)
    v1, rest = _split_at(vec, "def fit_word2vec(")
    v2, v3 = _split_at(rest, "def plot_embeddings_2d(")

    ev = _read_stripped("evaluation")
    mdl = _read_stripped("models")
    mdl = re.sub(
        r"    from avo_deep1\.evaluation import compute_metrics, prob_to_pred\n",
        "",
        mdl,
    )
    m_log, m_rest = _split_at(mdl, "def train_mlp(")
    m_mlp, m_tail = _split_at(m_rest, "def plot_mlp_histories(")

    pipe = _read_stripped("pipeline")
    start = pipe.find("def _pick_vector_variant(")
    end = pipe.find("\ndef run(", start)
    pick = pipe[start:end].strip()

    return [
        code_cell("§1.1: модуль загрузки данных", d1.rstrip() + "\n\n\n" + d2.lstrip()),
        code_cell("§1.2: ключи нормализации и EDA", pre1.rstrip() + "\n\n\n" + eda.lstrip()),
        code_cell("§2.1: токенизация и очистка", pre2),
        code_cell("§2.2: разбиение выборок", _read_stripped("splits")),
        code_cell("§3.1: векторизация — TF-IDF и SVD", v1),
        code_cell("§3.2: векторизация — эмбеддинги", v2),
        code_cell("§3.3: векторизация — сборка и 2D", v3),
        code_cell("§3.4: метрики", ev),
        code_cell("§3.5: логрегрессия и MLP (класс)", m_log),
        code_cell("§3.6: выбор представления", pick),
        code_cell("§4.1: MLP — обучение", m_mlp),
        code_cell("§4.2: графики и предсказание", m_tail.rstrip()),
    ]


def exec_cells_v9() -> list[dict]:
    return [
        code_cell(
            "§1.2: загрузка и обзор",
            """RUN_WALL_T0 = time.perf_counter()
df_raw = load_data()
RUN_TIMES['загрузка данных'] = time.perf_counter() - RUN_WALL_T0
print('Файл загружен, строк:', len(df_raw))
show_table(summarize(df_raw))
show_table(quality_report(df_raw))""",
        ),
        code_cell(
            "§1.3: гистограмма длин текстов",
            "plot_lengths(df_raw)\nplt.show()",
        ),
        code_cell(
            "§1.4: ручной просмотр текстов (исходные)",
            """samples = sample_by_class(df_raw, n=5, seed=SEED)
for _, row in samples.iterrows():
    print('---', row['label'], '---')
    print('Title:', row['title'][:120])
    print(row['text'][:400].replace('\\n', ' '), '...\\n')""",
        ),
        code_cell(
            "§2.3: очистка, разбиение, токенизация",
            """t0 = time.perf_counter()
df_clean, clean_stats = clean_data(df_raw)
splits = split_data(df_clean, SEED)
check_splits(splits)
tokens = {k: preprocess_series(splits[k]['text']) for k in splits}
splits, tokens, dedupe_n = dedupe_after_preprocess(splits, tokens)
RUN_TIMES['предобработка и разбиение'] = time.perf_counter() - t0
show_table(cleaning_summary_table(clean_stats))
print('Удалено пересечений после токенизации:', dedupe_n)
print('Размеры:', {k: len(v) for k, v in splits.items()})
check_splits(splits)""",
        ),
        code_cell(
            "§2.4: примеры до и после предобработки",
            """ex_idx = splits['train'].sample(2, random_state=SEED).index
for i in ex_idx:
    raw = splits['train'].loc[i, 'text'][:200]
    toks = preprocess(raw)
    print('ДО:', raw)
    print('ПОСЛЕ:', ' '.join(toks[:30]), '...\\n')""",
        ),
        code_cell(
            "§3.5: построение представлений",
            """y_train = encode_labels(splits['train']['label'])
y_val = encode_labels(splits['validation']['label'])
y_test = encode_labels(splits['test']['label'])
t0 = time.perf_counter()
bundles = build_all_representations(tokens, SEED)
for name, b in bundles.items():
    RUN_TIMES[f'векторизация: {name}'] = b.fit_time_sec
    msg = (
        f'{name}: {b.fit_time_sec:.1f} с, '
        f'train shape {b.train.shape}'
    )
    if b.explained_variance_ratio is not None:
        msg += f', SVD дисперсия {b.explained_variance_ratio:.1%}'
    print(msg)""",
        ),
        code_cell(
            "§3.6: визуализация PCA (2D)",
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
    plot_embeddings_2d(coords, labels_viz, rep, expl, ax)
plt.tight_layout()
plt.show()""",
        ),
        code_cell(
            "§3.7: выбор представления (validation)",
            """t0 = time.perf_counter()
best_rep, use_pca, vec_table = _pick_vector_variant(
    bundles, y_train, y_val, SEED,
)
RUN_TIMES['выбор представления'] = time.perf_counter() - t0
vec_show = vec_table.sort_values(
    'macro_f1_val', ascending=False,
).reset_index(drop=True)
show_table(vec_show)
chosen = variant_name(best_rep, use_pca)
print('Выбрано:', chosen)
print(
    'Лучший macro-F1 на validation:',
    vec_show['macro_f1_val'].iloc[0],
)""",
        ),
        code_cell(
            "§4.2: обучение логрегрессии и MLP",
            """bundle = bundles[best_rep]
X_train = get_feature_matrix(bundle, 'train', use_pca)
X_val = get_feature_matrix(bundle, 'validation', use_pca)
X_test = get_feature_matrix(bundle, 'test', use_pca)
t0 = time.perf_counter()
log_res = train_logistic(X_train, y_train, X_val, y_val, SEED)
RUN_TIMES['обучение: логрегрессия'] = time.perf_counter() - t0
mlp_results = []
for arch in sorted(ARCHITECTURES.keys()):
    t0 = time.perf_counter()
    r = train_mlp(X_train, y_train, X_val, y_val, arch, SEED)
    RUN_TIMES[f'обучение: {r.name}'] = time.perf_counter() - t0
    mlp_results.append(r)
val_rows = [{
    'model': 'logistic_regression',
    'params': log_res.n_params,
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
show_table(pd.DataFrame(val_rows))
plot_mlp_histories(mlp_results)
plt.show()
best_mlp = max(
    mlp_results,
    key=lambda x: (x.val_metrics['macro_f1'], -x.n_params),
)
print('Выбрана сеть по validation:', best_mlp.name)
print(
    'Лучшие веса эп.',
    best_mlp.best_epoch,
    ', остановка эп.',
    best_mlp.stopped_epoch,
)
print('macro-F1 val:', best_mlp.val_metrics['macro_f1'])""",
        ),
        code_cell(
            "§4.3: оценка на test и примеры",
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
cm = np.array(m_mlp['confusion_matrix'])
print('Confusion matrix (лучшая MLP):\\n', cm)
show_table(prediction_examples(
    splits['test'], y_test, pred_mlp, prob_mlp, SEED,
))""",
        ),
        code_cell(
            "§4.4: сводная таблица моделей (validation и test)",
            """def test_metrics_mlp(result):
    \"\"\"Метрики MLP на test (кроме уже посчитанной лучшей).\"\"\"
    p = predict_mlp(result, X_test)
    return compute_metrics(y_test, prob_to_pred(p))


cmp_rows = [{
    'model': 'logistic_regression',
    'params': log_res.n_params,
    'macro_f1_train': log_res.train_metrics['macro_f1'],
    'macro_f1_val': log_res.val_metrics['macro_f1'],
    'accuracy_val': log_res.val_metrics['accuracy'],
    'macro_f1_test': m_log['macro_f1'],
    'accuracy_test': m_log['accuracy'],
}]
for r in mlp_results:
    if r.name == best_mlp.name:
        mt = m_mlp
    else:
        mt = test_metrics_mlp(r)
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
    'macro_f1_val', ascending=False,
)
show_table(cmp_df)
best_val = cmp_df.iloc[0]
print(
    'Выбрано по validation (macro-F1):',
    best_val['model'],
    best_val['macro_f1_val'],
)""",
        ),
        code_cell(
            "§5.1: сводка времени прогона",
            """device = get_device()
order = [
    'загрузка данных',
    'предобработка и разбиение',
    'векторизация: tfidf',
    'векторизация: word2vec',
    'векторизация: fasttext',
    'выбор представления',
    'обучение: логрегрессия',
    'обучение: mlp_A',
    'обучение: mlp_B',
    'обучение: mlp_C',
]
rows = []
for key in order:
    if key in RUN_TIMES:
        rows.append({'этап': key, 'сек': round(RUN_TIMES[key], 2)})
for key, val in RUN_TIMES.items():
    if key not in order:
        rows.append({'этап': key, 'сек': round(val, 2)})
show_table(pd.DataFrame(rows))
wall = time.perf_counter() - (RUN_WALL_T0 or 0.0)
print('Устройство:', device)
print('Общее время прогона (с):', round(wall, 1))""",
        ),
    ]


def build_v9_notebook() -> dict:
    lib = section_code_cells()
    ex = exec_cells_v9()
    cells: list[dict] = [
        md_cell(note(0)),
        md_cell(note(1)),
        md_cell(note(2)),
        pip_cell_v9(),
        imports_cell_v9(),
        md_cell(note(5)),
        config_cell_v9(),
        md_cell(note(23)),
        lib[0],
        lib[1],
        ex[0],
        md_cell(note(25, rewrite=True)),
        ex[1],
        md_cell(note(28)),
        md_cell(note(29, rewrite=True)),
        ex[2],
        md_cell(note(31, rewrite=True)),
        md_cell(note(32)),
        lib[2],
        lib[3],
        ex[3],
        md_cell(note(34, rewrite=True)),
        ex[4],
        md_cell(note(37)),
        md_cell(note(38)),
        lib[4],
        lib[5],
        lib[6],
        lib[7],
        lib[8],
        lib[9],
        ex[5],
        md_cell(note(40, rewrite=True)),
        ex[6],
        md_cell(note(43)),
        ex[7],
        md_cell(note(46, rewrite=True)),
        md_cell(note(47)),
        lib[10],
        lib[11],
        ex[8],
        md_cell(note(49, rewrite=True)),
        ex[9],
        md_cell(note(52)),
        ex[10],
        md_cell(note(55)),
        md_cell(note(56)),
        ex[11],
        md_cell(note(58, rewrite=True)),
        md_cell(note(59)),
    ]
    for cell in cells:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"])
            text = _polish_cell_source(text)
            text = text.rstrip() + "\n"
            cell["source"] = [ln + "\n" for ln in text.splitlines()]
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