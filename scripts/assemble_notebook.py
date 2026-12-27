#!/usr/bin/env python3
"""Собирает автономный notebooks/avo_deep1.ipynb из модулей src (без import src)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "avo_deep1.ipynb"


def _read_module(name: str) -> str:
    text = (ROOT / "src" / "avo_deep1" / f"{name}.py").read_text(encoding="utf-8")
    text = re.sub(r"from avo_deep1\.\S+ import .+\n", "", text)
    text = re.sub(r"from avo_deep1 import config\n", "", text)
    text = re.sub(r"import avo_deep1\.\S+\n", "", text)
    text = re.sub(r"\bconfig\.", "", text)
    return text


def code_cell(title: str, source: str) -> dict:
    lines = [f"# @title {title}\n"] + [line + "\n" for line in source.splitlines()]
    return {
        "cell_type": "code",
        "metadata": {},
        "source": lines,
        "outputs": [],
        "execution_count": None,
    }


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [text + "\n"],
    }


def build() -> dict:
    cells = []

    cells.append(md_cell(
        "# Домашнее задание № 1: обнаружение фейковых новостей (вариант 1)\n\n"
        "Бинарная классификация английских новостей REAL/FAKE на датасете "
        "[textdb3](https://www.kaggle.com/datasets/hassanamin/textdb3). "
        "Ноутбук выполняется целиком без ручного ввода: данные ищутся в "
        "`/kaggle/input/` или скачиваются через Kaggle API."
    ))

    cells.append(code_cell(
        "§0.0: установка недостающих пакетов",
        (
            "import importlib.util\n"
            "import subprocess\n"
            "import sys\n\n"
            "_need = ['gensim', 'nltk']\n"
            "for _pkg in _need:\n"
            "    if importlib.util.find_spec(_pkg) is None:\n"
            "        subprocess.check_call(\n"
            "            [sys.executable, '-m', 'pip', 'install', '-q', _pkg]\n"
            "        )\n"
        ),
    ))

    libs = (
        "import hashlib\n"
        "import json\n"
        "import os\n"
        "import re\n"
        "import subprocess\n"
        "import tempfile\n"
        "import time\n"
        "from dataclasses import dataclass, field\n"
        "from functools import lru_cache\n"
        "from pathlib import Path\n"
        "from typing import Any\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "from gensim.models import FastText, Word2Vec\n"
        "from nltk.stem import PorterStemmer\n"
        "from scipy import sparse\n"
        "from sklearn.decomposition import PCA, TruncatedSVD\n"
        "from sklearn.feature_extraction.text import (\n"
        "    ENGLISH_STOP_WORDS,\n"
        "    TfidfVectorizer,\n"
        ")\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import (\n"
        "    accuracy_score,\n"
        "    classification_report,\n"
        "    confusion_matrix,\n"
        "    f1_score,\n"
        "    precision_recall_fscore_support,\n"
        ")\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n\n"
        "%matplotlib inline\n"
        "plt.rcParams['figure.dpi'] = 100\n"
    )
    cells.append(code_cell("§0.1: импорты и конфигурация", libs))

    config_code = _read_module("config")
    config_code = config_code.replace("from dataclasses import dataclass, field\n", "")
    config_code = config_code.replace(
        "from pathlib import Path\n\n", ""
    )
    cells.append(code_cell("§0.2: константы проекта", config_code))

    for mod, title in [
        ("data", "§0.3: загрузка данных"),
        ("preprocessing", "§2.1: предобработка (функции)"),
        ("splits", "§2.2: разбиение (функции)"),
        ("eda", "§1.1: EDA (функции)"),
        ("evaluation", "§4.1: метрики (функции)"),
        ("vectorization", "§3.1: векторизация (функции)"),
        ("models", "§4.2: модели (функции)"),
    ]:
        body = _read_module(mod)
        body = body.replace("from avo_deep1 import config\n", "")
        body = body.replace("from avo_deep1.preprocessing import preprocess\n", "")
        cells.append(code_cell(title, body))

    cells.append(md_cell(
        "## 1. EDA\n\n"
        "Разведочный анализ исходного датасета до очистки."
    ))

    cells.append(code_cell(
        "§1.2: загрузка и обзор",
        (
            "SEED = 42\n"
            "np.random.seed(SEED)\n"
            "torch.manual_seed(SEED)\n"
            "DEV_DATA = Path('data')\n"
            "df_raw = load_data(locate_dataset(dev_data_dir=DEV_DATA))\n"
            "print('Файл загружен, строк:', len(df_raw))\n"
            "display(summarize(df_raw))\n"
            "display(quality_report(df_raw))\n"
        ),
    ))
    cells.append(md_cell(
        "> **Заметка:** Датасет сбалансирован (~50/50), тексты длинные в среднем "
        "тысячи слов. Обнаружены пробельные `text` и сотни дубликатов — их уберём "
        "на этапе предобработки.\n\n"
        "> **Решение:** Для классификации используем столбец `text`; `title` "
        "показываем только в примерах [проектное решение В3]."
    ))

    cells.append(code_cell(
        "§1.3: гистограмма длин",
        "plot_lengths(df_raw)\nplt.show()",
    ))
    cells.append(md_cell(
        "Распределения длин у REAL и FAKE перекрываются; отдельного «короткого» "
        "класса не видно, значит признак длины в одиночку не решит задачу."
    ))

    cells.append(code_cell(
        "§1.4: случайные тексты для ручного просмотра",
        (
            "df_clean_tmp, _ = clean_data(df_raw)\n"
            "splits_preview = split_data(df_clean_tmp, SEED)\n"
            "train_preview = splits_preview['train']\n"
            "samples = sample_by_class(train_preview, n=5, seed=SEED)\n"
            "for _, row in samples.iterrows():\n"
            "    print('---', row['label'], '---')\n"
            "    print('Title:', row['title'][:120])\n"
            "    print(row['text'][:400].replace('\\n', ' '), '...\\n')\n"
        ),
    ))
    cells.append(md_cell(
        "**Наблюдения по выборке:** у REAL встречаются развёрнутые репортажи "
        "с именами и датами; у FAKE — эмоциональные формулировки, капслок, "
        "ссылки на сомнительные источники и «сенсационные» заголовки. "
        "Оба класса на английском; HTML/URL встречаются редко, но их всё равно "
        "удалим при очистке."
    ))

    cells.append(md_cell("## 2. Предобработка"))

    cells.append(code_cell(
        "§2.3: очистка, разбиение, токенизация",
        (
            "df_clean, clean_stats = clean_data(df_raw)\n"
            "print('Статистика очистки:', json.dumps(clean_stats, ensure_ascii=False))\n"
            "splits = split_data(df_clean, SEED)\n"
            "check_splits(splits)\n"
            "tokens = {k: preprocess_series(splits[k]['text']) for k in splits}\n"
            "splits, tokens, dedupe_n = dedupe_after_preprocess(splits, tokens)\n"
            "print('Удалено пересечений после токенизации:', dedupe_n)\n"
            "print('Размеры:', {k: len(v) for k, v in splits.items()})\n"
            "check_splits(splits)\n"
        ),
    ))
    cells.append(md_cell(
        f"> После очистки остаётся около 6050 строк (точное число — в выводе). "
        "Разбиение 70/15/15 стратифицировано; пересечений между выборками нет."
    ))

    cells.append(code_cell(
        "§2.4: примеры до/после предобработки",
        (
            "ex_idx = splits['train'].sample(2, random_state=SEED).index\n"
            "for i in ex_idx:\n"
            "    raw = splits['train'].loc[i, 'text'][:200]\n"
            "    toks = preprocess(splits['train'].loc[i, 'text'])\n"
            "    print('ДО:', raw, '\\nПОСЛЕ:', ' '.join(toks[:30]), '...\\n')\n"
        ),
    ))
    cells.append(md_cell(
        "**Вывод этапа предобработки:** тексты приведены к нижнему регистру, "
        "удалены URL и пунктуация, стоп-слова убраны с сохранением отрицаний, "
        "применён стемминг Портера. Очистка и split выполнены до обучения "
        "векторизаторов — утечек нет."
    ))

    cells.append(md_cell("## 3. Векторизация"))

    cells.append(code_cell(
        "§3.2: TF-IDF, Word2Vec, FastText и PCA",
        (
            "y_train = encode_labels(splits['train']['label'])\n"
            "y_val = encode_labels(splits['validation']['label'])\n"
            "y_test = encode_labels(splits['test']['label'])\n"
            "t0 = time.perf_counter()\n"
            "bundles = build_all_representations(tokens, SEED)\n"
            "print(f'Векторизация: {time.perf_counter() - t0:.1f} с')\n"
            "for name, b in bundles.items():\n"
            "    print(name, 'train shape', b.train.shape, 'PCA var', b.explained_variance_ratio)\n"
        ),
    ))
    cells.append(md_cell(
        "Построены три представления и PCA на 100 компонент; доля объяснённой "
        "дисперсии выведена выше. Word2Vec имеет ненулевую долю OOV-слов."
    ))

    cells.append(code_cell(
        "§3.3: визуализация PCA (2D)",
        (
            "rng = np.random.RandomState(SEED)\n"
            "idx = rng.choice(len(splits['train']), size=min(PCA_VIZ_SAMPLE, len(splits['train'])), replace=False)\n"
            "labels = splits['train']['label'].iloc[idx].tolist()\n"
            "fig, axes = plt.subplots(1, 3, figsize=(14, 4))\n"
            "for ax, rep in zip(axes, ['tfidf', 'word2vec', 'fasttext']):\n"
            "    coords = bundles[rep].pca_train[idx, :2]\n"
            "    plot_embeddings_2d(coords, labels, rep, None, ax=ax)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
    ))

    cells.append(code_cell(
        "§3.4: выбор представления по validation",
        (
            "best_rep, use_pca, vec_table = _pick_vector_variant(bundles, y_train, y_val, SEED)\n"
            "display(vec_table)\n"
            "chosen = variant_name(best_rep, use_pca)\n"
            "print('Выбрано:', chosen)\n"
        ),
    ))
    cells.append(md_cell(
        "> **Решение:** представление с максимальным macro-F1 на validation "
        "(см. таблицу). При равенстве предпочитаем меньшую размерность."
    ))

    cells.append(md_cell("## 4. Классификация"))

    cells.append(code_cell(
        "§4.3: обучение моделей",
        (
            "bundle = bundles[best_rep]\n"
            "X_train = get_feature_matrix(bundle, 'train', use_pca)\n"
            "X_val = get_feature_matrix(bundle, 'validation', use_pca)\n"
            "X_test = get_feature_matrix(bundle, 'test', use_pca)\n"
            "log_res = train_logistic(X_train, y_train, X_val, y_val, SEED)\n"
            "mlp_rows = []\n"
            "mlp_results = []\n"
            "for arch in ARCHITECTURES:\n"
            "    r = train_mlp(X_train, y_train, X_val, y_val, arch, SEED)\n"
            "    mlp_results.append(r)\n"
            "    mlp_rows.append({'arch': r.name, 'params': r.n_params, 'val_f1': r.val_metrics['macro_f1']})\n"
            "display(pd.DataFrame(mlp_rows))\n"
            "best_mlp = max(mlp_results, key=lambda x: x.val_metrics['macro_f1'])\n"
        ),
    ))

    cells.append(code_cell(
        "§4.4: итог на test",
        (
            "prob_log = predict_logistic(log_res, X_test)\n"
            "prob_mlp = predict_mlp(best_mlp, X_test)\n"
            "pred_log = prob_to_pred(prob_log)\n"
            "pred_mlp = prob_to_pred(prob_mlp)\n"
            "m_log = compute_metrics(y_test, pred_log, prob_log)\n"
            "m_mlp = compute_metrics(y_test, pred_mlp, prob_mlp)\n"
            "print('Логрег test macro-F1:', m_log['macro_f1'])\n"
            "print('MLP', best_mlp.name, 'test macro-F1:', m_mlp['macro_f1'])\n"
            "print(classification_report(y_test, pred_mlp, target_names=['REAL', 'FAKE']))\n"
            "print('Confusion matrix (MLP):\\n', np.array(m_mlp['confusion_matrix']))\n"
            "display(prediction_examples(splits['test'], y_test, pred_mlp, prob_mlp, SEED))\n"
        ),
    ))
    cells.append(md_cell(
        "**Вывод этапа классификации:** логистическая регрессия — базовая модель; "
        "полносвязная сеть даёт сравнимые или лучшие метрики на test. "
        "Разрыв train/validation контролировался ранней остановкой."
    ))

    cells.append(md_cell(
        "## Итог\n\n"
        "Пайплайн воспроизводим при `SEED=42`. Основная метрика — macro-F1. "
        "Для запуска на Kaggle подключите датасет **hassanamin/textdb3**; "
        "файл найдётся автоматически в `/kaggle/input/`."
    ))

    # inject pick helper into models cell area - add to pipeline snippet
    pick_fn = _read_module("pipeline")
    pick_fn = pick_fn.split("def _pick_vector_variant")[1]
    pick_fn = "def _pick_vector_variant" + pick_fn.split("def run")[0]
    cells.insert(-8, code_cell("§3.3b: сравнение векторов", pick_fn))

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


def main():
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(
        json.dumps(build(), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("Wrote", NB_PATH)


if __name__ == "__main__":
    main()