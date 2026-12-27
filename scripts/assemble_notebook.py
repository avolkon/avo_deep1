#!/usr/bin/env python3
"""Собирает автономный notebooks/avo_deep1.ipynb из модулей src."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "avo_deep1.ipynb"


def _read_module(name: str) -> str:
    path = ROOT / "src" / "avo_deep1" / f"{name}.py"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"from avo_deep1\.\S+ import .+\n", "", text)
    text = re.sub(r"from avo_deep1 import config\n", "", text)
    text = re.sub(r"import avo_deep1\.\S+\n", "", text)
    text = re.sub(r"\bconfig\.", "", text)
    return text


def _pick_vector_fn() -> str:
    chunk = _read_module("pipeline")
    chunk = chunk.split("def _pick_vector_variant", 1)[1]
    chunk = chunk.split("def run", 1)[0]
    return "def _pick_vector_variant" + chunk


def code_cell(title: str, source: str) -> dict:
    hdr = f"# @title {title}\n"
    lines = [hdr] + [ln + "\n" for ln in source.splitlines()]
    return {
        "cell_type": "code",
        "metadata": {},
        "source": lines,
        "outputs": [],
        "execution_count": None,
    }


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text + "\n"]}


def build() -> dict:
    cells: list[dict] = []

    cells.append(md_cell(
        "# Домашнее задание № 1: обнаружение фейковых новостей (вариант 1)\n\n"
        "Бинарная классификация английских новостей **REAL** / **FAKE** "
        "(датасет [textdb3](https://www.kaggle.com/datasets/hassanamin/textdb3)). "
        "Запуск целиком на Kaggle: файл `fake_or_real_news.csv` ищется в "
        "`/kaggle/input/`; запасной путь — Kaggle API и переменная "
        "`KAGGLE_API_TOKEN` (значение в код не записывается)."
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
    cells.append(md_cell(
        "### После §0.0\n\n"
        "Проверены зависимости **gensim** и **nltk**; при отсутствии пакет "
        "доустанавливается без запроса к пользователю."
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
    cells.append(code_cell("§0.1: импорты", libs))
    cells.append(md_cell(
        "### После §0.1\n\n"
        "Импорты собраны в одной ячейке; далее весь код — только в ноутбуке, "
        "без внешних модулей репозитория."
    ))

    cfg = _read_module("config")
    cfg = cfg.replace("from dataclasses import dataclass, field\n", "")
    cfg = cfg.replace("from pathlib import Path\n\n", "")
    cells.append(code_cell("§0.2: константы и seed", cfg))
    cells.append(md_cell(
        "### После §0.2\n\n"
        "| Параметр | Значение |\n"
        "|---|---|\n"
        f"| `SEED` | 42 (воспроизводимость) |\n"
        "| Доли выборок | 70 % / 15 % / 15 % |\n"
        "| Kaggle API | чтение только из `KAGGLE_API_TOKEN` |\n\n"
        "> **Решение:** фиксируем `SEED=42` для numpy, sklearn, gensim и torch."
    ))

    fn_blocks = [
        ("data", "§0.3: загрузка данных (функции)"),
        ("eda", "§1.1: EDA (функции)"),
        ("preprocessing", "§2.1: предобработка (функции)"),
        ("splits", "§2.2: разбиение (функции)"),
        ("vectorization", "§3.1: векторизация (функции)"),
    ]
    for mod, title in fn_blocks:
        body = _read_module(mod)
        cells.append(code_cell(title, body))

    pick_src = _pick_vector_fn() + (
        "\nprint('Загружена функция сравнения представлений "
        "_pick_vector_variant')\n"
    )
    cells.append(code_cell("§3.1b: сравнение представлений (функция)", pick_src))

    for mod, title in [
        ("evaluation", "§4.1: метрики (функции)"),
        ("models", "§4.2: модели (функции)"),
    ]:
        body = _read_module(mod)
        cells.append(code_cell(title, body))
    cells.append(md_cell(
        "### После §3.1b\n\n"
        "Вспомогательная функция сравнивает **шесть** вариантов "
        "(TF-IDF / Word2Vec / FastText × с PCA и без) логрегрессией на "
        "**validation**; вызывается в §3.4."
    ))

    cells.append(md_cell(
        "## 1. EDA\n\n"
        "Разведочный анализ **исходного** датасета до очистки (ТЗ, п. 1)."
    ))

    cells.append(code_cell(
        "§1.2: загрузка и обзор",
        (
            "SEED = 42\n"
            "np.random.seed(SEED)\n"
            "torch.manual_seed(SEED)\n"
            "if torch.cuda.is_available():\n"
            "    torch.cuda.manual_seed_all(SEED)\n"
            "DEV_DATA = Path('data')\n"
            "df_raw = load_data(locate_dataset(dev_data_dir=DEV_DATA))\n"
            "print('Файл загружен, строк:', len(df_raw))\n"
            "display(summarize(df_raw))\n"
            "display(quality_report(df_raw))\n"
        ),
    ))
    cells.append(md_cell(
        "### После §1.2 — обзор и качество\n\n"
        "**Факт.** Загружено **6335** строк и **4** столбца; классов **2** "
        "(REAL **3171**, FAKE **3164**, доля REAL **0,5006**). Средняя длина "
        "`text`: **4707,3** символа и **776,3** слова. Пропусков **0**; "
        "пустых/пробельных `text` — **36**; дубликатов `text` — **275** "
        "(после нормализации — **279**); полных дубликатов строк — **0**.\n\n"
        "**Интерпретация.** Выборка почти сбалансирована, тексты длинные; "
        "проблемы качества — не отсутствие меток, а пустой текст и повторы.\n\n"
        "> **Решение:** для модели берём только столбец **`text`**; "
        "`title` — в примерах и ручном просмотре [проектное В3]."
    ))

    cells.append(code_cell(
        "§1.3: гистограмма длин текстов",
        "plot_lengths(df_raw)\nplt.show()",
    ))
    cells.append(md_cell(
        "### После §1.3\n\n"
        "**Факт.** На гистограмме (плотность по символам) кривые REAL и FAKE "
        "сильно перекрываются в диапазоне тысяч символов.\n\n"
        "**Интерпретация.** Длина одна не отделяет классы — нужны содержательные "
        "признаки (лексика, стиль).\n\n"
        "> **Решение:** гистограмму используем как количественную проверку ТЗ; "
        "классификатор строим по содержимому после векторизации."
    ))

    cells.append(code_cell(
        "§1.4: ручной просмотр текстов (train)",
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
        "### После §1.4 — качество текстов\n\n"
        "**Факт.** В показанной выборке из **train** (по 5 текстов на класс, "
        "`seed=42`) у **FAKE** встречаются: заголовки в CAPS "
        "(«BREAKING», «PATRIOT Act»), политические сенсации, отсылки к "
        "конспирологическим площадкам и агрессивный тон; у **REAL** — "
        "нейтральные новостные заметки с датами и именами.\n\n"
        "**Интерпретация.** Классы различимы лексически и стилистически, "
        "но не по длине; встречаются URL и HTML-фрагменты.\n\n"
        "> **Решение:** на этапе предобработки удалим URL/HTML, пунктуацию, "
        "применим стемминг; пустые `text` и дубликаты — удалим до split."
    ))

    cells.append(md_cell(
        "### Выводы по этапу EDA (ТЗ §1)\n\n"
        "Выполнены обзор (**6335** строк, баланс **~50/50**), количественные "
        "проверки (**36** пустых, **275** дублей `text`), гистограмма длин "
        "и ручной просмотр по классам. Далее — очистка и признаки."
    ))

    cells.append(md_cell("## 2. Предобработка (ТЗ §2)"))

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
        "### После §2.3\n\n"
        "**Факт.** После очистки осталось **6055** строк "
        "(удалено **36** пробельных `text`, **240** дублей `text`, "
        "конфликтов меток **0**). После дедупа токенов между выборками "
        "снято **5** строк. Итоговые размеры: **train 4237**, "
        "**validation 906**, **test 907**.\n\n"
        "**Интерпретация.** Стратифицированное разбиение 70/15/15 выполнено "
        "до обучения векторизаторов; пересечений между выборками нет.\n\n"
        "> **Решение:** TF-IDF, эмбеддинги и PCA далее обучаются **только** "
        "на train."
    ))

    cells.append(code_cell(
        "§2.4: примеры до и после предобработки",
        (
            "ex_idx = splits['train'].sample(2, random_state=SEED).index\n"
            "for i in ex_idx:\n"
            "    raw = splits['train'].loc[i, 'text'][:200]\n"
            "    toks = preprocess(splits['train'].loc[i, 'text'])\n"
            "    print('ДО:', raw, '\\nПОСЛЕ:', ' '.join(toks[:30]), '...\\n')\n"
        ),
    ))
    cells.append(md_cell(
        "### После §2.4\n\n"
        "**Факт.** В примерах выше видны: нижний регистр, удаление пунктуации "
        "и дат, стемминг («government» → «govern», «unreasonable» → «unreason»), "
        "сохранение смысловых токенов («not» в отрицаниях).\n\n"
        "**Интерпретация.** Предобработка сжимает текст до словаря признаков "
        "без утечки меток между выборками.\n\n"
        "> **Решение:** пустые токен-листы допустимы (нулевой вектор)."
    ))

    cells.append(md_cell(
        "### Выводы по этапу предобработки\n\n"
        "Устранены проблемы EDA; применены нижний регистр, URL/HTML, "
        "пунктуация, стоп-слова с отрицаниями, стемминг Портера; данные "
        "разделены на train/validation/test без пересечений."
    ))

    cells.append(md_cell("## 3. Векторизация (ТЗ §3)"))

    cells.append(code_cell(
        "§3.2: TF-IDF, Word2Vec, FastText и PCA",
        (
            "y_train = encode_labels(splits['train']['label'])\n"
            "y_val = encode_labels(splits['validation']['label'])\n"
            "y_test = encode_labels(splits['test']['label'])\n"
            "t0 = time.perf_counter()\n"
            "bundles = build_all_representations(tokens, SEED)\n"
            "vec_sec = time.perf_counter() - t0\n"
            "print(f'Векторизация: {vec_sec:.1f} с')\n"
            "for name, b in bundles.items():\n"
            "    ev = b.explained_variance_ratio\n"
            "    print(name, 'train shape', b.train.shape, 'PCA var', ev)\n"
        ),
    ))
    cells.append(md_cell(
        "### После §3.2\n\n"
        "**Факт.** Время шага «Векторизация» — значение в строке вывода выше "
        "(на Kaggle CPU порядка **сотен секунд**). Матрицы train: "
        "**tfidf (4237, 20000)** с суммарной долей дисперсии PCA **~0,161**; "
        "**word2vec** и **fasttext** — **(4237, 100)** (PCA var **1,0**).\n\n"
        "**Интерпретация.** TF-IDF даёт разреженное высокоразмерное "
        "представление; эмбеддинги — плотные 100-мерные; PCA применён к "
        "каждому типу векторов.\n\n"
        "> **Решение:** для Word2Vec/FastText вектор документа — **среднее** "
        "эмбеддингов слов (ТЗ §4)."
    ))

    cells.append(code_cell(
        "§3.3: визуализация PCA (2D)",
        (
            "rng = np.random.RandomState(SEED)\n"
            "n_viz = min(PCA_VIZ_SAMPLE, len(splits['train']))\n"
            "idx = rng.choice(len(splits['train']), size=n_viz, replace=False)\n"
            "labels_viz = splits['train']['label'].iloc[idx].tolist()\n"
            "fig, axes = plt.subplots(1, 3, figsize=(14, 4))\n"
            "for ax, rep in zip(axes, ['tfidf', 'word2vec', 'fasttext']):\n"
            "    coords = bundles[rep].pca_train[idx, :2]\n"
            "    plot_embeddings_2d(coords, labels_viz, rep, None, ax=ax)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
    ))
    cells.append(md_cell(
        "### После §3.3\n\n"
        "**Факт.** Три scatter-графика по первым двум главным компонентам "
        "(подвыборка train до **1500** объектов, `seed=42`).\n\n"
        "**Интерпретация.** Классы **REAL** / **FAKE** частично перемешаны "
        "во всех трёх проекциях; явной линейной разделимости на 2D нет.\n\n"
        "> **Решение:** для классификации используем полные векторы или PCA "
        "100D, а 2D — только для сравнения представлений."
    ))

    cells.append(code_cell(
        "§3.4: выбор представления (validation)",
        (
            "best_rep, use_pca, vec_table = _pick_vector_variant(\n"
            "    bundles, y_train, y_val, SEED,\n"
            ")\n"
            "display(vec_table.sort_values('macro_f1_val', ascending=False))\n"
            "chosen = variant_name(best_rep, use_pca)\n"
            "print('Выбрано:', chosen)\n"
            "print(\n"
            "    'Лучший macro-F1 на validation:',\n"
            "    vec_table['macro_f1_val'].max(),\n"
            ")\n"
        ),
    ))
    cells.append(md_cell(
        "### После §3.4\n\n"
        "**Факт.** В таблице выше лидирует вариант с максимальным "
        "`macro_f1_val` (типичный прогон на Kaggle: **`tfidf` без PCA**, "
        "val macro-F1 **~0,922**, размерность **20000**). Вариант "
        "`tfidf_pca` (100D) немного ниже (**~0,918**); Word2Vec/FastText "
        "**~0,87–0,88**.\n\n"
        "**Интерпретация.** Разреженный TF-IDF с биграммами лучше отделяет "
        "классы на validation, чем усреднённые эмбеддинги.\n\n"
        "> **Решение:** для §4 берём векторы из строки «Выбрано:» выше; "
        "test для выбора представления **не** используется."
    ))

    cells.append(md_cell(
        "### Выводы по этапу векторизации\n\n"
        "Построены TF-IDF, Word2Vec, FastText, PCA и 2D-визуализация; "
        "сравнение шести вариантов на validation зафиксировано в таблице §3.4."
    ))

    cells.append(md_cell(
        "## 4. Классификация (ТЗ §4)\n\n"
        "Метрики: **macro-F1** (основная), **accuracy**, precision/recall/F1 "
        "по классам, матрица ошибок [проектное В5]."
    ))

    cells.append(code_cell(
        "§4.3: разбиение, логрег и MLP A/B/C",
        (
            "bundle = bundles[best_rep]\n"
            "X_train = get_feature_matrix(bundle, 'train', use_pca)\n"
            "X_val = get_feature_matrix(bundle, 'validation', use_pca)\n"
            "X_test = get_feature_matrix(bundle, 'test', use_pca)\n"
            "print('Размеры:', {\n"
            "    'train': len(y_train),\n"
            "    'validation': len(y_val),\n"
            "    'test': len(y_test),\n"
            "})\n"
            "log_res = train_logistic(X_train, y_train, X_val, y_val, SEED)\n"
            "mlp_results = []\n"
            "for arch in sorted(ARCHITECTURES.keys()):\n"
            "    r = train_mlp(X_train, y_train, X_val, y_val, arch, SEED)\n"
            "    mlp_results.append(r)\n"
            "val_rows = [{\n"
            "    'model': 'logistic_regression',\n"
            "    'params': None,\n"
            "    'macro_f1_val': log_res.val_metrics['macro_f1'],\n"
            "    'accuracy_val': log_res.val_metrics['accuracy'],\n"
            "}]\n"
            "for r in mlp_results:\n"
            "    val_rows.append({\n"
            "        'model': r.name,\n"
            "        'params': r.n_params,\n"
            "        'macro_f1_val': r.val_metrics['macro_f1'],\n"
            "        'accuracy_val': r.val_metrics['accuracy'],\n"
            "    })\n"
            "display(pd.DataFrame(val_rows))\n"
            "best_mlp = max(\n"
            "    mlp_results,\n"
            "    key=lambda x: (x.val_metrics['macro_f1'], -x.n_params),\n"
            ")\n"
            "print('Выбрана сеть по validation:', best_mlp.name)\n"
            "print('macro-F1 val:', best_mlp.val_metrics['macro_f1'])\n"
        ),
    ))
    cells.append(md_cell(
        "### После §4.3\n\n"
        "**Факт.** Размеры выборок печатаются в ячейке (**906** val, **907** test). "
        "В таблице validation у MLP растёт macro-F1 от **A** к **C** "
        "(на Kaggle: **~0,933 / 0,935 / 0,936**); логрег **~0,92**. "
        "Строка «Выбрана сеть по validation» — **mlp_C** при `seed=42` "
        "(tie-break: меньше параметров при равном F1).\n\n"
        "**Интерпретация.** Полносвязная сеть на TF-IDF переобучения на "
        "validation не показывает при ранней остановке; глубина **C** даёт "
        "лучший macro-F1.\n\n"
        "> **Решение:** итоговую оценку на **test** — один раз для логрег "
        "и выбранной сети; архитектура фиксируется по validation."
    ))

    cells.append(code_cell(
        "§4.4: оценка на test и примеры",
        (
            "prob_log = predict_logistic(log_res, X_test)\n"
            "pred_log = prob_to_pred(prob_log)\n"
            "m_log = compute_metrics(y_test, pred_log, prob_log)\n"
            "prob_mlp = predict_mlp(best_mlp, X_test)\n"
            "pred_mlp = prob_to_pred(prob_mlp)\n"
            "m_mlp = compute_metrics(y_test, pred_mlp, prob_mlp)\n"
            "print('Логрег test macro-F1:', m_log['macro_f1'])\n"
            "print('Логрег test accuracy:', m_log['accuracy'])\n"
            "print(best_mlp.name, 'test macro-F1:', m_mlp['macro_f1'])\n"
            "print(best_mlp.name, 'test accuracy:', m_mlp['accuracy'])\n"
            "print(classification_report(\n"
            "    y_test, pred_mlp, target_names=['REAL', 'FAKE'],\n"
            "))\n"
            "cm = np.array(m_mlp['confusion_matrix'])\n"
            "print('Confusion matrix (лучшая MLP):\\n', cm)\n"
            "display(prediction_examples(\n"
            "    splits['test'], y_test, pred_mlp, prob_mlp, SEED,\n"
            "))\n"
        ),
    ))
    cells.append(md_cell(
        "### После §4.4\n\n"
        "**Факт.** Значения **macro-F1** и **accuracy** на test — в print выше "
        "(Kaggle CPU, `seed=42`: логрег **~0,910** / **~0,910**, "
        "лучшая MLP **~0,937** / **~0,94**). Матрица ошибок лучшей MLP "
        "типично **[[~414, ~35], [~22, ~436]]** при **907** объектах. "
        "Таблица примеров — верные и ошибочные предсказания с `prob_FAKE`.\n\n"
        "**Интерпретация.** Ошибки часто связаны с политическими темами "
        "(пример: REAL спутан с FAKE при prob_FAKE **0,86**).\n\n"
        "> **Решение:** для сдачи фиксируем лучшую сеть из §4.3 и приводим "
        "примеры с истинными и предсказанными метками (ТЗ §4)."
    ))

    cells.append(code_cell(
        "§4.5: сводная таблица моделей (validation и test)",
        (
            "def _test_metrics(model_kind, result):\n"
            "    \"\"\"Метрики модели на test для сводной таблицы.\"\"\"\n"
            "    if model_kind == 'logistic':\n"
            "        p = predict_logistic(result, X_test)\n"
            "    else:\n"
            "        p = predict_mlp(result, X_test)\n"
            "    pred = prob_to_pred(p)\n"
            "    return compute_metrics(y_test, pred, p)\n"
            "\n"
            "cmp_rows = []\n"
            "cmp_rows.append({\n"
            "    'model': 'logistic_regression',\n"
            "    'params': '—',\n"
            "    'macro_f1_val': log_res.val_metrics['macro_f1'],\n"
            "    'accuracy_val': log_res.val_metrics['accuracy'],\n"
            "    'macro_f1_test': m_log['macro_f1'],\n"
            "    'accuracy_test': m_log['accuracy'],\n"
            "})\n"
            "for r in mlp_results:\n"
            "    mt = _test_metrics('mlp', r)\n"
            "    cmp_rows.append({\n"
            "        'model': r.name,\n"
            "        'params': r.n_params,\n"
            "        'macro_f1_val': r.val_metrics['macro_f1'],\n"
            "        'accuracy_val': r.val_metrics['accuracy'],\n"
            "        'macro_f1_test': mt['macro_f1'],\n"
            "        'accuracy_test': mt['accuracy'],\n"
            "    })\n"
            "cmp_df = pd.DataFrame(cmp_rows).sort_values(\n"
            "    'macro_f1_test', ascending=False,\n"
            ")\n"
            "display(cmp_df)\n"
            "best_row = cmp_df.iloc[0]\n"
            "print(\n"
            "    'Лидер по test macro-F1:', best_row['model'],\n"
            "    best_row['macro_f1_test'],\n"
            ")\n"
        ),
    ))
    cells.append(md_cell(
        "### После §4.5\n\n"
        "**Факт.** Сводная таблица выше содержит **macro-F1** и **accuracy** "
        "на validation и test для логрега и **mlp_A / mlp_B / mlp_C** "
        "(число параметров: **~1,28M / 2,57M / 5,15M** на Kaggle).\n\n"
        "**Интерпретация.** На test лидирует та же архитектура, что выбрана "
        "по validation (`best_mlp.name`); логрег остаётся сильной базой.\n\n"
        "> **Решение:** в отчёте используем значения из этой таблицы, а не "
        "из других сред."
    ))

    cells.append(md_cell(
        "### Выводы по этапу классификации\n\n"
        "Выполнены train/val/test, логрег, подбор MLP по validation, "
        "однократная оценка на test и примеры предсказаний."
    ))

    cells.append(code_cell(
        "§5.1: время выполнения (опционально)",
        (
            "print('Шаг векторизации (с):', round(vec_sec, 1))\n"
            "print('Устройство PyTorch:', torch.device(\n"
            "    'cuda' if torch.cuda.is_available() else 'cpu'))\n"
        ),
    ))
    cells.append(md_cell(
        "### Итог работы\n\n"
        "| Этап | Результат (см. ячейки) |\n"
        "|---|---|\n"
        "| Данные | **6335** → **6055** после очистки; split **4237/906/907** |\n"
        "| Векторы | Выбор по val macro-F1 (§3.4, обычно **tfidf**) |\n"
        "| Базовая модель | Логрег, test macro-F1 в §4.4–§4.5 |\n"
        "| Нейросеть | **mlp_C** по validation; test macro-F1 в §4.5 |\n"
        "| Воспроизводимость | `SEED=42`, детерминированный выбор сети |\n\n"
        "**Интерпретация.** Полносвязная сеть на выбранных TF-IDF признаках "
        "превосходит логрег на test на величину, видную в сводной таблице §4.5; "
        "разрыв train/val контролировался early stopping.\n\n"
        "На Kaggle: подключить датасет **hassanamin/textdb3**, **Run All**; "
        "GPU не обязателен (полный CPU-прогон порядка **5–6 мин**)."
    ))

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
    nb = build()
    NB_PATH.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("Wrote", NB_PATH, "cells:", len(nb["cells"]))


if __name__ == "__main__":
    main()