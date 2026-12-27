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

    cfg = _read_module("config")
    cfg = cfg.replace("from dataclasses import dataclass, field\n", "")
    cfg = cfg.replace("from pathlib import Path\n\n", "")
    cells.append(code_cell("§0.2: константы и seed", cfg))
    cells.append(md_cell(
        "Фиксируем **`SEED=42`**, разбиение **70 % / 15 % / 15 %**; токен API "
        "читаем только из `KAGGLE_API_TOKEN`.\n\n"
        "> **Решение:** все случайные компоненты завязаны на этот seed."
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
        "В файле **6335** строк, **4** столбца, **2** класса: REAL **3171**, "
        "FAKE **3164** (доля REAL **0,5006**). Средняя длина `text` — "
        "**4707,3** символа и **776,3** слова. Пропусков нет; "
        "пустых/пробельных `text` — **36**; дубликатов `text` — **275** "
        "(после нормализации — **279**).\n\n"
        "Баланс классов и длина текстов говорят о том, что модель не может "
        "опираться только на «короткий vs длинный» текст — нужна очистка "
        "повторов и содержательные признаки.\n\n"
        "> **Решение:** обучаем классификатор на **`text`**; **`title`** "
        "оставляем для просмотра и примеров [проектное В3]."
    ))

    cells.append(code_cell(
        "§1.3: гистограмма длин текстов",
        "plot_lengths(df_raw)\nplt.show()",
    ))
    cells.append(md_cell(
        "На гистограмме плотностей по символам кривые REAL и FAKE почти "
        "совпадают в диапазоне тысяч символов — длина сама по себе классы "
        "не разделяет.\n\n"
        "> **Решение:** гистограмма закрывает пункт ТЗ; для модели перейдём "
        "к TF-IDF и эмбеддингам."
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
        "В выборке из **train** (по 5 текстов на класс, `seed=42`) у FAKE "
        "видны CAPS-заголовки («BREAKING», «PATRIOT Act»), сенсационный тон "
        "и ссылки на агрегаторы; у REAL — спокойные репортажи с датами. "
        "Встречаются сырые URL и обрывки HTML.\n\n"
        "> **Решение:** удалим пустые `text` и дубликаты до split; в "
        "предобработке — URL, HTML, пунктуация и стемминг."
    ))

    cells.append(md_cell(
        "**Выводы EDA (ТЗ §1).** Обзор **6335** строк при балансе "
        "**3171 / 3164**, количественные проверки (**36** пустых, "
        "**275** дубликатов `text`), гистограмма длин и ручной просмотр "
        "завершены; переходим к очистке и признакам."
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
        "После очистки остаётся **6055** строк: снято **36** пробельных "
        "`text` и **240** дублей, конфликтов меток **0**. Дедуп токенов "
        "между выборками убрал ещё **5** строк. Split: **train 4237**, "
        "**validation 906**, **test 907** — стратификация без пересечений.\n\n"
        "> **Решение:** векторизаторы, PCA и scaler обучаем только на **train**."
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
        "Пары «до/после» показывают нижний регистр, вырезание пунктуации и "
        "стемминг Портера при сохранении отрицаний; текст превращается в "
        "список токенов без утечки между выборками.\n\n"
        "> **Решение:** пустой список токенов даёт нулевой вектор признаков."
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
        "Шаг векторизации занял **227 с** (CPU). Train-матрицы: "
        "**tfidf (4237, 20000)**; PCA для TF-IDF объясняет **16,1 %** "
        "дисперсии; **word2vec** и **fasttext** — **(4237, 100)** с полным "
        "сжатием в 100D.\n\n"
        "Разреженный TF-IDF несёт больше лексической детали, чем 100-мерные "
        "усреднённые эмбеддинги.\n\n"
        "> **Решение:** для Word2Vec/FastText документ — **среднее** "
        "векторов слов (ТЗ §4)."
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
        "Три scatter-графика (первые 2 главные компоненты, до **1500** "
        "строк train, `seed=42`) показывают сильное перемешивание REAL и FAKE "
        "— в 2D классы не разделимы линейно.\n\n"
        "> **Решение:** 2D служит только сравнению представлений; "
        "классификатор обучаем в полном пространстве или в PCA 100D."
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
        "По macro-F1 на validation лидирует **`tfidf`** без PCA — **0,9216** "
        "(размерность **20000**). Далее: **`tfidf_pca` 0,9183**; "
        "**fasttext 0,8785**; **word2vec 0,8686** (с PCA те же ранги).\n\n"
        "Биграммный TF-IDF на train отделяет классы точнее, чем усреднённые "
        "эмбеддинги.\n\n"
        "> **Решение:** в §4 используем вариант из строки «Выбрано:»; "
        "**test** для выбора векторов не трогаем."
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
        "Выборки: **906** validation, **907** test. Macro-F1 на validation: "
        "логрег **0,9216**; **mlp_A 0,9326**, **mlp_B 0,9348**, "
        "**mlp_C 0,9359** — по этому критерию фиксируем **`mlp_C`** "
        "(`seed=42`, при равенстве F1 — меньше параметров).\n\n"
        "Ранняя остановка сдерживает рост loss на validation у более глубокой "
        "сети без явного провала метрик.\n\n"
        "> **Решение:** test используем один раз после выбора архитектуры "
        "по validation."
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
        "На **test** (907 объектов) логрег: macro-F1 **0,9095**, accuracy "
        "**0,9096**; **`mlp_C`**: macro-F1 **0,9371**, accuracy **0,94**. "
        "Матрица ошибок **`mlp_C`**: **[[414, 35], [22, 436]]** — "
        "**35** ложных FAKE и **22** ложных REAL.\n\n"
        "В таблице примеров среди ошибок — заголовок *«7 Times Obama Failed "
        "to Support Israel»*: истина **REAL**, предсказание **FAKE**, "
        "`prob_FAKE` **0,8613**; также **FAKE** ошибочно принят за **REAL** "
        "при низкой уверенности (**0,1102**).\n\n"
        "> **Решение:** для демонстрации ТЗ показываем выбранную **`mlp_C`** "
        "и пары «истина / прогноз» из вывода."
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
        "Сводка (macro-F1): логрег **0,9095** на test; **mlp_A 0,9294**, "
        "**mlp_B 0,9283**, **mlp_C 0,9371**. Параметров: **1 280 129 / "
        "2 568 449 / 5 153 281**.\n\n"
        "На validation **mlp_B (0,9348)** обгоняла **mlp_A (0,9326)**, "
        "но на test **mlp_B (0,9283)** уступает **mlp_A (0,9294)** — разница "
        "**0,11 п. п.**, в пределах **1 п. п.** между сетями при **907** "
        "объектах test. Это похоже на шум выборки, **не** повод менять модель "
        "по test: **`mlp_C`** остаётся выбранной по validation.\n\n"
        "Разрыв **`mlp_C`** и логрега на test по macro-F1: **+2,8 п. п.** "
        "(**0,9371** vs **0,9095**)."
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
        "| Этап | Результат |\n"
        "|---|---|\n"
        "| Данные | **6335** → **6055**; split **4237 / 906 / 907** |\n"
        "| Векторы | **tfidf**, val macro-F1 **0,9216**; векторизация **227 с** |\n"
        "| Логрег (test) | macro-F1 **0,9095**, accuracy **0,9096** |\n"
        "| **mlp_C** (val → test) | **0,9359** → **0,9371**; CM **[[414,35],[22,436]]** |\n"
        "| mlp_A / mlp_B (test F1) | **0,9294** / **0,9283** |\n\n"
        "Лучший результат даёт **`mlp_C`** на TF-IDF (**+2,8 п. п.** macro-F1 "
        "к логрегу на test) при выборе архитектуры только по validation. "
        "Логрег остаётся сильной базой (**0,9095**). Сравнение **mlp_B** и "
        "**mlp_A** на test в пределах **1 п. п.** — отражает шум test, "
        "а не основание для пересмотра модели.\n\n"
        "Ограничения: бинарная задача на одном английском корпусе; политические "
        "тексты остаются зоной ошибок; без GPU полный прогон на CPU занимает "
        "около **6 мин** при `SEED=42`."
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