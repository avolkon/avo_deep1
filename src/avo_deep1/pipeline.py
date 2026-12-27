"""Единый конвейер решения."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from avo_deep1 import config
from avo_deep1.config import PipelineConfig
from avo_deep1.data import load_data, locate_dataset
from avo_deep1.eda import quality_report, summarize
from avo_deep1.evaluation import (
    compute_metrics,
    encode_labels,
    prediction_examples,
    prob_to_pred,
)
from avo_deep1.models import (
    ARCHITECTURES,
    get_device,
    predict_logistic,
    predict_mlp,
    set_seeds,
    train_logistic,
    train_mlp,
)
from avo_deep1.preprocessing import clean_data, preprocess_series
from avo_deep1.splits import check_splits, dedupe_after_preprocess, split_data
from avo_deep1.vectorization import (
    build_all_representations,
    get_feature_matrix,
    variant_name,
)


def _pick_vector_variant(
    bundles: dict,
    y_train: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[str, bool, pd.DataFrame]:
    """Сравнивает 6 вариантов логрегом на validation."""
    rows = []
    best_name = ""
    best_pca = False
    best_f1 = -1.0
    best_dim = 10**9
    best_time = 10**9.0

    for rep in ("tfidf", "word2vec", "fasttext"):
        for use_pca in (False, True):
            b = bundles[rep]
            Xtr = get_feature_matrix(b, "train", use_pca)
            Xva = get_feature_matrix(b, "validation", use_pca)
            t0 = time.perf_counter()
            res = train_logistic(Xtr, y_train, Xva, y_val, seed)
            elapsed = time.perf_counter() - t0
            vname = variant_name(rep, use_pca)
            f1 = res.val_metrics["macro_f1"]
            dim = Xtr.shape[1]
            rows.append({
                "variant": vname,
                "macro_f1_val": f1,
                "dim": dim,
                "time_sec": round(elapsed, 3),
                "explained_var": (
                    float(b.explained_variance_ratio) if use_pca else None
                ),
            })
            if (
                f1 > best_f1
                or (f1 == best_f1 and dim < best_dim)
                or (f1 == best_f1 and dim == best_dim and elapsed < best_time)
            ):
                best_f1 = f1
                best_name = rep
                best_pca = use_pca
                best_dim = dim
                best_time = elapsed

    table = pd.DataFrame(rows).sort_values(
        "macro_f1_val", ascending=False
    )
    return best_name, best_pca, table


def run(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """
    Запускает полный конвейер и возвращает результаты всех этапов.

    Returns:
        Словарь с метриками, конфигурацией и временем этапов.
    """
    cfg = cfg or PipelineConfig()
    set_seeds(cfg.seed)
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    if cfg.data_path:
        df = load_data(Path(cfg.data_path))
        data_source = str(cfg.data_path)
    else:
        path = locate_dataset(dev_data_dir=cfg.dev_data_dir)
        df = load_data(path)
        data_source = str(path)
    timings["load"] = time.perf_counter() - t0

    eda_summary = summarize(df)
    eda_quality = quality_report(df)

    t0 = time.perf_counter()
    df_clean, clean_stats = clean_data(df)
    splits = split_data(df_clean, cfg.seed)
    check_splits(splits)
    timings["clean_split"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    tokens = {
        k: preprocess_series(splits[k]["text"]) for k in splits
    }
    splits, tokens, dedupe_removed = dedupe_after_preprocess(splits, tokens)
    check_splits(splits)
    timings["preprocess"] = time.perf_counter() - t0

    y_train = encode_labels(splits["train"]["label"])
    y_val = encode_labels(splits["validation"]["label"])
    y_test = encode_labels(splits["test"]["label"])

    t0 = time.perf_counter()
    bundles = build_all_representations(tokens, cfg.seed)
    rep_name, use_pca, vec_compare = _pick_vector_variant(
        bundles, y_train, y_val, cfg.seed,
    )
    timings["vectorization"] = time.perf_counter() - t0

    bundle = bundles[rep_name]
    X_train = get_feature_matrix(bundle, "train", use_pca)
    X_val = get_feature_matrix(bundle, "validation", use_pca)
    X_test = get_feature_matrix(bundle, "test", use_pca)
    chosen_variant = variant_name(rep_name, use_pca)

    t0 = time.perf_counter()
    log_res = train_logistic(X_train, y_train, X_val, y_val, cfg.seed)
    mlp_results = []
    for arch in ARCHITECTURES:
        mlp_results.append(
            train_mlp(X_train, y_train, X_val, y_val, arch, cfg.seed)
        )

    best_mlp = max(
        mlp_results,
        key=lambda r: (r.val_metrics["macro_f1"], -r.n_params),
    )
    arch_rows = []
    for r in mlp_results:
        arch_rows.append({
            "architecture": r.name,
            "n_params": r.n_params,
            "time_sec": round(r.train_time_sec, 2),
            "macro_f1_train": r.train_metrics["macro_f1"],
            "macro_f1_val": r.val_metrics["macro_f1"],
        })
    arch_table = pd.DataFrame(arch_rows)

    gap = (
        best_mlp.train_metrics["macro_f1"]
        - best_mlp.val_metrics["macro_f1"]
    )
    overfit_note = ""
    if gap > config.OVERFIT_F1_GAP:
        overfit_note = (
            f"Разрыв macro-F1 train/val = {gap:.3f} > "
            f"{config.OVERFIT_F1_GAP}; усилена регуляризация архитектуры C."
        )

    prob_test_log = predict_logistic(log_res, X_test)
    prob_test_mlp = predict_mlp(best_mlp, X_test)
    pred_test_log = prob_to_pred(prob_test_log)
    pred_test_mlp = prob_to_pred(prob_test_mlp)
    test_metrics_log = compute_metrics(y_test, pred_test_log, prob_test_log)
    test_metrics_mlp = compute_metrics(y_test, pred_test_mlp, prob_test_mlp)
    timings["training"] = time.perf_counter() - t0

    examples = prediction_examples(
        splits["test"],
        y_test,
        pred_test_mlp,
        prob_test_mlp,
        seed=cfg.seed,
    )

    timings["total"] = time.perf_counter() - t_all
    split_sizes = {k: len(v) for k, v in splits.items()}

    return {
        "seed": cfg.seed,
        "data_source": data_source,
        "device": str(get_device()),
        "eda_summary": eda_summary.to_dict(orient="records"),
        "eda_quality": eda_quality.to_dict(orient="records"),
        "clean_stats": clean_stats,
        "dedupe_after_preprocess_removed": dedupe_removed,
        "split_sizes": split_sizes,
        "vector_comparison": vec_compare.to_dict(orient="records"),
        "chosen_vector": chosen_variant,
        "use_pca": use_pca,
        "logistic_val": log_res.val_metrics,
        "logistic_test": test_metrics_log,
        "mlp_architectures": arch_table.to_dict(orient="records"),
        "best_mlp": best_mlp.name,
        "best_mlp_val": best_mlp.val_metrics,
        "best_mlp_test": test_metrics_mlp,
        "overfit_note": overfit_note,
        "train_val_f1_gap": round(gap, 4),
        "examples": examples.to_dict(orient="records"),
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
    }


def save_results(results: dict, path: Path) -> None:
    """Сохраняет JSON с результатами (без моделей)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)