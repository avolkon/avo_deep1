"""Командный интерфейс для воспроизведения результатов."""

from __future__ import annotations

import argparse
from pathlib import Path

from avo_deep1.config import PipelineConfig
from avo_deep1.pipeline import run, save_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Запуск конвейера avo_deep1 (fake news classification).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Путь к fake_or_real_news.csv (иначе автопоиск).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/dev_results.json"),
        help="Файл для сохранения метрик.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed (по умолчанию из config).",
    )
    args = parser.parse_args(argv)

    cfg = PipelineConfig(data_path=args.data)
    if args.seed is not None:
        cfg.seed = args.seed

    results = run(cfg)
    save_results(results, args.output)

    print("=== avo_deep1: прогон завершён ===")
    print(f"Источник данных: {results['data_source']}")
    print(f"Размеры выборок: {results['split_sizes']}")
    print(f"Выбранные векторы: {results['chosen_vector']}")
    print(f"Логрег test macro-F1: {results['logistic_test']['macro_f1']}")
    print(
        f"MLP {results['best_mlp']} test macro-F1: "
        f"{results['best_mlp_test']['macro_f1']}"
    )
    print(f"Время (сек): {results['timings_sec']}")
    print(f"Результаты записаны в {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())