# avo_deep1 — обнаружение фейковых новостей

Учебный проект Яндекс Практикума «Домашнее задание № 1. Базовые методы классификации текста». Вариант 1: бинарная классификация английских новостей REAL/FAKE (датасет [hassanamin/textdb3](https://www.kaggle.com/datasets/hassanamin/textdb3)).

## Состояние
Реализованы пакет `src/avo_deep1/`, тесты, CLI и автономный ноутбук `notebooks/avo_deep1.ipynb` (итоговый прогон с выводами на Kaggle, V13).

## Результаты (Kaggle, V13)
- **Представление:** полный **TF-IDF** (20 000 признаков), выбрано по validation.
- **Логистическая регрессия:** macro-F1 validation **0,9216** / test **0,9095**; accuracy test **0,9096**.
- **MLP-C** (итоговая сеть): macro-F1 validation **0,9359** / test **0,9371**; accuracy test **0,9372**.

## Запуск на Kaggle
1. Создать ноутбук из `notebooks/avo_deep1.ipynb` (или загрузить файл).
2. Подключить датасет **Fake News / textdb3** (Add Data → `hassanamin/textdb3`).
3. Запустить все ячейки (Run All). GPU не обязателен; полный прогон на CPU ~3–5 минут, на GPU быстрее этап обучения MLP.
4. На Kaggle к ноутбуку должен быть подключён датасет hassanamin/textdb3.

## Разработка в репозитории
```bash
pip install -r requirements.txt
# датасет локально (публичное скачивание или Kaggle API):
# curl -L -o data/textdb3.zip 'https://www.kaggle.com/api/v1/datasets/download/hassanamin/textdb3?datasetVersionNumber=1'
# unzip -d data data/textdb3.zip

PYTHONHASHSEED=42 PYTHONPATH=src python3 -m pytest -q
PYTHONHASHSEED=42 PYTHONPATH=src python3 -m avo_deep1.cli --data data/fake_or_real_news.csv
python3 scripts/assemble_notebook.py   # пересборка ноутбука из src
```

## Структура
| Путь | Содержание |
|---|---|
| `data/` | Описание датасета; CSV в Git не хранится |
| `src/avo_deep1/` | Модули конвейера |
| `tests/` | pytest |
| `notebooks/avo_deep1.ipynb` | Итоговый монолитный ноутбук |
| `scripts/assemble_notebook.py` | Сборка ноутбука из `src` |
| `Разработка/` | ТЗ, техдизайн, плейбук |

## Документация
- [ТЗ](Разработка/ТЗ.txt)
- [Техдизайн](Разработка/Техдизайн_avo_deep1.md)
- [Задание на разработку](Разработка/Задание_на_разработку_avo_deep1.md)