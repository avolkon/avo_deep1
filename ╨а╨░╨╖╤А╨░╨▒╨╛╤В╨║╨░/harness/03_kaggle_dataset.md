# Выжимка: Kaggle Fake News

Снято 2026-12-27 (Europe/Moscow). Это сохранённая выжимка, а не полная копия страницы: из предпросмотра оставлены первые строки.

## Страница https://www.kaggle.com/datasets/hassanamin/textdb3

# Fake News

Balanced dataset for fake news analysis

## About Dataset

### Context

Fake news has become one of the biggest problems of our age. It has serious impact on our online as well as offline discourse. One can even go as far as saying that, to date, fake news poses a clear and present danger to western democracy and stability of the society.

### Content

What's inside is more than just rows and columns. Make it easy for others to get started by describing how you acquired the data and what time period it represents, too.

### Acknowledgements

We wouldn't be here without the help of others. If you owe any attributions or thanks, include them here along with any citations of past research.

### Inspiration

Your data will be in front of the world's largest data science community. What questions do you want to see answered?

## Usability

info

6.47

## License

GNU Lesser General Public License 3.0

## Expected update frequency

Not specified

## fake_or_real_news.csv(30.7 MB)

grid_3x3 sort text_format title sort text_format text sort text_format label sort

2 10.6k

6256

unique values

6060

unique values

REAL 50%

FAKE 50%

Первые строки предпросмотра:
8476You Can Smell Hillary’s FearDaniel Greenfield, a Shillman Journalism Fellow at the Freedom Center, is a New York writer focusing...FAKE

## Data Explorer

Version 1 (30.7 MB)

- calendar_view_week

fake_or_real_news.csv

## Summary

lightbulb

## See what others are saying about this dataset

Learning 1 Research 0 Application 0 LLM Fine-Tuning 0

Well-documented 0 Well-maintained 0 Clean data 1 Original 0 High-quality notebooks 0 Other

## Metadata

## Activity Overview

## Публичный API Kaggle

- https://www.kaggle.com/api/v1/datasets/view/hassanamin/textdb3 : `id` 129603, `ref` hassanamin/textdb3, `currentVersionNumber` 1, `totalBytes` 30696129, `isPrivate` false, `licenseName` GNU Lesser General Public License 3.0, `lastUpdated` 2019-03-01T10:09:42.223Z.
- https://www.kaggle.com/api/v1/datasets/list/hassanamin/textdb3 : единственный файл `fake_or_real_news.csv`, 30696129 байт; список `columns` в ответе пуст.

## Проверка скачанного файла

2026-12-27 архив https://www.kaggle.com/api/v1/datasets/download/hassanamin/textdb3?datasetVersionNumber=1 скачался без авторизации (HTTP 200, 12016425 байт). В архиве один файл `fake_or_real_news.csv`. Сам датасет в репозиторий не копировался.

Файл разобран стандартным модулем Python `csv`, кодировка UTF-8.

| Проверка | Результат |
|---|---|
| SHA-256 CSV | bb7fa746dd7148b63b0a10e47b329f4b4825afc85b206d3fea18ecfce28ee731 |
| Заголовок | `['', 'title', 'text', 'label']` |
| Строк данных | 6335, в каждой 4 поля |
| Классы | REAL 3171, FAKE 3164 |
| Пустые строки `''` | 0 во всех столбцах |
| Тексты из одних пробельных символов | 36, все содержат один пробел и имеют метку FAKE |
| Уникальные значения | первый столбец 6335, `title` 6256, `text` 6060, `label` 2 |
| Полные дубликаты строк | 0 |
| Повторные строки по `title`, `text`, `label` | 29 |
| Повторные значения `text` | 275 лишних строк в 69 группах; групп с разными метками нет |
| Повторы после приведения `text` к нижнему регистру и замены всего, кроме `[a-z0-9]`, пробелами | 279 лишних строк в 69 группах; групп с разными метками нет |
| Длина `text` в символах | средняя 4707,25; минимум 1; максимум 115372 |
| Длина `text` в словах (разбиение по пробельным символам) | средняя 776,30; минимум 0; максимум 20891 |
| Тексты с подстрокой `http` | FAKE 286, REAL 9 |
| Тексты с подстрокой `Featured image` | FAKE 35, REAL 0 |
| Тексты с фрагментами вида HTML-тегов | 22 |
