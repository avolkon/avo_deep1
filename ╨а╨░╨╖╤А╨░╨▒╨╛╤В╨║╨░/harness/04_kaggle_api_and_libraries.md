# Выжимка: документация Kaggle и библиотек

Снято 2026-12-27 (Europe/Moscow).

## Kaggle

- https://www.kaggle.com/docs/notebooks : датасет подключается в панели Input кнопкой «Add Input». Результаты можно сохранять в `/kaggle/working`. Интернет включается в Settings.
- https://raw.githubusercontent.com/Kaggle/kaggle-api/main/docs/README.md : токен задаётся переменной окружения `KAGGLE_API_TOKEN`; устаревший вариант — файл `~/.kaggle/kaggle.json`. Текущая документация CLI указывает Python 3.11+.
- https://raw.githubusercontent.com/Kaggle/kaggle-api/main/docs/datasets.md : `kaggle datasets download owner/dataset-name/version-number`, параметры `-p, --path`, `-f, --file`, `--unzip`.
- https://raw.githubusercontent.com/Kaggle/kaggle-api/main/docs/kernels.md : секреты Kaggle добавляются через Add-ons, затем Secrets; чтение через `kaggle_secrets.UserSecretsClient().get_secret(...)`. Пакет работает только в ноутбуке Kaggle.
- https://github.com/Kaggle/kagglehub/blob/main/README.md : токен можно хранить в секрете Google Colab с именем `KAGGLE_API_TOKEN`.

Точный путь подключённого датасета `/kaggle/input/...` на Kaggle не проверялся.

## Библиотеки

- https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html : PCA центрирует данные. Разреженные входы поддерживаются только некоторыми решателями, например `arpack` и `covariance_eigh`. Число компонент: `0 < n_components < min(X.shape)`.
- https://radimrehurek.com/gensim/models/fasttext.html : для полностью воспроизводимого обучения gensim указывает `workers=1` и `PYTHONHASHSEED`. Значение `bucket` по умолчанию 2000000.
- https://www.nltk.org/api/nltk.stem.html : в NLTK есть стеммер Портера и лемматизатор WordNet; WordNet требует загрузки корпуса.
