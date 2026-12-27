"""Векторизация текстов и снижение размерности."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from gensim.models import FastText, Word2Vec
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from avo_deep1 import config


@dataclass
class VectorBundle:
    """Набор матриц признаков для одного представления."""

    name: str
    train: Any
    validation: Any
    test: Any
    pca_train: np.ndarray | None = None
    pca_validation: np.ndarray | None = None
    pca_test: np.ndarray | None = None
    explained_variance_ratio: float | None = None
    fit_time_sec: float = 0.0
    extra: dict = field(default_factory=dict)


def mean_embedding(
    tokens: list[str],
    model: Word2Vec | FastText,
    dim: int,
    use_vocab_only: bool = True,
) -> np.ndarray:
    """
    Усредняет векторы слов документа.

    Для пустого текста или отсутствия слов в словаре — нулевой вектор.
    """
    if not tokens:
        return np.zeros(dim, dtype=np.float32)
    vecs: list[np.ndarray] = []
    for w in tokens:
        if use_vocab_only:
            if w in model.wv:
                vecs.append(model.wv[w])
        else:
            vecs.append(model.wv[w])
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def _tokens_to_strings(token_lists: list[list[str]]) -> list[str]:
    return [" ".join(t) for t in token_lists]


def fit_tfidf(train_tokens: list[list[str]]) -> TfidfVectorizer:
    """TF-IDF только на train [проектное решение]."""
    vec = TfidfVectorizer(
        tokenizer=lambda x: x.split(),
        preprocessor=lambda x: x,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=config.TFIDF_MIN_DF,
        max_features=config.TFIDF_MAX_FEATURES,
        sublinear_tf=True,
    )
    vec.fit(_tokens_to_strings(train_tokens))
    return vec


def transform_tfidf(
    vec: TfidfVectorizer,
    token_lists: list[list[str]],
):
    return vec.transform(_tokens_to_strings(token_lists))


def fit_word2vec(train_tokens: list[list[str]], seed: int) -> Word2Vec:
    return Word2Vec(
        sentences=train_tokens,
        vector_size=config.W2V_VECTOR_SIZE,
        window=config.W2V_WINDOW,
        min_count=config.W2V_MIN_COUNT,
        workers=1,
        seed=seed,
        epochs=config.W2V_EPOCHS,
    )


def fit_fasttext(train_tokens: list[list[str]], seed: int) -> FastText:
    return FastText(
        sentences=train_tokens,
        vector_size=config.W2V_VECTOR_SIZE,
        window=config.W2V_WINDOW,
        min_count=config.W2V_MIN_COUNT,
        workers=1,
        seed=seed,
        epochs=config.W2V_EPOCHS,
        bucket=config.FASTTEXT_BUCKET,
    )


def embed_corpus(
    token_lists: list[list[str]],
    model: Word2Vec | FastText,
    use_vocab_only: bool,
) -> np.ndarray:
    dim = config.W2V_VECTOR_SIZE
    return np.vstack([
        mean_embedding(t, model, dim, use_vocab_only=use_vocab_only)
        for t in token_lists
    ])


def oov_rate(token_lists: list[list[str]], w2v: Word2Vec) -> float:
    total = 0
    oov = 0
    for toks in token_lists:
        for w in toks:
            total += 1
            if w not in w2v.wv:
                oov += 1
    return oov / max(total, 1)


def fit_pca_dense(
    X_train: np.ndarray,
    seed: int,
) -> PCA:
    n = min(config.PCA_N_COMPONENTS, X_train.shape[1], X_train.shape[0])
    pca = PCA(n_components=n, random_state=seed, svd_solver="randomized")
    pca.fit(X_train)
    return pca


def fit_pca_sparse(X_train, seed: int) -> TruncatedSVD:
    n = min(config.PCA_N_COMPONENTS, X_train.shape[1] - 1, X_train.shape[0])
    svd = TruncatedSVD(n_components=n, random_state=seed, algorithm="arpack")
    svd.fit(X_train)
    return svd


def apply_pca(model, X) -> np.ndarray:
    return model.transform(X)


def plot_embeddings_2d(
    coords: np.ndarray,
    labels: list[str],
    title: str,
    explained: np.ndarray | None,
    ax=None,
):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    colors = {"REAL": "C0", "FAKE": "C1"}
    for lab in sorted(set(labels)):
        mask = [lbl == lab for lbl in labels]
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=colors.get(lab, "gray"), alpha=0.4, s=12, label=lab,
        )
    xlabel = "PC1"
    ylabel = "PC2"
    if explained is not None and len(explained) >= 2:
        xlabel += f" ({explained[0]:.1%})"
        ylabel += f" ({explained[1]:.1%})"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return ax


def build_all_representations(
    tokens: dict[str, list[list[str]]],
    seed: int,
) -> dict[str, VectorBundle]:
    """Строит TF-IDF, Word2Vec, FastText и PCA для каждого."""
    t0 = time.perf_counter()
    tfidf_vec = fit_tfidf(tokens["train"])
    tfidf_time = time.perf_counter() - t0

    bundles: dict[str, VectorBundle] = {}
    tf_train = transform_tfidf(tfidf_vec, tokens["train"])
    tf_val = transform_tfidf(tfidf_vec, tokens["validation"])
    tf_test = transform_tfidf(tfidf_vec, tokens["test"])

    t0 = time.perf_counter()
    svd = fit_pca_sparse(tf_train, seed)
    ev = float(svd.explained_variance_ratio_.sum())
    bundles["tfidf"] = VectorBundle(
        name="tfidf",
        train=tf_train,
        validation=tf_val,
        test=tf_test,
        pca_train=apply_pca(svd, tf_train),
        pca_validation=apply_pca(svd, tf_val),
        pca_test=apply_pca(svd, tf_test),
        explained_variance_ratio=ev,
        fit_time_sec=tfidf_time,
        extra={"pca_model": "TruncatedSVD"},
    )

    t0 = time.perf_counter()
    w2v = fit_word2vec(tokens["train"], seed)
    w2v_time = time.perf_counter() - t0
    w2v_train = embed_corpus(tokens["train"], w2v, True)
    w2v_val = embed_corpus(tokens["validation"], w2v, True)
    w2v_test = embed_corpus(tokens["test"], w2v, True)
    oov = oov_rate(tokens["train"] + tokens["validation"], w2v)
    pca_w = fit_pca_dense(w2v_train, seed)
    bundles["word2vec"] = VectorBundle(
        name="word2vec",
        train=w2v_train,
        validation=w2v_val,
        test=w2v_test,
        pca_train=apply_pca(pca_w, w2v_train),
        pca_validation=apply_pca(pca_w, w2v_val),
        pca_test=apply_pca(pca_w, w2v_test),
        explained_variance_ratio=float(
            pca_w.explained_variance_ratio_.sum()
        ),
        fit_time_sec=w2v_time,
        extra={"oov_rate": round(oov, 4), "w2v_model": w2v},
    )

    t0 = time.perf_counter()
    ft = fit_fasttext(tokens["train"], seed)
    ft_time = time.perf_counter() - t0
    ft_train = embed_corpus(tokens["train"], ft, False)
    ft_val = embed_corpus(tokens["validation"], ft, False)
    ft_test = embed_corpus(tokens["test"], ft, False)
    pca_f = fit_pca_dense(ft_train, seed)
    bundles["fasttext"] = VectorBundle(
        name="fasttext",
        train=ft_train,
        validation=ft_val,
        test=ft_test,
        pca_train=apply_pca(pca_f, ft_train),
        pca_validation=apply_pca(pca_f, ft_val),
        pca_test=apply_pca(pca_f, ft_test),
        explained_variance_ratio=float(
            pca_f.explained_variance_ratio_.sum()
        ),
        fit_time_sec=ft_time,
        extra={"fasttext_model": ft},
    )
    return bundles


def get_feature_matrix(
    bundle: VectorBundle,
    split: str,
    use_pca: bool,
):
    if use_pca:
        key = f"pca_{split}"
        return getattr(bundle, key)
    return getattr(bundle, split)


def variant_name(rep: str, use_pca: bool) -> str:
    return f"{rep}" + ("_pca" if use_pca else "")