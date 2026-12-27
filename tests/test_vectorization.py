"""Тесты векторизации."""

import numpy as np
from gensim.models import Word2Vec

from avo_deep1.vectorization import fit_tfidf, mean_embedding, transform_tfidf


def test_mean_embedding_empty():
    model = Word2Vec(
        sentences=[["a", "b"], ["c"]],
        vector_size=10,
        min_count=1,
        workers=1,
        seed=42,
        epochs=1,
    )
    v = mean_embedding([], model, 10)
    assert np.allclose(v, 0)
    v2 = mean_embedding(["zzzunknown"], model, 10, use_vocab_only=True)
    assert np.allclose(v2, 0)


def test_mean_embedding_average():
    sents = [["cat", "dog"], ["cat"]]
    model = Word2Vec(
        sentences=sents,
        vector_size=4,
        min_count=1,
        workers=1,
        seed=42,
        epochs=5,
    )
    v = mean_embedding(["cat", "dog"], model, 4, use_vocab_only=True)
    manual = (model.wv["cat"] + model.wv["dog"]) / 2
    assert np.allclose(v, manual, atol=1e-5)


def test_tfidf_fit_only_train():
    train = [["word", "one"], ["word", "two"]]
    test = [["word", "three"]]
    vec = fit_tfidf(train)
    m_train = transform_tfidf(vec, train)
    m_test = transform_tfidf(vec, test)
    assert m_train.shape[0] == 2
    assert "word" in vec.vocabulary_