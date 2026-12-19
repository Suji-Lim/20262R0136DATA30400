"""Ranking functions from the final submission (Untitled.ipynb cells 230 and 248)."""
import numpy as np


def zscore(scores):
    scores = np.asarray(scores, dtype=np.float64)
    return (scores - scores.mean(axis=1, keepdims=True)) / (
        scores.std(axis=1, keepdims=True) + 1e-8)


def rank_scores(ids, scores):
    assert ids.shape == scores.shape
    return np.take_along_axis(ids, np.argsort(-scores, axis=1, kind="stable"), axis=1)


def v9_predict(models, X, n, k=100):
    return np.mean([zscore(m.predict(X, num_threads=4).reshape(n, k))
                    for m in models], axis=0)


def rrf(base, new, c, w, top_k=200):
    assert len(base) == len(new)
    output = []
    for a, b in zip(base, new):
        union = np.union1d(a, b)
        score = np.zeros(len(union), dtype=np.float64)
        score[np.searchsorted(union, a)] += (1-w)/(c+np.arange(1, len(a)+1))
        score[np.searchsorted(union, b)] += w/(c+np.arange(1, len(b)+1))
        order = np.argsort(-score, kind="stable")
        assert len(union) >= top_k
        output.append(union[order][:top_k])
    return np.stack(output).astype(np.int32)
