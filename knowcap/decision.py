"""The decisions (Section 2.2). Every rule returns (models, loads) for each request.

P: (n, M, 2) estimated chances, C: (M, 2) mean training cost of each pair, v: value of an accepted answer.
"""
import numpy as np


def choose_joint(P, C, v):
    """KnowCap: the pair with the highest expected value v * P - cost, over models and loads at once."""
    n, M, _ = P.shape
    best = np.argmax((v * P - C).reshape(n, 2 * M), axis=1)
    return best // 2, best % 2


def choose_model_first(P, C, v, score, threshold):
    """MF-T: pick the model by its value without the document, then load when the retrieval score passes a threshold."""
    return np.argmax(v * P[:, :, 0] - C[:, 0], axis=1), (score > threshold).astype(int)


def choose_always_load(P, C, v):
    """LF-A: give the document to whichever model is chosen, then pick the model by its value with it."""
    model = np.argmax(v * P[:, :, 1] - C[:, 1], axis=1)
    return model, np.ones(len(model), int)


def choose_fixed(mean_accept, C, v, n):
    """Fixed: the one pair with the best value on the training requests, for every request."""
    best = int(np.argmax((v * mean_accept - C).ravel()))
    return np.full(n, best // 2), np.full(n, best % 2)


def value_threshold(P, C, v, score, accept, candidates):
    """MF-T's threshold with the highest realized value on the training requests."""
    rows = np.arange(len(score))
    model = np.argmax(v * P[:, :, 0] - C[:, 0], axis=1)
    value = v * accept[rows, model] - C[model]                              # (n, 2)
    order = np.argsort(-score, kind="stable")
    gain = np.concatenate([[0.0], np.cumsum((value[:, 1] - value[:, 0])[order])])
    loaded = (score[None, :] > candidates[:, None]).sum(1)
    return candidates[np.argmax(gain[loaded])]


def accept_threshold(score, accept, candidates):
    """The threshold with the highest accept rate on the training requests, pooled over the models."""
    rates = [np.where((score > t)[:, None], accept[:, :, 1], accept[:, :, 0]).mean() for t in candidates]
    return candidates[int(np.argmax(rates))]
