"""The KnowCap estimator (Section 3.1): the chance that each (model, load) pair answers a request acceptably.

Level 1  a ridge logistic regression per pair on the request's features;
Level 2  a logistic regression per model on the probe readings of the retrieved document;
Level 3  a blend of the two weighted by the evidence for each, plus a shrunk residual per document.
"""
import copy

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import Setting

COMPONENTS = 32       # principal components of the request embedding
KAPPA = 10.0          # pseudo-count of the per-document residual
RIDGE = 1.0           # L2 penalty of the request-level fit
MAX_WEIGHT = 12.0     # bound on each request-level weight, in log-odds


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p, clip=1e-4):
    p = np.clip(p, clip, 1 - clip)
    return np.log(p / (1 - p))


def fit_logistic(X, y, ridge=RIDGE, steps=100):
    """Ridge logistic regression by Newton steps with backtracking and bounded weights."""
    def loss(w):
        p = np.clip(sigmoid(X @ w), 1e-4, 1 - 1e-4)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum() + 0.5 * ridge * w @ w

    w = np.zeros(X.shape[1])
    current = loss(w)
    for _ in range(steps):
        p = sigmoid(X @ w)
        gradient = X.T @ (p - y) + ridge * w
        hessian = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        step, scale = np.linalg.solve(hessian, gradient), 1.0
        while scale > 1e-4:
            candidate = np.clip(w - scale * step, -MAX_WEIGHT, MAX_WEIGHT)
            new = loss(candidate)
            if new <= current:
                break
            scale *= 0.5
        else:
            break
        moved = np.abs(candidate - w).max()
        w, current = candidate, new
        if moved < 1e-7:
            break
    return w


class KnowCap:
    """Fit on the graded requests `train`, then predict the chances of any requests of the same setting.

    `predict` returns an array (requests, models, 2) with the chance without and with the document.
    """

    def fit(self, data: Setting, train: np.ndarray) -> "KnowCap":
        self.data, self.train, self.probed = data, train, data.has_probes
        M = len(data.models)
        accept, doc = data.accept[train], data.doc[train]

        # Standardized principal components of the request embedding, from the training requests only.
        E = data.embedding[train]
        self.mean, self.sd = E.mean(0), E.std(0) + 1e-6
        Z = (E - self.mean) / self.sd
        self.axes = np.linalg.eigh(Z.T @ Z)[1][:, ::-1][:, :COMPONENTS]
        self.scale = (Z @ self.axes).std(0) + 1e-6

        # Level 1: one regression per (model, load) pair.
        X = self._request_features(train)
        self.w = np.array([[fit_logistic(X, accept[:, m, k]) for k in (0, 1)] for m in range(M)])

        # n_ms: graded training requests that retrieved each document.
        self.n = np.bincount(doc, minlength=max(int(doc.max()) + 1, int(data.doc.max()) + 1, len(data.probe_count)))

        # Level 2: one regression per model on the probe readings, with the library's default L2 penalty of 1.
        if self.probed:
            rates = data.probe_rate[doc]                                    # (n, M, 2)
            self.mean_rate = np.nanmean(rates, axis=0)                      # stands in for a document without probes
            raw = self._probe_similarity(train)
            self.sim_mean, self.sim_sd = np.nanmean(raw, axis=(0, 1)), np.nanstd(raw, axis=(0, 1))
            self.sim_sd = np.where(self.sim_sd > 0, self.sim_sd, 1.0)
            F = self._probe_features(train, self._request_level(train)[:, :, 0])
            self.probe_fit = [LogisticRegression(max_iter=1000).fit(F[:, m], accept[:, m, 1]) for m in range(M)]

        return self._fit_residual()

    def without_probe(self) -> "KnowCap":
        """The same fit with Level 2 left out, for the probe check."""
        other = copy.copy(self)
        other.probed = False
        return other._fit_residual()

    def _fit_residual(self):
        """Level 3: the residual of each (document, model, load), shrunk by KAPPA pseudo-requests."""
        P, accept, doc = self._before_residual(self.train), self.data.accept[self.train], self.data.doc[self.train]
        self.residual = np.zeros((len(self.n),) + P.shape[1:])
        for s in np.unique(doc):
            rows = doc == s
            prior = np.clip(P[rows], 0.005, 0.995).mean(0)
            observed = (accept[rows].sum(0) + KAPPA * prior) / (rows.sum() + KAPPA)
            self.residual[s] = logit(observed, 0.005) - logit(prior, 0.005)
        return self

    def predict(self, rows: np.ndarray) -> np.ndarray:
        P = self._before_residual(rows)
        seen = self.n[self.data.doc[rows]] > 0
        corrected = sigmoid(logit(P, 0.005) + self.residual[self.data.doc[rows]])
        return np.where(seen[:, None, None], corrected, P)

    # ------------------------------------------------------------------ parts

    def _request_features(self, rows):
        x = ((self.data.embedding[rows] - self.mean) / self.sd) @ self.axes / self.scale
        return np.column_stack([np.ones(len(rows)), logit(self.data.score[rows]), x])

    def _request_level(self, rows):
        return sigmoid(np.einsum("qf,mkf->qmk", self._request_features(rows), self.w))

    def _probe_similarity(self, rows):
        """(n, M, 3): similarity to the document's probe questions, its margin, similarity x probe gain."""
        d = self.data
        gain = logit(d.probe_rate[d.doc[rows], :, 1]) - logit(d.probe_rate[d.doc[rows], :, 0])
        sim = np.broadcast_to(d.probe_sim[rows, None], gain.shape)
        margin = np.broadcast_to(d.probe_margin[rows, None], gain.shape)
        return np.stack([sim, margin, sim * gain], axis=2)

    def _probe_features(self, rows, p_none):
        d = self.data
        rate = d.probe_rate[d.doc[rows]]
        rate = np.where(np.isnan(rate), self.mean_rate, rate)
        sim = np.nan_to_num((self._probe_similarity(rows) - self.sim_mean) / self.sim_sd)
        score = np.broadcast_to(logit(d.score[rows])[:, None], p_none.shape)
        return np.concatenate([np.stack([logit(p_none), logit(rate[:, :, 1]), logit(rate[:, :, 0]), score], axis=2), sim], axis=2)

    def _before_residual(self, rows):
        P = self._request_level(rows)
        if not self.probed:
            return P
        F = self._probe_features(rows, P[:, :, 0])
        by_probe = np.column_stack([fit.predict_proba(F[:, m])[:, 1] for m, fit in enumerate(self.probe_fit)])
        doc = self.data.doc[rows]
        n, n_probe = self.n[doc][:, None], self.data.probe_count[doc]
        weight = n / np.maximum(n + n_probe, 1)                             # evidence for the request level
        P[:, :, 1] = sigmoid(weight * logit(P[:, :, 1]) + (1 - weight) * logit(by_probe))
        return P
