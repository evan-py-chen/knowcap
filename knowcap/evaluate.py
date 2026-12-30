"""Cross-validated comparison at equal budgets.

For each test fold, everything (the fits, the pair costs, MF-T's threshold and the value v) comes from the other four
folds. v is chosen on decisions for each of those four folds held out in turn: the value with the best accept rate whose
mean cost fits the budget there, and whose estimated cost on the test requests fits it too.
"""
import numpy as np

from .data import Setting
from .decision import accept_threshold, choose_always_load, choose_fixed, choose_joint, choose_model_first, value_threshold
from .estimator import KnowCap

DESIGNS = ("KnowCap", "MF-T", "LF-A", "Fixed")
PROBE_TOLERANCE = 0.005      # log-loss by which the fit without the probe must be better to replace it


def decide_all(data, train, test, model, values):
    """Each design's choices on `test` at every v, from what `train` gives: {design: (models, loads)}, (V, n) each."""
    P_train, P_test = model.predict(train), model.predict(test)
    C, accept, score = data.cost[train].mean(0), data.accept[train], data.score[train]
    M = len(data.models)
    candidates = np.unique(np.quantile(np.repeat(score, M), np.linspace(0, 1, 101)))
    by_accept = accept_threshold(score, accept, candidates)
    s = data.score[test]
    model_first = [choose_model_first(P_test, C, v, s, value_threshold(P_train, C, v, score, accept, candidates)) for v in values]
    model_first += [choose_model_first(P_test, C, v, s, by_accept) for v in values]     # both tunings compete
    out = {"KnowCap": [choose_joint(P_test, C, v) for v in values], "MF-T": model_first,
           "LF-A": [choose_always_load(P_test, C, v) for v in values],
           "Fixed": [choose_fixed(accept.mean(0), C, v, len(test)) for v in values]}
    return {k: tuple(np.array(x) for x in zip(*rows)) for k, rows in out.items()}


def fit_fold(data, k):
    """[(training rows, held-out rows, fitted estimator)]: test fold k first, then each inner fold held out in turn."""
    splits = [(data.fold != k, data.fold == k)]
    splits += [((data.fold != k) & (data.fold != j), data.fold == j) for j in np.unique(data.fold) if j != k]
    return [(np.where(a)[0], np.where(b)[0], KnowCap().fit(data, np.where(a)[0])) for a, b in splits]


def held_out_loss(data, fits):
    """Log-loss of the with-document chance on the inner held-out requests whose document has a probe."""
    y = np.concatenate([data.accept[rows, :, 1] for _, rows, _ in fits[1:]])
    p = np.concatenate([model.predict(rows)[:, :, 1] for _, rows, model in fits[1:]])
    probed = np.concatenate([data.probe_count[data.doc[rows]] > 0 for _, rows, _ in fits[1:]])
    y, p = y[probed], np.clip(p[probed], 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def probe_check(data, fits):
    """Keep the probe unless the fits without it have the lower held-out loss by more than the tolerance."""
    if not data.has_probes:
        return fits
    plain = [(train, rows, model.without_probe()) for train, rows, model in fits]
    return plain if held_out_loss(data, plain) < held_out_loss(data, fits) - PROBE_TOLERANCE else fits


def evaluate(data: Setting, n_budgets=9, n_values=60):
    """Per design: (accept, cost) of the chosen answer, (budgets, requests) each, NaN where a budget is out of reach."""
    mean_cost = data.cost.mean(0)
    # From the smallest model without the document to the largest model with it, evenly in log scale.
    budgets = np.geomspace(mean_cost[0, 0], mean_cost[-1, 1], n_budgets)
    Q = len(data.fold)
    result = {d: (np.full((n_budgets, Q), np.nan), np.full((n_budgets, Q), np.nan)) for d in DESIGNS}
    for k in np.unique(data.fold):
        fits = probe_check(data, fit_fold(data, k))
        train, test, _ = fits[0]
        C = data.cost[train].mean(0)
        values = np.geomspace(C.min() * 1e-3, C.max() * 2e4, n_values)
        outer = decide_all(data, *fits[0], values)
        inner = [(rows, decide_all(data, tr, rows, model, values)) for tr, rows, model in fits[1:]]
        for d in DESIGNS:
            models, loads = outer[d]
            estimated = C[models, loads].mean(1)
            acc = np.concatenate([data.accept[r, x[d][0], x[d][1]] for r, x in inner], axis=1).mean(1)
            cst = np.concatenate([data.cost[r, x[d][0], x[d][1]] for r, x in inner], axis=1).mean(1)
            for b, budget in enumerate(budgets):
                ok = np.where((cst <= budget * (1 + 1e-9)) & (estimated <= budget * (1 + 1e-9)))[0]
                if len(ok):
                    i = ok[np.argmax(acc[ok])]
                    result[d][0][b, test] = data.accept[test, models[i], loads[i]]
                    result[d][1][b, test] = data.cost[test, models[i], loads[i]]
    return budgets, result


def summarize(result, bootstrap=1000, seed=0):
    """Accept rates averaged over the budgets that every design reaches, and KnowCap's gains with 95% paired intervals."""
    reached = np.all([np.isfinite(a).all(1) for a, _ in result.values()], axis=0)
    per_request = {d: 100 * a[reached].mean(0) for d, (a, _) in result.items()}
    Q = len(per_request["KnowCap"])
    draws = np.random.default_rng(seed).integers(0, Q, size=(bootstrap, Q))
    gains = {}
    for d in DESIGNS[1:]:
        diff = per_request["KnowCap"] - per_request[d]
        gains[d] = (diff.mean(), *np.percentile(diff[draws].mean(1), [2.5, 97.5]))
    return reached, {d: x.mean() for d, x in per_request.items()}, gains
