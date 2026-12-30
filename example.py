"""One held-out request, step by step: the estimates, the costs, and the pair that KnowCap picks."""
import argparse
import sys

import numpy as np

from check_grades import load_answers
from knowcap import KnowCap, choose_joint, choose_model_first, load_setting
from knowcap.decision import value_threshold

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--request", type=int, default=0, help="index of the request, 0 to 2199")
parser.add_argument("--value", type=float, default=2e-4, help="dollar value v of an accepted answer")
args = parser.parse_args()
sys.stdout.reconfigure(errors="replace")                            # some saved answers contain symbols that a console may lack

answers = load_answers()
if not (0 <= args.request < len(answers)):
    raise SystemExit(f"--request must be between 0 and {len(answers) - 1}")
data, request, q, v = load_setting("templates"), answers[args.request], np.array([args.request]), args.value
train = np.where(data.fold != data.fold[args.request])[0]           # the request's own fold stays out of the fit
model = KnowCap().fit(data, train)
P, C = model.predict(q), data.cost[train].mean(0)

print(f"Task: {request['calculator']}\nNote: {request['note']}\nReference answer: {request['reference']}\n")
print(f"{'model':15s}{'document':10s}{'est. chance':>12s}{'cost ($)':>11s}{'value ($)':>12s}   saved answer")
for m, name in enumerate(data.models):
    for load in (0, 1):
        answer = str(request["answers"][name][load])
        grade = "accepted" if data.accept[args.request, m, load] else "rejected"
        print(f"{name:15s}{'yes' if load else 'no':10s}{P[0, m, load]:12.3f}{C[m, load]:11.2e}{v * P[0, m, load] - C[m, load]:12.2e}   {grade}: {answer[:40]}")

candidates = np.unique(np.quantile(np.repeat(data.score[train], len(data.models)), np.linspace(0, 1, 101)))
threshold = value_threshold(model.predict(train), C, v, data.score[train], data.accept[train], candidates)
for label, (m, load) in (("KnowCap", choose_joint(P, C, v)), ("MF-T", choose_model_first(P, C, v, data.score[q], threshold))):
    grade = "accepted" if data.accept[args.request, m[0], load[0]] else "rejected"
    print(f"\n{label} picks {data.models[m[0]]} {'with' if load[0] else 'without'} the document: {grade}", end="")
print("\n\n(Costs above are training-fold means across all 11 calculators; Bazett-only mean costs have a 4.1x Gemma/Llama ratio.)")
