"""Reproduce the main-table rows of three settings from the recorded outcomes (about a minute on a laptop CPU)."""
import argparse

from knowcap.data import load_setting
from knowcap.evaluate import DESIGNS, evaluate, summarize

# The paper's accept rates (%) and gains of KnowCap (points), averaged over the budgets that every design reaches.
PAPER = {
    "templates": {"accept": (77.5, 57.8, 75.5, 55.4), "gain": ("+19.6 [+18.4, +20.8]", "+2.0 [+1.3, +2.6]", "+22.0 [+20.7, +23.4]")},
    "finchain": {"accept": (88.9, 86.9, 84.4, 80.8), "gain": ("+2.0 [+1.3, +2.8]", "+4.5 [+3.7, +5.3]", "+8.1 [+7.0, +9.2]")},
    "exercism": {"accept": (28.5, 25.0, 23.9, 18.1), "gain": ("+3.5 [+2.4, +4.6]", "+4.6 [+3.1, +6.2]", "+10.3 [+8.9, +11.9]")},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", nargs="*", default=list(PAPER), help="templates, finchain, exercism (default: all)")
    for name in parser.parse_args().settings:
        data = load_setting(name)
        budgets, result = evaluate(data)
        reached, accept, gains = summarize(result)
        print(f"\n{name}: {len(data.fold):,} requests, {len(data.models)} models, {reached.sum()} of {len(budgets)} budgets reached by every design")
        print(f"  {'':10s}{'accept rate (%)':>18s}{'paper':>8s}   {'gain of KnowCap over it':26s}{'paper'}")
        for i, d in enumerate(DESIGNS):
            here = "" if d == "KnowCap" else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*gains[d])
            paper = "" if d == "KnowCap" else PAPER[name]["gain"][i - 1]
            print(f"  {d:10s}{accept[d]:18.1f}{PAPER[name]['accept'][i]:8.1f}   {here:26s}{paper}".rstrip())


if __name__ == "__main__":
    main()
