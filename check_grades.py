"""Recompute the accept labels of the medical templates from the models' saved final answers.

Every line of data/templates_answers.jsonl.gz is one request: our synthetic note, the reference answer with its accepted
range, and each model's final answer without and with the document. An answer is accepted when its number lies in the
range, or for a date question when the date (or the weeks and days) is equal.
"""
import gzip
import json
import re

from knowcap.data import DATA, load_setting

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
WEEKS = re.compile(r"(\d+)\s*(?:weeks?)?[\"']?\s*,?\s*(?:and\s+)?[\"']?(\d+)\s*(?:days?)?")


def accepted(answer, request):
    if answer is None:                                  # no final answer in the reply
        return False
    if request["type"] in ("date", "weeks and days"):
        pattern = DATE if request["type"] == "date" else WEEKS
        given, reference = pattern.search(answer), pattern.search(request["reference"])
        return bool(given) and [int(x) for x in given.groups()] == [int(x) for x in reference.groups()]
    numbers = NUMBER.findall(answer.replace(",", ""))
    return bool(numbers) and request["range"][0] <= float(numbers[-1]) <= request["range"][1]


def load_answers():
    with gzip.open(DATA / "templates_answers.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    data, requests = load_setting("templates"), load_answers()
    same = total = 0
    for q, request in enumerate(requests):
        for m, model in enumerate(data.models):
            for load in (0, 1):
                same += accepted(request["answers"][model][load], request) == bool(data.accept[q, m, load])
                total += 1
    print(f"{same:,} of {total:,} accept labels reproduced from the saved answers")
