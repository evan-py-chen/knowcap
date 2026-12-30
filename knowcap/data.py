"""One setting: Q requests, M models, and two loads (0 = no document, 1 = with the retrieved document)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Setting:
    models: list            # M model names, smallest first
    accept: np.ndarray      # (Q, M, 2) graded outcome of each pair on each request, 0 or 1
    cost: np.ndarray        # (Q, M, 2) cost of that answer in US dollars
    score: np.ndarray       # (Q,) retrieval score of the top document, in (0, 1)
    embedding: np.ndarray   # (Q, 768) request embedding
    doc: np.ndarray         # (Q,) index of the top document
    fold: np.ndarray        # (Q,) cross-validation fold, 0 to 4
    # Probe readings. All NaN or 0 in a setting whose documents have no probe.
    probe_rate: np.ndarray  # (D, M, 2) smoothed accept rate on the document's probe questions, without / with it
    probe_count: np.ndarray # (D, M) number of kept probe questions
    probe_sim: np.ndarray   # (Q,) largest cosine similarity of the request to a probe question of its document
    probe_margin: np.ndarray  # (Q,) that similarity minus the largest one to any other document's probe questions

    @property
    def has_probes(self) -> bool:
        return bool((self.probe_count > 0).any())


def load_setting(name: str) -> Setting:
    path = DATA / f"{name}.npz"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in DATA.glob("*.npz")))
        raise ValueError(f"unknown setting {name!r} (choose from: {available})")
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["models"] = d["models"].tolist()
    for k in ("accept", "cost", "score", "embedding", "probe_rate", "probe_sim", "probe_margin"):
        d[k] = d[k].astype(float)
    return Setting(**d)
