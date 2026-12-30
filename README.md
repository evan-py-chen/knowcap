<div align="center">

# KnowCap

**A Capability-Context View of Joint LLM Selection and Retrieval**

[![arXiv](https://img.shields.io/badge/arXiv-2612.00339-b31b1b.svg)](https://arxiv.org/abs/2612.00339)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab.svg)](https://www.python.org/)
[![CPU Quickstart](https://img.shields.io/badge/CPU%20demo-%3C%201%20min-16a34a.svg)](#60-second-cpu-quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br/>

<img src="assets/demo.gif" width="100%" alt="Animation: the same formula takes Gemma-2-27B from 100% to 1% correct and Llama-3.1-8B from 8.5% to 94.5%. Model first picks Gemma and then adds the formula; KnowCap chooses the model and the formula together, at 4.1x lower cost. Across budgets on 2,200 medical calculation questions, KnowCap is 19.6 points higher on average."/>

</div>

**KnowCap** wraps any frozen LLM router and retriever—leaving weights and documents untouched—to choose the **(model, load) pair** jointly in one pass. Because the same procedural document can rescue a cheap model while breaking a larger one, picking the model first and retrieving second leaves a structural regret gap that KnowCap eliminates without per-document retraining.

---

## Why Joint `(Model, Load)` Selection?

- **Opposite effects from the same document:** On the Bazett QTc formula, loading the exact formula rescues `Llama-3.1-8B` (**8.5% → 94.5%**) while collapsing `Gemma-2-27B` (**100% → 1%**) due to a millisecond/second unit conversion.
- **Zero changes to existing routers, retrievers, or documents:** KnowCap combines (1) shared request-level weights, (2) a gated zero-shot document **probe** for unseen document types, and (3) prior-shrunk **per-document residuals** as graded answers arrive.
- **Strong cost–quality Pareto gains:** Across the full paper's 12 single-step settings and unseen multi-agent workflows, KnowCap reaches **98% of commercial frontier quality** at **1.2–4.2× lower cost** and gains up to **+17.5 points** over the top query-only router at matched cost.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="KnowCap architecture overview"/>
</p>

---

## 60-Second CPU Quickstart

Everything in this repository runs on a standard CPU in under a minute—**no GPU, model download, or API key required**.

```bash
git clone https://github.com/evan-py-chen/knowcap.git
cd knowcap
pip install -r requirements.txt

python example.py       # Step-by-step Bazett QTc walkthrough (KnowCap vs. MF-T)
python reproduce.py     # Reproduce 3 main-table benchmarks next to paper numbers
python check_grades.py  # Recompute all 22,000 medical-template grades from saved answers
```

### Minimal Python API

```python
import numpy as np
from knowcap import KnowCap, choose_joint, load_setting

data = load_setting("finchain")
train, test = np.where(data.fold != 0)[0], np.where(data.fold == 0)[0]

chance = KnowCap().fit(data, train).predict(test)              # shape: (requests, models, 2)
model, load = choose_joint(chance, data.cost[train].mean(0), v=1e-3)
```

---

## Reproduced Benchmark Slice

This self-contained package includes three of the paper's twelve primary settings (`Qwen2.5-7B`, `Llama-3.1-8B`, `Mistral-7B`, `Gemma-2-27B`, `Llama-3.1-70B`), comparing **KnowCap** against model-first thresholding (**MF-T**), always-load (**LF-A**), and the best **Fixed** pair. Running `python reproduce.py` reproduces all 12 accept rates and 9 gains to the printed decimal:

| Setting | Requests | KnowCap | MF-T | LF-A | Fixed | Gain vs. MF-T | Gain vs. LF-A |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Medical Templates** | 2,200 | **77.5%** | 57.8% | 75.5% | 55.4% | **+19.6** | +2.0 |
| **FinChain** | 3,197 | **88.9%** | 86.9% | 84.4% | 80.8% | +2.0 | **+4.5** |
| **Exercism** | 1,139 | **28.5%** | 25.0% | 23.9% | 18.1% | **+3.5** | **+4.6** |

*Bootstrap intervals in `reproduce.py` resample rows with a fixed seed rather than cluster groups, so CI endpoints can differ from the paper by ~0.1–0.2 points. See the [paper](https://arxiv.org/abs/2612.00339) for all 12 settings, published baselines, unseen-type transfer, and multi-agent workflows.*

---

## Repository Structure

```text
knowcap/
├── knowcap/
│   ├── decision.py      # Joint (model, load) rule, MF-T, and LF-A policies
│   ├── estimator.py     # Level-1 request weights, Level-2 probe head, Level-3 residual
│   ├── evaluate.py      # Cross-validated budget curves, probe check, bootstrap summary
│   └── data.py          # Setting loader for recorded (accept, cost, embedding, probe) arrays
├── data/                # Recorded outcomes & e5-base-v2 embeddings (3 settings + template answers)
├── assets/              # README demo animation and architecture overview
├── example.py           # Single-request Bazett QTc walkthrough
├── reproduce.py         # Main-table reproduction script
└── check_grades.py      # Verifies 22,000 / 22,000 template accept labels from raw answers
```

*Data note:* `data/templates_answers.jsonl.gz` holds synthetic notes (modeled after MedCalc-Bench calculators) alongside model answers and reference values. For FinChain and Exercism, only recorded outcomes, costs, and `intfloat/e5-base-v2` embeddings are included (no benchmark text).

---

## Citation

```bibtex
@article{chen2026knowcap,
  title={A Capability-Context View of Joint LLM Selection and Retrieval},
  author={Chen, Evan and Wan, Kelly and Brinton, Christopher G. and Wu, Liang},
  journal={arXiv preprint arXiv:2612.00339},
  year={2026}
}
```
