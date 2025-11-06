# Pond Bot & Sybil Detection Toolkit

A practical, reproducible toolkit to build better datasets and methods for detecting bots/Sybils. This repo includes:

- End-to-end pipeline: data ingest → processing → feature engineering → detection → evaluation
- Multiple detection strategies: simple heuristics, ML classifier, and lightweight graph-based scoring
- Synthetic dataset with clear schema and data dictionary; plug-in interface for real data
- CLI to reproduce results and evaluate on new data

Note: Include your Pond profile URL here for verification:

- Pond profile: https://cryptopond.xyz/developer/fe74fb1f-6b5f-11f0-a1f3-024775222cc3

## Problem Definition
Detect inauthentic entities (bots/Sybils) and behaviors in an activity dataset representing accounts and their interactions over time. Typical signals include temporal burstiness, abnormal degree/entropy, repetition patterns, device/IP reuse, and graph centrality anomalies.

This repo focuses on a generalizable abstraction:

- `accounts.csv` — per-account attributes and (optional) labels
- `interactions.csv` — timestamped edges between accounts (e.g., submissions, messages, transfers)

You can map social accounts, wallets, or platform users into this schema.

## Repository Structure

```
.
├─ data/
│  └─ sample/
│     ├─ accounts.csv
│     └─ interactions.csv
├─ src/
│  └─ pond_botdet/
│     ├─ __init__.py
│     ├─ pipeline.py
│     ├─ cli.py
│     ├─ data/
│     │  ├─ schemas.py
│     │  └─ generate_synthetic.py
│     ├─ processing/
│     │  └─ clean.py
│     ├─ features/
│     │  └─ build_features.py
│     ├─ models/
│     │  ├─ heuristics.py
│     │  ├─ ml.py
│     │  └─ graph.py
│     └─ evaluation/
│        └─ metrics.py
├─ requirements.txt
└─ LICENSE
```

## Dataset

- Location: `data/sample/`
- License: MIT (see `LICENSE`)
- Data Dictionary:
  - `accounts.csv`
    - `account_id` (str): unique ID
    - `created_at` (ISO str): account creation timestamp
    - `label` (str, optional): `bot` | `human` | empty
  - `interactions.csv`
    - `src_account_id` (str): actor
    - `dst_account_id` (str): recipient/target
    - `timestamp` (ISO str): interaction time
    - `type` (str): interaction type (e.g., post, like, transfer)
    - `value` (float, optional): numeric value (e.g., amount)

The synthetic generator writes this schema and supports class imbalance and configurable behavior patterns for bots vs humans.

## Quickstart

1) Create a virtual environment and install dependencies:

```bash
python -m venv .venv
. .venv/bin/activate  # on Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

2) Generate synthetic data (optional — sample already included):

```bash
python -m pond_botdet.cli generate-synthetic --out-dir data/sample --num-accounts 1000 --bot-ratio 0.2
```

3) Run the end-to-end pipeline on the dataset:

```bash
python -m pond_botdet.cli run --data-dir data/sample --model ml --report out/report.json
```

4) Evaluate results (precision/recall/AUC; saves artifacts under `out/`):

```bash
python -m pond_botdet.cli evaluate --predictions out/preds.csv --labels data/sample/accounts.csv --report out/report.json
```

## Methods

- Heuristics:
  - Activity burstiness and inter-event entropy
  - Repetition ratio by `type` and target entropy
  - Night/day uniformity score
- ML (sklearn):
  - Gradient boosting classifier on engineered features
  - Calibrated probabilities with train/val split
- Graph-based:
  - Degree-normalized propagation score inspired by Sybil detection heuristics (lightweight, no external libs)

## Reproducibility
- Deterministic seeds where applicable
- CLI commands to reproduce datasets, features, models, and reports
- Clear, minimal dependencies in `requirements.txt`

## Extending to Real Data
- Map your platform data to the provided schema
- Implement a custom loader/transformer if needed, then reuse feature builders and models
- Add domain signals: device/IP reuse, signer diversity, cross-entity overlap, smart-contract entropy, etc.

## Citation
If you use this toolkit or the synthetic dataset, please reference this repository.

## License
MIT — see `LICENSE`.


