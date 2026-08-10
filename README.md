# Switchboard

**Repository-aware intelligent model routing for coding agents**

Switchboard treats LLM selection as a **recommendation / ranking** problem. It learns from
execution-scored `(task, model)` outcomes and predicts which candidate is most likely to
succeed for a coding prompt, with optional cost and latency policies on top.

---

## Results (current)

On the multi-language historical holdout (MultiPL-E + LiveCodeBench, pointwise LightGBM,
`no_ops` ablation):

| Metric | Value |
| --- | --- |
| Headroom captured vs fair best-fixed | **33.2%** |
| Router score | 0.440 |
| Best fixed (available-best) | 0.390 |
| Oracle | 0.541 |

Production-only (5 deployable LCB models, frozen 701/176 task split) is harder: Claude is
already near the fixed baseline. Generic-embedding pointwise residual captures **−2.7%**
headroom and generic LambdaRank captures **−0.9%**. The best isolated experiment,
LambdaRank with the first 384 dimensions of `Salesforce/SweRankEmbed-Small`, scores
**0.4705 vs Claude-fixed 0.4580** and captures **9.8%** headroom.

Both calibrated Claude-default cascades currently fail the shipping gates and remain
disabled: neither produces enough high-precision switches on the frozen test set.

---

## Why?

A fixed model strategy is inefficient:

```text
1,000,000 requests → always the same frontier model
```

Switchboard aims for:

```text
1,000,000 requests
   ↓
score every (prompt, model)
   ↓
pick under a quality / cost / latency policy
```

---

## High-level architecture

```text
Prompt
   ↓
Feature Extraction (prompt + structure + complexity + embeddings + model registry)
   ↓
Candidate Models
   ↓
Quality model (pointwise LightGBM)  or  LambdaRank (NDCG@1)
   ↓
Policy (quality / cost / latency) + optional production guard
   ↓
Selected Model
```

Serving surfaces:

* CLI: `scripts/route_prompt.py`
* Probe matrix: `scripts/route_benchmark.py`
* HTTP: `POST /route` via FastAPI (`api/main.py`)

---

## Training data

The router is trained from **historical benchmark results** (no paid inference for labels):

| Source | Coverage | Signal |
| --- | --- | --- |
| [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E-completions) | HumanEval + MBPP → 19 languages | execution exit status |
| [LiveCodeBench](https://github.com/LiveCodeBench/submissions) | Python competitive programming | `pass@1` |

Production candidate set (serving + `--production-only` training):

* `Claude-3.5-Sonnet-20241022`
* `DeepSeek-V3`
* `GPT-4O-2024-08-06`
* `GPT-4O-mini-2024-07-18`
* `Qwen2.5-Coder-Ins-32B`

---

## Quick start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
# optional API extras
pip install -e '.[api]'
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

### 2. Bootstrap historical observations

```bash
python scripts/bootstrap_historical.py --tasks-per-language 200
```

### 3. Build features → matrix → train → evaluate

```bash
# Feature Parquet (BGE-small embeddings by default)
python -m switchboard.training.build_training_dataset

# Dense LightGBM matrix (min 4 models / task)
python -m switchboard.training.prepare_matrix

# Pointwise regressor (best research ablation drops cost/latency/context)
python -m switchboard.training.train_router --ablation no_ops
python -m switchboard.training.evaluate_router --ablation no_ops
```

### 4. Production-only path

```bash
python -m switchboard.training.prepare_matrix --production-only
python -m switchboard.training.train_router --production-only --ablation no_ops
python -m switchboard.training.evaluate_router --production-only --ablation no_ops

# Parallel LambdaRank objective (does not replace the pointwise pipeline)
python -m switchboard.training.train_lambdarank --production-only
python -m switchboard.training.evaluate_lambdarank --production-only

# Leakage-safe Claude-default cascade experiments
python -m switchboard.training.calibrate_cascade --production-only
python -m switchboard.training.train_pairwise_claude --production-only
python -m switchboard.training.evaluate_cascade --strategy gap --production-only
python -m switchboard.training.evaluate_cascade --strategy pairwise --production-only
```

### 5. Route a prompt

```bash
python scripts/route_prompt.py --production-only --language rust \
  "Implement a tokio TCP proxy"

python scripts/route_benchmark.py --production-only
```

### 6. Serve the API

```bash
uvicorn api.main:app --reload --port 8000
```

```bash
curl -X POST localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{
    "language": "rust",
    "policy": "cost",
    "prompt": "Write a tokio TCP proxy..."
  }'
```

---

## Repository structure

```text
switchboard/
├── api/                         # FastAPI /route + health
├── switchboard/
│   ├── features/extractors/     # prompt, structural, complexity, embeddings, model registry
│   ├── training/                # matrix prep, pointwise + LambdaRank train/eval
│   ├── ranking/                 # RouterInference, production model set, policies
│   ├── datasets/historical/     # MultiPL-E + LiveCodeBench loaders
│   └── ...
├── scripts/                     # bootstrap, route_prompt, route_benchmark
├── benchmarks/probes.yaml       # curated routing probes
├── models/registry.yaml         # cost / latency / context metadata
├── datasets/processed/          # train / features / matrices (gitignored parquet)
└── artifacts/                   # trained models + reports (mostly gitignored)
```

---

## Evaluation metrics

Primary **task-level** metrics (not row RMSE):

* **Router score** — mean actual score of `argmax(predicted)` per task
* **Best fixed** — coverage-gated available-best policy (≥95% task coverage)
* **Oracle** — mean of per-task max actual score
* **Headroom captured** — `(router − best_fixed) / (oracle − best_fixed)`

LambdaRank reports also include top-1 / top-3 oracle hit rate and mean oracle gap.

---

## Design principles

* Prefer **execution-based** labels over LLM judges.
* Score every `(request, model)` pair — ranking, not single-label classification.
* Keep **policy** (quality vs cost vs latency) outside the trained scorer.
* Keep pointwise and LambdaRank pipelines **parallel** so they can be compared.

---

## Roadmap

* [x] Historical multi-language training matrix
* [x] Feature pipeline + LightGBM pointwise router
* [x] Production-only training / serving candidate set
* [x] LambdaRank (NDCG@1) production pipeline
* [x] CLI + FastAPI `/route`
* [x] Isolated SweRank + Jina code-embedding experiments
* [x] Leakage-safe confidence and pairwise Claude-default cascade evaluation
* [ ] Improve calibrated switch precision enough to enable the cascade
* [ ] Reach the 25% production headroom target (current best: 9.8%)
* [ ] Repository-aware Git sidecar
* [ ] Online shadow evaluation loop

---

## License

MIT
