# Switchboard

**Repository-aware intelligent model routing for coding agents**

Switchboard is a recommendation-system-style router for LLMs. Instead of hardcoding rules like *"if prompt contains code, use Claude"*, it learns from **evaluated model outcomes** and predicts which model is most likely to succeed for a given task while balancing **quality, cost, and latency**.

The architecture is inspired by modern **retrieval → ranking → policy optimization → feedback learning** systems used in search, ads, and recommendation platforms.

---

## Why?

A fixed model strategy is inefficient:

```text
1,000,000 requests → always GPT-5
```

Switchboard aims for:

```text
1,000,000 requests
   ↓
predict best model per request
   ↓
higher quality + lower cost
```

The router is continuously improved from **counterfactual evaluations** gathered through shadow traffic.

---

## High-level architecture

```text
Prompt
   ↓
Feature Extraction
   ↓
Candidate Models
   ↓
Quality Regressor (LightGBM)
   ↓
Pareto Policy Optimizer
   ↓
Selected Model
   ↓
User Response

      Shadow Sampling (1%)
               ↓
        Multi-model Evaluation
               ↓
        Training Dataset
               ↓
        Retrain + Regret Analysis
```

---

## Core ideas

### Recommendation, not classification

Switchboard does **not** predict a single "best model" label.

Instead it learns a score for every `(request, model)` pair:

| prompt          | model  | predicted quality |
| --------------- | ------ | ----------------- |
| test generation | sonnet | 0.94              |
| test generation | gpt-5  | 0.88              |
| test generation | qwen   | 0.61              |

This allows:

* adding/removing models without redesigning the router,
* flexible cost/latency optimization,
* continuous online learning.

---

## Repository structure

```text
switchboard/
├── api/               # OpenAI-compatible edge proxy
├── switchboard/
│   ├── providers/    # OpenAI / Anthropic / Ollama adapters
│   ├── features/     # embeddings + feature extraction
│   ├── evaluation/   # scoring pipelines
│   ├── training/     # train / validate / promote
│   ├── ranking/      # LightGBM inference + policy optimizer
│   ├── routing/      # online routing engine
│   └── telemetry/    # logging + storage
├── datasets/         # raw / generated / processed data
├── artifacts/        # trained router models
├── jobs/             # offline generation + retraining jobs
└── tests/
```

---

## The intelligence loop

### 1. Generate responses

For each benchmark prompt:

```python
for model in MODELS:
    response = generate(model, prompt)
```

### 2. Evaluate responses

For coding tasks:

* compilation,
* linting,
* type checking,
* unit tests,
* optional mutation testing.

### 3. Train the router

The router learns:

```python
P(task_success | request_features, model_features)
```

### 4. Route future requests

At inference time:

```python
scores = rank_models(prompt)
selected = optimize(scores, policy="balanced")
```

### 5. Continuously improve

A small percentage of requests are evaluated against **all candidate models**:

```python
if random() < 0.01:
    shadow_evaluate(prompt)
```

The resulting outcomes become new training data.

---

## Current focus

The initial implementation targets **Python coding tasks** because they provide strong deterministic evaluation signals:

* `py_compile`
* `ruff`
* `mypy`
* `pytest`

This avoids relying entirely on expensive LLM-as-judge scoring.

---

## Quick start

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure providers

Create `.env`:

```env
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

### 3. Bootstrap a benchmark dataset

```bash
python scripts/bootstrap_dataset.py
```

### 4. Generate multi-model responses

```bash
python jobs/generate_responses.py
```

### 5. Evaluate responses

```bash
python jobs/evaluate_responses.py
```

### 6. Build the training set

```bash
python jobs/build_training_set.py
```

### 7. Train the router

```bash
python scripts/run_training.py
```

### 8. Start the intelligent proxy

```bash
uvicorn api.main:app --reload --port 8787
```

Configure Cursor / Aider / Continue to use:

```text
http://localhost:8787/v1
```

---

## Example

### Request

```json
{
  "model": "auto",
  "messages": [
    {
      "role": "user",
      "content": "Generate unit tests for retry logic in payment_retry.py"
    }
  ]
}
```

### Router output

```json
{
  "selected_model": "claude-sonnet-4",
  "predicted_quality": 0.93,
  "expected_cost_saving_vs_gpt5": 0.42,
  "policy": "balanced"
}
```

---

## Routing policies

Switchboard separates **prediction** from **optimization**.

### Quality-first

```yaml
quality: 0.85
cost: 0.05
latency: 0.10
```

### Balanced

```yaml
quality: 0.70
cost: 0.20
latency: 0.10
```

### Cost-saver

```yaml
quality: 0.50
cost: 0.40
latency: 0.10
```

Policies can be changed **without retraining the router**.

---

## Regret analysis

The key evaluation metric is **routing regret**:

```text
regret =
best_actual_model_score
-
selected_model_score
```

A perfect router has:

```text
mean_regret = 0
```

Switchboard tracks:

* mean regret,
* p95 regret,
* cost-adjusted regret,
* quality improvement vs best fixed model.

---

## Roadmap

### Week 1

* [x] Dataset generation
* [x] Multi-model evaluation
* [x] Feature extraction
* [x] LightGBM router
* [x] Pareto policy optimization
* [x] OpenAI-compatible proxy
* [x] Shadow evaluation
* [x] Retraining + regret comparison

### Next milestones

* [ ] Repository-aware Git sidecar
* [ ] Sandboxed execution harness
* [ ] Firecracker isolation
* [ ] Bayesian confidence-aware routing
* [ ] Learning-to-rank (LambdaRank)
* [ ] Online exploration strategies
* [ ] Grafana / OpenTelemetry observability

---

## Tech stack

| Area         | Technology                 |
| ------------ | -------------------------- |
| Edge proxy   | FastAPI + uvicorn + uvloop |
| LLM adapters | LiteLLM                    |
| Embeddings   | BGE Small                  |
| ML           | LightGBM                   |
| Database     | PostgreSQL + pgvector      |
| Queue        | NATS JetStream             |
| Cache        | Redis                      |
| Evaluation   | pytest / ruff / mypy       |
| Dashboard    | Next.js + Recharts         |

---

## Design principles

### Deterministic evaluation first

Whenever possible, prefer **execution-based signals** over subjective LLM judging.

### Recommendation-system architecture

Treat model routing as a **ranking problem**, not a prompt-classification problem.

### Separate serving from learning

* **Online path** → fast, cheap, predictable.
* **Offline path** → slow, expensive, truth-generating.

### Policy is not the model

Business trade-offs (quality vs cost vs latency) belong in the **policy optimizer**, not in the trained ranker.

---

## Status

Switchboard is currently an **experimental intelligent routing platform** focused on validating the recommendation-system approach to LLM selection for coding workflows.

The long-term objective is to provide a continuously-learning routing layer that can improve **quality, accuracy, and cost efficiency simultaneously** as more evaluation data is collected.

---

## License

MIT
