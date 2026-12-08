# Switchboard

**AI-first multi-model routing for coding assistants.**

Switchboard scores a coding prompt against a production candidate set, then picks a
model under a cost / quality / latency policy. The v1 release ships a LambdaRank
router with SweRank-384 embeddings, a FastAPI gateway, a React dashboard, BYOK
provider keys, telemetry, and a gated online training loop.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│  Clients                                                         │
│    React dashboard  ·  CLI (route_prompt)  ·  HTTP /route         │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  FastAPI gateway (`api/main.py`)                                 │
│    /route  /explain  /feedback  /models  /metrics  /policies     │
│    /providers/key  /providers/status  /health                    │
└───────┬───────────────────────────────┬──────────────────────────┘
        │                               │
        ▼                               ▼
┌───────────────────────┐    ┌─────────────────────────────────────┐
│  RouterInference      │    │  Side services                      │
│  (release/vN bundle)  │    │    ProviderKeyStore (Fernet BYOK)   │
│                       │    │    TelemetryStore (JSONL logs)      │
│  1. prompt / struct / │    └──────────────────┬──────────────────┘
│     complexity feats  │                       │
│  2. SweRank-384 embed │                       ▼
│  3. model registry    │         logs/router_events.jsonl
│  4. LambdaRank score  │         logs/router_feedback.jsonl
│  5. confidence gap    │                       │
└───────────┬───────────┘                       ▼
            │                     ┌─────────────────────────────────┐
            ▼                     │  Online loop (gated)            │
┌───────────────────────┐         │  ingest traces → hybrid matrix  │
│  Policy optimizer     │         │  train_lambdarank → evaluate    │
│  preset or Cost↔Qual  │         │  promote release/vN iff Δ≥0.002 │
│  utility = q·Q−c·C−l·L│         └──────────────────┬──────────────┘
└───────────┬───────────┘                            │
            ▼                                        ▼
   recommended model +                    release/latest.json
   ranked candidates                      release/vN/{router,schema,…}
```

**Serving path:** load `release/latest.json` → score the production candidate set → apply policy weights → return recommendation + alternatives.

**Learning path:** `/route` + `/feedback` append JSONL → hybrid dataset builder → `python -m switchboard.training.online_train` → promote only when holdout router score improves by at least `0.002`.

---

## Quick start

### One-command demo (Docker)

```bash
./run_demo.sh
```

### One-command demo (no Docker)

Runs the API and dashboard directly on the host — use this when Docker is unavailable:

```bash
./run_demo_local.sh
```

| Service   | URL                   |
| --------- | --------------------- |
| Dashboard | http://localhost:3000 |
| API       | http://localhost:8000 |
| Docs      | http://localhost:8000/docs |

### Local API only

```bash
python -m pip install -e ".[api]"
export SWITCHBOARD_FORCE_MOCK=1   # optional fast demo without loading SweRank
uvicorn api.main:app --reload --port 8000
```

### Dashboard only

```bash
cd dashboard
npm install
VITE_API_BASE=http://localhost:8000 npm run dev
```

---

## API example

```bash
curl -X POST localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Implement a debounced SSR-safe React localStorage hook",
    "language": "typescript",
    "policy": "balanced_default"
  }'
```

Response shape:

```json
{
  "recommended_model": "DeepSeek-V3",
  "predicted_quality": 0.4705,
  "estimated_cost_per_1m": 2.66,
  "estimated_latency_ms": 2410,
  "confidence": "moderate",
  "candidate_models": []
}
```

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Router / embedding / policy status |
| `GET` | `/models` | Production candidate set |
| `GET` | `/metrics` | Benchmark + release metadata |
| `GET` | `/policies` | Utility weight presets |
| `POST` | `/route` | Recommend a model |
| `POST` | `/explain` | Feature contributions + utility breakdown |
| `POST` | `/feedback` | Outcome feedback for online learning |
| `POST` | `/providers/key` | Save encrypted BYOK key |
| `GET` | `/providers/status` | Connection status (masked keys only) |

---

## Dashboard

The React dashboard (`dashboard/`) includes:

* Prompt + language + task type controls
* Policy presets and a Cost ↔ Quality slider
* Recommendation card (model, confidence, quality, cost, latency)
* Alternatives table
* Recharts Pareto scatter (cost × quality)
* BYOK provider cards with `localStorage` UI persistence

![Dashboard](docs/dashboard.png)

> If `docs/dashboard.png` is missing, open http://localhost:3000 after `./run_demo.sh` and capture a screenshot there.

---

## Production benchmark

Frozen production holdout (176 tasks, SweRank-384 LambdaRank release):

| Metric | Value |
| --- | --- |
| Router | **0.4705** |
| Claude fixed | 0.4580 |
| Oracle | 0.5858 |
| Headroom captured | **9.8%** |

### Cost vs quality

| Policy | Quality | Cost / 1M |
| --- | --- | --- |
| Always Claude | 0.4580 | $9.00 |
| Switchboard Balanced | 0.4591 | $2.28 |
| Switchboard Quality | **0.4705** | **$2.66** |

> **~70–75% lower estimated inference cost while matching or exceeding the Claude-only baseline on the held-out production benchmark.**

Policy presets:

| Preset | Quality | Cost | Latency |
| --- | --- | --- | --- |
| `ultra_cheap` | 0.30 | 0.70 | 0.00 |
| `balanced_default` | 0.60 | 0.30 | 0.10 |
| `quality` | 0.85 | 0.10 | 0.05 |
| `fastest` | 0.50 | 0.10 | 0.40 |

---

## Online learning workflow

1. Every `/route` call appends to `logs/router_events.jsonl`
2. Clients submit outcomes to `POST /feedback` → `logs/router_feedback.jsonl`
3. Collect real editor traces with `scripts/collect_real_traces.html`
4. Ingest traces:

```bash
python scripts/ingest_real_traces.py path/to/export.json
python scripts/build_hybrid_dataset.py
```

5. Retrain with a promotion gate (+0.002 router score minimum):

```bash
python -m switchboard.training.online_train
```

Successful runs promote `release/vN` and update `release/latest.json`. Failures leave the current release untouched.

---

## Release snapshot

```text
release/
├── latest.json
└── v1/
    ├── manifest.json
    ├── router.txt
    ├── report.json
    ├── cost_quality_report.json
    └── feature_schema.json
```

---

## Security notes (BYOK)

* Keys are encrypted with Fernet (`SWITCHBOARD_FERNET_KEY`)
* Full keys are never logged and never returned after save
* `/providers/status` returns masked keys only (`sk-****abcd`)

---

## Roadmap

* [x] Production LambdaRank + SweRank-384 release bundle
* [x] Cost / quality / latency policy optimizer
* [x] FastAPI production gateway
* [x] React dashboard + Pareto chart
* [x] BYOK provider management
* [x] Real editor-trace collector
* [x] Hybrid dataset builder
* [x] Gated online training loop
* [x] Dockerized one-command demo
* [ ] Raise production headroom above 25%
* [ ] Enable high-precision Claude-default cascade in serving
* [ ] Repository-aware Git sidecar

---

## Development

```bash
python -m pip install -e ".[api,dev]"
pytest -q
```

Training pipelines under `switchboard/training/train_lambdarank.py` and
`evaluate_lambdarank.py` are frozen for v1 — online learning orchestrates them
without modifying their internals.
