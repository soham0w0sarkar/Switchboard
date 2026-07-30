# Switchboard

LLM request gateway that routes each call to the best candidate model for quality, latency, and cost.

Anthropic-compatible `POST /v1/messages` on the front; feature extraction, rule + LightGBM ranking, and provider execution behind it. Telemetry and shadow evaluation feed offline training.

## Architecture

```
Request → Gateway (auth, rate limit)
       → Features (structural → semantic if needed)
       → Routing (candidates → ranker → policy)
       → Executor (Anthropic / OpenAI / LiteLLM)
       → Validation + Telemetry
       → (optional) Shadow eval off-path
```

| Module | Role |
|--------|------|
| `api/` | FastAPI routers — messages, admin, health |
| `gateway/` | Token → tenant auth, Redis rate limiting |
| `features/` | Cheap structural signals; semantic only when ambiguous |
| `registry/` | Model specs and pricing history |
| `routing/` | Rule filter, LightGBM ranker, tenant policy |
| `executor/` | Provider adapters |
| `validation/` | Schema / empty / refusal checks |
| `telemetry/` | Postgres ops + ClickHouse analytics |
| `shadow/` | Sampled async LLM-as-judge |
| `training/` | Prompt matrix, judges, LightGBM train/eval (offline) |

## Local development

```bash
docker compose up -d   # postgres, redis, app
```

Migrations live under `alembic/`. App config is env-driven via `switchboard/config.py`.

## Project layout

```
switchboard/
├── pyproject.toml
├── docker-compose.yml
├── alembic/
├── switchboard/          # FastAPI application
├── tests/
│   ├── unit/
│   └── integration/
└── deploy/
```

## Status

Scaffold only — package layout and module stubs. Implementation TBD.
