import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";
const STORAGE_KEY = "switchboard.dashboard.v1";

type Policy = "ultra_cheap" | "balanced_default" | "quality" | "fastest";

type Candidate = {
  model: string;
  quality: number;
  cost: number;
  latency_ms: number;
  utility?: number;
};

type RouteResult = {
  request_id: string;
  recommended_model: string;
  predicted_quality: number;
  estimated_cost_per_1m: number;
  estimated_latency_ms: number;
  confidence: string;
  candidate_models: Candidate[];
  policy: string;
};

type ProviderStatus = {
  provider: string;
  connected: boolean;
  masked_key: string | null;
  created_at: string | null;
};

const POLICIES: Policy[] = [
  "ultra_cheap",
  "balanced_default",
  "quality",
  "fastest",
];

const PROVIDERS = ["openai", "anthropic", "gemini", "deepseek"] as const;

function loadLocal() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

function saveLocal(next: Record<string, unknown>) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
}

export default function App() {
  const initial = useMemo(() => loadLocal(), []);
  const [prompt, setPrompt] = useState(
    initial.prompt ??
      "Implement a debounced SSR-safe React localStorage hook with TypeScript types.",
  );
  const [language, setLanguage] = useState(initial.language ?? "typescript");
  const [taskType, setTaskType] = useState(initial.taskType ?? "frontend");
  const [policy, setPolicy] = useState<Policy>(initial.policy ?? "balanced_default");
  const [slider, setSlider] = useState<number>(initial.slider ?? 0.6);
  const [useSlider, setUseSlider] = useState<boolean>(initial.useSlider ?? false);
  const [result, setResult] = useState<RouteResult | null>(null);
  const [providers, setProviders] = useState<ProviderStatus[]>([]);
  const [keyDrafts, setKeyDrafts] = useState<Record<string, string>>({});
  const [health, setHealth] = useState<string>("…");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    saveLocal({ prompt, language, taskType, policy, slider, useSlider });
  }, [prompt, language, taskType, policy, slider, useSlider]);

  useEffect(() => {
    void refreshMeta();
  }, []);

  async function refreshMeta() {
    try {
      const [h, p] = await Promise.all([
        fetch(`${API_BASE}/health`).then((r) => r.json()),
        fetch(`${API_BASE}/providers/status`).then((r) => r.json()),
      ]);
      setHealth(
        `${h.router} · ${h.embedding} · ${h.policy}${h.mock_mode ? " · mock" : ""}`,
      );
      setProviders(p.providers ?? []);
    } catch (err) {
      setHealth("API offline");
      setError(String(err));
    }
  }

  async function route() {
    setBusy(true);
    setError(null);
    try {
      const body: Record<string, unknown> = {
        prompt,
        language,
        task_type: taskType,
        policy,
      };
      if (useSlider) body.cost_quality = slider;
      const res = await fetch(`${API_BASE}/route`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function saveKey(provider: string) {
    const api_key = keyDrafts[provider]?.trim();
    if (!api_key) return;
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/providers/key`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider, api_key }),
      });
      if (!res.ok) throw new Error(await res.text());
      setKeyDrafts((prev) => ({ ...prev, [provider]: "" }));
      await refreshMeta();
    } catch (err) {
      setError(String(err));
    }
  }

  const chartData =
    result?.candidate_models.map((c) => ({
      ...c,
      selected: c.model === result.recommended_model,
    })) ?? [];

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1 className="brand">Switchboard</h1>
          <p className="subtitle">
            Route coding prompts across frontier models with cost, quality, and
            latency tradeoffs.
          </p>
        </div>
        <div className="badge">{health}</div>
      </header>

      <div className="layout">
        <section className="panel">
          <h2>Prompt</h2>
          <label htmlFor="prompt">Task prompt</label>
          <textarea
            id="prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />

          <label htmlFor="language">Language</label>
          <select
            id="language"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
          >
            {["typescript", "python", "javascript", "go", "rust", "sql"].map(
              (lang) => (
                <option key={lang} value={lang}>
                  {lang}
                </option>
              ),
            )}
          </select>

          <label htmlFor="taskType">Task type</label>
          <select
            id="taskType"
            value={taskType}
            onChange={(e) => setTaskType(e.target.value)}
          >
            {[
              "frontend",
              "backend",
              "debugging",
              "refactoring",
              "testing",
              "code_generation",
            ].map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>

          <h2>Policy</h2>
          <div className="presets">
            {POLICIES.map((p) => (
              <button
                key={p}
                className={!useSlider && policy === p ? "active" : ""}
                onClick={() => {
                  setUseSlider(false);
                  setPolicy(p);
                }}
              >
                {p}
              </button>
            ))}
          </div>

          <div className="slider-row">
            <span>Cost</span>
            <span>Quality</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={slider}
            onChange={(e) => {
              setUseSlider(true);
              setSlider(Number(e.target.value));
            }}
          />

          <button className="primary" onClick={() => void route()} disabled={busy}>
            {busy ? "Routing…" : "Route prompt"}
          </button>
          {error ? <div className="error">{error}</div> : null}
        </section>

        <section className="panel">
          <h2>Recommendation</h2>
          {result ? (
            <>
              <div className="rec-card">
                <div className="rec-title">{result.recommended_model}</div>
                <div className="metrics">
                  <div className="metric">
                    <span>Confidence</span>
                    <strong>{result.confidence}</strong>
                  </div>
                  <div className="metric">
                    <span>Quality</span>
                    <strong>{result.predicted_quality.toFixed(4)}</strong>
                  </div>
                  <div className="metric">
                    <span>Cost / 1M</span>
                    <strong>${result.estimated_cost_per_1m.toFixed(2)}</strong>
                  </div>
                  <div className="metric">
                    <span>Latency</span>
                    <strong>{Math.round(result.estimated_latency_ms)} ms</strong>
                  </div>
                </div>
              </div>

              <h2>Alternatives</h2>
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Quality</th>
                    <th>Cost</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {result.candidate_models.map((c) => (
                    <tr
                      key={c.model}
                      className={
                        c.model === result.recommended_model ? "selected-row" : ""
                      }
                    >
                      <td>{c.model}</td>
                      <td>{c.quality.toFixed(4)}</td>
                      <td>${c.cost.toFixed(2)}</td>
                      <td>{Math.round(c.latency_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <h2>Pareto frontier</h2>
              <div className="chart-wrap">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 12, right: 12, bottom: 12, left: 0 }}>
                    <CartesianGrid stroke="#243444" />
                    <XAxis
                      type="number"
                      dataKey="cost"
                      name="cost"
                      unit="$"
                      stroke="#8ea5b8"
                    />
                    <YAxis
                      type="number"
                      dataKey="quality"
                      name="quality"
                      domain={[0.3, 0.6]}
                      stroke="#8ea5b8"
                    />
                    <ZAxis range={[80, 200]} />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3" }}
                      contentStyle={{
                        background: "#101820",
                        border: "1px solid #243444",
                      }}
                      formatter={(value: number, name: string) => [
                        name === "cost" ? `$${value.toFixed(2)}` : value.toFixed(4),
                        name,
                      ]}
                      labelFormatter={() => ""}
                    />
                    <Scatter data={chartData}>
                      {chartData.map((entry) => (
                        <Cell
                          key={entry.model}
                          fill={entry.selected ? "#2fd3c1" : "#f2c14e"}
                        />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <p style={{ color: "var(--muted)" }}>
              Run a route to see the recommendation, alternatives, and cost/quality
              frontier.
            </p>
          )}
        </section>
      </div>

      <section className="panel bottom">
        <h2>Provider connections (BYOK)</h2>
        <div className="providers">
          {PROVIDERS.map((provider) => {
            const status =
              providers.find((p) => p.provider === provider) ??
              ({
                provider,
                connected: false,
                masked_key: null,
                created_at: null,
              } as ProviderStatus);
            return (
              <div className="provider" key={provider}>
                <div className="provider-head">
                  <strong>{provider}</strong>
                  <span className={status.connected ? "status-ok" : "status-off"}>
                    {status.connected
                      ? status.masked_key ?? "connected"
                      : "not connected"}
                  </span>
                </div>
                <input
                  type="password"
                  placeholder={`${provider} API key`}
                  value={keyDrafts[provider] ?? ""}
                  onChange={(e) =>
                    setKeyDrafts((prev) => ({
                      ...prev,
                      [provider]: e.target.value,
                    }))
                  }
                />
                <div className="provider-actions">
                  <button className="ghost" onClick={() => void saveKey(provider)}>
                    Save key
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
