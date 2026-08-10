"""Tests for LightGBM router training and task-level evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from switchboard.training.evaluate_router import (
    best_fixed_baseline,
    evaluate_router,
    headroom_captured,
    oracle_score,
    select_router_choices,
)
from switchboard.training.prepare_matrix import prepare_matrix
from switchboard.training.train_router import split_by_task, train_router


def _fake_features(n_tasks: int = 20, models: list[str] | None = None) -> pd.DataFrame:
    models = models or ["sonnet", "deepseek", "qwen", "mini"]
    rows = []
    rng = np.random.default_rng(0)
    for t in range(n_tasks):
        # Give each model a stable quality prior so routing is learnable.
        base = {"sonnet": 0.7, "deepseek": 0.55, "qwen": 0.4, "mini": 0.25}
        # Flip winner on some tasks so a fixed policy is suboptimal.
        if t % 5 == 0:
            base = {"sonnet": 0.3, "deepseek": 0.8, "qwen": 0.5, "mini": 0.2}
        prompt_len = 100 + t
        emb = (rng.normal(size=8) + t * 0.01).astype(np.float32).tolist()
        for model in models:
            rows.append(
                {
                    "task_id": f"task-{t}",
                    "model": model,
                    "score": float(np.clip(base[model] + rng.normal(0, 0.02), 0, 1)),
                    "language": "python" if t % 2 == 0 else "go",
                    "task_type": "code_generation",
                    "prompt_length_chars": prompt_len,
                    "prompt_length_words": prompt_len // 5,
                    "prompt_length_lines": 5,
                    "estimated_token_count": prompt_len / 4.0,
                    "contains_code": 1,
                    "contains_json": 0,
                    "contains_sql": 0,
                    "contains_regex": 0,
                    "contains_stacktrace": 0,
                    "contains_markdown": 1,
                    "num_examples_in_prompt": 1 + (t % 3),
                    "num_function_signatures": 1,
                    "num_assert_statements": t % 4,
                    "num_imports": t % 2,
                    "cyclomatic_hint": 2 + (t % 5),
                    "has_recursion_keywords": int(t % 7 == 0),
                    "has_dynamic_programming_keywords": int(t % 11 == 0),
                    "embedding": emb,
                    "cost_per_1m_tokens": {"sonnet": 9.0, "deepseek": 0.7, "qwen": 0.8, "mini": 0.4}[
                        model
                    ],
                    "avg_latency_ms": 1000.0,
                    "max_context_tokens": 8192,
                }
            )
    return pd.DataFrame(rows)


def test_prepare_matrix_expands_embeddings(tmp_path: Path) -> None:
    source = tmp_path / "features.parquet"
    dest = tmp_path / "matrix.parquet"
    _fake_features(8).to_parquet(source, index=False)

    prepare_matrix(source, dest, min_models_per_task=4, embedding_dim=8)
    matrix = pd.read_parquet(dest)
    assert "emb_0" in matrix.columns and "emb_7" in matrix.columns
    assert "embedding" not in matrix.columns
    assert str(matrix["model"].dtype) == "category"
    assert matrix["task_id"].nunique() == 8


def test_split_by_task_has_no_leakage(tmp_path: Path) -> None:
    source = tmp_path / "features.parquet"
    dest = tmp_path / "matrix.parquet"
    _fake_features(30).to_parquet(source, index=False)
    prepare_matrix(source, dest, min_models_per_task=4, embedding_dim=8)
    frame = pd.read_parquet(dest)
    train, test, manifest = split_by_task(frame, test_size=0.2, seed=0)
    assert set(train.task_id).isdisjoint(set(test.task_id))
    assert set(manifest.test_task_ids).isdisjoint(set(manifest.train_task_ids))


def test_select_router_choices_argmax() -> None:
    frame = pd.DataFrame(
        {
            "task_id": ["a", "a", "b", "b"],
            "model": ["m1", "m2", "m1", "m2"],
            "score": [0.2, 0.9, 0.8, 0.1],
            "predicted_score": [0.7, 0.4, 0.3, 0.6],
        }
    )
    chosen = select_router_choices(frame)
    assert set(chosen["task_id"]) == {"a", "b"}
    a = chosen.loc[chosen.task_id == "a"].iloc[0]
    b = chosen.loc[chosen.task_id == "b"].iloc[0]
    assert a.selected_model == "m1"
    assert a.router_actual_score == pytest.approx(0.2)
    assert b.selected_model == "m2"
    assert b.router_actual_score == pytest.approx(0.1)


def test_oracle_and_headroom_helpers() -> None:
    frame = pd.DataFrame(
        {
            "task_id": ["a", "a", "b", "b"],
            "model": ["m1", "m2", "m1", "m2"],
            "score": [0.2, 0.9, 0.8, 0.1],
        }
    )
    assert oracle_score(frame) == pytest.approx(0.85)
    # Global means: m1=0.5, m2=0.5 — policy still ≤ oracle on every task.
    _, best_score, scores = best_fixed_baseline(frame)
    assert scores["m1"] == pytest.approx(0.5)
    assert scores["m2"] == pytest.approx(0.5)
    assert best_score <= oracle_score(frame) + 1e-9
    assert headroom_captured(router=0.57, best_fixed=0.49, oracle=0.61) == pytest.approx(
        (0.57 - 0.49) / (0.61 - 0.49)
    )
    assert headroom_captured(router=0.5, best_fixed=0.5, oracle=0.5) == 0.0


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    features = tmp_path / "features.parquet"
    matrix = tmp_path / "matrix.parquet"
    model = tmp_path / "router_lgbm.txt"
    importance = tmp_path / "importance.csv"
    metrics = tmp_path / "metrics.json"
    split = tmp_path / "split.json"
    report = tmp_path / "report.json"

    _fake_features(40).to_parquet(features, index=False)
    prepare_matrix(features, matrix, min_models_per_task=4, embedding_dim=8)

    _, reg, manifest = train_router(
        matrix,
        model_path=model,
        importance_path=importance,
        metrics_path=metrics,
        split_path=split,
        test_size=0.25,
        seed=42,
    )
    assert model.exists() and importance.exists() and metrics.exists() and split.exists()
    assert len(manifest.test_task_ids) >= 1
    assert reg.rmse >= 0.0

    routing = evaluate_router(
        matrix,
        model_path=model,
        split_path=split,
        importance_path=importance,
        metrics_path=metrics,
        report_path=report,
    )
    assert report.exists()
    assert routing.n_test_tasks == len(manifest.test_task_ids)
    assert 0.0 <= routing.router_score <= 1.0
    assert routing.oracle_score + 1e-9 >= routing.router_score
    assert routing.oracle_score + 1e-9 >= routing.best_fixed_score


def test_ablation_no_ops_drops_operational_features(tmp_path: Path) -> None:
    features = tmp_path / "features.parquet"
    matrix = tmp_path / "matrix.parquet"
    _fake_features(20).to_parquet(features, index=False)
    prepare_matrix(features, matrix, min_models_per_task=4, embedding_dim=8)
    frame = pd.read_parquet(matrix)
    _, _, manifest = split_by_task(frame, test_size=0.25, seed=0, ablation="no_ops")
    assert "avg_latency_ms" not in manifest.feature_columns
    assert "cost_per_1m_tokens" not in manifest.feature_columns
    assert "max_context_tokens" not in manifest.feature_columns
    assert "model" in manifest.feature_columns
    assert "emb_0" in manifest.feature_columns


def test_complexity_features_unit() -> None:
    from switchboard.features.extractors.complexity_features import extract_complexity_features

    prompt = """
    Example:
    >>> fib(3)
    def fib(n):
        if n < 2:
            return n
        return fib(n-1) + fib(n-2)
    assert fib(3) == 2
    import math
    Recursion with memoization / dynamic programming.
    """
    feats = extract_complexity_features(prompt)
    assert feats["num_examples_in_prompt"] >= 1
    assert feats["num_function_signatures"] >= 1
    assert feats["num_assert_statements"] >= 1
    assert feats["num_imports"] >= 1
    assert feats["cyclomatic_hint"] >= 1
    assert feats["has_recursion_keywords"] == 1
    assert feats["has_dynamic_programming_keywords"] == 1
