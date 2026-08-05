"""Tests for MultiPL-E multi-language observation ingestion (no network)."""

from __future__ import annotations

import pytest

from switchboard.datasets.historical.multipl_e import (
    LANGUAGE_NAMES,
    _cap_per_language,
    _pass_rate,
    config_name,
    row_to_observation,
)
from switchboard.datasets.historical.schemas import RoutingObservation


def test_config_name_matches_upstream_layout() -> None:
    assert config_name("humaneval", "ts", "codegen") == "humaneval.ts.codegen.0.2.reworded"
    assert (
        config_name("mbpp", "go", "davinci", temperature="0.8", variant="keep")
        == "mbpp.go.davinci.0.8.keep"
    )


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["OK", "OK", "OK", "OK"], (1.0, 4, 4)),
        (["OK", "AssertionError", "Timeout", "SyntaxError"], (0.25, 1, 4)),
        (["Exception", "Timeout"], (0.0, 0, 2)),
        ([], (0.0, 0, 0)),
        (None, (0.0, 0, 0)),
    ],
)
def test_pass_rate(statuses: list[str] | None, expected: tuple[float, int, int]) -> None:
    assert _pass_rate(statuses) == expected


def test_row_to_observation_uses_config_language_not_file_suffix() -> None:
    # Upstream stores a file suffix in ``language`` (e.g. ``go_test.go``), which
    # must never leak into the canonical language field.
    row = {
        "problem": "HumanEval_0_has_close_elements",
        "language": "go_test.go",
        "prompt": "package has_close_elements_test",
        "tests": "func TestHas_Close_Elements(t *testing.T)",
        "statuses": ["OK", "OK", "AssertionError", "Timeout"],
    }
    obs = row_to_observation(row, model="codegen", benchmark="humaneval", language="go")

    assert obs.task_id == "multipl-humaneval-go-HumanEval_0_has_close_elements"
    assert obs.language == "go"
    assert obs.task_type == "code_generation"
    assert obs.score == 0.5
    assert obs.metrics == {
        "pass@1": 0.5,
        "pass_rate": 0.5,
        "passed_samples": 2.0,
        "total_samples": 4.0,
    }
    assert obs.metadata["language_code"] == "go"
    assert obs.metadata["language_suffix"] == "go_test.go"
    assert obs.metadata["source"] == "multipl_e_completions"


def test_row_to_observation_maps_short_codes_to_names() -> None:
    for code, name in (("ts", "typescript"), ("rs", "rust"), ("sh", "bash"), ("py", "python")):
        obs = row_to_observation(
            {"problem": "p1", "prompt": "stub", "statuses": ["OK"]},
            model="m",
            benchmark="humaneval",
            language=code,
        )
        assert obs.language == name == LANGUAGE_NAMES[code]


@pytest.mark.parametrize("missing", ["problem", "prompt"])
def test_row_to_observation_rejects_incomplete_rows(missing: str) -> None:
    row = {"problem": "p1", "prompt": "stub", "statuses": ["OK"]}
    row[missing] = ""
    with pytest.raises(ValueError):
        row_to_observation(row, model="m", benchmark="humaneval", language="ts")


def _observation(task_id: str, model: str, language: str) -> RoutingObservation:
    return RoutingObservation(
        task_id=task_id,
        prompt=f"prompt {task_id}",
        model=model,
        score=0.5,
        language=language,
        metadata={"benchmark": "multipl-e/humaneval"},
    )


def test_cap_per_language_prefers_densely_covered_tasks() -> None:
    observations = [
        _observation("sparse", "m1", "rust"),
        *[_observation("dense", model, "rust") for model in ("m1", "m2", "m3")],
        *[_observation("mid", model, "rust") for model in ("m1", "m2")],
    ]

    kept = _cap_per_language(observations, tasks_per_language=2, min_models_per_task=1)

    kept_tasks = {o.task_id for o in kept}
    assert kept_tasks == {"dense", "mid"}
    assert len(kept) == 5


def test_cap_per_language_drops_thin_tasks_and_caps_each_language() -> None:
    observations = [
        _observation("solo", "m1", "go"),
        *[_observation(f"go{i}", model, "go") for i in range(3) for model in ("m1", "m2")],
        *[_observation(f"ts{i}", model, "typescript") for i in range(3) for model in ("m1", "m2")],
    ]

    kept = _cap_per_language(observations, tasks_per_language=2, min_models_per_task=2)

    by_language: dict[str, set[str]] = {}
    for obs in kept:
        by_language.setdefault(obs.language, set()).add(obs.task_id)
    assert by_language == {"go": {"go0", "go1"}, "typescript": {"ts0", "ts1"}}
    assert "solo" not in {o.task_id for o in kept}


def test_cap_per_language_keeps_everything_when_uncapped() -> None:
    observations = [_observation(f"t{i}", model, "ruby") for i in range(5) for model in ("a", "b")]
    kept = _cap_per_language(observations, tasks_per_language=None, min_models_per_task=2)
    assert len(kept) == 10
