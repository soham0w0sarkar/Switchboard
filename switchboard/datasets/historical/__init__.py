"""Historical benchmark ingestion (LiveCodeBench, MultiPL-E, and friends)."""

from switchboard.datasets.historical.io import (
    load_routing_observations,
    observations_to_evaluations,
    observations_to_tasks,
    save_routing_observations,
)
from switchboard.datasets.historical.livecodebench import (
    DEFAULT_LCB_MODELS,
    DEFAULT_LCB_OUTPUT_PATH,
    load_livecodebench_observations,
)
from switchboard.datasets.historical.multipl_e import (
    DEFAULT_MULTIPLE_LANGUAGES,
    DEFAULT_MULTIPLE_MODELS,
    DEFAULT_MULTIPLE_OUTPUT_PATH,
    LANGUAGE_NAMES,
    MultiPLELoadError,
    load_multipl_e_observations,
)
from switchboard.datasets.historical.schemas import RoutingObservation

__all__ = [
    "DEFAULT_LCB_MODELS",
    "DEFAULT_LCB_OUTPUT_PATH",
    "DEFAULT_MULTIPLE_LANGUAGES",
    "DEFAULT_MULTIPLE_MODELS",
    "DEFAULT_MULTIPLE_OUTPUT_PATH",
    "LANGUAGE_NAMES",
    "MultiPLELoadError",
    "RoutingObservation",
    "load_livecodebench_observations",
    "load_multipl_e_observations",
    "load_routing_observations",
    "observations_to_evaluations",
    "observations_to_tasks",
    "save_routing_observations",
]
