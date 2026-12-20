"""P0 baseline models (SPEC-§8.2-01, PAPER-§7.1-08)."""
from src.tchin.models.baselines.base import (
    BATCH1,
    Baseline,
    BaselineConfig,
    ResidualT,
    build_baseline,
    fit_residual_t,
    lag_matrix,
    load_baseline_config,
    prepare_X,
    slice_block,
)

__all__ = [
    "BATCH1",
    "Baseline",
    "BaselineConfig",
    "ResidualT",
    "build_baseline",
    "fit_residual_t",
    "lag_matrix",
    "load_baseline_config",
    "prepare_X",
    "slice_block",
]
