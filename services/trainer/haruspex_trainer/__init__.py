"""Haruspex Trainer package: chronological walk-forward CV, calibration, stacking, and backtesting."""

from .backtester import render_backtest_markdown, run_walk_forward_backtest
from .calibration import apply_temperature, compute_ece, compute_reliability_bins, fit_temperature
from .data_loader import load_training_data
from .feature_config import FeatureConfig
from .pipeline import predict_bundle_proba, train_all_models, train_model
from .splits import ChronologicalEventSplit

__all__ = [
    "ChronologicalEventSplit",
    "FeatureConfig",
    "apply_temperature",
    "compute_ece",
    "compute_reliability_bins",
    "fit_temperature",
    "load_training_data",
    "predict_bundle_proba",
    "render_backtest_markdown",
    "run_walk_forward_backtest",
    "train_all_models",
    "train_model",
]
