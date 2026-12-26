"""Sport-aware feature group configuration with blended vs. fundamental odds mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from haruspex_shared.features import get_sport_config, get_sport_features


class FeatureConfig:
    """Manages per-sport feature selection by group, YAML/JSON config, and odds mode."""

    def __init__(
        self,
        sport: str = "horse_racing",
        enabled_groups: list[str] | None = None,
        config_file: str | None = None,
        odds_mode: str = "blended",
    ):
        self.sport = sport.strip().lower()
        self.odds_mode = odds_mode.strip().lower()
        if self.odds_mode not in {"blended", "fundamental"}:
            raise ValueError(f"Unsupported odds_mode '{odds_mode}'. Expected 'blended' or 'fundamental'.")

        self.sport_config = get_sport_config(self.sport)
        self.feature_groups: dict[str, dict[str, Any]] = self.sport_config["feature_groups"]

        if config_file:
            groups = self._load_from_file(config_file)
        elif enabled_groups:
            groups = [g.strip() for g in enabled_groups if g.strip()]
        else:
            groups = list(self.feature_groups.keys())

        if self.odds_mode == "fundamental":
            groups = [g for g in groups if g != "market"]

        invalid = set(groups) - set(self.feature_groups.keys())
        if invalid:
            raise ValueError(f"Invalid feature groups for sport '{self.sport}': {sorted(invalid)}")
        if not groups:
            raise ValueError(f"No feature groups remain enabled for sport '{self.sport}' (odds_mode='{self.odds_mode}')")

        self.enabled_groups = groups

    def get_selected_features(self) -> list[str]:
        return get_sport_features(self.sport, self.enabled_groups)

    def get_enabled_groups(self) -> list[str]:
        return list(self.enabled_groups)

    def get_categorical_features(self) -> list[str]:
        selected = set(self.get_selected_features())
        return [c for c in self.sport_config.get("categorical_features", []) if c in selected]

    def _load_from_file(self, config_file: str) -> list[str]:
        path = Path(config_file)
        if not path.exists():
            raise FileNotFoundError(f"Feature config file not found: {config_file}")
        raw = path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) if path.suffix.lower() in {".yaml", ".yml"} else json.loads(raw)
        if "enabled_groups" in data:
            return list(data["enabled_groups"])
        if "feature_groups" in data:
            return list(data["feature_groups"])
        raise ValueError("Feature config file must contain 'enabled_groups' or 'feature_groups'")
