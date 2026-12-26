"""Sport-aware feature group configuration for Haruspex Trainer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from haruspex_shared.features import get_sport_config, get_sport_features


class FeatureConfig:
    """Manages per-sport feature selection by group or YAML/JSON config file."""

    def __init__(
        self,
        sport: str = "horse_racing",
        enabled_groups: list[str] | None = None,
        config_file: str | None = None,
    ):
        self.sport = sport.strip().lower()
        self.sport_config = get_sport_config(self.sport)
        self.feature_groups: dict[str, dict[str, Any]] = self.sport_config["feature_groups"]

        if config_file:
            self.enabled_groups = self._load_from_file(config_file)
        elif enabled_groups:
            self.enabled_groups = [g.strip() for g in enabled_groups if g.strip()]
        else:
            self.enabled_groups = list(self.feature_groups.keys())

        invalid = set(self.enabled_groups) - set(self.feature_groups.keys())
        if invalid:
            raise ValueError(f"Invalid feature groups for sport '{self.sport}': {sorted(invalid)}")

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
