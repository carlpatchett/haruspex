"""
Horse Racing Feature Configuration

Defines feature groups based on proven racing indicators used by tipsters.
Allows flexible configuration of which features to use in model training.
"""

import yaml
import json
from pathlib import Path
from typing import List, Dict, Set, Optional


# Feature group definitions based on tipster indicators
FEATURE_GROUPS = {
    'core': {
        'description': 'Core rating and class indicators',
        'features': [
            'official_rating',
            'or_rank_in_field',
            'or_vs_race_avg',
            'percentage_with_lower_or',
            'or_change',
            'or_trend_5',
            'or_volatility',
            'days_since_peak_or',
            'class_change',
            'class_grade_num',
            'class_move_frequency',
        ]
    },
    
    'form': {
        'description': 'Recent form and performance trends',
        'features': [
            'days_since_last_run',
            'layoff_bucket',
            'first_run_after_60_layoff',
            'form_sum1',
            'form_sum2',
            'form_sum4',
            'form_sum8',
            'form_std_dev',
            'form_weighted_avg',
            'form_trend',
            'win_strike_rate_5',
            'win_strike_rate_10',
            'win_strike_rate_20',
            'place_strike_rate_5',
            'place_strike_rate_10',
            'best_position_5',
            'worst_position_5',
            'percentage_top3_finishes',
            'avg_finish_position_5',
            'avg_finish_position_10',
        ]
    },
    
    'course': {
        'description': 'Course, distance, and going performance',
        'features': [
            'course_winner',
            'distance_winner',
            'going_winner',
            'track_win_rate',
            'distance_win_rate',
            'going_win_rate',
            'avg_position_at_track',
            'avg_position_at_distance',
            'avg_position_on_going',
            'avg_position_in_class',
            'avg_win_margin',
            'avg_defeat_margin',
        ]
    },
    
    'connections': {
        'description': 'Jockey and trainer performance',
        'features': [
            'trainer_form_14d',
            'jockey_form_14d',
            'jockey_trainer_runs_7d',
            'jockey_trainer_wins_7d',
            'jockey_trainer_strike_rate_7d',
            'jockey_trainer_runs_14d',
            'jockey_trainer_wins_14d',
            'jockey_trainer_strike_rate_14d',
            'jockey_trainer_runs_30d',
            'jockey_trainer_wins_30d',
            'jockey_trainer_strike_rate_30d',
            'jockey_trainer_runs_180d',
            'jockey_trainer_wins_180d',
            'jockey_trainer_strike_rate_180d',
            'jockey_change',
            'trainer_change',
        ]
    },
    
    'market': {
        'description': 'Market indicators and betting patterns',
        'features': [
            'sp_decimal',
            'sp_rank',
            'is_favorite',
            'is_second_favorite',
            'sp_percentile',
            'sp_vs_race_avg',
        ]
    },
    
    'sectionals': {
        'description': 'Pace and speed analysis',
        'features': [
            'sectional_avg_speed',
            'sectional_max_speed',
            'sectional_min_speed',
            'sectional_speed_std',
            'late_pace',
            'early_pace',
            'late_vs_early_pace',
            'overall_avg_speed',
        ]
    },
    
    'context': {
        'description': 'Race context and field composition',
        'features': [
            'field_size',
            'field_quality_avg_or',
            'field_quality_std_or',
            'draw',
            'draw_percentile',
            'draw_position',
            'draw_in_top_quartile',
            'draw_in_bottom_quartile',
            'draw_vs_winners',
            'age',
            'weight_num',
            'weight_vs_race_avg',
            'weight_percentile',
            'age_vs_optimal_for_distance',
            'weight_per_age',
            'prize_money_num',
        ]
    },
    
    'changes': {
        'description': 'Equipment and situational changes',
        'features': [
            'gear_change',
            'first_time_blinkers',
            'first_time_tongue_tie',
            'gear_removed',
            'days_since_gear_change',
            'claim',
        ]
    },
    
    'head_to_head': {
        'description': 'Previous meetings with rivals',
        'features': [
            'head_to_head_beaten',
            'head_to_head_lost',
        ]
    },
    
    'running_style': {
        'description': 'Running style and trip characteristics',
        'features': [
            'run_style_front_runner',
            'run_style_hold_up',
            'run_style_closer',
            'troubled_trip',
            'wide_trip',
            'clear_run',
            'front_runner_count',
            'closer_count',
            'pace_advantage',
        ]
    },
}


# Default configuration: all groups enabled for maximum predictive power
DEFAULT_GROUPS = list(FEATURE_GROUPS.keys())


class FeatureConfig:
    """
    Manages feature selection based on group configuration.
    """
    
    def __init__(self, enabled_groups: Optional[List[str]] = None, config_file: Optional[str] = None):
        """
        Initialize feature configuration.
        
        Args:
            enabled_groups: List of group names to enable (default: all groups)
            config_file: Path to YAML/JSON config file (overrides enabled_groups)
        """
        self.feature_groups = FEATURE_GROUPS
        
        if config_file:
            self.enabled_groups = self._load_from_file(config_file)
        elif enabled_groups:
            self.enabled_groups = enabled_groups
        else:
            self.enabled_groups = DEFAULT_GROUPS
        
        # Validate groups
        invalid_groups = set(self.enabled_groups) - set(FEATURE_GROUPS.keys())
        if invalid_groups:
            raise ValueError(f"Invalid feature groups: {invalid_groups}")
    
    def get_selected_features(self) -> List[str]:
        """
        Get list of features from enabled groups.
        
        Returns:
            List of feature names
        """
        features = []
        for group in self.enabled_groups:
            features.extend(self.feature_groups[group]['features'])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_features = []
        for feat in features:
            if feat not in seen:
                seen.add(feat)
                unique_features.append(feat)
        
        return unique_features
    
    def get_feature_count(self) -> int:
        """Get total number of selected features."""
        return len(self.get_selected_features())
    
    def get_enabled_groups(self) -> List[str]:
        """Get list of enabled feature groups."""
        return self.enabled_groups
    
    def get_group_info(self) -> Dict[str, Dict]:
        """
        Get information about all available groups.
        
        Returns:
            Dictionary mapping group names to their info (description, feature count)
        """
        info = {}
        for group_name, group_data in self.feature_groups.items():
            info[group_name] = {
                'description': group_data['description'],
                'feature_count': len(group_data['features']),
                'enabled': group_name in self.enabled_groups
            }
        return info
    
    def print_summary(self):
        """Print a summary of the feature configuration."""
        print("\n=== Feature Configuration Summary ===")
        print(f"Enabled Groups: {', '.join(self.enabled_groups)}")
        print(f"Total Features: {self.get_feature_count()}")
        print("\nGroup Breakdown:")
        
        for group_name, info in self.get_group_info().items():
            status = "✓" if info['enabled'] else "✗"
            print(f"  {status} {group_name}: {info['feature_count']} features - {info['description']}")
        print()
    
    def _load_from_file(self, config_file: str) -> List[str]:
        """Load configuration from YAML or JSON file."""
        config_path = Path(config_file)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")
        
        with open(config_path, 'r') as f:
            if config_path.suffix in ['.yaml', '.yml']:
                config = yaml.safe_load(f)
            elif config_path.suffix == '.json':
                config = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # Extract enabled groups
        if 'enabled_groups' in config:
            return config['enabled_groups']
        elif 'feature_groups' in config:
            return config['feature_groups']
        else:
            raise ValueError("Config file must contain 'enabled_groups' or 'feature_groups' key")
    
    def save_to_file(self, output_path: str):
        """
        Save current configuration to a YAML file.
        
        Args:
            output_path: Path to save configuration
        """
        config = {
            'enabled_groups': self.enabled_groups,
            'total_features': self.get_feature_count(),
        }
        
        output_path = Path(output_path)
        with open(output_path, 'w') as f:
            if output_path.suffix in ['.yaml', '.yml']:
                yaml.dump(config, f, default_flow_style=False)
            elif output_path.suffix == '.json':
                json.dump(config, f, indent=2)
            else:
                raise ValueError(f"Unsupported output format: {output_path.suffix}")


def create_default_config(output_path: str = 'features.yaml'):
    """
    Create a default feature configuration file.
    
    Args:
        output_path: Path to save the configuration file
    """
    config = {
        'enabled_groups': DEFAULT_GROUPS,
        'description': 'Default feature configuration - all groups enabled',
    }
    
    with open(output_path, 'w') as f:
        if output_path.endswith('.json'):
            json.dump(config, f, indent=2)
        else:
            yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created default config: {output_path}")


def get_all_available_features() -> List[str]:
    """Get list of all available features across all groups."""
    all_features = []
    for group_data in FEATURE_GROUPS.values():
        all_features.extend(group_data['features'])
    
    # Remove duplicates
    return list(set(all_features))


if __name__ == '__main__':
    # Demo: print feature group information
    print("=== Horse Racing Feature Groups ===\n")
    
    for group_name, group_data in FEATURE_GROUPS.items():
        print(f"{group_name.upper()}: {group_data['description']}")
        print(f"  Features ({len(group_data['features'])}):")
        for feat in group_data['features'][:5]:  # Show first 5
            print(f"    - {feat}")
        if len(group_data['features']) > 5:
            print(f"    ... and {len(group_data['features']) - 5} more")
        print()
    
    print(f"\nTotal unique features: {len(get_all_available_features())}")
    print(f"Default configuration: {len(DEFAULT_GROUPS)} groups enabled")
    
    # Demo: create a config with specific groups
    config = FeatureConfig(enabled_groups=['core', 'form', 'market'])
    config.print_summary()

