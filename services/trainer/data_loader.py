"""
Horse Trainer Data Loader

Unified data loading module supporting both DuckDB (V2 schema) and legacy JSON formats.
Handles schema mapping from snake_case (V2) to training-ready DataFrames.
"""

import duckdb
import pandas as pd
import numpy as np
import glob
import json
import os
from pathlib import Path


class DataLoader:
    """
    Loads training data from DuckDB (local or MotherDuck) or JSON files.
    Maps V2 schema (snake_case) to training format.
    """
    
    def __init__(self, source, feature_config=None):
        """
        Initialize data loader.
        
        Args:
            source: DuckDB path (md:database_name or path.duckdb) or JSON directory
            feature_config: FeatureConfig instance (optional, loads all features if None)
        """
        self.source = source
        self.feature_config = feature_config
        self.is_duckdb = source.startswith('md:') or source.endswith('.duckdb')
    
    def load_data(self):
        """
        Load training data based on source type.
        
        Returns:
            tuple: (X, y, groups, feature_names, cat_features)
                - X: Feature DataFrame
                - y: Target Series (winner boolean)
                - groups: Group IDs for GroupKFold (race identifiers)
                - feature_names: List of feature column names
                - cat_features: List of categorical feature names
        """
        if self.is_duckdb:
            return self._load_from_duckdb()
        else:
            return self._load_from_json()
    
    def _load_from_duckdb(self):
        """Load data from DuckDB V2 schema (local or MotherDuck)."""
        print(f"Loading data from DuckDB: {self.source}")
        
        # Connect to DuckDB (supports md: prefix for MotherDuck)
        con = duckdb.connect(self.source)
        
        # Detect table name (race_results for V2, or races for V1)
        table_name = self._detect_table_name(con)
        print(f"Using table: {table_name}")
        
        # Build SELECT query based on schema version
        if table_name == 'race_results':
            # V2 schema (wide table)
            if self.feature_config:
                feature_cols = self.feature_config.get_selected_features()
            else:
                feature_cols = self._get_all_duckdb_features(con, table_name)
            
            select_cols = ['result_id', 'race_date', 'track', 'horse_name', 'winner'] + feature_cols
            select_str = ', '.join(select_cols)
            query = f"""
                SELECT {select_str}
                FROM race_results
                ORDER BY race_date, track, race_time
            """
        else:
            # V1 schema (normalized) - need to join tables
            # This is a fallback for older databases
            print("Warning: Using V1 normalized schema. Consider migrating to V2 for better performance.")
            print("Note: Feature configuration may be limited with V1 schema.")
            
            # Get available columns from race_entries
            available_cols = self._get_all_duckdb_features(con, table_name)
            
            # Build query with proper table aliases
            select_parts = [
                're.entry_id AS result_id',
                'r.date AS race_date', 
                'r.track', 
                'h.name AS horse_name', 
                're.winner'
            ]
            
            # Add available columns from race_entries
            for col in available_cols:
                select_parts.append(f're.{col}')
            
            select_str = ', '.join(select_parts)
            query = f"""
                SELECT {select_str}
                FROM race_entries re
                JOIN races r ON re.race_id = r.race_id
                JOIN horses h ON re.horse_id = h.horse_id
                ORDER BY r.date, r.track, r.race_time
            """
            feature_cols = available_cols  # Use available columns for V1
        
        df = con.execute(query).df()
        con.close()
        
        print(f"Loaded {len(df)} race entries")
        
        # Prepare features and target
        X = df[feature_cols].copy()
        y = df['winner'].astype(int)
        groups = df['result_id']
        
        # Identify categorical features (string/object types)
        cat_features = [col for col in feature_cols if X[col].dtype == 'object']
        
        # Handle missing values
        for col in cat_features:
            X[col] = X[col].fillna('Unknown')
        
        for col in X.columns:
            if col not in cat_features:
                X[col] = X[col].fillna(-999)
        
        return X, y, groups, feature_cols, cat_features
    
    def _detect_table_name(self, con):
        """Detect which table exists in the database."""
        # Check for V2 schema (race_results)
        try:
            result = con.execute("SELECT 1 FROM race_results LIMIT 1").fetchone()
            return 'race_results'
        except:
            pass
        
        # Check for V1 schema (races + race_entries)
        try:
            result = con.execute("SELECT 1 FROM races LIMIT 1").fetchone()
            result = con.execute("SELECT 1 FROM race_entries LIMIT 1").fetchone()
            return 'races'  # V1 normalized schema
        except:
            pass
        
        # If neither exists, raise error
        raise ValueError("No recognized table schema found. Expected 'race_results' (V2) or 'races'/'race_entries' (V1)")
    
    def _get_all_duckdb_features(self, con, table_name):
        """Get all feature columns from DuckDB schema (excluding metadata)."""
        if table_name == 'race_results':
            # V2 schema (wide table)
            schema_query = "DESCRIBE race_results"
            schema_df = con.execute(schema_query).df()
            
            # Exclude non-feature columns
            exclude_cols = {
                'result_id', 'race_date', 'track', 'race_time', 'horse_name', 
                'jockey', 'trainer', 'winner', 'finish_position', 'notes',
                'form', 'sp', 'distance_beaten', 'gear', 'gear_raw',
                'sectional_times', 'sectional_speeds', 'sectional_lengths'  # JSON fields
            }
            
            feature_cols = [
                col for col in schema_df['column_name'].tolist()
                if col not in exclude_cols
            ]
        else:
            # V1 schema (normalized) - get features from race_entries
            schema_query = "DESCRIBE race_entries"
            schema_df = con.execute(schema_query).df()
            
            # Exclude non-feature columns
            exclude_cols = {
                'entry_id', 'race_id', 'horse_id', 'winner', 'finish_position', 
                'notes', 'form', 'sp', 'sectional_times', 'sectional_speeds', 'sectional_lengths'
            }
            
            feature_cols = [
                col for col in schema_df['column_name'].tolist()
                if col not in exclude_cols
            ]
        
        return feature_cols
    
    def _load_from_json(self):
        """Load data from legacy JSON files (old format with PascalCase)."""
        print(f"Loading data from JSON directory: {self.source}")
        
        json_paths = glob.glob(os.path.join(self.source, '**', '*.json'), recursive=True)
        print(f"Found {len(json_paths)} JSON files")
        
        rows = []
        for path in json_paths:
            with open(path, 'r') as f:
                race = json.load(f)
            
            # Race-level features (exclude Runners and Winner)
            race_features = {k: v for k, v in race.items() if k not in ['Runners', 'Winner']}
            race_id = os.path.relpath(path, self.source)  # e.g. 2010-04-19/Hexham/14:30.json
            
            for runner in race.get('Runners', []):
                row = {**race_features, **runner}
                row['RaceID'] = race_id
                rows.append(row)
        
        df = pd.DataFrame(rows)
        print(f"Loaded {len(df)} race entries")
        
        # Remove columns with dicts or lists (except specific ones)
        scalar_cols = []
        for col in df.columns:
            if df[col].apply(lambda x: not isinstance(x, (dict, list))).all():
                scalar_cols.append(col)
        df = df[scalar_cols]
        
        # Get features based on config or all available
        if self.feature_config:
            # Map V2 feature names to legacy JSON names if possible
            feature_cols = self._map_features_to_json(df.columns)
        else:
            # Default: exclude non-feature columns
            exclude_cols = [
                'Result', 'SP', 'SP_Decimal', 'Notes', 'SectionalTimesByLabel', 
                'Winner', 'Name', 'Jockey', 'Trainer', 'RaceID', 'Track', 
                'RaceTime', 'Date', 'Start', 'Distance', 'Going', 'ClassGrade', 
                'RaceType', 'AgeRange', 'PrizeMoney', 'Weather', 'Wind', 
                'Rainfall', 'DrawAdvantage', 'Form', 'DistanceBeaten', 'Gear'
            ]
            feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].copy()
        y = df['Winner'].astype(int)
        groups = df['RaceID']
        
        # Identify categorical features
        cat_features = [col for col in feature_cols if X[col].dtype == 'object']
        
        # Handle missing values
        for col in cat_features:
            X[col] = X[col].fillna('Unknown')
        
        for col in X.columns:
            if col not in cat_features:
                X[col] = X[col].fillna(-999)
        
        return X, y, groups, feature_cols, cat_features
    
    def _map_features_to_json(self, available_cols):
        """Map V2 schema feature names to legacy JSON names where possible."""
        # This is a best-effort mapping for backwards compatibility
        # Legacy JSON uses PascalCase, so try to match
        
        if self.feature_config:
            v2_features = self.feature_config.get_selected_features()
        else:
            return [col for col in available_cols if col not in ['Winner', 'RaceID']]
        
        # Try to find matching columns
        matched_features = []
        for v2_feat in v2_features:
            # Convert snake_case to PascalCase
            pascal_feat = ''.join(word.capitalize() for word in v2_feat.split('_'))
            
            if pascal_feat in available_cols:
                matched_features.append(pascal_feat)
            elif v2_feat in available_cols:
                matched_features.append(v2_feat)
        
        return matched_features


def load_training_data(source, feature_config=None):
    """
    Convenience function to load training data.
    
    Args:
        source: DuckDB path (md:database or file.duckdb) or JSON directory
        feature_config: FeatureConfig instance (optional)
    
    Returns:
        tuple: (X, y, groups, feature_names, cat_features)
    """
    loader = DataLoader(source, feature_config)
    return loader.load_data()

