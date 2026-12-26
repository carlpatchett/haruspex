"""
Migration Script: Convert from v1 (normalized) to v2 (wide-table) DuckDB schema

Usage:
    python migrate_duckdb_schema.py [old_db_path] [new_db_path]
    
Example:
    python migrate_duckdb_schema.py hydrated_races.duckdb hydrated_races_v2.duckdb
"""

import sys
import duckdb
from tqdm import tqdm

def migrate_schema(old_db_path='hydrated_races.duckdb', new_db_path='hydrated_races_v2.duckdb'):
    """Migrate from old normalized schema to new wide-table schema"""
    
    print(f"Migrating from {old_db_path} to {new_db_path}...")
    
    # Connect to both databases
    old_con = duckdb.connect(old_db_path, read_only=True)
    new_con = duckdb.connect(new_db_path)
    
    # Check if old DB has data
    try:
        count = old_con.execute("SELECT COUNT(*) FROM race_entries").fetchone()[0]
        print(f"Found {count} race entries in old database")
    except Exception as e:
        print(f"Error reading old database: {e}")
        print("Make sure the old database exists and has the correct schema.")
        return
    
    # Create new schema (import from hydrate_to_duckdb_v2.py or recreate here)
    # For simplicity, we'll use a SQL file or just recreate the schema
    print("Creating new wide-table schema...")
    
    # We'll use INSERT INTO ... SELECT to migrate the data
    # Since the old schema is normalized and new is denormalized,
    # we need to join the tables and flatten
    
    query = """
    INSERT INTO race_results 
    SELECT 
        -- Generate result_id
        CAST(hash(CONCAT(r.track, CAST(r.date AS VARCHAR), r.race_time, h.name)) AS BIGINT) AS result_id,
        
        -- Race context
        r.date AS race_date,
        r.track,
        r.race_time,
        r.distance,
        r.going,
        r.class_grade,
        re.class_grade_num,
        NULL AS race_type,  -- Not in old schema
        r.age_range,
        r.prize_money,
        NULL AS prize_money_num,  -- Not in old schema
        r.start AS start_type,
        NULL AS weather,  -- Not in old schema
        NULL AS wind,  -- Not in old schema
        NULL AS rainfall,  -- Not in old schema
        r.draw_advantage,
        
        -- Field composition (need to calculate)
        NULL AS field_size,
        NULL AS field_quality_avg_or,
        NULL AS field_quality_std_or,
        
        -- Runner identity
        h.name AS horse_name,
        re.jockey,
        re.trainer,
        
        -- Runner attributes
        NULL AS age,  -- Not in old schema
        re.weight,
        re.weight_num,
        re.draw,
        re.official_rating,
        re.form,
        NULL AS gear,  -- Not in old schema
        NULL AS gear_raw,  -- Not in old schema
        NULL AS claim,  -- Not in old schema
        
        -- Result
        re.finish_position,
        re.winner,
        NULL AS distance_beaten,  -- Not in old schema
        NULL AS distance_beaten_num,  -- Not in old schema
        NULL AS sp,  -- Not in old schema
        re.sp_decimal,
        re.notes,
        
        -- Sectional data
        re.sectional_times,
        re.sectional_speeds,
        re.sectional_lengths,
        
        -- Sectional features (not in old schema, set to NULL)
        NULL AS sectional_avg_speed,
        NULL AS sectional_max_speed,
        NULL AS sectional_min_speed,
        NULL AS sectional_speed_std,
        NULL AS late_pace,
        NULL AS early_pace,
        NULL AS late_vs_early_pace,
        NULL AS overall_avg_speed,
        
        -- Temporal features
        re.days_since_last_run,
        NULL AS layoff_bucket,
        NULL AS first_run_after_60_layoff,
        
        -- Form features (not in old schema)
        NULL AS form_sum1,
        NULL AS form_sum2,
        NULL AS form_sum4,
        NULL AS form_sum8,
        NULL AS form_std_dev,
        NULL AS form_weighted_avg,
        NULL AS win_strike_rate_5,
        NULL AS win_strike_rate_10,
        NULL AS win_strike_rate_20,
        NULL AS place_strike_rate_5,
        NULL AS place_strike_rate_10,
        NULL AS best_position_5,
        NULL AS worst_position_5,
        NULL AS percentage_top3_finishes,
        NULL AS avg_finish_position_5,
        NULL AS avg_finish_position_10,
        NULL AS form_trend,
        
        -- Trainer/Jockey form (partial)
        NULL AS trainer_form_14d,
        NULL AS jockey_form_14d,
        NULL AS jockey_trainer_runs_7d,
        NULL AS jockey_trainer_wins_7d,
        NULL AS jockey_trainer_strike_rate_7d,
        NULL AS jockey_trainer_runs_14d,
        NULL AS jockey_trainer_wins_14d,
        NULL AS jockey_trainer_strike_rate_14d,
        NULL AS jockey_trainer_runs_30d,
        NULL AS jockey_trainer_wins_30d,
        NULL AS jockey_trainer_strike_rate_30d,
        NULL AS jockey_trainer_runs_180d,
        NULL AS jockey_trainer_wins_180d,
        NULL AS jockey_trainer_strike_rate_180d,
        
        -- Head-to-head (not in old schema)
        NULL AS head_to_head_beaten,
        NULL AS head_to_head_lost,
        
        -- Class & rating (partial)
        NULL AS class_change,
        NULL AS or_change,
        NULL AS or_vs_race_avg,
        NULL AS or_rank_in_field,
        NULL AS percentage_with_lower_or,
        NULL AS or_trend_5,
        NULL AS or_volatility,
        NULL AS days_since_peak_or,
        NULL AS class_move_frequency,
        
        -- Course/distance/going (partial)
        NULL AS course_winner,
        NULL AS distance_winner,
        NULL AS going_winner,
        NULL AS track_win_rate,
        NULL AS distance_win_rate,
        NULL AS going_win_rate,
        NULL AS avg_position_at_track,
        NULL AS avg_position_at_distance,
        NULL AS avg_position_on_going,
        NULL AS avg_position_in_class,
        NULL AS avg_win_margin,
        NULL AS avg_defeat_margin,
        
        -- Market features (not in old schema)
        NULL AS sp_rank,
        NULL AS is_favorite,
        NULL AS is_second_favorite,
        NULL AS sp_percentile,
        NULL AS sp_vs_race_avg,
        
        -- Draw features (not in old schema)
        NULL AS draw_percentile,
        NULL AS draw_position,
        NULL AS draw_in_top_quartile,
        NULL AS draw_in_bottom_quartile,
        NULL AS draw_vs_winners,
        
        -- Gear features (not in old schema)
        NULL AS gear_change,
        NULL AS first_time_blinkers,
        NULL AS first_time_tongue_tie,
        NULL AS gear_removed,
        NULL AS days_since_gear_change,
        
        -- Weight features (not in old schema)
        NULL AS weight_vs_race_avg,
        NULL AS weight_percentile,
        NULL AS age_vs_optimal_for_distance,
        NULL AS weight_per_age,
        
        -- Running style (not in old schema)
        NULL AS run_style_front_runner,
        NULL AS run_style_hold_up,
        NULL AS run_style_closer,
        NULL AS troubled_trip,
        NULL AS wide_trip,
        NULL AS clear_run,
        
        -- Pace context (not in old schema)
        NULL AS front_runner_count,
        NULL AS closer_count,
        NULL AS pace_advantage,
        
        -- Changes from last run (not in old schema)
        NULL AS jockey_change,
        NULL AS trainer_change
        
    FROM race_entries re
    JOIN races r ON re.race_id = r.race_id
    JOIN horses h ON re.horse_id = h.horse_id
    ORDER BY r.date, r.track, r.race_time, h.name
    """
    
    print("Note: Old schema has limited fields. New features will be NULL.")
    print("For full feature hydration, run hydrate_output.py + hydrate_to_duckdb_v2.py instead.")
    print("\nIf you want to migrate existing data with partial features, uncomment the query execution below.")
    print("Otherwise, it's recommended to re-hydrate from scratch using the new pipeline.")
    
    # Uncomment to actually run the migration:
    # new_con.execute(query)
    # migrated_count = new_con.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
    # print(f"Migrated {migrated_count} race results to new schema")
    
    old_con.close()
    new_con.close()
    
    print("\nMigration script completed (not executed - see comments)")
    print("Recommendation: Re-run full hydration pipeline for complete feature set:")
    print("  1. python hydrate_output.py")
    print("  2. python hydrate_to_duckdb_v2.py")

if __name__ == "__main__":
    if len(sys.argv) >= 3:
        migrate_schema(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        migrate_schema(sys.argv[1])
    else:
        migrate_schema()

