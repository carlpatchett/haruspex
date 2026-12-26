#!/usr/bin/env python3
"""
Sync a local DuckDB file to MotherDuck
Usage: python3 sync_to_motherduck.py [local_file] [motherduck_path]
"""

import duckdb
import sys
import os

# Get paths from command line or use defaults
LOCAL_FILE = sys.argv[1] if len(sys.argv) > 1 else 'temp_hydrated_v2.duckdb'
MOTHERDUCK_PATH = sys.argv[2] if len(sys.argv) > 2 else 'md:horse_racing'

if not os.path.exists(LOCAL_FILE):
    print(f"❌ Local file not found: {LOCAL_FILE}")
    sys.exit(1)

print(f"Syncing: {LOCAL_FILE} → {MOTHERDUCK_PATH}")
print("This will prompt for MotherDuck authentication if needed...")
print()

try:
    # Connect to MotherDuck (will prompt for auth)
    print("Connecting to MotherDuck...")
    md_con = duckdb.connect(MOTHERDUCK_PATH)
    print("✓ Connected to MotherDuck")
    
    # Attach local database
    print(f"\nAttaching local database: {LOCAL_FILE}")
    md_con.execute(f"ATTACH '{LOCAL_FILE}' AS local_db")
    print("✓ Attached local database")
    
    # Check local table
    row_count_local = md_con.execute("SELECT COUNT(*) FROM local_db.race_results").fetchone()[0]
    print(f"✓ Local database has {row_count_local:,} rows")
    
    # Check if table exists in MotherDuck
    table_exists = False
    try:
        md_con.execute("SELECT 1 FROM race_results LIMIT 1")
        table_exists = True
        row_count_before = md_con.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
        print(f"✓ MotherDuck table exists with {row_count_before:,} rows")
    except:
        print("MotherDuck table doesn't exist yet")
        pass
    
    if not table_exists:
        # Table doesn't exist - create it from scratch
        print("\nCreating new table in MotherDuck... (this may take a few minutes)")
        md_con.execute("""
            CREATE TABLE race_results AS 
            SELECT * FROM local_db.race_results
        """)
        print("✓ Table created in MotherDuck")
    else:
        # Table exists - merge new data using INSERT OR REPLACE
        print("\nMerging data into existing MotherDuck table... (this may take a few minutes)")
        md_con.execute("""
            INSERT OR REPLACE INTO race_results 
            SELECT * FROM local_db.race_results
        """)
        print("✓ Data merged into MotherDuck")
    print("✓ Table copied to MotherDuck")
    
    # Verify row count
    row_count_md = md_con.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
    print(f"✓ MotherDuck now has {row_count_md:,} rows")
    
    if row_count_local != row_count_md:
        print(f"⚠️  Warning: Row count mismatch! Local: {row_count_local}, MotherDuck: {row_count_md}")
    
    # Create indexes
    print("\nCreating indexes on MotherDuck...")
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_race_date ON race_results(race_date);')
    print("  ✓ idx_race_date")
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_track_date ON race_results(track, race_date);')
    print("  ✓ idx_track_date")
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_horse ON race_results(horse_name);')
    print("  ✓ idx_horse")
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_trainer ON race_results(trainer);')
    print("  ✓ idx_trainer")
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_jockey ON race_results(jockey);')
    print("  ✓ idx_jockey")
    
    md_con.close()
    
    print(f"\n✅ Successfully synced {row_count_md:,} rows to {MOTHERDUCK_PATH}")
    print("\nYou can now query from MotherDuck:")
    print(f"  python3 -c \"import duckdb; con = duckdb.connect('{MOTHERDUCK_PATH}'); print(con.execute('SELECT COUNT(*) FROM race_results').fetchone())\"")
    
except Exception as e:
    print(f"\n❌ Error syncing to MotherDuck: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

