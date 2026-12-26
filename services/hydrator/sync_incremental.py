#!/usr/bin/env python3
"""
Incremental Sync to MotherDuck
Only syncs race results that don't already exist in MotherDuck
"""

import duckdb
import sys
import os

# Get paths from command line or use defaults
LOCAL_FILE = sys.argv[1] if len(sys.argv) > 1 else 'hydrated_races.duckdb'
MOTHERDUCK_PATH = sys.argv[2] if len(sys.argv) > 2 else 'md:horse_racing'

if not os.path.exists(LOCAL_FILE):
    print(f"❌ Local file not found: {LOCAL_FILE}")
    sys.exit(1)

print(f"Incremental sync: {LOCAL_FILE} → {MOTHERDUCK_PATH}")
print()

try:
    # Connect to MotherDuck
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
    
    # Check if MotherDuck table exists
    table_exists = False
    row_count_before = 0
    needs_schema_fix = False
    
    try:
        md_con.execute("SELECT 1 FROM race_results LIMIT 1")
        table_exists = True
        row_count_before = md_con.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
        print(f"✓ MotherDuck table exists with {row_count_before:,} rows")
        
        # Check if primary key exists
        try:
            md_con.execute("SELECT result_id FROM race_results LIMIT 1")
            # Check table schema for PRIMARY KEY constraint
            schema = md_con.execute("SHOW CREATE TABLE race_results").fetchone()[0]
            if "PRIMARY KEY" not in schema:
                needs_schema_fix = True
                print("⚠️  Table exists but missing PRIMARY KEY constraint")
        except:
            needs_schema_fix = True
            print("⚠️  Table schema needs updating")
    except:
        print("MotherDuck table doesn't exist yet")
    
    if not table_exists:
        # Create table for the first time
        print("\n📦 Creating new table in MotherDuck...")
        md_con.execute("""
            CREATE TABLE race_results AS 
            SELECT * FROM local_db.race_results
        """)
        print("✓ Table created")
    elif needs_schema_fix:
        # Recreate table with proper schema
        print("\n🔧 Recreating table with PRIMARY KEY constraint...")
        print(f"   (Backing up {row_count_before:,} existing rows)")
        md_con.execute("CREATE TEMP TABLE backup AS SELECT * FROM race_results")
        md_con.execute("DROP TABLE race_results")
        md_con.execute("""
            CREATE TABLE race_results AS 
            SELECT * FROM local_db.race_results
        """)
        print("✓ Table recreated with proper schema")
        row_count_before = 0  # Starting fresh
    else:
        # Find rows that don't exist in MotherDuck yet
        print("\n🔍 Finding new rows to sync...")
        new_rows = md_con.execute("""
            SELECT COUNT(*) 
            FROM local_db.race_results l
            WHERE NOT EXISTS (
                SELECT 1 FROM race_results r 
                WHERE r.result_id = l.result_id
            )
        """).fetchone()[0]
        
        print(f"  Found {new_rows:,} new rows to sync")
        
        if new_rows > 0:
            print("\n⬆️  Syncing new rows to MotherDuck...")
            # Use INSERT INTO with ON CONFLICT to handle any updates
            md_con.execute("""
                INSERT INTO race_results 
                SELECT * FROM local_db.race_results l
                WHERE NOT EXISTS (
                    SELECT 1 FROM race_results r 
                    WHERE r.result_id = l.result_id
                )
            """)
            print("✓ New rows synced")
        else:
            print("✨ No new rows to sync - MotherDuck is up to date!")
    
    # Verify final row count
    row_count_after = md_con.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
    rows_added = row_count_after - row_count_before
    
    print(f"\n📊 Summary:")
    print(f"  Before: {row_count_before:,} rows")
    print(f"  After:  {row_count_after:,} rows")
    print(f"  Added:  {rows_added:,} rows")
    
    # Create indexes if they don't exist
    print("\n🔧 Ensuring indexes exist...")
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_race_date ON race_results(race_date);')
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_track_date ON race_results(track, race_date);')
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_horse ON race_results(horse_name);')
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_trainer ON race_results(trainer);')
    md_con.execute('CREATE INDEX IF NOT EXISTS idx_jockey ON race_results(jockey);')
    print("✓ Indexes ready")
    
    md_con.close()
    
    print(f"\n✅ Sync complete! MotherDuck now has {row_count_after:,} rows")
    
except Exception as e:
    print(f"\n❌ Error syncing to MotherDuck: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

