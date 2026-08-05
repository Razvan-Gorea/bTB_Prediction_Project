# =============================================================================
# 10_build_duckdb.py
#
# PURPOSE:
#   Build the bTB DuckDB database by ingesting all 9 years of CSV data.
#   Run this ONCE. After it finishes, the database file (btb.duckdb) contains
#   everything — all years, all tables, all pre-built views.
#
# WHAT IT DOES:
#   ┌─────────────────────────────────────────────────────────────────┐
#   │  Step 1  Create schema (5 tables + 4 views/macros)              │
#   │  Step 2  For each year 2016-2024:                               │
#   │            • Load herd_number    → fact_herd_composition        │
#   │            • Load herd_status    → fact_herd_status             │
#   │            • Load animal_test    → fact_herd_test_summary       │
#   │              (aggregated via SQL GROUP BY — never loads 8M rows) │
#   │            • Load animal_move    → fact_herd_movement           │
#   │              (aggregated via SQL GROUP BY — never loads 3M rows) │
#   │  Step 3  Populate dim_herd (master herd list)                   │
#   │  Step 4  Verify row counts                                      │
#   └─────────────────────────────────────────────────────────────────┘
#
# KEY ADVANTAGE:
#   DuckDB reads CSVs using compiled C++ with full parallelism.
#   The GROUP BY aggregation happens INSIDE DuckDB before any data
#   reaches Python — so the 8.7M row animal_test file is reduced to
#   ~110K herd-summary rows in seconds, not minutes.
#
# OUTPUT:
#   btb.duckdb   (single file, typically 200-500 MB for all 9 years)
#
# HOW TO RUN:
#   python3 10_build_duckdb.py
#   Expected time: 5-15 minutes total for all 9 years
#
# =============================================================================

import duckdb
import pandas as pd
import os
from glob import glob

DATA_DIR = "data"
DB_PATH  = "btb.duckdb"

# Remove old database if rebuilding
if os.path.exists(DB_PATH):
    print(f"Removing existing {DB_PATH} to rebuild fresh...")
    os.remove(DB_PATH)

con = duckdb.connect(DB_PATH)

YEARS = list(range(2016, 2025))  # 2016 to 2024 inclusive
# EDA notes:
#   animal_test_2020 is MISSING — step [C] skips 2020 automatically (find_file returns None)
#   animal_move_2019 has 0 herd-to-herd edges — all herd IDs anonymised for that year
#   All other files: columns fully consistent across all years, no schema changes

def find_file(year, keyword):
    """Find the CSV file for a given year and dataset type."""
    for pat in [f"*{keyword}*{year}*.csv", f"*{year}*{keyword}*.csv"]:
        hits = glob(os.path.join(DATA_DIR, pat))
        if hits:
            return hits[0].replace("\\", "/")  # normalise path separators
    return None

# =============================================================================
# STEP 1 — CREATE SCHEMA
# =============================================================================

print("\n" + "="*60)
print("STEP 1: Creating schema")
print("="*60)

con.execute("""
    -- Master herd dimension table
    CREATE TABLE IF NOT EXISTS dim_herd (
        herd_id        VARCHAR PRIMARY KEY,
        first_seen_year INT,
        last_seen_year  INT
    )
""")

con.execute("""
    -- Quarterly herd cattle composition
    -- Source: texp_TB_model_DCU_herd_number_YYYY.csv
    -- One row per (herd, year, quarter)
    CREATE TABLE IF NOT EXISTS fact_herd_composition (
        herd_id               VARCHAR,
        year                  INT,
        quarter               INT,
        cattle_number         INT,
        beef_male_number      INT,
        beef_heifer_number    INT,
        beef_cow_number       INT,
        dairy_male_number     INT,
        dairy_heifer_number   INT,
        dairy_cow_number      INT,
        sheep_total           INT,
        goat_total            INT,
        herd_has_deer         BOOLEAN,
        herd_has_equine       BOOLEAN,
        beef_male_imported    INT,
        beef_male_exported    INT,
        beef_heifer_imported  INT,
        beef_heifer_exported  INT,
        beef_cow_imported     INT,
        beef_cow_exported     INT,
        dairy_male_imported   INT,
        dairy_male_exported   INT,
        dairy_heifer_imported INT,
        dairy_heifer_exported INT,
        dairy_cow_imported    INT,
        dairy_cow_exported    INT,
        PRIMARY KEY (herd_id, year, quarter)
    )
""")

con.execute("""
    -- Herd TB status records (multiple rows per herd per year)
    -- Source: texp_TB_model_DCU_herd_status_YYYY.csv
    CREATE TABLE IF NOT EXISTS fact_herd_status (
        herd_id              VARCHAR,
        year                 INT,
        status_group         VARCHAR,
        status               VARCHAR,
        status_group_level   INT,
        date_from            VARCHAR,
        date_to              VARCHAR,
        breakdown_disease    VARCHAR,
        breakdown_test_type  VARCHAR
    )
""")

con.execute("""
    -- Herd-level test summary (aggregated from animal_test)
    -- Source: texp_TB_model_DCU_animal_test_YYYY.csv  (8M rows → ~110K rows)
    -- One row per (herd, year)
    CREATE TABLE IF NOT EXISTS fact_herd_test_summary (
        herd_id             VARCHAR,
        year                INT,
        total_tested        INT,
        total_positive      INT,
        total_inconclusive  INT,
        pct_positive        FLOAT,
        herd_size_at_test   FLOAT,
        PRIMARY KEY (herd_id, year)
    )
""")

con.execute("""
    -- Herd-to-herd movement summary (aggregated from animal_move)
    -- Source: texp_TB_model_DCU_animal_move_YYYY.csv  (3M rows → ~300K rows)
    -- One row per (from_herd, to_herd, year)
    CREATE TABLE IF NOT EXISTS fact_herd_movement (
        from_herd_id  VARCHAR,
        to_herd_id    VARCHAR,
        year          INT,
        animal_count  INT,
        edge_weight   FLOAT,
        PRIMARY KEY (from_herd_id, to_herd_id, year)
    )
""")

print("  Tables created.")

# =============================================================================
# STEP 2 — INGEST ALL YEARS
# =============================================================================

print("\n" + "="*60)
print("STEP 2: Ingesting CSV files (this is the slow part)")
print("="*60)

for year in YEARS:
    print(f"\n  ── Year {year} ──────────────────────────────────────────")

    # ── A: herd_number → fact_herd_composition ──────────────────────────────
    # Use pandas for this file — it's small (~440K rows) and pandas handles
    # column aliasing cleanly. DuckDB speed is saved for the multi-million row files.
    path = find_file(year, "herd_number")
    if path:
        print(f"    [A] herd_number ...", end=" ", flush=True)
        hn = pd.read_csv(path)
        # Normalise column names to lowercase to avoid case issues
        hn.columns = [c.lower() for c in hn.columns]
        hn = hn.rename(columns={'business_ref_id': 'herd_id',
                                 'summary_year':    'year',
                                 'summary_quarter': 'quarter'})
        for col in ['herd_has_deer', 'herd_has_equine']:
            if col in hn.columns:
                hn[col] = (hn[col] == 'Y')
        # Keep only columns that exist in our table schema
        table_cols = ['herd_id', 'year', 'quarter', 'cattle_number',
                      'beef_male_number', 'beef_heifer_number', 'beef_cow_number',
                      'dairy_male_number', 'dairy_heifer_number', 'dairy_cow_number',
                      'sheep_total', 'goat_total', 'herd_has_deer', 'herd_has_equine',
                      'beef_male_imported', 'beef_male_exported',
                      'beef_heifer_imported', 'beef_heifer_exported',
                      'beef_cow_imported', 'beef_cow_exported',
                      'dairy_male_imported', 'dairy_male_exported',
                      'dairy_heifer_imported', 'dairy_heifer_exported',
                      'dairy_cow_imported', 'dairy_cow_exported']
        # Add any missing table columns as 0 so the DataFrame always has all 26 columns
        for col in table_cols:
            if col not in hn.columns:
                hn[col] = 0
        hn = hn[table_cols].fillna(0)   # reorder to match table exactly
        # Insert using explicit column list to avoid column count mismatch
        cols_str = ', '.join(table_cols)
        con.execute(f"INSERT OR IGNORE INTO fact_herd_composition ({cols_str}) SELECT {cols_str} FROM hn")
        n = con.execute(f"SELECT COUNT(*) FROM fact_herd_composition WHERE year={year}").fetchone()[0]
        del hn
        print(f"  {n:,} rows")
    else:
        print(f"    [A] SKIP — herd_number file not found for {year}")

    # ── B: herd_status → fact_herd_status ───────────────────────────────────
    # Also small (~450K rows) — use pandas for clean column mapping
    path = find_file(year, "herd_status")
    if path:
        print(f"    [B] herd_status  ...", end=" ", flush=True)
        hs = pd.read_csv(path, low_memory=False)
        hs.columns = [c.lower() for c in hs.columns]
        hs = hs.rename(columns={
            'business_ref_id':          'herd_id',
            'status_year':              'year',
            'status_group':             'status_group',
            'status':                   'status',
            'status_group_level':       'status_group_level',
            'date_status_effective_frm': 'date_from',
            'date_status_effective_to':  'date_to',
            'breakdown_disease_type':   'breakdown_disease',
            'breakdown_test_type':      'breakdown_test_type',
        })
        keep = ['herd_id', 'year', 'status_group', 'status', 'status_group_level',
                'date_from', 'date_to', 'breakdown_disease', 'breakdown_test_type']
        hs = hs[[c for c in keep if c in hs.columns]]
        con.execute("INSERT INTO fact_herd_status SELECT * FROM hs")
        n = con.execute(f"SELECT COUNT(*) FROM fact_herd_status WHERE year={year}").fetchone()[0]
        del hs
        print(f"  {n:,} rows")
    else:
        print(f"    [B] SKIP — herd_status file not found for {year}")

    # ── C: animal_test → fact_herd_test_summary (GROUP BY in SQL) ───────────
    # This is the big file (8.7M rows). DuckDB reads it natively in C++
    # and aggregates it — only ~110K summary rows are returned to Python.
    path = find_file(year, "animal_test")
    if path:
        print(f"    [C] animal_test  ...", end=" ", flush=True)
        con.execute(f"""
            INSERT OR IGNORE INTO fact_herd_test_summary
            SELECT
                BUSINESS_REF_ID                                          AS herd_id,
                TEST_YEAR                                                AS year,
                COUNT(*)                                                 AS total_tested,
                SUM(CASE WHEN TEST_RESULT = 'POSITIVE'
                         THEN 1 ELSE 0 END)                             AS total_positive,
                SUM(CASE WHEN TEST_RESULT LIKE '%INCONCLUSIVE%'
                         THEN 1 ELSE 0 END)                             AS total_inconclusive,
                AVG(CASE WHEN TEST_RESULT = 'POSITIVE'
                         THEN 1.0 ELSE 0.0 END)                        AS pct_positive,
                AVG(TRY_CAST(HERD_SIZE_YEAR AS FLOAT))                 AS herd_size_at_test
            FROM read_csv_auto('{path}', sample_size=-1)
            WHERE BUSINESS_REF_ID IS NOT NULL
            GROUP BY BUSINESS_REF_ID, TEST_YEAR
        """)
        n = con.execute(f"SELECT COUNT(*) FROM fact_herd_test_summary WHERE year={year}").fetchone()[0]
        print(f"  {n:,} rows  (aggregated from millions)")
    else:
        print(f"    [C] SKIP — animal_test file not found for {year}")

    # ── D: animal_move → fact_herd_movement (GROUP BY in SQL) ───────────────
    # Same approach — 3.1M rows aggregated to ~300K (source, dest) pairs.
    path = find_file(year, "animal_move")
    if path:
        print(f"    [D] animal_move  ...", end=" ", flush=True)
        # First insert raw aggregated counts (edge_weight computed after)
        con.execute(f"""
            INSERT OR IGNORE INTO fact_herd_movement
            SELECT
                MOVED_FROM_BUSINESS_REF_ID AS from_herd_id,
                MOVED_TO_BUSINESS_REF_ID   AS to_herd_id,
                MOVE_YEAR                  AS year,
                COUNT(*)                   AS animal_count,
                0.0                        AS edge_weight   -- filled below
            FROM read_csv_auto('{path}', sample_size=-1)
            WHERE MOVED_FROM_BUSINESS_REF_ID IS NOT NULL
              AND MOVED_TO_BUSINESS_REF_ID   IS NOT NULL
              AND MOVE_IS_IMPORT = 'N'
              AND MOVE_IS_EXPORT = 'N'
              AND MOVED_FROM_BUSINESS_REF_ID != MOVED_TO_BUSINESS_REF_ID
              AND MOVE_YEAR = {year}
            GROUP BY MOVED_FROM_BUSINESS_REF_ID, MOVED_TO_BUSINESS_REF_ID, MOVE_YEAR
        """)
        # Normalise edge weights for this year (min-max to [0,1])
        con.execute(f"""
            UPDATE fact_herd_movement
            SET edge_weight = animal_count::FLOAT / (
                SELECT MAX(animal_count) FROM fact_herd_movement WHERE year = {year}
            )
            WHERE year = {year}
        """)
        n = con.execute(f"SELECT COUNT(*) FROM fact_herd_movement WHERE year={year}").fetchone()[0]
        print(f"  {n:,} edges")
    else:
        print(f"    [D] SKIP — animal_move file not found for {year}")

# ── Special case: synthetic edges for 2019 ────────────────────────────────────
# animal_move_2019 has all herd IDs anonymised (0 real h2h edges).
# We use the intersection of 2018 and 2020 edges as a proxy — stable trading
# relationships that existed in both surrounding years almost certainly existed
# in 2019 too. This is temporal interpolation (standard missing-data approach).
print("\n  ── Synthetic edges for 2019 (2018 ∩ 2020 intersection) ──────────")
synthetic_path = "processed/synthetic_edges_2019.csv"
if os.path.exists(synthetic_path):
    synth = pd.read_csv(synthetic_path)
    # normalise edge weight
    max_count = synth['animal_count'].max()
    synth['edge_weight'] = synth['animal_count'] / max_count
    synth = synth.rename(columns={'source': 'from_herd_id', 'destination': 'to_herd_id'})
    synth['year'] = 2019
    synth = synth[['from_herd_id', 'to_herd_id', 'year', 'animal_count', 'edge_weight']]
    con.execute("INSERT OR IGNORE INTO fact_herd_movement SELECT * FROM synth")
    n = con.execute("SELECT COUNT(*) FROM fact_herd_movement WHERE year=2019").fetchone()[0]
    print(f"    Synthetic 2019 edges loaded: {n:,}")
    print(f"    (Run EDA_bTB_Dataset.ipynb first to generate synthetic_edges_2019.csv)")
else:
    print(f"    SKIP — {synthetic_path} not found.")
    print(f"    Run EDA_bTB_Dataset.ipynb cell 6 to generate it, then re-run this script.")

# =============================================================================
# STEP 3 — POPULATE dim_herd
# =============================================================================

print("\n" + "="*60)
print("STEP 3: Building master herd list (dim_herd)")
print("="*60)

con.execute("""
    INSERT INTO dim_herd
    SELECT
        herd_id,
        MIN(year) AS first_seen_year,
        MAX(year) AS last_seen_year
    FROM (
        SELECT herd_id, year FROM fact_herd_composition
        UNION ALL
        SELECT herd_id, year FROM fact_herd_status
        UNION ALL
        SELECT herd_id, year FROM fact_herd_test_summary
    ) t
    GROUP BY herd_id
    ON CONFLICT (herd_id) DO UPDATE SET
        first_seen_year = LEAST(excluded.first_seen_year, dim_herd.first_seen_year),
        last_seen_year  = GREATEST(excluded.last_seen_year, dim_herd.last_seen_year)
""")

n_herds = con.execute("SELECT COUNT(*) FROM dim_herd").fetchone()[0]
print(f"  Total unique herds across all years: {n_herds:,}")

# =============================================================================
# STEP 4 — CREATE VIEWS (reusable queries for GNN preprocessing)
# =============================================================================

print("\n" + "="*60)
print("STEP 4: Creating views and macros")
print("="*60)

# ── Node features view (one year) ────────────────────────────────────────────
# Joins composition (averaged over quarters) + status + test history
con.execute("""
    CREATE OR REPLACE MACRO vw_node_features(feat_year) AS TABLE
    SELECT
        c.herd_id,
        -- Herd size
        AVG(c.cattle_number)         AS cattle_number,
        -- Beef composition
        AVG(c.beef_male_number)      AS beef_male_number,
        AVG(c.beef_heifer_number)    AS beef_heifer_number,
        AVG(c.beef_cow_number)       AS beef_cow_number,
        -- Dairy composition
        AVG(c.dairy_male_number)     AS dairy_male_number,
        AVG(c.dairy_heifer_number)   AS dairy_heifer_number,
        AVG(c.dairy_cow_number)      AS dairy_cow_number,
        -- Other livestock
        AVG(c.sheep_total)           AS sheep_total,
        AVG(c.goat_total)            AS goat_total,
        MAX(c.herd_has_deer::INT)    AS herd_has_deer,
        MAX(c.herd_has_equine::INT)  AS herd_has_equine,
        -- Import/export activity
        SUM(c.beef_male_imported + c.beef_heifer_imported + c.beef_cow_imported +
            c.dairy_male_imported + c.dairy_heifer_imported + c.dairy_cow_imported)
                                     AS total_imported,
        SUM(c.beef_male_exported + c.beef_heifer_exported + c.beef_cow_exported +
            c.dairy_male_exported + c.dairy_heifer_exported + c.dairy_cow_exported)
                                     AS total_exported,
        -- Engineered: beef/dairy ratio
        CASE WHEN AVG(c.cattle_number) > 0
             THEN AVG(c.beef_male_number + c.beef_heifer_number + c.beef_cow_number)
                  / AVG(c.cattle_number) ELSE 0 END AS feat_pct_beef,
        CASE WHEN AVG(c.cattle_number) > 0
             THEN AVG(c.dairy_male_number + c.dairy_heifer_number + c.dairy_cow_number)
                  / AVG(c.cattle_number) ELSE 0 END AS feat_pct_dairy,
        -- Historical TB status (from same year — these are FEATURES, not labels)
        MAX(CASE WHEN s.status_group = 'TB_BREAKDOWN' THEN 1 ELSE 0 END)
                                     AS feat_prev_breakdown,
        MAX(CASE WHEN s.status_group = 'TB_RISK'      THEN 1 ELSE 0 END)
                                     AS feat_prev_risk,
        -- Test history
        COALESCE(t.total_tested,        0)    AS total_tested,
        COALESCE(t.total_positive,      0)    AS total_positive,
        COALESCE(t.total_inconclusive,  0)    AS total_inconclusive,
        COALESCE(t.pct_positive,        0.0)  AS feat_pct_positive,
        COALESCE(t.herd_size_at_test,   0.0)  AS herd_size_at_test
    FROM fact_herd_composition c
    LEFT JOIN fact_herd_status       s ON c.herd_id = s.herd_id AND s.year = feat_year
    LEFT JOIN fact_herd_test_summary t ON c.herd_id = t.herd_id AND t.year = feat_year
    WHERE c.year = feat_year
    GROUP BY c.herd_id, t.total_tested, t.total_positive,
             t.total_inconclusive, t.pct_positive, t.herd_size_at_test
""")
print("  Created: vw_node_features(feat_year)")

# ── Labels view (one year) ───────────────────────────────────────────────────
con.execute("""
    CREATE OR REPLACE MACRO vw_labels(lbl_year) AS TABLE
    SELECT
        herd_id,
        MAX(CASE WHEN status_group = 'TB_BREAKDOWN' THEN 1 ELSE 0 END) AS label
    FROM fact_herd_status
    WHERE year = lbl_year
    GROUP BY herd_id
""")
print("  Created: vw_labels(lbl_year)")

# ── Edges view (one year) ────────────────────────────────────────────────────
con.execute("""
    CREATE OR REPLACE MACRO vw_edges(feat_year) AS TABLE
    SELECT
        from_herd_id  AS source,
        to_herd_id    AS destination,
        animal_count,
        edge_weight
    FROM fact_herd_movement
    WHERE year = feat_year
      AND from_herd_id IS NOT NULL
      AND to_herd_id   IS NOT NULL
""")
print("  Created: vw_edges(feat_year)")

# ── GNN-ready view: features + labels in one shot ────────────────────────────
con.execute("""
    CREATE OR REPLACE MACRO vw_gnn_ready(feat_year, lbl_year) AS TABLE
    SELECT
        f.*,
        COALESCE(l.label, 0) AS label
    FROM vw_node_features(feat_year) f
    LEFT JOIN vw_labels(lbl_year) l USING (herd_id)
""")
print("  Created: vw_gnn_ready(feat_year, lbl_year)")

# =============================================================================
# STEP 5 — VERIFY
# =============================================================================

print("\n" + "="*60)
print("STEP 5: Row counts per table")
print("="*60)

tables = ['dim_herd', 'fact_herd_composition', 'fact_herd_status',
          'fact_herd_test_summary', 'fact_herd_movement']
for t in tables:
    n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print(f"  {t:<30} {n:>12,} rows")

print("\nPer-year breakdown (fact_herd_status):")
rows = con.execute("""
    SELECT year, COUNT(DISTINCT herd_id) as herds, COUNT(*) as records
    FROM fact_herd_status GROUP BY year ORDER BY year
""").fetchall()
print(f"  {'Year':>6}  {'Unique Herds':>13}  {'Status Records':>15}")
print(f"  {'─'*40}")
for yr, herds, recs in rows:
    print(f"  {yr:>6}  {herds:>13,}  {recs:>15,}")

# DB file size
size_mb = os.path.getsize(DB_PATH) / (1024**2)
print(f"\nDatabase file: {DB_PATH}  ({size_mb:.0f} MB)")
print("\nDone! Run python3 11_fast_preprocess.py next.")

con.close()
