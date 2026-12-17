"""
Step 03: Build the customer feature table (thesis Section 2.2, Data Preprocessing).

WHAT THIS STEP DOES
  Steps 01 and 02 only LOOKED at the data. This step produces the table that every model in the
  next steps will use: ONE ROW PER EXPERIMENT CUSTOMER (200,039 rows) with
    - the experiment columns:  client_id, treatment_flg, target
    - customer variables:      age, gender, card_issue_days
    - purchase-history variables built from the 45.8 million purchase rows (RFM = Recency,
      Frequency, Monetary value, plus a few diversity measures)

TWO THINGS TO KNOW ABOUT THE PURCHASES TABLE (found in step 02)
  1. One row is one PRODUCT LINE of a receipt. Rows of the same receipt (transaction_id) repeat the
     receipt total `purchase_sum`. If we summed purchase_sum over the rows, every receipt would be
     counted once per product. So we first collapse the rows to ONE ROW PER RECEIPT, and only then
     compute customer variables.
  2. The date of the communication is not documented. The X5 documentation says the table is the
     history BEFORE the communication, so we treat the whole table as history. "Today" is therefore
     the date of the last purchase in the table (the reference date), and "recency" is counted back
     from it.

WHAT IS NOT USED
  first_redeem_date is not a feature: step 01 showed it is the only variable that (weakly) predicts
  who received the communication, and it may be recorded after the communication.

HOW TO RUN (from the repository root, after steps 01 and 02 worked):
    python scripts/03_build_features.py
  It takes a few minutes. Output: data/features.csv.gz (git ignores data/).
"""

import os

import duckdb

PURCHASES_FILE = "data/purchases.csv.gz"
TRAIN_FILE = "data/uplift_train.csv.gz"
CLIENTS_FILE = "data/clients.csv.gz"
OUTPUT_FILE = "data/features.csv.gz"

# Columns that this script needs in the purchases table. If one is missing the script stops and
# prints the real column names, so the names below can be corrected.
NEEDED_PURCHASE_COLUMNS = ["client_id", "transaction_id", "transaction_datetime", "purchase_sum", "store_id", "product_id"]

for path in (PURCHASES_FILE, TRAIN_FILE, CLIENTS_FILE):
    if not os.path.exists(path):
        raise SystemExit(f"File not found: {path}  (see 'HOW TO RUN' at the top of this file)")

con = duckdb.connect()

# client_id is read as text in all three files so that they can be joined safely.
con.execute(f"CREATE VIEW purchases AS SELECT * FROM read_csv_auto('{PURCHASES_FILE}', types={{'client_id': 'VARCHAR'}})")
con.execute(f"CREATE VIEW train AS SELECT * FROM read_csv_auto('{TRAIN_FILE}', types={{'client_id': 'VARCHAR'}})")
con.execute(f"CREATE VIEW clients AS SELECT * FROM read_csv_auto('{CLIENTS_FILE}', types={{'client_id': 'VARCHAR'}})")

found = [row[0] for row in con.execute("DESCRIBE purchases").fetchall()]
missing = [c for c in NEEDED_PURCHASE_COLUMNS if c not in found]
if missing:
    raise SystemExit(f"These columns are not in the purchases table: {missing}. Columns found: {found}")

# ----------------------------------------------------------------------------------------
# 1. Reference date
# ----------------------------------------------------------------------------------------
# HOW TO READ: this is the "today" from which recency and the 30/60/90-day windows are counted.
# It should be the end of the period reported in step 02 (about 18 March 2019).
reference_date = con.execute("SELECT CAST(max(CAST(transaction_datetime AS TIMESTAMP)) AS DATE) FROM purchases").fetchone()[0]
print("=== 1. Reference date (date of the last purchase in the table) ===")
print(reference_date)

# ----------------------------------------------------------------------------------------
# 2. Collapse product lines to receipts (only for experiment customers)
# ----------------------------------------------------------------------------------------
# One row per (customer, receipt). purchase_sum is repeated on every line of a receipt, so max()
# takes it once. product_lines = how many product lines the receipt has.
print("\n=== 2. Building the receipt table (this is the slow step) ===")
con.execute(f"""
    CREATE TABLE receipts AS
    SELECT client_id,
           transaction_id,
           CAST(min(CAST(transaction_datetime AS TIMESTAMP)) AS DATE) AS receipt_date,
           max(purchase_sum) AS receipt_sum,
           count(*) AS product_lines,
           max(store_id) AS store_id
    FROM purchases
    WHERE client_id IN (SELECT client_id FROM train)
    GROUP BY client_id, transaction_id
""")
n_receipts = con.execute("SELECT count(*) FROM receipts").fetchone()[0]
print(f"Receipts of the experiment customers: {n_receipts:,}")

# ----------------------------------------------------------------------------------------
# 3. Purchase-history variables per customer (RFM and diversity)
# ----------------------------------------------------------------------------------------
# recency_days          days since the last receipt (small = bought recently)
# n_receipts            frequency: number of receipts in the whole history
# n_receipts_30/60/90d  frequency inside the last 30 / 60 / 90 days before the reference date
# total_spend           monetary value: sum of receipt totals;  avg_spend = mean receipt total
# spend_90d             spending in the last 90 days (0 if the customer bought nothing then)
# days_between_receipts average gap between receipts; EMPTY for customers with a single receipt
#                       (a gap needs two receipts), which is why missing values are handled later
# n_distinct_stores / n_distinct_products   how many different stores / products the customer used
# avg_product_lines     average number of product lines on a receipt (basket size)
print("\n=== 3. Building customer variables ===")
con.execute(f"""
    CREATE TABLE history AS
    WITH dated AS (
        SELECT *, date_diff('day', receipt_date, DATE '{reference_date}') AS days_before
        FROM receipts
    )
    SELECT client_id,
           min(days_before) AS recency_days,
           max(days_before) AS history_days,
           count(*) AS n_receipts,
           count(*) FILTER (WHERE days_before < 30) AS n_receipts_30d,
           count(*) FILTER (WHERE days_before < 60) AS n_receipts_60d,
           count(*) FILTER (WHERE days_before < 90) AS n_receipts_90d,
           sum(receipt_sum) AS total_spend,
           avg(receipt_sum) AS avg_spend,
           coalesce(sum(receipt_sum) FILTER (WHERE days_before < 90), 0) AS spend_90d,
           (max(days_before) - min(days_before)) / nullif(count(*) - 1, 0) AS days_between_receipts,
           count(DISTINCT store_id) AS n_distinct_stores,
           avg(product_lines) AS avg_product_lines
    FROM dated
    GROUP BY client_id
""")

con.execute("""
    CREATE TABLE diversity AS
    SELECT client_id, count(DISTINCT product_id) AS n_distinct_products
    FROM purchases
    WHERE client_id IN (SELECT client_id FROM train)
    GROUP BY client_id
""")

# ----------------------------------------------------------------------------------------
# 4. Join everything: one row per experiment customer
# ----------------------------------------------------------------------------------------
# age: values outside 18-90 are data errors and become empty (missing), as in step 01.
# gender: F, M or U (unknown); a missing gender is also treated as U.
# card_issue_days: days between 1 January 2017 and the day the loyalty card was issued.
con.execute("""
    CREATE TABLE features AS
    SELECT t.client_id,
           t.treatment_flg,
           t.target,
           CASE WHEN c.age BETWEEN 18 AND 90 THEN c.age END AS age,
           coalesce(c.gender, 'U') AS gender,
           date_diff('day', DATE '2017-01-01', CAST(CAST(c.first_issue_date AS TIMESTAMP) AS DATE)) AS card_issue_days,
           h.recency_days, h.history_days, h.n_receipts, h.n_receipts_30d, h.n_receipts_60d, h.n_receipts_90d,
           h.total_spend, h.avg_spend, h.spend_90d, h.days_between_receipts,
           h.n_distinct_stores, d.n_distinct_products, h.avg_product_lines
    FROM train t
    LEFT JOIN clients c ON t.client_id = c.client_id
    LEFT JOIN history h ON t.client_id = h.client_id
    LEFT JOIN diversity d ON t.client_id = d.client_id
""")

# ----------------------------------------------------------------------------------------
# 5. Checks before saving
# ----------------------------------------------------------------------------------------
# 5a. One row per customer.
# HOW TO READ: rows and distinct customers must both be 200,039. If rows is larger, a join
# duplicated customers and every later result would be wrong.
print("\n=== 5a. Rows and distinct customers ===")
rows, customers = con.execute("SELECT count(*), count(DISTINCT client_id) FROM features").fetchone()
print(f"rows = {rows:,}   distinct customers = {customers:,}")
if rows != customers:
    raise SystemExit("Some customers appear more than once: check the joins before using this table.")

# 5b. Missing values.
# HOW TO READ: age is missing for about 1.6% (invalid ages). days_between_receipts is missing for
# customers with a single receipt. Any other column with missing values means the customer has no
# purchase history in the table. A large share of missing values makes a poor feature.
print("\n=== 5b. Share of missing values per column (%) ===")
frame = con.execute("SELECT * FROM features").fetchdf()
missing_share = (frame.isna().mean() * 100).round(2)
print(missing_share[missing_share > 0].to_string() if (missing_share > 0).any() else "no missing values")

# 5c. Summary of the numerical columns.
# HOW TO READ: look for impossible values (negative recency, spending of zero for everybody) and
# for very large maxima, which can be data errors or very big customers.
print("\n=== 5c. Summary of the numerical columns ===")
print(frame.drop(columns=["client_id", "gender"]).describe().T.round(2).to_string())
print("\nGender counts:")
print(frame["gender"].value_counts().to_string())

# ----------------------------------------------------------------------------------------
# 6. Save
# ----------------------------------------------------------------------------------------
con.execute(f"COPY features TO '{OUTPUT_FILE}' (FORMAT CSV, HEADER, COMPRESSION gzip)")
print(f"\nSaved {rows:,} rows and {frame.shape[1]} columns to {OUTPUT_FILE}")
