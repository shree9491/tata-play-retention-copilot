import sqlite3
import pandas as pd
from pathlib import Path

# Locate the cleaned datasets
ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"

# Load the three cleaned tables
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

print("SQLITE DATABASE CREATION")
print("-" * 50)
print("SQLite version:", sqlite3.sqlite_version)

# Validate the table relationships
assert subscribers["subscriber_id"].is_unique
assert recharges["recharge_id"].is_unique
assert plans["plan_id"].is_unique

assert subscribers["plan_id"].isin(plans["plan_id"]).all()
assert recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
).all()

# Connect to SQLite and store the cleaned tables
connection = sqlite3.connect(DB_PATH)

try:
    plans.to_sql(
        "plans",
        connection,
        if_exists="replace",
        index=False
    )

    subscribers.to_sql(
        "subscribers",
        connection,
        if_exists="replace",
        index=False
    )

    recharges.to_sql(
        "recharges",
        connection,
        if_exists="replace",
        index=False
    )

    # Create unique indexes for record identifiers
    connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_plan_id
        ON plans(plan_id)
    """)

    connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_subscriber_id
        ON subscribers(subscriber_id)
    """)

    connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_recharge_id
        ON recharges(recharge_id)
    """)

    # Index frequently joined columns
    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_subscriber_plan
        ON subscribers(plan_id)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_recharge_subscriber
        ON recharges(subscriber_id)
    """)

    connection.commit()

    print("\nDatabase table counts:")

    tables = {
        "plans": len(plans),
        "subscribers": len(subscribers),
        "recharges": len(recharges)
    }

    for table_name, expected_count in tables.items():
        count = connection.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]

        print(f"{table_name}: {count}")

        assert count == expected_count

    # Check that missing values are preserved as SQL NULL
    print("\nMissing subscriber values:")

    missing_values = connection.execute("""
        SELECT
            SUM(age IS NULL),
            SUM(payment_mode IS NULL),
            SUM(next_cycle_recharge_inr IS NULL)
        FROM subscribers
    """).fetchone()

    print("Missing age:", missing_values[0])
    print("Missing payment mode:", missing_values[1])
    print("Missing next-cycle recharge:", missing_values[2])

    # Verify database integrity
    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    print("\nDatabase integrity:", integrity)

    assert integrity == "ok"

finally:
    connection.close()

print("\nDatabase saved to:", DB_PATH)
print("Database creation completed successfully.")