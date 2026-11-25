import sqlite3
import pandas as pd
from pathlib import Path

# Locate the database, SQL file and cleaned datasets
ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "tataplay.db"
SQL_PATH = ROOT / "sql" / "queries.sql"
CLEAN_DIR = ROOT / "data" / "clean"

# Make sure the database has already been created
if not DB_PATH.exists():
    raise FileNotFoundError(
        "Database not found. Run build_database.py first."
    )

# Read the four SQL queries from the SQL file
sql_text = SQL_PATH.read_text(encoding="utf-8")

queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

assert len(queries) == 4, "Expected exactly four SQL queries"

connection = sqlite3.connect(DB_PATH)

try:
    # Q1: Revenue by plan
    print("\n" + "=" * 75)
    print("Q1 - REVENUE BY SUBSCRIPTION PLAN")
    print("=" * 75)

    q1 = pd.read_sql_query(queries[0], connection)

    print(q1.to_string(index=False))

    print(
        "\nTotal revenue:",
        q1["total_revenue_inr"].sum()
    )

    # Confirm the Premium plan result independently using pandas
    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    recharges = pd.read_csv(
        CLEAN_DIR / "recharges.csv"
    )

    plans = pd.read_csv(
        CLEAN_DIR / "plans.csv"
    )

    successful = recharges.loc[
        recharges["status"] == "success"
    ]

    combined = successful.merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="subscriber_id"
    ).merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id"
    )

    pandas_summary = combined.groupby(
        "plan_name"
    ).agg(
        total_revenue_inr=("amount_inr", "sum"),
        average_recharge_inr=("amount_inr", "mean"),
        subscriber_count=("subscriber_id", "nunique")
    )

    pandas_summary["average_recharge_inr"] = (
        pandas_summary["average_recharge_inr"].round(2)
    )

    premium_pandas = pandas_summary.loc["Premium"]

    premium_sql = q1.set_index(
        "plan_name"
    ).loc["Premium"]

    print("\nPandas verification - Premium plan:")

    print(premium_pandas.to_string())

    assert (
        premium_pandas["total_revenue_inr"]
        == premium_sql["total_revenue_inr"]
    )

    assert (
        premium_pandas["average_recharge_inr"]
        == premium_sql["average_recharge_inr"]
    )

    assert (
        premium_pandas["subscriber_count"]
        == premium_sql["subscriber_count"]
    )

    print("\nPremium plan verification passed.")

    # Q2: Subscribers without successful recharges
    print("\n" + "=" * 75)
    print("Q2 - SUBSCRIBERS WITHOUT SUCCESSFUL RECHARGES")
    print("=" * 75)

    q2 = pd.read_sql_query(queries[1], connection)

    print("Subscribers without successful recharges:", len(q2))

    zero_tenure = (
        q2["tenure_months"] == 0
    ).sum()

    print("Subscribers with zero tenure:", zero_tenure)

    print("\nFirst five matching subscribers:")

    print(q2.head().to_string(index=False))

    # Q3: Ranking subscribers within each city
    print("\n" + "=" * 75)
    print("Q3 - SUBSCRIBER RANKING BY CITY")
    print("=" * 75)

    q3 = pd.read_sql_query(queries[2], connection)

    rank_counts = (
        q3.loc[q3["spending_rank"] == 1]
        .groupby("city")
        .size()
        .rename("rank_1_count")
    )

    dense_rank_counts = (
        q3.loc[q3["dense_rank"] == 1]
        .groupby("city")
        .size()
        .rename("dense_rank_1_count")
    )

    row_number_counts = (
        q3.loc[q3["row_number"] == 1]
        .groupby("city")
        .size()
        .rename("row_number_1_count")
    )

    city_summary = pd.concat(
        [
            rank_counts,
            dense_rank_counts,
            row_number_counts
        ],
        axis=1
    )

    print("\nTop spender counts by city:")

    print(city_summary.to_string())

    print("\nFirst four ranked subscribers in Kolkata:")

    kolkata_top = q3.loc[
        q3["city"] == "Kolkata"
    ].head(4)

    print(kolkata_top.to_string(index=False))

    # Q4: Running recharge total
    print("\n" + "=" * 75)
    print("Q4 - RUNNING TOTAL FOR TP00010")
    print("=" * 75)

    q4 = pd.read_sql_query(queries[3], connection)

    print(q4.to_string(index=False))

    print("\nNumber of successful recharges:", len(q4))

    if not q4.empty:
        print(
            "Final running total:",
            q4["running_total_inr"].iloc[-1]
        )

finally:
    connection.close()

print("\nAll four SQL queries executed successfully.")