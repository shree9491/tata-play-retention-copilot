import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Locate the cleaned datasets
ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")
RANDOM_STATE = 42

# Numeric features available at prediction time
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

# Categorical features available at prediction time
CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "churned"

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]


def build_modelling_table():
    """Build subscriber-level features as of the snapshot date."""

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    recharges = pd.read_csv(
        CLEAN_DIR / "recharges.csv",
        parse_dates=["recharge_date"]
    )

    # Keep transactions within the six-month observation period
    history = recharges.loc[
        recharges["recharge_date"].between(
            WINDOW_START, SNAPSHOT_DATE
        )
    ].copy()

    # Separate successful and failed recharge transactions
    successful = history.loc[
        history["status"] == "success"
    ]

    failed = history.loc[
        history["status"] == "failed"
    ]

    # Count successful recharges per subscriber
    success_counts = successful.groupby(
        "subscriber_id"
    ).size()

    # Count failed recharges per subscriber
    failed_counts = failed.groupby(
        "subscriber_id"
    ).size()

    # Find each subscriber's most recent successful recharge
    last_success = successful.groupby(
        "subscriber_id"
    )["recharge_date"].max()

    # Join recharge features to the subscriber table
    modelling = subscribers.copy()

    modelling["n_success_6m"] = (
        modelling["subscriber_id"]
        .map(success_counts)
        .fillna(0)
        .astype(int)
    )

    modelling["n_failed_6m"] = (
        modelling["subscriber_id"]
        .map(failed_counts)
        .fillna(0)
        .astype(int)
    )

    # Recency stays missing if no successful recharge exists
    last_success_dates = modelling[
        "subscriber_id"
    ].map(last_success)

    modelling["recency_days"] = (
        SNAPSHOT_DATE - last_success_dates
    ).dt.days

    # Validate the modelling table
    assert len(modelling) == len(subscribers)
    assert modelling["subscriber_id"].is_unique

    assert len(NUMERIC_FEATURES) == 12
    assert len(CATEGORICAL_FEATURES) == 4

    assert not set(FEATURES).intersection(LEAKAGE_COLUMNS)
    assert TARGET not in FEATURES
    assert "subscriber_id" not in FEATURES

    assert modelling["n_success_6m"].sum() == len(successful)
    assert modelling["n_failed_6m"].sum() == len(failed)

    assert (
        modelling["recency_days"].isna()
        == modelling["n_success_6m"].eq(0)
    ).all()

    return modelling


def split_modelling_table(modelling):
    """Create reproducible stratified train, validation and test sets."""

    # First hold out 20% as the test set
    train_val, test = train_test_split(
        modelling,
        test_size=0.2,
        stratify=modelling[TARGET],
        random_state=RANDOM_STATE
    )

    # Split the remaining 80% into training and validation
    train, validation = train_test_split(
        train_val,
        test_size=0.25,
        stratify=train_val[TARGET],
        random_state=RANDOM_STATE
    )

    # Confirm that the same subscriber never appears in two sets
    train_ids = set(train["subscriber_id"])
    validation_ids = set(validation["subscriber_id"])
    test_ids = set(test["subscriber_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert (
        len(train) + len(validation) + len(test)
        == len(modelling)
    )

    return train, validation, test


def main():

    modelling = build_modelling_table()

    print("=" * 65)
    print("PART B2 - FEATURE ENGINEERING AND DATA SPLITTING")
    print("=" * 65)

    print("\nSnapshot date:", SNAPSHOT_DATE.date())
    print("Observation start:", WINDOW_START.date())

    print("\nModelling table shape:", modelling.shape)
    print("Unique subscribers:",
          modelling["subscriber_id"].nunique())

    print("\nCLASS BALANCE")

    churned = modelling[TARGET].sum()
    retained = len(modelling) - churned

    print("Total subscribers:", len(modelling))
    print("Churned subscribers:", churned)
    print("Retained subscribers:", retained)
    print(f"Churn rate: {churned / len(modelling):.2%}")

    print("\nRECHARGE FEATURE VERIFICATION")

    print("Total successful recharges:",
          modelling["n_success_6m"].sum())

    print("Total failed recharges:",
          modelling["n_failed_6m"].sum())

    print("Missing recency values:",
          modelling["recency_days"].isna().sum())

    print("Missing successful recharge counts:",
          modelling["n_success_6m"].isna().sum())

    print("Missing failed recharge counts:",
          modelling["n_failed_6m"].isna().sum())

    print("\nFirst five subscriber feature records:")

    print(modelling[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ].head().to_string(index=False))

    print("\nMODEL FEATURES")

    print("Numeric features:", len(NUMERIC_FEATURES))

    for feature in NUMERIC_FEATURES:
        print(" -", feature)

    print("\nCategorical features:", len(CATEGORICAL_FEATURES))

    for feature in CATEGORICAL_FEATURES:
        print(" -", feature)

    print("\nTotal legitimate features:", len(FEATURES))

    print("\nLEAKAGE COLUMNS EXCLUDED FROM FEATURES")

    for column in LEAKAGE_COLUMNS:
        print(" -", column)

    # Create the three data splits
    train, validation, test = split_modelling_table(
        modelling
    )

    print("\nSTRATIFIED DATA SPLIT")

    summary = []

    for name, subset in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        positive_count = subset[TARGET].sum()

        summary.append({
            "dataset": name,
            "rows": len(subset),
            "retained": len(subset) - positive_count,
            "churned": positive_count,
            "churn_rate_pct": round(
                subset[TARGET].mean() * 100, 2
            )
        })

    print(pd.DataFrame(summary).to_string(index=False))

    print("\nNo subscriber overlap between datasets.")
    print("No statistical imputation or scaling performed.")
    print("No model has been trained.")
    print("Test set reserved for final evaluation.")

    print("\nFeature engineering and splitting completed.")


if __name__ == "__main__":
    main()
