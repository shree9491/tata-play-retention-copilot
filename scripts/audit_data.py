import pandas as pd
from pathlib import Path

# Locate the raw data folder from the project root
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# Load the original datasets without modifying them
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")


# Display the basic information about each dataset
def audit_table(df, table_name):
    print("\n" + "=" * 65)
    print(table_name.upper())
    print("=" * 65)

    print("Shape:", df.shape)
    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))

    audit = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Missing Count": df.isna().sum(),
        "Missing Percentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    print("\nColumn-wise audit:")
    print(audit.to_string())

    print("\nExact duplicate rows:", df.duplicated().sum())


# Audit both raw tables
audit_table(subscribers, "Subscribers")
audit_table(recharges, "Recharges")


# Subscriber-specific quality checks
print("\n" + "=" * 65)
print("SUBSCRIBER QUALITY CHECKS")
print("=" * 65)

invalid_age = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

print("Total subscribers:", len(subscribers))

print("Exact duplicate rows:",
      subscribers.duplicated().sum())

print("Distinct subscriber IDs:",
      subscribers["subscriber_id"].nunique())

print("Missing age:",
      subscribers["age"].isna().sum())

print("Invalid age values:",
      invalid_age.sum())

print("Missing payment mode:",
      subscribers["payment_mode"].isna().sum())

print("Distinct raw city spellings:",
      subscribers["city"].nunique())

print("Distinct raw auto-renew spellings:",
      subscribers["auto_renew"].nunique())

print("Missing next cycle recharge:",
      subscribers["next_cycle_recharge_inr"].isna().sum())

print("\nRaw city spellings:")
print(subscribers["city"].value_counts().to_string())

print("\nRaw auto-renew spellings:")
print(subscribers["auto_renew"].value_counts().to_string())


# Recharge-specific quality checks
print("\n" + "=" * 65)
print("RECHARGE QUALITY CHECKS")
print("=" * 65)

# Values that cannot be converted into numbers
numeric_amounts = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

invalid_amounts = (
    numeric_amounts.isna() &
    recharges["amount_inr"].notna()
)

# Recharge records without a matching subscriber
orphan_rows = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print("Total recharge records:", len(recharges))

print("Exact duplicate rows:",
      recharges.duplicated().sum())

print("Distinct recharge IDs:",
      recharges["recharge_id"].nunique())

print("Non-numeric recharge amounts:",
      invalid_amounts.sum())

print("Distinct raw status spellings:",
      recharges["status"].nunique())

print("Recharge rows with unknown subscriber IDs:",
      orphan_rows.sum())

print("\nRaw recharge status spellings:")
print(recharges["status"].value_counts().to_string())

print("\nRaw data audit completed.")
print("No changes were made to the original datasets.")