import pandas as pd
from pathlib import Path
import shutil

# Locate the data folders
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Load recharge data and the cleaned subscriber table
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")

print("RECHARGE DATA CLEANING")
print("-" * 50)
print("Original shape:", recharges.shape)

# 1. Remove exact duplicate records
duplicate_count = recharges.duplicated().sum()

recharges = recharges.drop_duplicates().copy()

print("\nDuplicate rows removed:", duplicate_count)
print("Rows after duplicate removal:", len(recharges))

# 2. Remove records with unknown subscriber IDs
valid_subscribers = recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

unknown_count = (~valid_subscribers).sum()

recharges = recharges.loc[valid_subscribers].copy()

print("\nUnknown subscriber records removed:", unknown_count)
print("Rows remaining:", len(recharges))

# 3. Standardise recharge status
original_status = recharges["status"].copy()

recharges["status"] = (
    recharges["status"].str.lower()
)

status_changes = (
    original_status != recharges["status"]
).sum()

print("\nStatus values corrected:", status_changes)

print("\nFinal status distribution:")
print(recharges["status"].value_counts().to_string())

# 4. Convert recharge amounts into numeric values
numeric_amounts = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Identify non-numeric entries without filling original blanks
invalid_amounts = (
    numeric_amounts.isna()
    & recharges["amount_inr"].notna()
)

rebuilt_count = invalid_amounts.sum()

# Create a lookup using each subscriber's monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Rebuild invalid amounts using the subscriber's monthly amount
numeric_amounts.loc[invalid_amounts] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

recharges["amount_inr"] = numeric_amounts

print("\nNon-numeric amounts rebuilt:", rebuilt_count)
print("Missing recharge amounts:",
      recharges["amount_inr"].isna().sum())

# 5. Convert recharge dates into datetime format
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    format="%Y-%m-%d",
    errors="raise"
)

print("\nRecharge dates parsed:", len(recharges))
print("Missing recharge dates:",
      recharges["recharge_date"].isna().sum())

# 6. Calculate revenue from successful recharges only
successful = recharges.loc[
    recharges["status"] == "success"
]

total_revenue = successful["amount_inr"].sum()

print("\nSuccessful recharge count:", len(successful))
print(f"Total successful revenue: INR {total_revenue:,.2f}")

# 7. Validate the cleaned recharge data
assert recharges["recharge_id"].is_unique
assert recharges.duplicated().sum() == 0

assert recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
).all()

assert set(recharges["status"]) == {
    "success", "failed", "pending"
}

assert recharges["amount_inr"].notna().all()
assert recharges["recharge_date"].notna().all()

print("\nData validation passed.")

# 8. Save the cleaned recharge table
output_file = CLEAN_DIR / "recharges.csv"

recharges.to_csv(
    output_file,
    index=False,
    date_format="%Y-%m-%d"
)

# 9. Copy the plans table without changing its contents
shutil.copyfile(
    RAW_DIR / "plans.csv",
    CLEAN_DIR / "plans.csv"
)

print("\nFinal shape:", recharges.shape)
print("Recharge file saved to:", output_file)
print("Plans file copied without modification.")

print("No originally missing values were imputed.")
print("\nRecharge cleaning completed.")