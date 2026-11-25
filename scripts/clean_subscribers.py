import pandas as pd
from pathlib import Path

# Set the input and output folder paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Load raw subscriber data
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")

print("SUBSCRIBER DATA CLEANING")
print("-" * 50)
print("Original shape:", subscribers.shape)

# 1. Remove exact duplicate records
duplicate_count = subscribers.duplicated().sum()

subscribers = subscribers.drop_duplicates().copy()

print("\nDuplicate rows removed:", duplicate_count)
print("Rows remaining:", len(subscribers))

# 2. Standardise city names
city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

original_city = subscribers["city"].copy()

city_keys = subscribers["city"].str.strip().str.lower()

subscribers["city"] = city_keys.map(city_mapping)

# Check whether every city was mapped successfully
assert subscribers["city"].notna().all(), "Unmapped city found"

city_changes = (
    original_city != subscribers["city"]
).sum()

print("\nCity values corrected:", city_changes)
print("Distinct cities:", subscribers["city"].nunique())

print("\nCity distribution:")
print(subscribers["city"].value_counts().to_string())

# 3. Standardise auto-renew values
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

original_auto = subscribers["auto_renew"].copy()

auto_keys = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
)

subscribers["auto_renew"] = auto_keys.map(auto_mapping)

assert subscribers["auto_renew"].notna().all(), "Unmapped auto-renew value"

auto_changes = (
    original_auto != subscribers["auto_renew"]
).sum()

print("\nAuto-renew values corrected:", auto_changes)

print("\nAuto-renew distribution:")
print(subscribers["auto_renew"].value_counts().to_string())

# 4. Replace impossible ages with missing values
missing_age_before = subscribers["age"].isna().sum()

invalid_age = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

invalid_age_count = invalid_age.sum()

subscribers.loc[invalid_age, "age"] = float("nan")

print("\nMissing ages after duplicate removal:", missing_age_before)
print("Invalid ages converted to missing:", invalid_age_count)
print("Final missing ages:", subscribers["age"].isna().sum())

# 5. Check the remaining missing values
print("\nRemaining missing values:")

missing_counts = subscribers.isna().sum()

print(missing_counts[missing_counts > 0].to_string())

# 6. Calculate the churn rate
churned_count = subscribers["churned"].sum()
churn_rate = subscribers["churned"].mean() * 100

print("\nChurned subscribers:", churned_count)
print(f"Churn rate: {churn_rate:.2f}%")

# 7. Validate the cleaned dataset
assert subscribers["subscriber_id"].is_unique, "Duplicate subscriber ID"
assert subscribers.duplicated().sum() == 0, "Duplicate rows remain"
assert subscribers["city"].nunique() == 7, "Unexpected city count"
assert set(subscribers["auto_renew"]) == {"Yes", "No"}
assert subscribers["age"].dropna().between(10, 100).all()

print("\nData validation passed.")

# 8. Save the cleaned subscriber dataset
output_file = CLEAN_DIR / "subscribers.csv"

subscribers.to_csv(output_file, index=False)

print("\nFinal shape:", subscribers.shape)
print("Cleaned file saved to:", output_file)
print("No missing values were filled.")
print("\nSubscriber cleaning completed.")