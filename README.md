# Tata Play Subscriber Retention & Support Copilot

## About the Project

The main idea behind this project is to understand subscriber behaviour, identify customers who are likely to cancel their subscriptions and help the customer support team handle common issues more efficiently.

The project brings together data cleaning, SQL, machine learning and language models in a single system.

All the data used in this project is synthetic. It does not represent actual Tata Play customers, prices or company policies. All monetary values are in INR.

## Project Breakdown

| Part | Description | Marks |
|---|---|---:|
| A | Data cleaning, auditing and SQL analysis | 16 |
| B | Customer churn prediction | 28 |
| C | Customer segmentation and revenue at risk | 18 |
| D | AI-powered customer support | 38 |
| Total | | 100 |

## Development Environment

I am developing this project using Visual Studio Code on Windows. I created a separate virtual environment to avoid conflicts with packages installed for my other Python projects.

- Python: 3.12.10
- IDE: Visual Studio Code
- Database: SQLite
- Virtual environment: .venv
- Random seed used by the data generator: 42

### Libraries Used

| Library | Version |
|---|---|
| pandas | 3.1.1 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| pydantic | 2.14.4 |
| langchain-core | 1.8.4 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.3.0 |
| torch | 2.15.0 |

The NumPy version installed on my system is slightly different from the reference environment mentioned in the project brief. I will check whether this affects the results in the upcoming tasks.

## Reproduce

The following commands can be used to set up the project from its root folder in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python scripts/audit_data.py
python scripts/clean_subscribers.py
```

## Part A - Data Foundation

### A1. Environment Setup and Data Generation

I started by checking the Python versions available on my laptop. Since the existing versions were Python 3.10 and 3.13, I installed Python 3.12.10 to meet the project requirements.

After creating and activating the virtual environment, I installed the required libraries and saved their versions in requirements.txt using pip freeze.

I also created a .gitignore file to prevent unnecessary files, virtual environments and sensitive information from being uploaded to GitHub.

Before generating the data, I checked the installed packages for dependency conflicts using:

```powershell
python -m pip check
```

The output was:

```text
No broken requirements found.
```

I then ran the supplied generate_data.py script without changing its data generation logic.

The script produced the following output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### Data Generation Results

| Dataset | Expected count | Generated count |
|---|---:|---:|
| Subscribers | 2415 | 2415 |
| Recharges | 13055 | 13055 |
| Support tickets | 150 | 150 |
| Policy documents | 5 | 5 |

All four counts matched the reference values provided in the project brief.

The generated data will be used in the next task to identify duplicate records, missing values, inconsistent spellings and invalid entries before cleaning the datasets.



### A2. Raw Data Audit

Before cleaning the datasets, I wanted to understand what kinds of problems were present in the raw data. I used pandas to inspect both the subscriber and recharge tables.

The audit covered the number of rows and columns, data types, missing values, duplicate records, inconsistent spellings and invalid entries.

The audit script is available in `scripts/audit_data.py`.

To run the audit:

```powershell
python scripts/audit_data.py
```

#### Subscriber Dataset

The raw subscriber dataset contains 2,415 rows and 17 columns.

| Column | Data type | Missing count | Missing percentage |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

#### Subscriber Audit Results

| Quality check | Expected | Actual |
|---|---:|---:|
| Total records | 2415 | 2415 |
| Exact duplicate rows | 15 | 15 |
| Distinct subscriber IDs | 2400 | 2400 |
| Missing age values | 99 | 99 |
| Age values outside 10–100 | 6 | 6 |
| Missing payment modes | 116 | 116 |
| Distinct city spellings | 22 | 22 |
| Distinct auto-renew spellings | 6 | 6 |
| Missing next-cycle recharge values | 516 | 516 |

One of the first issues I noticed was that the dataset had 2,415 records but only 2,400 unique subscriber IDs. The duplicate check confirmed that 15 rows were exact duplicates.

The city column also had inconsistent spellings. For example, Mumbai appeared as Mumbai, mumbai and Bombay. Similar variations were present for the other cities. Although the data represents only seven cities, the raw column contains 22 distinct spellings.

The auto-renew column contains six different values: Yes, yes, Y, No, no and N. These represent only two actual categories.

There were 99 missing age values and another six age values outside the acceptable range of 10 to 100. The payment mode column also contained 116 missing values.

The next-cycle recharge column had the highest percentage of missing values at 21.37%. After examining the supplied data generation script, I found that this field is intentionally left blank for churned subscribers.

#### Recharge Dataset

The raw recharge dataset contains 13,055 rows and six columns.

| Column | Data type | Missing count | Missing percentage |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

#### Recharge Audit Results

| Quality check | Expected | Actual |
|---|---:|---:|
| Total recharge records | 13055 | 13055 |
| Exact duplicate rows | 60 | 60 |
| Distinct recharge IDs | 12995 | 12995 |
| Non-numeric amounts | 366 | 366 |
| Distinct status spellings | 6 | 6 |
| Records with unknown subscriber IDs | 10 | 10 |

Although the recharge dataset has no missing values, it still contains several data quality problems.

There are 60 exact duplicate rows and 10 recharge records that do not belong to any subscriber in the subscriber dataset. Keeping these records could lead to incorrect revenue calculations.

The amount_inr column was read as a string instead of a numeric column because 366 entries contain values such as INR 498. These entries need to be corrected before calculating revenue.

The recharge status column also contains different capitalisations of the same status.

| Raw status | Count |
|---|---:|
| success | 6867 |
| Success | 2362 |
| SUCCESS | 2275 |
| failed | 946 |
| FAILED | 483 |
| pending | 122 |

These six spellings need to be reduced to three consistent categories: success, failed and pending.

#### Audit Conclusion

All the audit counts matched the reference checkpoints provided in the project brief.

This task helped identify the changes required before using the data for SQL analysis or machine learning. No records were removed, modified or filled during the audit. Both raw CSV files were kept unchanged.


### A3. Subscriber Data Cleaning

After completing the raw data audit, I started cleaning the subscriber dataset. I kept the original CSV unchanged and worked on a separate copy of the data.

The cleaning script is available in `scripts/clean_subscribers.py`.

To run the script:

```powershell
python scripts/clean_subscribers.py
```

#### Removing Duplicate Records

The raw dataset contained 2,415 rows, including 15 exact duplicate records. I used the pandas drop_duplicates() function to remove these records.

After removing the duplicates, 2,400 subscriber records remained. Each subscriber ID is now unique.

#### Standardising City Names

During the audit, I found 22 different city spellings representing only seven cities. I removed unnecessary spaces, converted the names to lowercase for comparison and used a dictionary to map them to their correct names.

| Alternative name | Standardised name |
|---|---|
| Bombay | Mumbai |
| New Delhi | Delhi |
| Madras | Chennai |
| Bangalore | Bengaluru |
| Hyd | Hyderabad |
| Calcutta | Kolkata |

Different capitalisations of the original city names were also corrected.

A total of 892 city values were changed during this process.

The final city distribution is shown below.

| City | Expected count | Actual count |
|---|---:|---:|
| Mumbai | 524 | 524 |
| Delhi | 436 | 436 |
| Chennai | 391 | 391 |
| Bengaluru | 386 | 386 |
| Hyderabad | 262 | 262 |
| Pune | 245 | 245 |
| Kolkata | 156 | 156 |
| Total | 2400 | 2400 |

All seven city counts matched the reference values.

#### Standardising Auto-Renew Values

The auto-renew column originally contained six different spellings. I converted Yes, yes and Y into Yes, while No, no and N were converted into No.

This operation corrected 695 values.

| Auto-renew | Subscriber count | Percentage |
|---|---:|---:|
| No | 1355 | 56.46% |
| Yes | 1045 | 43.54% |
| Total | 2400 | 100.00% |

The results show that more than half of the subscribers do not use auto-renew. Whether this behaviour is associated with churn will be examined in Part B.

#### Handling Invalid Ages

The project defines a valid age as any value between 10 and 100.

After removing duplicate records, there were 98 missing age values. I identified another six records containing ages outside the allowed range and converted those values into missing values.

I decided not to remove the entire subscriber record because the other information in those records was still useful.

The final number of missing age values was 104.

#### Remaining Missing Values

| Column | Missing count |
|---|---:|
| age | 104 |
| payment_mode | 114 |
| next_cycle_recharge_inr | 514 |

No missing values were filled during this task.

Imputation will be handled inside the machine learning pipeline in Part B using training data only. Doing it before splitting the data could allow information from the test dataset to influence the training process.

The missing next-cycle recharge values are intentionally generated for churned subscribers and should not be treated as ordinary missing values.

#### Churn Distribution

| Subscriber status | Count | Percentage |
|---|---:|---:|
| Churned | 514 | 21.42% |
| Retained | 1886 | 78.58% |
| Total | 2400 | 100.00% |

The dataset contains considerably more retained subscribers than churned subscribers. This is something to consider when choosing model evaluation metrics in Part B.

#### Cleaning Summary

| Operation | Records affected |
|---|---:|
| Duplicate records removed | 15 |
| City values corrected | 892 |
| Auto-renew values corrected | 695 |
| Invalid ages converted to missing | 6 |
| Missing values imputed | 0 |

#### Final Validation

After cleaning the dataset, I checked that:

Every subscriber ID was unique.

No exact duplicate rows remained.

Only seven standard city names were present.

Auto-renew contained only Yes and No.

All non-missing age values were within the accepted range.

All validation checks passed, and the final dataset contained 2,400 rows and 17 columns.

The cleaned dataset was saved as data/clean/subscribers.csv.

All subscriber cleaning reference checkpoints matched exactly. The original subscriber CSV was kept unchanged.

### A4. Recharge Data Cleaning

Once the subscriber dataset was cleaned, I moved on to the recharge records. Having a clean subscriber table made it easier to identify recharge transactions that did not belong to a valid subscriber.

The cleaning script is available in `scripts/clean_recharges.py`.

To run the script:

```powershell
python scripts/clean_recharges.py
```

#### Removing Duplicate Records

The raw recharge dataset contained 13,055 rows. During the audit, I identified 60 exact duplicate records.

I removed these duplicates before performing the remaining cleaning operations. This reduced the dataset to 12,995 rows.

Removing duplicates is important because counting the same transaction more than once would overstate the company's revenue.

#### Removing Unknown Subscriber Records

I compared the subscriber IDs in the recharge table with those in the cleaned subscriber table.

There were 10 recharge records whose subscriber IDs did not exist in the subscriber dataset. I removed these records because they could not be connected to a valid subscriber.

After removing duplicates and unknown subscriber records, 12,985 recharge records remained.

#### Standardising Recharge Status

The raw status column contained six different spellings because of inconsistent capitalisation.

I converted all status values to lowercase. This corrected 5,099 entries and reduced the column to three standard categories.

| Recharge status | Count |
|---|---:|
| success | 11442 |
| failed | 1422 |
| pending | 121 |
| Total | 12985 |

Keeping the status values consistent makes it easier to filter successful transactions when calculating revenue.

#### Correcting Recharge Amounts

During the raw data audit, I found 366 recharge amounts stored as text instead of numbers.

After removing duplicate records and unknown subscriber records, 364 non-numeric amounts remained.

I first attempted to convert the amount_inr column into numeric values using pandas. Wherever the conversion failed, I used the corresponding subscriber's monthly_recharge_inr value from the cleaned subscriber table.

For example, a text entry such as INR 498 was rebuilt using the monthly recharge amount recorded for that subscriber.

This approach follows the cleaning rule specified in the project brief. It corrects malformed values using existing subscriber information rather than estimating missing values using an average.

A total of 364 recharge amounts were rebuilt. No missing recharge amounts remained after cleaning.

#### Converting Recharge Dates

The recharge_date column was originally stored as text.

I converted all 12,985 recharge dates into datetime values and saved them in YYYY-MM-DD format. No missing or invalid dates were found.

This conversion will help when calculating recharge recency, arranging transactions in chronological order and performing running-total calculations in SQL.

#### Successful Recharge Revenue

I calculated revenue using only transactions whose status was success. Failed and pending transactions were excluded because they do not represent confirmed revenue.

| Metric | Result |
|---|---:|
| Successful recharge transactions | 11442 |
| Total successful recharge revenue (INR) | 6457573.00 |

The total successful recharge amount was INR 6,457,573, which matched the reference value exactly.

#### Cleaning Summary

| Cleaning operation | Records affected |
|---|---:|
| Duplicate rows removed | 60 |
| Unknown subscriber records removed | 10 |
| Status values standardised | 5099 |
| Non-numeric amounts rebuilt | 364 |
| Recharge dates parsed | 12985 |
| Originally missing values imputed | 0 |

#### Reference Checkpoint Verification

| Checkpoint | Expected | Actual |
|---|---:|---:|
| Cleaned recharge records | 12985 | 12985 |
| Amounts rebuilt | 364 | 364 |
| Successful recharges | 11442 | 11442 |
| Failed recharges | 1422 | 1422 |
| Pending recharges | 121 | 121 |
| Successful recharge revenue (INR) | 6457573 | 6457573 |

All recharge cleaning reference checkpoints matched exactly.

#### Final Validation

After completing the cleaning operations, I checked that every recharge ID was unique, all subscriber IDs existed in the cleaned subscriber table, no duplicate rows remained and the status column contained only the three accepted categories.

I also checked that all recharge amounts were numeric and all recharge dates were valid.

The final recharge dataset contains 12,985 rows and six columns.

The plans table did not require any cleaning, so I copied it without modifying its contents.

The following cleaned files are now available:

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`

The original raw files were kept unchanged.

No originally missing values were imputed in Part A. Subscriber feature imputation will be performed inside the Part B machine learning pipeline using training data only to avoid data leakage.

The three cleaned tables are now ready to be stored in SQLite for further analysis.