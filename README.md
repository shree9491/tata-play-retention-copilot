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

The installed NumPy version differs from the reference environment. The observed Part A and B2–B6 results matched the required checkpoints or accepted tolerances.

## Reproduce

The following commands can be used to set up the project from its root folder in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python scripts/audit_data.py
python scripts/clean_subscribers.py
python scripts/clean_recharges.py
python scripts/build_database.py
python scripts/run_queries.py
python scripts/churn_features.py
python scripts/churn_prediction.py
python scripts/subscriber_segmentation.py
python scripts/spend_prediction.py
python scripts/revenue_at_risk.py
$env:LLM_MODE = "mock"
python llm_client.py
python ticket_classifier.py
python ticket_extractor.py
python policy_assistant.py
python copilot.py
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

### A5. SQLite Database and SQL Analysis

After cleaning the subscriber and recharge datasets, I wanted to store the three tables in one database so that they could be queried together without repeatedly loading and merging separate CSV files.

I used SQLite because it is included with Python and does not require a separate database server.

#### Database Creation

The database creation script is available in `scripts/build_database.py`.

I used pandas to load the three cleaned CSV files and the to_sql() method to store them in SQLite.

The database was created at `data/tataplay.db`.

| Database information | Value |
|---|---|
| Database engine | SQLite |
| SQLite version | 3.49.1 |
| Database file | data/tataplay.db |
| Number of tables | 3 |
| Integrity check | ok |

The following tables were created successfully.

| Table | Number of records | Identifier |
|---|---:|---|
| plans | 6 | plan_id |
| subscribers | 2400 | subscriber_id |
| recharges | 12985 | recharge_id |

The subscribers table is connected to the plans table through plan_id, while the recharges table is connected to the subscribers table through subscriber_id.

Before creating the database, I checked that the identifiers were unique and that every subscriber and recharge record had a valid corresponding reference.

I also created unique indexes on the identifier columns and additional indexes on the columns used frequently in joins.

#### Missing Value Verification

I checked the database after importing the cleaned tables to make sure that missing values had not been accidentally replaced during the import process.

| Column | Missing values in SQLite |
|---|---:|
| age | 104 |
| payment_mode | 114 |
| next_cycle_recharge_inr | 514 |

The missing values were preserved as SQL NULL values.

The SQLite integrity check returned ok, confirming that no database integrity problems were detected.

#### Executing the SQL Queries

All four SQL queries are stored in `sql/queries.sql`.

I created a separate Python script, `scripts/run_queries.py`, to read and execute these queries using sqlite3 and pandas.

The following commands create the database and execute the queries:

```powershell
python scripts/build_database.py
python scripts/run_queries.py
```

### Q1. Revenue by Subscription Plan

The first query calculates how much revenue each subscription plan generated.

I used INNER JOIN to combine the recharge, subscriber and plan tables. Only successful recharges were included because failed and pending transactions do not represent confirmed revenue.

The results were grouped by plan name and sorted from the highest revenue to the lowest.

| Plan name | Total revenue (INR) | Average recharge (INR) | Distinct subscribers |
| --- | --- | --- | --- |
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.60 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.30 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

The total revenue across all six plans was INR 6,457,573.

Premium generated the highest total revenue, contributing INR 1,471,199. However, Premium Plus had the highest average recharge amount of INR 1,075.30.

Standard had the largest number of subscribers with at least one successful recharge, at 559.

#### Verification Using Pandas

To independently verify the SQL result, I merged the three cleaned datasets using pandas and grouped the successful recharge records by plan name.

I selected the Premium plan for comparison.

| Metric | SQL result | Pandas result |
| --- | --- | --- |
| Total revenue (INR) | 1471199 | 1471199 |
| Average recharge (INR) | 860.35 | 860.35 |
| Distinct subscribers | 339 | 339 |

Both methods produced the same values.

All six plan results matched the reference checkpoints exactly.

### Q2. Subscribers Who Never Successfully Recharged

The second query identifies subscribers who do not have any successful recharge transactions in the available observation period.

I used LEFT JOIN between subscribers and successful recharges, followed by an IS NULL condition on recharge_id.

| Metric | Result |
| --- | --- |
| Subscribers without successful recharges | 76 |
| Subscribers with zero tenure among them | 68 |
| Subscribers with non-zero tenure among them | 8 |

Most subscribers in this group have zero months of tenure, which explains why they may not have completed their first recharge yet.

The first five matching records are shown below.

| Subscriber ID | City | Plan ID | Tenure months |
| --- | --- | --- | --- |
| TP00023 | Hyderabad | P01 | 0 |
| TP00030 | Mumbai | P02 | 0 |
| TP00054 | Delhi | P04 | 0 |
| TP00056 | Mumbai | P04 | 0 |
| TP00061 | Hyderabad | P05 | 0 |

#### Why LEFT JOIN Instead of INNER JOIN?

An INNER JOIN would return only subscribers who have a matching successful recharge and would silently exclude the 76 subscribers without one. A LEFT JOIN keeps all subscribers, allowing the unmatched records to be identified using the IS NULL condition.

Both reference checkpoints matched exactly.

### Q3. Ranking Subscribers Within Each City

The third query calculates the total successful recharge amount for each subscriber and ranks subscribers within their respective cities.

I used three SQL window functions to understand how each one handles subscribers with equal spending amounts.

RANK() assigns the same rank to equal values and skips the following ranks.

DENSE_RANK() assigns the same rank to equal values without skipping ranks.

ROW_NUMBER() assigns a separate sequential number to every record.

For ROW_NUMBER(), subscriber_id was used as an additional sorting column to make the order consistent when spending amounts were equal.

#### Top Spender Counts by City

| City | RANK = 1 | DENSE_RANK = 1 | ROW_NUMBER = 1 |
| --- | --- | --- | --- |
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

The results show that several subscribers share the highest spending amount within the same city.

Using ROW_NUMBER() would return only one subscriber per city, even when multiple subscribers have the same highest spending amount.

#### First Four Ranked Subscribers in Kolkata

| Subscriber ID | Total spending (INR) | RANK | DENSE_RANK | ROW_NUMBER |
| --- | --- | --- | --- | --- |
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

The Kolkata results clearly demonstrate the difference between the three ranking functions.

The first two subscribers both spent INR 6,876. RANK() assigns both of them rank 1 and then skips to rank 3. DENSE_RANK() assigns both rank 1 and continues with rank 2.

#### Choosing the Appropriate Ranking Function

For identifying all top spenders in each city, I would use RANK() because it includes tied winners; DENSE_RANK() also gives the same correct list when filtering for rank 1, whereas ROW_NUMBER() would incorrectly exclude additional subscribers tied for first place.

All city ranking counts and the first four Kolkata records matched the reference checkpoints exactly.

### Q4. Running Recharge Total for TP00010

The final query calculates the cumulative successful recharge amount for subscriber TP00010.

I used SUM(amount_inr) as a window function and ordered the transactions by recharge_date and recharge_id.

This allows each transaction amount to be added to the total of the preceding successful transactions without combining the rows into a single record.

| Recharge ID | Recharge date | Amount (INR) | Running total (INR) |
| --- | --- | --- | --- |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

Subscriber TP00010 completed five successful recharge transactions during the available observation period.

Each successful recharge was worth INR 498, and the final running total was INR 2,490.

Both the transaction count and the final running total matched the reference checkpoints exactly.

### Part A - Final Checkpoint Summary

| Task | Description | Validation result |
| --- | --- | --- |
| A1 | Environment setup and data generation | Passed |
| A2 | Raw data audit | Passed |
| A3 | Subscriber data cleaning | Passed |
| A4 | Recharge data cleaning | Passed |
| A5 | Database creation and SQL analysis | Passed |

### Part A Conclusion

Part A helped me understand why data preparation is important before building machine learning models.

The raw datasets contained duplicate records, inconsistent spellings, invalid ages, incorrectly formatted recharge amounts and transactions that could not be connected to valid subscribers.

After cleaning, the subscriber dataset contains 2,400 unique subscribers and the recharge dataset contains 12,985 valid recharge records. The plans table contains six subscription plans and was kept unchanged.

All three tables were successfully stored in SQLite, and all four SQL queries produced the expected results.

No originally missing values were imputed during Part A. In Part B, feature imputation will be performed inside the machine learning pipeline using training data only to prevent data leakage.

The generated SQLite database is excluded from Git because the project requires a text-only repository. It can be recreated locally by running the database creation script.

The cleaned datasets and SQLite database now provide the data foundation needed for churn prediction, customer segmentation, revenue prediction and the support copilot in the remaining parts of the project.

## Part B - Churn Prediction You Can Trust

### B1. Problem Framing

After completing the data cleaning and SQL analysis in Part A, the next step is to understand which subscribers are likely to cancel their subscriptions.

The aim of this part is to build a machine learning model that predicts subscriber churn in April 2026 using information available up to 31 March 2026.

Before selecting a machine learning algorithm, I considered the business problem, the people who would use the predictions and the consequences of incorrect predictions.

| Framing question | Answer |
|---|---|
| What decision does the prediction support? | It helps identify subscribers who should be prioritised for retention efforts before they cancel their subscriptions. |
| Who acts on the prediction, and what do they do differently? | The retention desk uses the predicted churn risk to prioritise customer calls, investigate service problems and consider suitable retention offers according to company policy. |
| What is the exact target column? | The target column is `churned`, where 1 represents a subscriber who leaves and 0 represents a subscriber who stays. |
| Is the target a number, category or absent? | The target is a binary category represented by the numbers 0 and 1. Therefore, this is a supervised binary classification problem rather than a regression problem. |
| What does a wrong prediction cost? | Missing a subscriber who eventually leaves costs INR 1,200 in lost revenue. Making an unnecessary retention offer to a subscriber who would have stayed costs INR 300. |

#### Class Balance

The cleaned subscriber dataset contains 2,400 records.

| Subscriber status | Target value | Count | Percentage |
|---|---:|---:|---:|
| Retained | 0 | 1886 | 78.58% |
| Churned | 1 | 514 | 21.42% |
| Total | | 2400 | 100.00% |

The churn rate is 21.42%, which matches the reference checkpoint provided in the project brief.

There are considerably more retained subscribers than churned subscribers. Because of this imbalance, accuracy alone may not provide a useful picture of model performance.

For example, a model that predicts every subscriber will stay could achieve relatively high accuracy without identifying a single churner.

#### Business Cost of Incorrect Predictions

| Prediction error | Meaning | Cost (INR) |
|---|---|---:|
| False negative | A subscriber who actually leaves is predicted to stay. | 1200 |
| False positive | A subscriber who would have stayed receives an unnecessary retention offer. | 300 |

The total cost will be calculated as:

`Total cost = (1200 × FN) + (300 × FP)`

Missing an actual churner is four times more expensive than making an unnecessary retention offer.

For this reason, I will evaluate the models using precision, recall, F1-score and business cost rather than relying only on accuracy. The alert threshold will be selected using validation data to minimise the specified business cost.

### B2. Modelling Table, Data Splitting and Leakage Detection

After framing the business problem, I prepared the modelling dataset using the cleaned subscriber and recharge files produced in Part A.

The feature engineering and data splitting code is available in `scripts/churn_features.py`, while the leakage experiment is implemented in `scripts/churn_prediction.py`.

#### B2(a). Recharge Feature Engineering

The prediction snapshot date is 31 March 2026. I used recharge transactions from 1 October 2025 to 31 March 2026 so that the model only uses recharge information available before the prediction period.

I created three additional features by grouping recharge transactions using subscriber_id and mapping the calculated values back to the subscriber dataset.

| Feature | Description |
|---|---|
| n_success_6m | Number of successful recharges during the six-month observation period. |
| n_failed_6m | Number of failed recharges during the six-month observation period. |
| recency_days | Number of days between the last successful recharge and 31 March 2026. |

Pending transactions were excluded from both the successful and failed recharge counts.

Subscribers without matching successful or failed transactions were assigned zero for the corresponding count. This represents the actual absence of transactions rather than statistical imputation.

For subscribers without any successful recharge, recency_days was left missing because there was no valid last successful recharge date.

#### Feature Engineering Results

| Checkpoint | Expected | Actual |
|---|---:|---:|
| Subscriber records | 2400 | 2400 |
| Modelling table columns | 20 | 20 |
| Unique subscriber IDs | 2400 | 2400 |
| Total successful recharges | 11442 | 11442 |
| Total failed recharges | 1422 | 1422 |
| Missing recency values | 76 | 76 |
| Missing successful recharge counts | 0 | 0 |
| Missing failed recharge counts | 0 | 0 |

All feature engineering checkpoints matched the reference values.

The first five subscriber feature records are shown below.

| Subscriber ID | n_success_6m | n_failed_6m | recency_days |
| --- | --- | --- | --- |
| TP01119 | 6 | 0 | 26 |
| TP01122 | 1 | 0 | 15 |
| TP01077 | 3 | 3 | 8 |
| TP00183 | 6 | 0 | 26 |
| TP01992 | 5 | 1 | 3 |

#### Feature Selection

I selected 12 numeric features and four categorical features that are available at prediction time.

| Numeric features | Categorical features |
| --- | --- |
| tenure_months | city |
| age | plan_id |
| add_on_count | payment_mode |
| monthly_recharge_inr | auto_renew |
| hours_watched_per_week |  |
| hd_hours_per_week |  |
| sports_hours_per_week |  |
| channels_watched |  |
| support_calls_90d |  |
| n_success_6m |  |
| n_failed_6m |  |
| recency_days |  |

The modelling table contains 20 columns, but only 16 are legitimate model input features.

The subscriber_id column is retained for identifying subscribers, while churned is the target variable. The remaining two columns contain future information and are excluded from legitimate prediction models.

#### B2(b). Stratified Data Splitting

I divided the dataset into training, validation and test sets using train_test_split.

The first split reserved 20% of the complete dataset as the test set. The remaining 80% was divided again using a test_size of 0.25 to create the validation set.

Both splits used stratification based on the churned target and random_state=42.

The final distribution is 60% training, 20% validation and 20% testing.

| Dataset | Total rows | Retained | Churned | Churn rate |
| --- | --- | --- | --- | --- |
| Training | 1440 | 1132 | 308 | 21.39% |
| Validation | 480 | 377 | 103 | 21.46% |
| Test | 480 | 377 | 103 | 21.46% |
| Total | 2400 | 1886 | 514 | 21.42% |

The row counts and churner counts matched the reference values exactly.

The training set is used to learn preprocessing statistics, train models and perform cross-validation; the validation set is used to compare models and select alert thresholds; the test set is reserved for final evaluation after model and threshold selection.

I also checked that no subscriber appeared in more than one dataset.

No statistical imputation, scaling or encoding was performed before splitting the data.

#### B2(c). Identifying Data Leakage

Data leakage occurs when a model uses information that would not actually be available when making a prediction.

According to the prediction-time restrictions specified in the project brief, the following two columns must not be used as legitimate model features.

| Leakage column | Reason for exclusion |
| --- | --- |
| closure_request_logged | This information is recorded during the future outcome period and is not available at the prediction snapshot. |
| next_cycle_recharge_inr | This contains recharge information from the next billing cycle, which occurs after the prediction date. |

To understand how much these columns affect model performance, I trained two Random Forest classifiers using the same training and validation sets.

Both models used 100 trees and random_state=42.

The first experiment included the two leakage columns, while the second experiment used only the 16 legitimate features.

The closure_request_logged column was treated as categorical, and next_cycle_recharge_inr was treated as numeric.

There were 308 missing next-cycle recharge values in the training dataset. I deliberately left these values missing and allowed the median imputer inside the pipeline to handle them instead of replacing them with zero.

Both models used the same preprocessing strategy, with preprocessing statistics learned from training rows only.

#### Leakage Experiment Results

| Experiment | Input features | Validation accuracy | Validation churn F1 |
| --- | --- | --- | --- |
| With leakage | 18 | 0.983 | 0.961 |
| Without leakage | 16 | 0.823 | 0.514 |

Including the leakage columns increased validation accuracy by 16.04 percentage points and the churn-class F1-score by 0.447.

| Metric | Reference | Actual |
| --- | --- | --- |
| Accuracy with leakage | 0.983 | 0.983 |
| F1 with leakage | 0.961 | 0.961 |
| Accuracy without leakage | Approximately 0.820 | 0.823 |
| F1 without leakage | Approximately 0.510 | 0.514 |

All four model evaluation results were within the accepted reference tolerances.

The leaky model achieved unusually high scores because it had access to future information closely connected to whether a subscriber eventually cancelled. It cannot be deployed because those values would not be available when the retention desk needs to make its prediction.

Although the model without leakage achieved lower accuracy and F1, its results provide a more realistic indication of prediction performance.

The two leakage columns will remain excluded from all subsequent legitimate prediction models.

The test dataset was not used for fitting or evaluating either model during this experiment, and the leaky model was not saved.

#### B2 Conclusion

The modelling table was successfully constructed without removing any subscribers. All recharge feature and stratified splitting checkpoints matched the project references.

The leakage experiment demonstrated that using future information can make a model appear significantly more accurate than it would be in an actual prediction scenario.

The next step is to verify the preprocessing pipeline and examine the statistics learned exclusively from the training dataset.

### B3. Preprocessing Without Leakage

The cleaned modelling dataset still contains missing values and categorical features that need to be converted into a suitable format before training machine learning models.

Instead of performing preprocessing on the complete dataset, I created a reusable preprocessing pipeline that learns its statistics from the training dataset only.

The implementation is available in `scripts/churn_prediction.py`.

#### Preprocessing Strategy

I used a ColumnTransformer to apply different preprocessing operations to numeric and categorical features.

| Feature type | First operation | Second operation |
|---|---|---|
| Numeric | SimpleImputer with median strategy | StandardScaler |
| Categorical | SimpleImputer with most_frequent strategy | OneHotEncoder with handle_unknown="ignore" |

Median imputation replaces missing numeric values using the median learned from the training dataset. I used the median because it is less sensitive to unusually large or small values than the mean.

StandardScaler brings numeric features to a comparable scale, which is particularly useful for models such as logistic regression.

For categorical features, missing values are replaced using the most frequently occurring category in the training dataset.

OneHotEncoder converts categorical values into separate numeric indicator columns. The handle_unknown="ignore" setting allows the pipeline to handle previously unseen categories during prediction.

#### Missing Values Before Preprocessing

Before fitting the preprocessor, the training dataset contained missing values in three features.

| Feature | Missing values in training |
|---|---:|
| age | 66 |
| recency_days | 43 |
| payment_mode | 62 |
| Total | 171 |

These missing values were handled inside the preprocessing pipeline rather than modifying the cleaned CSV files.

#### Dataset Dimensions Before and After Preprocessing

| Dataset | Rows | Original features | Transformed features |
|---|---:|---:|---:|
| Training | 1440 | 16 | 31 |
| Validation | 480 | 16 | 31 |

The number of rows remained unchanged. The number of columns increased from 16 to 31 because categorical features were expanded using one-hot encoding.

#### Learned Numeric Preprocessing Statistics

I retrieved the learned statistics directly from the fitted SimpleImputer and StandardScaler objects.

| Statistic | Reference | Actual |
|---|---:|---:|
| Median age learned by the imputer | 38.0 | 38.0 |
| Mean tenure_months learned by the scaler | 22.65 | 22.65 |
| Full-data mean tenure_months | 22.46 | 22.46 |

All three statistics matched the reference values.

The training tenure mean differs from the full-data tenure mean because the training subset contains a slightly different distribution of subscriber tenure compared with the complete dataset.

The full-data mean was calculated only for comparison and was not used to fit the scaler.

#### Learned Categorical Imputation Statistics

The most frequent categorical values learned from the training dataset are shown below.

| Feature | Most frequent training value |
|---|---|
| city | Mumbai |
| plan_id | P03 |
| payment_mode | UPI |
| auto_renew | No |

For example, missing payment_mode values are replaced with UPI because it is the most frequently occurring payment mode in the training dataset.

#### One-Hot Encoding Results

| Feature group | Output columns |
|---|---:|
| Numeric features | 12 |
| city | 7 |
| plan_id | 6 |
| payment_mode | 4 |
| auto_renew | 2 |
| Total | 31 |

The four categorical input features produced 19 encoded columns. Combined with the 12 numeric features, the final transformed dataset contains 31 features.

#### Transformed Feature Names

I retrieved the transformed feature names using get_feature_names_out().

| No. | Transformed feature |
|---:|---|
| 1 | num__tenure_months |
| 2 | num__age |
| 3 | num__add_on_count |
| 4 | num__monthly_recharge_inr |
| 5 | num__hours_watched_per_week |
| 6 | num__hd_hours_per_week |
| 7 | num__sports_hours_per_week |
| 8 | num__channels_watched |
| 9 | num__support_calls_90d |
| 10 | num__n_success_6m |
| 11 | num__n_failed_6m |
| 12 | num__recency_days |
| 13 | cat__city_Bengaluru |
| 14 | cat__city_Chennai |
| 15 | cat__city_Delhi |
| 16 | cat__city_Hyderabad |
| 17 | cat__city_Kolkata |
| 18 | cat__city_Mumbai |
| 19 | cat__city_Pune |
| 20 | cat__plan_id_P01 |
| 21 | cat__plan_id_P02 |
| 22 | cat__plan_id_P03 |
| 23 | cat__plan_id_P04 |
| 24 | cat__plan_id_P05 |
| 25 | cat__plan_id_P06 |
| 26 | cat__payment_mode_Card |
| 27 | cat__payment_mode_Cash |
| 28 | cat__payment_mode_NetBanking |
| 29 | cat__payment_mode_UPI |
| 30 | cat__auto_renew_No |
| 31 | cat__auto_renew_Yes |

These feature names will be useful when interpreting model coefficients and Random Forest feature importance in the later tasks.

#### Missing Value Verification

After preprocessing, I checked both the training and validation feature matrices for missing and infinite values.

| Dataset | Missing values after transformation | Validation result |
|---|---:|---|
| Training | 0 | Passed |
| Validation | 0 | Passed |

Both transformed matrices contained only finite numeric values.

I also included assertions in the Python script to confirm that no missing values remained and that the number of transformed columns was exactly 31.

#### Preventing Preprocessing Leakage

The imputer, scaler and encoder were fitted exclusively on the 1,440 training rows.

The validation dataset was transformed using the statistics already learned from the training dataset without fitting the preprocessor again.

The test dataset was not used to fit or verify the preprocessing pipeline.

All subsequent models will use a Pipeline containing the same preprocessing strategy so that preprocessing remains connected to model training, including during cross-validation.

#### B3 Conclusion

The preprocessing pipeline successfully converted the original 16 input features into 31 numeric features without leaving any missing values.

The learned median age, training tenure mean and full-data tenure mean matched the reference checkpoints exactly.

The original cleaned datasets were kept unchanged, and no preprocessing statistics were learned from validation or test rows.

The next step is to compare baseline and machine learning models and examine how increasing model complexity affects overfitting.

### B4. Baseline Models, Simple Models and Overfitting

After verifying the preprocessing pipeline, I compared several classification models to understand how well they predict subscriber churn and how model complexity affects performance.

The implementation is available in `scripts/churn_prediction.py`.

All machine learning models used the 16 legitimate input features identified in B2 and the preprocessing strategy implemented in B3.

The two leakage columns were excluded from every model in this task.

#### B4(a). Majority-Class Baseline

Before training machine learning models, I created a simple baseline that predicts every subscriber as retained, meaning that every prediction is assigned the value 0.

This baseline helps establish whether a machine learning model provides useful improvement over making the same prediction for every subscriber.

| Metric | Actual result |
|---|---:|
| Training accuracy | 0.786 |
| Validation accuracy | 0.785 |
| Validation precision | 0.000 |
| Validation recall | 0.000 |
| Validation churn F1 | 0.000 |

Although the baseline achieved 78.5% validation accuracy, it failed to identify any of the 103 churned subscribers in the validation dataset.

This shows why accuracy alone is not sufficient for evaluating a churn prediction model, especially when the retained class is much larger than the churned class.

#### B4(b). Logistic Regression

I trained a LogisticRegression model with max_iter=1000 using a Pipeline that combines preprocessing and classification.

The model was fitted on the 1,440 training subscribers and evaluated on the 480 validation subscribers.

| Metric | Reference | Actual |
|---|---:|---:|
| Validation accuracy | 0.833 | 0.833 |
| Validation precision | 0.646 | 0.646 |
| Validation recall | 0.495 | 0.495 |
| Validation churn F1 | 0.560 | 0.560 |

The training accuracy was 0.833.

All four validation metrics matched the reference values exactly.

Logistic Regression correctly identifies approximately 49.5% of the actual churners at its default classification threshold. Its precision of 0.646 means that approximately 64.6% of subscribers predicted to churn actually churned.

The model provides a substantial improvement over the majority-class baseline and also offers a relatively straightforward way to interpret the relationship between subscriber features and churn risk.

#### B4(c). Decision Tree and Random Forest

I trained two additional classifiers to examine whether more complex models could improve churn prediction.

The DecisionTreeClassifier used random_state=42 without restricting the maximum tree depth.

The RandomForestClassifier used 100 trees and random_state=42, with the remaining parameters left at their default values.

Both classifiers were trained using the same preprocessing pipeline and legitimate feature set.

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Training accuracy | 1.000 | 1.000 |
| Validation accuracy | 0.750 | 0.823 |
| Validation precision | 0.429 | 0.625 |
| Validation recall | 0.495 | 0.437 |
| Validation churn F1 | 0.459 | 0.514 |

Both models achieved perfect training accuracy but performed less effectively on the validation dataset.

The Random Forest achieved better validation accuracy and F1 than the unrestricted Decision Tree, indicating that combining multiple trees improved generalisation in this experiment.

However, neither model achieved a higher validation F1 than Logistic Regression at the default classification threshold.

#### Overall Model Comparison

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.786 | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

Logistic Regression achieved the highest validation F1 of 0.560 among the four models.

The unrestricted Decision Tree had the largest training-validation accuracy gap, while Logistic Regression achieved the same training and validation accuracy when rounded to three decimal places.

These results show that increasing model complexity does not automatically lead to better performance on unseen data.

The final model will be selected in B6 after tuning and business cost analysis.

#### B4(d). Decision Tree Depth Sweep

I trained ten decision trees with max_depth from 1 to 10, using random_state=42 and the same training-only preprocessing pipeline.

| Maximum depth | Training accuracy | Validation accuracy | Validation F1 | Accuracy gap |
| --- | --- | --- | --- | --- |
| 1 | 0.815 | 0.777 | 0.434 | 0.037 |
| 2 | 0.832 | 0.810 | 0.413 | 0.022 |
| 3 | 0.839 | 0.806 | 0.408 | 0.033 |
| 4 | 0.844 | 0.800 | 0.422 | 0.044 |
| 5 | 0.863 | 0.796 | 0.529 | 0.067 |
| 6 | 0.883 | 0.798 | 0.545 | 0.085 |
| 7 | 0.908 | 0.777 | 0.488 | 0.131 |
| 8 | 0.924 | 0.752 | 0.489 | 0.172 |
| 9 | 0.944 | 0.758 | 0.468 | 0.185 |
| 10 | 0.957 | 0.746 | 0.440 | 0.211 |
The accuracy gap was calculated using the unrounded training and validation accuracy values before displaying the results to three decimal places.

#### Best Decision Tree Depth

I selected the best depth based on the highest validation churn F1 rather than the highest training accuracy.

| Checkpoint | Reference | Actual |
| --- | --- | --- |
| Depth 1 training accuracy | 0.815 | 0.815 |
| Depth 10 training accuracy | 0.957 | 0.957 |
| Best maximum depth | 5–7 | 6 |
| Best validation F1 | Approximately 0.545 | 0.545 |
| Depth 10 validation F1 | Approximately 0.440 | 0.440 |

The best maximum depth was 6, with a validation F1 of 0.545, training accuracy of 0.883 and validation accuracy of 0.798.

All depth sweep checkpoints matched the accepted reference values.

#### Explanation of Overfitting

As the maximum tree depth increased from 1 to 10, training accuracy increased from 0.815 to 0.957, but validation F1 peaked at depth 6 before falling to 0.440 at depth 10, showing that the deeper trees were increasingly fitting training-specific patterns.

Because a decision tree greedily selects splits that improve its performance on training data, allowing too many levels can create overly specific rules that do not generalise well to unseen subscribers, resulting in a widening training-validation accuracy gap.

#### Preventing Data Leakage During Model Comparison

All machine learning classifiers were fitted using a Pipeline containing the preprocessing steps defined in B3.

The imputer, scaler and encoder learned their statistics from training rows only.

Validation rows were transformed using the fitted preprocessing steps without refitting.

The validation dataset was used to compare model performance and select the best Decision Tree depth.

The test dataset was not used for model fitting, threshold selection or evaluation during this task.

#### B4 Conclusion

The majority-class baseline demonstrated that a high accuracy score can be misleading when a model fails to identify any churned subscribers.

Logistic Regression achieved the highest validation F1 among the four untuned models, while the unrestricted Decision Tree and Random Forest achieved perfect training accuracy but lower validation F1 scores.

The Decision Tree depth sweep identified depth 6 as the best depth and demonstrated how excessive model complexity can lead to overfitting.

The next step is to perform stratified cross-validation and hyperparameter tuning for Logistic Regression and Random Forest using the training dataset only.

### B5. Cross-Validation and Hyperparameter Tuning

After comparing the baseline models in B4, I performed hyperparameter tuning for Logistic Regression and Random Forest to identify configurations that generalise well across different subsets of the training dataset.

The implementation is available in `scripts/churn_prediction.py`.

#### Cross-Validation Strategy

I used StratifiedKFold with five folds, shuffle=True and random_state=42.

Stratification was used to maintain approximately the same proportion of churned and retained subscribers in each fold.

The cross-validation process was performed exclusively on the 1,440 training subscribers.

In each fold, 1,152 subscribers were used for fitting and the remaining 288 subscribers were used for internal cross-validation evaluation.

| Configuration | Value |
|---|---|
| Cross-validation method | StratifiedKFold |
| Number of folds | 5 |
| Shuffle | True |
| Random state | 42 |
| Training subscribers | 1440 |
| Scoring metric | F1 |
| Search method | GridSearchCV |
| Refit best estimator | True |

I selected churn-class F1 as the scoring metric because it balances precision and recall and is more informative than accuracy alone for this imbalanced classification problem.

#### Cross-Validation Fold Distribution

| Fold | Fitting rows | Fold-validation rows | Fitting churners | Fold-validation churners |
|---:|---:|---:|---:|---:|
| 1 | 1152 | 288 | 247 | 61 |
| 2 | 1152 | 288 | 247 | 61 |
| 3 | 1152 | 288 | 246 | 62 |
| 4 | 1152 | 288 | 246 | 62 |
| 5 | 1152 | 288 | 246 | 62 |

The fold distribution confirms that stratification maintained a similar churn proportion across all five folds.

The separate 480-row validation dataset and 480-row test dataset were not used during hyperparameter tuning.

#### B5(a). Logistic Regression Hyperparameter Tuning

I used LogisticRegression with max_iter=1000 and evaluated five values of the regularisation parameter C.

The parameter grid was:

```python
logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}
```

The C parameter controls the inverse strength of regularisation. Smaller values apply stronger regularisation, while larger values apply weaker regularisation.

Each parameter configuration was evaluated using five-fold stratified cross-validation.

This resulted in five parameter combinations and 25 cross-validation fits.

#### Logistic Regression Search Results

| C | Mean CV F1 | Standard deviation | Rank |
| --- | --- | --- | --- |
| 100.000 | 0.507 | 0.035 | 1 |
| 10.000 | 0.505 | 0.032 | 2 |
| 1.000 | 0.503 | 0.029 | 3 |
| 0.100 | 0.500 | 0.041 | 4 |
| 0.010 | 0.415 | 0.032 | 5 |

The best parameter was C=100, with a mean cross-validation F1 of 0.507 and a standard deviation of 0.035.

The results show that strong regularisation at C=0.01 reduced model performance. However, the F1 scores for C values between 0.1 and 100 were relatively close.

The best configuration was selected automatically by GridSearchCV based on the highest mean cross-validation F1.

#### Best Logistic Regression Configuration

| Parameter or metric | Actual result |
| --- | --- |
| C | 100 |
| max_iter | 1000 |
| Mean CV F1 | 0.507 |
| CV standard deviation | 0.035 |
| Parameter combinations | 5 |
| Cross-validation fits | 25 |

The best C value, mean F1 and standard deviation matched the reference results exactly.

#### B5(b). Random Forest Hyperparameter Tuning

For Random Forest, I evaluated different combinations of the number of trees, maximum tree depth and maximum number of features considered at each split.

The parameter grid was:

```python
forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}
```

The RandomForestClassifier used random_state=42.

The n_estimators parameter controls the number of trees in the forest.

The max_depth parameter restricts tree complexity and helps control overfitting.

The max_features parameter controls the number of candidate features considered when finding a split.

The complete search contained 45 parameter combinations. With five-fold cross-validation, this resulted in 225 cross-validation fits.

#### Top 10 Random Forest Configurations

| n_estimators | max_depth | max_features | Mean CV F1 | Standard deviation | Rank |
| --- | --- | --- | --- | --- | --- |
| 100 | 8 | 5 | 0.439 | 0.061 | 1 |
| 50 | 8 | 5 | 0.425 | 0.065 | 2 |
| 150 | 8 | 4 | 0.421 | 0.048 | 3 |
| 150 | 8 | 5 | 0.420 | 0.055 | 4 |
| 50 | 8 | 4 | 0.419 | 0.023 | 5 |
| 100 | 8 | 4 | 0.414 | 0.050 | 6 |
| 50 | 6 | 5 | 0.394 | 0.056 | 7 |
| 150 | 5 | 5 | 0.380 | 0.037 | 8 |
| 100 | 6 | 5 | 0.379 | 0.039 | 9 |
| 150 | 6 | 5 | 0.377 | 0.039 | 10 |

The best Random Forest configuration used 100 trees, a maximum depth of 8 and a maximum of five candidate features at each split.

This configuration achieved a mean cross-validation F1 of 0.439 and a standard deviation of 0.061.

#### Best Random Forest Configuration

| Parameter or metric | Actual result |
| --- | --- |
| n_estimators | 100 |
| max_depth | 8 |
| max_features | 5 |
| random_state | 42 |
| Mean CV F1 | 0.439 |
| CV standard deviation | 0.061 |
| Parameter combinations | 45 |
| Cross-validation fits | 225 |

The selected hyperparameters matched the reference configuration exactly.

The mean F1 was slightly higher than the reference value of approximately 0.434, but the difference was within the accepted tolerance.

#### B5(c). Cross-Validation Model Comparison

| Model | Best hyperparameters | Mean CV F1 | Standard deviation |
| --- | --- | --- | --- |
| Logistic Regression | C=100 | 0.507 | 0.035 |
| Random Forest | n_estimators=100, max_depth=8, max_features=5 | 0.439 | 0.061 |

Logistic Regression achieved a higher mean cross-validation F1 than Random Forest, indicating better average churn prediction performance across the five folds.

Logistic Regression was also more consistent across the folds because its standard deviation of 0.035 was lower than the Random Forest standard deviation of 0.061.

The comparison suggests that Logistic Regression generalises more consistently across different training subsets at the default classification threshold.

However, this does not automatically make it the final production model because the retention desk assigns different business costs to false negatives and false positives.

The final model selection will therefore be based on validation business costs after threshold optimisation in B6.

#### Reference Checkpoint Verification

| Checkpoint | Reference | Actual |
| --- | --- | --- |
| Logistic Regression best C | 100 | 100 |
| Logistic Regression mean CV F1 | 0.507 | 0.507 |
| Logistic Regression standard deviation | 0.035 | 0.035 |
| Random Forest best n_estimators | 100 | 100 |
| Random Forest best max_depth | 8 | 8 |
| Random Forest best max_features | 5 | 5 |
| Random Forest mean CV F1 | Approximately 0.434 | 0.439 |
| Random Forest standard deviation | Approximately 0.060 | 0.061 |

The selected hyperparameters matched the reference configurations, and both mean F1 scores were within the accepted tolerance.

#### Total Hyperparameter Search Workload

| Model | Parameter combinations | CV folds | Cross-validation fits |
| --- | --- | --- | --- |
| Logistic Regression | 5 | 5 | 25 |
| Random Forest | 45 | 5 | 225 |
| Total | 50 | 5 | 250 |

A total of 250 cross-validation fits were completed.

After identifying the best parameters for each classifier, GridSearchCV refitted each best pipeline on the complete training dataset using refit=True. These two additional fits are not included in the 250 cross-validation fits.

I used n_jobs=1 to keep execution straightforward in my Windows Python environment.

#### Preventing Data Leakage During Cross-Validation

I passed the complete model Pipeline to GridSearchCV rather than preprocessing the entire training dataset before starting cross-validation.

This ensured that the imputer, scaler and encoder were fitted separately using only the fitting portion of each cross-validation fold.

The internal fold-validation rows were transformed using the statistics learned from the corresponding fitting rows.

Both future-information leakage columns remained excluded from the model input features.

The external validation dataset was not used during the hyperparameter search, and the test dataset remained reserved for final evaluation.

The two best fitted pipelines were returned by the tuning function so that they can be reused during threshold selection without manually reconstructing the models.

#### B5 Conclusion

Hyperparameter tuning was successfully completed for Logistic Regression and Random Forest using five-fold stratified cross-validation and F1 scoring.

Logistic Regression achieved the highest mean cross-validation F1 of 0.507 and the lowest standard deviation of 0.035 among the two selected configurations.

Random Forest achieved a mean cross-validation F1 of 0.439 using 100 trees, a maximum depth of 8 and five candidate features per split.

All required hyperparameter combinations were evaluated, and the reference checkpoints were satisfied.

The next step is to optimise the classification threshold for each tuned model using business costs on the validation dataset before evaluating the selected approach on the held-out test dataset. 

### B6. Business Cost, Threshold Selection and Test Evaluation

After identifying the best hyperparameters for both models, I optimised their classification thresholds using the business costs specified in the project brief.

#### B6(a). Business Cost Definition

| Prediction outcome | Description | Cost in INR |
| --- | --- | --- |
| True positive | Correctly identified churner | 0 |
| True negative | Correctly identified retained subscriber | 0 |
| False positive | Unnecessary retention offer | 300 |
| False negative | Missed churner | 1200 |

The business cost was calculated using:

Total Cost = (1200 × FN) + (300 × FP)

A missed churner costs four times as much as an unnecessary retention offer. Therefore, the default classification threshold of 0.50 may not be the most suitable threshold for the business.

I evaluated 17 thresholds ranging from 0.10 to 0.90 in increments of 0.05 for each tuned model using the 480-row validation dataset.

A subscriber was classified as a potential churner when the predicted churn probability was greater than or equal to the selected threshold.

#### Logistic Regression Validation Threshold Sweep

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.10 | 199 | 178 | 10 | 93 | 0.343 | 0.903 | 0.497 | 65400 |
| 0.15 | 241 | 136 | 17 | 86 | 0.387 | 0.835 | 0.529 | 61200 |
| 0.20 | 265 | 112 | 19 | 84 | 0.429 | 0.816 | 0.562 | 56400 |
| 0.25 | 287 | 90 | 28 | 75 | 0.455 | 0.728 | 0.560 | 60600 |
| 0.30 | 300 | 77 | 32 | 71 | 0.480 | 0.689 | 0.566 | 61500 |
| 0.35 | 313 | 64 | 36 | 67 | 0.511 | 0.650 | 0.573 | 62400 |
| 0.40 | 328 | 49 | 41 | 62 | 0.559 | 0.602 | 0.579 | 63900 |
| 0.45 | 339 | 38 | 46 | 57 | 0.600 | 0.553 | 0.576 | 66600 |
| 0.50 | 348 | 29 | 53 | 50 | 0.633 | 0.485 | 0.549 | 72300 |
| 0.55 | 354 | 23 | 57 | 46 | 0.667 | 0.447 | 0.535 | 75300 |
| 0.60 | 360 | 17 | 62 | 41 | 0.707 | 0.398 | 0.509 | 79500 |
| 0.65 | 365 | 12 | 64 | 39 | 0.765 | 0.379 | 0.506 | 80400 |
| 0.70 | 367 | 10 | 69 | 34 | 0.773 | 0.330 | 0.463 | 85800 |
| 0.75 | 370 | 7 | 72 | 31 | 0.816 | 0.301 | 0.440 | 88500 |
| 0.80 | 375 | 2 | 76 | 27 | 0.931 | 0.262 | 0.409 | 91800 |
| 0.85 | 377 | 0 | 82 | 21 | 1.000 | 0.204 | 0.339 | 98400 |
| 0.90 | 377 | 0 | 91 | 12 | 1.000 | 0.117 | 0.209 | 109200 |

The optimal Logistic Regression threshold was 0.20, with a minimum validation business cost of INR 56,400.

#### Random Forest Validation Threshold Sweep

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.10 | 141 | 236 | 5 | 98 | 0.293 | 0.951 | 0.449 | 76800 |
| 0.15 | 209 | 168 | 11 | 92 | 0.354 | 0.893 | 0.507 | 63600 |
| 0.20 | 251 | 126 | 15 | 88 | 0.411 | 0.854 | 0.555 | 55800 |
| 0.25 | 284 | 93 | 22 | 81 | 0.466 | 0.786 | 0.585 | 54300 |
| 0.30 | 308 | 69 | 27 | 76 | 0.524 | 0.738 | 0.613 | 53100 |
| 0.35 | 325 | 52 | 36 | 67 | 0.563 | 0.650 | 0.604 | 58800 |
| 0.40 | 339 | 38 | 39 | 64 | 0.627 | 0.621 | 0.624 | 58200 |
| 0.45 | 349 | 28 | 48 | 55 | 0.663 | 0.534 | 0.591 | 66000 |
| 0.50 | 361 | 16 | 59 | 44 | 0.733 | 0.427 | 0.540 | 75600 |
| 0.55 | 366 | 11 | 72 | 31 | 0.738 | 0.301 | 0.428 | 89700 |
| 0.60 | 374 | 3 | 83 | 20 | 0.870 | 0.194 | 0.317 | 100500 |
| 0.65 | 376 | 1 | 89 | 14 | 0.933 | 0.136 | 0.237 | 107100 |
| 0.70 | 377 | 0 | 91 | 12 | 1.000 | 0.117 | 0.209 | 109200 |
| 0.75 | 377 | 0 | 99 | 4 | 1.000 | 0.039 | 0.075 | 118800 |
| 0.80 | 377 | 0 | 102 | 1 | 1.000 | 0.010 | 0.019 | 122400 |
| 0.85 | 377 | 0 | 102 | 1 | 1.000 | 0.010 | 0.019 | 122400 |
| 0.90 | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123600 |

The optimal Random Forest threshold was 0.30, with a minimum validation business cost of INR 53,100.

#### B6(b). Optimal Validation Threshold Comparison

| Metric | Logistic Regression | Random Forest |
| --- | --- | --- |
| Optimal threshold | 0.20 | 0.30 |
| True negatives | 265 | 308 |
| False positives | 112 | 69 |
| False negatives | 19 | 27 |
| True positives | 84 | 76 |
| Accuracy | 0.727 | 0.800 |
| Precision | 0.429 | 0.524 |
| Recall | 0.816 | 0.738 |
| F1 | 0.562 | 0.613 |
| Business cost (INR) | 56400 | 53100 |

Random Forest achieved a lower validation business cost than Logistic Regression and was therefore selected as the final model before generating any test predictions.

The selected Random Forest configuration was:

| Parameter | Selected value |
| --- | --- |
| n_estimators | 100 |
| max_depth | 8 |
| max_features | 5 |
| random_state | 42 |
| Classification threshold | 0.30 |

Both the model and classification threshold were locked before test evaluation.

When threshold costs are equal, the implementation prefers higher recall, followed by the lower threshold.

#### B6(c). Held-Out Test Evaluation

After completing model selection, I evaluated both tuned pipelines on the 480-row test dataset using their respective validation-selected thresholds.

No model was refitted using validation or test rows.

#### Logistic Regression Confusion Matrix

Threshold: 0.20

| Actual class | Predicted retained | Predicted churned |
| --- | --- | --- |
| Retained | 275 | 102 |
| Churned | 17 | 86 |

Business cost:

False negative cost = 17 × 1200 = INR 20,400

False positive cost = 102 × 300 = INR 30,600

Total cost = INR 51,000

#### Random Forest Confusion Matrix

Threshold: 0.30

| Actual class | Predicted retained | Predicted churned |
| --- | --- | --- |
| Retained | 310 | 67 |
| Churned | 29 | 74 |

Business cost:

False negative cost = 29 × 1200 = INR 34,800

False positive cost = 67 × 300 = INR 20,100

Total cost = INR 54,900

#### Final Test Model Comparison

| Metric | Logistic Regression | Random Forest |
| --- | --- | --- |
| Classification threshold | 0.20 | 0.30 |
| True negatives | 275 | 310 |
| False positives | 102 | 67 |
| False negatives | 17 | 29 |
| True positives | 86 | 74 |
| Accuracy | 0.752 | 0.800 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 | 0.591 | 0.607 |
| Business cost (INR) | 51000 | 54900 |

#### Business Baseline Comparison

The test dataset contains 103 churned subscribers and 377 retained subscribers.

If no retention action is taken, all 103 churners are missed.

No-action cost = 103 × 1200 = INR 123,600

If retention offers are sent to every subscriber, all 377 retained subscribers receive unnecessary offers.

Offer-everyone cost = 377 × 300 = INR 113,100

| Retention strategy | Test business cost (INR) |
| --- | --- |
| No retention action | 123600 |
| Offer everyone | 113100 |
| Tuned Logistic Regression | 51000 |
| Selected Random Forest | 54900 |

The selected Random Forest model reduced the estimated business cost compared with both baseline strategies.

#### Selected Model Business Impact

| Metric | Actual result |
| --- | --- |
| Selected model | Random Forest |
| Selected threshold | 0.30 |
| Test subscribers | 480 |
| Actual churners | 103 |
| Correctly identified churners | 74 |
| Missed churners | 29 |
| Unnecessary retention offers | 67 |
| Total retention alerts | 141 |
| Test business cost (INR) | 54900 |
| Savings against no action (INR) | 68700 |
| Cost reduction | 55.58% |

Cost savings = 123600 − 54900 = INR 68,700

Percentage cost reduction = (68700 / 123600) × 100 = 55.58%

These savings represent estimated reductions in misclassification costs under the assumptions of the project, rather than actual realised financial savings.

#### Reference Checkpoint Verification

| Checkpoint | Reference | Actual |
| --- | --- | --- |
| Logistic Regression optimal threshold | 0.20 | 0.20 |
| Random Forest optimal threshold | 0.30 | 0.30 |
| Logistic Regression validation cost (INR) | 56400 | 56400 |
| Random Forest validation cost (INR) | 51900 | 53100 |
| Logistic Regression test cost (INR) | 51000 | 51000 |
| Random Forest test cost (INR) | 54600 | 54900 |
| Random Forest test precision | 0.529 | 0.525 |
| Random Forest test recall | 0.718 | 0.718 |
| Random Forest test F1 | 0.609 | 0.607 |

The optimal thresholds matched the reference values exactly.

The Random Forest validation cost differed from the reference by INR 1,200, while its test cost differed by INR 300. These differences were within the accepted tolerances.

#### Acceptance Criteria

| Criterion | Required | Actual | Result |
| --- | --- | --- | --- |
| Maximum test cost (INR) | 74160 | 54900 | Pass |
| Minimum test recall | 0.55 | 0.718 | Pass |
| Minimum test F1 | 0.50 | 0.607 | Pass |
| Minimum cost reduction | 40% | 55.58% | Pass |

All mandatory acceptance criteria were satisfied.

#### Final Model Selection Justification

I selected Random Forest with a threshold of 0.30 because its validation business cost of INR 53,100 was lower than the Logistic Regression validation cost of INR 56,400.

The selected Random Forest also achieved a higher validation F1 and accuracy at its optimal threshold, although Logistic Regression provided higher recall and was easier to interpret directly.

While Logistic Regression achieved a lower cost on the held-out test dataset, I retained the original Random Forest selection because changing the model after observing test performance would introduce selection bias.

The selected Random Forest satisfied all mandatory acceptance criteria, reduced estimated business costs by 55.58% compared with taking no action, and can be explained using feature importance.

#### Preventing Data Leakage

All preprocessing and model parameters were learned using the training dataset only.

Hyperparameter tuning was performed using internal cross-validation folds within the training dataset.

Classification thresholds were selected using the separate validation dataset.

The final model and threshold were locked before generating test predictions.

No model parameters or classification thresholds were modified based on test results.

#### B6 Conclusion

Business cost-based threshold selection successfully identified Random Forest with a threshold of 0.30 as the final retention model.

The model identified 74 of the 103 actual churners in the test dataset and achieved a test F1 of 0.607.

Its estimated test business cost was INR 54,900, representing a reduction of INR 68,700 compared with the no-action baseline.

The next step is to interpret the tuned models, save the selected pipeline and generate the required subscriber-level prediction scores.

### B7. Explain, Persist and Score

After selecting Random Forest with a classification threshold of 0.30 in B6, I examined the fitted models to understand which subscriber features contributed to churn prediction.

I then saved the selected pipeline and generated subscriber-level churn probabilities for the held-out test dataset.

The implementation is available in `scripts/churn_prediction.py`.

#### B7(a). Random Forest Feature Importance

I retrieved the transformed feature names from the fitted preprocessor using `get_feature_names_out()` and extracted the importance values from the tuned Random Forest classifier using `feature_importances_`.

The importance values were sorted in descending order to identify the five most influential features.

| Rank | Transformed feature | Importance | Business interpretation |
|---:|---|---:|---|
| 1 | num__support_calls_90d | 0.196122 | Recent support interactions provide a strong signal for identifying subscribers who may require retention assistance. |
| 2 | num__recency_days | 0.090646 | The time since the last successful recharge helps identify changes in subscriber payment activity. |
| 3 | num__tenure_months | 0.081846 | The length of the subscriber relationship helps distinguish different patterns of churn risk. |
| 4 | num__n_success_6m | 0.078591 | Successful recharge frequency provides information about subscription continuity and payment behaviour. |
| 5 | num__hd_hours_per_week | 0.066802 | HD viewing activity provides information about subscriber engagement with the television service. |

The five most important features accounted for approximately 51.40% of the total feature importance.

Support calls during the previous 90 days were the most influential feature, followed by recharge recency and subscriber tenure.

These results suggest that customer support activity, payment behaviour and viewing engagement are useful signals for identifying subscribers at risk of churn.

Random Forest feature importance measures the contribution of a feature to impurity reduction across the trees. It does not indicate the direction of the relationship or establish causation.

#### Feature Importance Reference Verification

| Feature | Approximate reference | Actual |
|---|---:|---:|
| support_calls_90d | 0.20 | 0.196122 |
| recency_days | 0.09 | 0.090646 |
| tenure_months | 0.08 | 0.081846 |

The three leading features and their importance values were consistent with the reference checkpoints.

#### B7(b). Logistic Regression Coefficient Interpretation

Although Random Forest was selected as the final model, I also examined the tuned Logistic Regression model to understand the direction of the relationship between subscriber features and predicted churn odds.

I retrieved the coefficients using `coef_` and matched them to the transformed feature names from the fitted Logistic Regression preprocessor.

#### Complete Logistic Regression Coefficients

| Transformed feature | Coefficient |
|---|---:|
| num__tenure_months | -0.511159 |
| num__age | +0.026720 |
| num__add_on_count | -0.017000 |
| num__monthly_recharge_inr | -0.222693 |
| num__hours_watched_per_week | -0.043057 |
| num__hd_hours_per_week | -0.083342 |
| num__sports_hours_per_week | -0.058430 |
| num__channels_watched | -0.044140 |
| num__support_calls_90d | +1.074682 |
| num__n_success_6m | -0.218256 |
| num__n_failed_6m | +0.211074 |
| num__recency_days | +0.272692 |
| cat__city_Bengaluru | -0.059435 |
| cat__city_Chennai | +0.065485 |
| cat__city_Delhi | -0.267263 |
| cat__city_Hyderabad | +0.084515 |
| cat__city_Kolkata | -0.567716 |
| cat__city_Mumbai | -0.291546 |
| cat__city_Pune | +0.001232 |
| cat__plan_id_P01 | -0.290079 |
| cat__plan_id_P02 | -0.150812 |
| cat__plan_id_P03 | -0.017263 |
| cat__plan_id_P04 | -0.210561 |
| cat__plan_id_P05 | -0.065260 |
| cat__plan_id_P06 | -0.300753 |
| cat__payment_mode_Card | +0.047313 |
| cat__payment_mode_Cash | -0.204300 |
| cat__payment_mode_NetBanking | -0.527773 |
| cat__payment_mode_UPI | -0.349967 |
| cat__auto_renew_No | +0.288989 |
| cat__auto_renew_Yes | -1.323716 |

#### Three Business-Relevant Coefficient Signs

| Feature | Reference | Actual | Business interpretation |
|---|---:|---:|---|
| support_calls_90d | +1.07 | +1.074682 | Subscribers with more support calls have higher predicted churn odds, suggesting that repeated support interactions can be a useful retention signal. |
| tenure_months | -0.51 | -0.511159 | Subscribers with longer tenure have lower predicted churn odds, suggesting that newer subscribers may require additional retention attention. |
| n_failed_6m | +0.21 | +0.211074 | Subscribers with more failed recharge transactions have higher predicted churn odds, suggesting that payment difficulties may help identify at-risk subscribers. |

The numeric features were standardised before fitting Logistic Regression. Therefore, each numeric coefficient describes the change in predicted log-odds associated with a one-standard-deviation increase in that feature, holding other model features constant.

All three required coefficient signs and approximate magnitudes matched the reference checkpoints.

These coefficients describe associations learned by the model and should not be interpreted as evidence that the features directly cause churn.

#### B7(c). Persisting the Selected Model

I saved the fitted Random Forest pipeline using `joblib.dump()`.

The pipeline was saved at:

`outputs/churn_model.joblib`

I saved the complete fitted pipeline rather than saving only the Random Forest classifier. This ensures that the numeric imputer, scaler, categorical imputer and one-hot encoder remain connected to the trained model.

No additional model fitting was performed during persistence.

#### Final Model Configuration

| Parameter | Selected value |
|---|---|
| Model | Random Forest |
| n_estimators | 100 |
| max_depth | 8 |
| max_features | 5 |
| random_state | 42 |
| Classification threshold | 0.30 |
| Positive class | 1 |
| Selection criterion | Minimum validation business cost |
| Prediction snapshot | 2026-03-31 |

#### Threshold Metadata

I also saved the classification threshold and supporting model information in:

`outputs/churn_threshold.json`

The metadata contains the selected model name, threshold, positive class, decision rule, prediction snapshot date, selection criterion and ordered list of the 16 legitimate input features.

The decision rule is:

`churn_probability >= threshold`

The threshold is stored separately because the classifier's standard predict method does not automatically apply the business-optimised threshold selected in B6.

This metadata allows downstream components to use the same classification rule without manually selecting a new threshold.

#### Reload Verification

After saving the pipeline, I loaded it again using `joblib.load()`.

I generated churn probabilities for the same held-out test subscribers using the reloaded pipeline and compared them with the probabilities generated before saving.

I also compared the classification predictions obtained by applying the locked threshold of 0.30.

| Verification check | Actual result |
|---|---|
| Identical test probabilities after reload | Pass |
| Identical threshold-based predictions after reload | Pass |
| Maximum absolute probability difference | 0.000000000000 |

The verification confirmed that saving and reloading the pipeline did not change its predicted probabilities or threshold-based classification decisions.

#### B7(d). Generating Subscriber-Level Test Scores

I generated the required subscriber-level prediction file using the selected Random Forest pipeline.

The file was saved at:

`outputs/test_scores.csv`

The file contains the following three columns:

| Column | Description |
|---|---|
| subscriber_id | Unique identifier of the test subscriber |
| churn_probability | Predicted probability of subscriber churn |
| churned | Actual churn outcome, where 1 represents churn and 0 represents retention |

The actual churn outcome is included only for evaluation and was not supplied as a prediction feature.

#### First Five Test Score Records

| subscriber_id | churn_probability | churned |
| --- | --- | --- |
| TP02319 | 0.05371721124758601 | 0 |
| TP00393 | 0.12100472361522055 | 0 |
| TP01980 | 0.13722294286172823 | 0 |
| TP00432 | 0.08079002452724947 | 0 |
| TP01395 | 0.22768244937503318 | 0 |

The full probability values were retained in the CSV file instead of rounding them to three decimal places.

#### Test Score File Verification

| Checkpoint | Expected | Actual |
| --- | --- | --- |
| Number of test records | 480 | 480 |
| Number of columns | 3 | 3 |
| Unique subscriber IDs | 480 | 480 |
| Missing values | 0 | 0 |
| Actual churners | 103 | 103 |
| Retention alerts at threshold 0.30 | 141 | 141 |

All score-file verification checks passed.

The 141 retention alerts are consistent with the selected model's B6 confusion matrix, which contains 74 true positives and 67 false positives.

#### Generated Output Files

| File | Purpose |
| --- | --- |
| outputs/churn_model.joblib | Complete fitted preprocessing and Random Forest pipeline |
| outputs/churn_threshold.json | Selected threshold and model metadata |
| outputs/test_scores.csv | Held-out subscriber churn probabilities and actual outcomes |

The binary joblib file is excluded from Git to comply with the text-only repository requirement.

It can be recreated locally by running python scripts/churn_prediction.py after completing the data generation and cleaning steps.

The CSV and JSON outputs are text-based files.

#### Final Leakage Prevention Confirmation

The subscriber dataset was divided into training, validation and test sets before any statistical preprocessing was performed.

The imputer, scaler and encoder learned their statistics from training rows only. During cross-validation, preprocessing was fitted separately inside each training fold.

Model hyperparameters were selected using training-only cross-validation.

The classification thresholds and final model were selected using the external validation dataset.

No imputer, scaler, encoder, model parameter or classification threshold was fitted or selected using test rows.

The test dataset was used only for final evaluation, prediction generation and persistence verification.

The original model selection was preserved after examining the test results.

#### B7 Conclusion

I successfully interpreted the tuned Random Forest and Logistic Regression models, saved the selected Random Forest pipeline and verified that its predictions remained identical after reloading.

I also generated 480 subscriber-level test prediction records and confirmed that the file contained the required columns, unique subscriber IDs and no missing values.

The selected model and its classification threshold are now available for use in the remaining parts of the project.

### Part B - Final Checkpoint Summary

| Task | Description | Result |
| --- | --- | --- |
| B1 | Problem framing and business costs | Passed |
| B2 | Feature engineering, splitting and leakage detection | Passed |
| B3 | Preprocessing without leakage | Passed |
| B4 | Baseline models and overfitting | Passed |
| B5 | Cross-validation and hyperparameter tuning | Passed |
| B6 | Business cost and threshold selection | Passed |
| B7 | Model explanation, persistence and scoring | Passed |

### Part B - Final Model Performance

| Metric | Final result |
| --- | --- |
| Model | Random Forest |
| Number of trees | 100 |
| Maximum depth | 8 |
| Maximum features | 5 |
| Classification threshold | 0.30 |
| Training subscribers | 1440 |
| Validation subscribers | 480 |
| Test subscribers | 480 |
| Legitimate input features | 16 |
| Transformed features | 31 |
| Mean CV F1 | 0.439 |
| CV standard deviation | 0.061 |
| Validation accuracy | 0.800 |
| Validation F1 | 0.613 |
| Validation business cost (INR) | 53100 |
| Test accuracy | 0.800 |
| Test precision | 0.525 |
| Test recall | 0.718 |
| Test F1 | 0.607 |
| Test business cost (INR) | 54900 |
| No-action baseline cost (INR) | 123600 |
| Offer-everyone baseline cost (INR) | 113100 |
| Estimated savings against no action (INR) | 68700 |
| Estimated cost reduction | 55.58% |
| Test score records generated | 480 |

### Part B Conclusion

Part B helped me understand the importance of building machine learning models that can generalise to unseen data rather than simply achieving high training accuracy.

The leakage experiment demonstrated how future information could produce misleadingly high evaluation scores. The preprocessing pipeline and stratified data splitting ensured that legitimate model training and evaluation remained separate.

Although Logistic Regression performed better during cross-validation, Random Forest achieved the lower business cost on the validation dataset after threshold optimisation and was therefore selected as the final retention model.

The selected model identified 74 of the 103 actual churners in the held-out test dataset and achieved a test F1 of 0.607.

Under the project's assumed misclassification costs, it reduced the estimated retention business cost by INR 68,700, equivalent to a 55.58% reduction compared with taking no action.

All mandatory model performance criteria were satisfied.

The fitted pipeline, classification threshold and subscriber-level test scores provide the foundation for customer segmentation, revenue-at-risk calculations and the subscriber support copilot in the remaining parts of the project.

## Part C — Segments, Spend Model and Revenue at Risk

### Introduction

Predicting subscriber churn alone is not sufficient for making effective retention decisions. Different subscribers have different viewing habits, subscription tenures and spending patterns.

In Part C, I use customer segmentation to identify groups of subscribers with similar characteristics. I also investigate correlations between viewing features, develop regression models to predict next-cycle recharge amounts and calculate revenue at risk to prioritise retention activities.

The implementation uses the cleaned subscriber dataset from Part A and the held-out subscriber prediction scores from Part B.

| Input file | Records | Purpose |
|---|---:|---|
| data/clean/subscribers.csv | 2400 | Subscriber segmentation and spend prediction |
| outputs/test_scores.csv | 480 | Churn probabilities for revenue-at-risk calculations |

### C1. Cluster with K-means

#### Objective

The objective of this task is to identify meaningful subscriber groups using K-means clustering.

Unlike the supervised classification models developed in Part B, K-means identifies patterns in the input features without requiring a target variable.

The implementation is available in `scripts/subscriber_segmentation.py`.

#### C1(a). Feature Selection and Dataset Verification

I selected the three clustering features specified in the project requirements.

| Feature | Business meaning |
|---|---|
| tenure_months | Duration of the subscriber relationship in months |
| hours_watched_per_week | Average weekly television viewing activity |
| monthly_recharge_inr | Monthly subscriber spending in INR |

All 2400 cleaned subscribers were included in the clustering process.

| Verification check | Actual result |
|---|---:|
| Total subscriber records | 2400 |
| Unique subscriber IDs | 2400 |
| Number of clustering features | 3 |
| Missing clustering feature values | 0 |
| Subscriber records removed | 0 |

The churned, closure_request_logged and next_cycle_recharge_inr columns were excluded from the clustering features.

The churn outcome was used only after clustering to describe the characteristics of the resulting segments.

#### C1(b). Feature Distribution Before Standardisation

The descriptive statistics of the three selected features were:

| Statistic | tenure_months | hours_watched_per_week | monthly_recharge_inr |
|---|---:|---:|---:|
| Count | 2400 | 2400 | 2400 |
| Mean | 22.460 | 18.359 | 557.301 |
| Standard deviation | 15.307 | 10.416 | 261.100 |
| Minimum | 0.000 | 2.000 | 199.000 |
| 25th percentile | 8.000 | 9.000 | 348.000 |
| Median | 21.000 | 17.100 | 498.000 |
| 75th percentile | 35.000 | 25.100 | 746.000 |
| Maximum | 60.000 | 48.200 | 1146.000 |

The monthly recharge feature has a much larger numerical scale than subscriber tenure and weekly viewing hours. Without scaling, recharge amounts could dominate the Euclidean distance calculations used by K-means.

#### C1(c). Standardisation

I used StandardScaler to transform all three clustering features.

The standardisation formula is:

z = (x - mean) / standard deviation

Since this task involves unsupervised segmentation of the complete cleaned subscriber population, the scaler was fitted on all 2400 subscribers as required.

The fitted scaler statistics and transformed feature statistics were:

| Feature | Original mean | Original population SD | Scaled mean | Scaled SD |
|---|---:|---:|---:|---:|
| tenure_months | 22.460000 | 15.303351 | 0.000000 | 1.000000 |
| hours_watched_per_week | 18.359208 | 10.413543 | 0.000000 | 1.000000 |
| monthly_recharge_inr | 557.301250 | 261.045940 | 0.000000 | 1.000000 |

The standard deviations reported by StandardScaler use the population definition, which explains the small differences compared with the descriptive statistics calculated using pandas.

The standardised feature matrix had a shape of (2400, 3).

All transformed features had approximately zero mean and a population standard deviation of one.

The standardisation checks also confirmed that there were no missing or infinite values in the transformed matrix.

#### C1(d). K-means Configuration

I evaluated K-means models for every value of K from 2 to 8.

The model configuration was:

```python
KMeans(
    n_clusters=k,
    n_init=10,
    random_state=42
)
```

Each model was fitted using the same standardised feature matrix.

Using 10 initialisations allows K-means to evaluate multiple starting configurations and retain the solution with the lowest inertia among those initialisations.

The random state was fixed at 42 to support reproducibility.

#### C1(e). Inertia and Silhouette Results

Inertia measures the sum of squared distances between subscribers and their assigned cluster centroids.

The silhouette score measures how similar a subscriber is to its own cluster compared with neighbouring clusters. A higher silhouette score generally indicates better cluster separation.

The actual results were:

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

#### Reference Checkpoint Verification

| K | Reference inertia | Actual inertia | Reference silhouette | Actual silhouette | Result |
|---:|---:|---:|---:|---:|---|
| 2 | 3728.2 | 3728.219 | 0.420 | 0.420 | Pass |
| 3 | 2813.0 | 2812.958 | 0.346 | 0.346 | Pass |
| 4 | 2193.9 | 2193.933 | 0.340 | 0.340 | Pass |
| 5 | 1781.1 | 1781.092 | 0.343 | 0.343 | Pass |
| 6 | 1502.5 | 1502.476 | 0.344 | 0.344 | Pass |
| 7 | 1292.8 | 1292.830 | 0.364 | 0.364 | Pass |
| 8 | 1191.4 | 1191.417 | 0.336 | 0.336 | Pass |

All inertia values were within the permitted 5% tolerance, and all silhouette scores were within the permitted absolute tolerance of 0.03.

#### C1(f). Elbow Analysis

To examine the elbow, I calculated the reduction in inertia between consecutive values of K.

| K | Inertia | Reduction from previous K | Percentage reduction |
|---:|---:|---:|---:|
| 2 | 3728.219 | N/A | N/A |
| 3 | 2812.958 | 915.261 | 24.550% |
| 4 | 2193.933 | 619.025 | 22.006% |
| 5 | 1781.092 | 412.841 | 18.817% |
| 6 | 1502.476 | 278.616 | 15.643% |
| 7 | 1292.830 | 209.645 | 13.953% |
| 8 | 1191.417 | 101.414 | 7.844% |

The inertia reduction was largest when moving from two to three clusters. A fourth cluster still produced a substantial reduction, but the additional improvements gradually became smaller as more clusters were introduced.

The elbow is gradual rather than sharply defined. Therefore, I considered the silhouette scores and business usefulness of the resulting segments in addition to inertia.

#### C1(g). Comparison of Eligible K Values

The project requires selecting the final K from the values 3, 4 and 5.

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |

To assess business interpretability, I examined the subscriber profiles for all three eligible configurations.

##### Candidate K = 3

| Segment ID | Size | Mean tenure | Mean weekly hours | Mean monthly recharge (INR) | Churn rate |
|---:|---:|---:|---:|---:|---:|
| 0 | 651 | 34.187 | 31.729 | 872.598 | 11.060% |
| 1 | 717 | 32.416 | 13.362 | 404.237 | 16.039% |
| 2 | 1032 | 8.145 | 13.397 | 464.752 | 31.686% |

The three-cluster solution identifies broad groups of established higher-value subscribers, established lower-spending subscribers and newer subscribers with higher churn rates.

However, the groups provide less detail for distinguishing different levels of engagement and spending.

##### Candidate K = 4

| Segment ID | Size | Mean tenure | Mean weekly hours | Mean monthly recharge (INR) | Churn rate |
|---:|---:|---:|---:|---:|---:|
| 0 | 593 | 23.583 | 7.077 | 301.325 | 22.428% |
| 1 | 543 | 34.162 | 22.239 | 559.727 | 13.444% |
| 2 | 480 | 34.202 | 33.639 | 942.323 | 10.625% |
| 3 | 784 | 6.316 | 14.851 | 513.508 | 32.781% |

The four-cluster solution separates budget subscribers with low viewing activity, established subscribers with moderate spending, premium subscribers with high engagement and newer subscribers with elevated churn rates.

These profiles provide four distinct groups for developing different retention strategies.

##### Candidate K = 5

| Segment ID | Size | Mean tenure | Mean weekly hours | Mean monthly recharge (INR) | Churn rate |
| --- | --- | --- | --- | --- | --- |
| 0 | 563 | 6.531 | 10.379 | 345.840 | 35.346% |
| 1 | 459 | 36.475 | 22.582 | 560.556 | 13.072% |
| 2 | 442 | 35.538 | 34.116 | 950.923 | 9.276% |
| 3 | 438 | 28.735 | 7.472 | 315.977 | 17.580% |
| 4 | 498 | 10.424 | 19.079 | 656.253 | 27.510% |

The five-cluster solution provides additional detail by separating newer subscribers into groups with different spending and viewing characteristics.

This may be useful for more detailed campaigns, but it also introduces another segment for the retention team to manage.

The churn rates in all candidate profiles were calculated after the corresponding clustering models had been fitted. Churn labels were never supplied to K-means or StandardScaler.

#### C1(h). Final K Selection

I selected K = 4 as the final number of subscriber segments.

| Selection criterion | Selected result |
| --- | --- |
| Number of clusters | 4 |
| Inertia | 2193.933 |
| Silhouette score | 0.340 |
| Number of subscribers | 2400 |
| Clustering features | 3 |
| Random state | 42 |
| Number of initialisations | 10 |

I selected four clusters because the elbow analysis showed a substantial reduction in inertia when moving from K=3 to K=4, while subsequent improvements became smaller.

The silhouette score of 0.340 was close to the scores of 0.346 and 0.343 obtained for K=3 and K=5 respectively.

From a business perspective, the four-cluster solution distinguishes budget, established, premium and newer at-risk subscribers without introducing unnecessary segmentation complexity.

This makes K=4 a practical balance between clustering quality and business interpretability.

#### Why Inertia and Silhouette Alone Cannot Select K

K=8 has lower inertia than K=2 because additional centroids allow observations to be grouped more closely, and the optimal within-cluster squared distance cannot increase as more clusters are introduced. K=2 has the highest silhouette score of 0.420 because the two broad groups have stronger overall separation relative to their internal distances in this dataset. Neither result alone selects the most useful K, since inertia favours additional clusters while silhouette may favour broad groups that provide insufficient detail for business decisions.

#### C1 Conclusion

I successfully standardised the three required subscriber features and evaluated seven K-means configurations using inertia and silhouette scores.

All numerical results matched the reference checkpoints within the required tolerances.

After examining the elbow, silhouette scores and the characteristics of the candidate subscriber groups, I selected K=4 for the final segmentation.

The selected configuration will be used in C2 to name the segments, recommend retention actions, manually assign a new subscriber and generate the subscriber segment file.

### C2. Profile, Name and Assign

#### Objective

After selecting K=4 in C1, I examined the characteristics of the four subscriber segments to understand how they differ in tenure, viewing activity, monthly spending and observed churn.

I assigned meaningful business names, recommended a retention action for each segment and manually calculated the cluster assignment for a new subscriber.

The implementation is available in `scripts/subscriber_segmentation.py`.

#### C2(a). Final Segment Profiling

I reused the fitted four-cluster K-means model and the StandardScaler from C1.

Each subscriber was assigned the cluster label generated by the fitted K-means model.

The segment profiles were calculated using the original feature values rather than the standardised values so that the results could be interpreted in months, hours and INR.

The observed churn rate was calculated as the mean of the binary churned column within each segment.

Churn rate (%) = Number of churned subscribers in the segment / Total subscribers in the segment × 100

The churn label was used only for describing the segments after clustering. It was not included in the features used to fit StandardScaler or K-means.

#### Final Segment Profile

| Segment ID | Segment name | Size | Mean tenure (months) | Mean weekly viewing (hours) | Mean monthly recharge (INR) | Churn rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Budget | 593 | 23.583 | 7.077 | 301.325 | 22.428% |
| 1 | Established | 543 | 34.162 | 22.239 | 559.727 | 13.444% |
| 2 | Premium | 480 | 34.202 | 33.639 | 942.323 | 10.625% |
| 3 | At-Risk | 784 | 6.316 | 14.851 | 513.508 | 32.781% |
| Total | All subscribers | 2400 | | | | |

#### Segment Distribution

| Segment | Subscriber count | Percentage of subscribers |
|---|---:|---:|
| Budget | 593 | 24.71% |
| Established | 543 | 22.63% |
| Premium | 480 | 20.00% |
| At-Risk | 784 | 32.67% |

Percentages are rounded independently.

#### C2(b). Segment Naming and Business Recommendations

I identified the Premium segment programmatically by finding the segment with the highest mean monthly recharge.

The At-Risk segment was identified by finding the segment with the highest observed churn rate.

The remaining two segments were named according to their monthly spending and viewing characteristics.

| Segment | Business interpretation | Recommended action |
|---|---|---|
| Budget | Subscribers with relatively low monthly spending and limited weekly viewing activity. | Recommend affordable channel packs suited to their viewing habits. |
| Established | Longer-tenure subscribers with moderate spending and consistent viewing engagement. | Encourage auto-renewal through a loyalty campaign. |
| Premium | High-value subscribers with the highest mean monthly recharge and strong viewing engagement. | Provide priority support to protect high-value relationships. |
| At-Risk | Relatively new subscribers with the highest observed churn rate. | Conduct proactive onboarding and retention calls. |

#### Premium Segment Identification

| Metric | Actual result |
|---|---:|
| Segment ID | 2 |
| Subscriber count | 480 |
| Mean tenure | 34.202 months |
| Mean weekly viewing | 33.639 hours |
| Mean monthly recharge | INR 942.323 |
| Observed churn rate | 10.625% |

The Premium segment had the highest mean monthly recharge among all four segments.

Although its observed churn rate was relatively low, retaining these subscribers remains important because of their higher spending.

#### At-Risk Segment Identification

| Metric | Actual result |
|---|---:|
| Segment ID | 3 |
| Subscriber count | 784 |
| Mean tenure | 6.316 months |
| Mean weekly viewing | 14.851 hours |
| Mean monthly recharge | INR 513.508 |
| Observed churn rate | 32.781% |

The At-Risk segment was the largest segment and had the shortest mean tenure and highest observed churn rate.

These characteristics suggest that early subscriber onboarding and proactive support could be useful retention strategies.

The segment names are descriptive business labels rather than individual churn predictions.

Cluster numbers are arbitrary identifiers assigned by K-means. They have no inherent numerical ranking or business order.

#### Reference Profile Verification

| Checkpoint | Approximate reference | Actual |
|---|---:|---:|
| Budget segment size | 593 | 593 |
| Established segment size | 543 | 543 |
| Premium segment size | 480 | 480 |
| At-Risk segment size | 784 | 784 |
| Premium mean recharge (INR) | 942 | 942.323 |
| Premium churn rate | 11% | 10.625% |
| At-Risk mean tenure | 6.3 months | 6.316 months |
| At-Risk churn rate | 33% | 32.781% |

The segment profiles were consistent with the official reference checkpoints for K=4.

#### C2(c). Manual Assignment of a New Subscriber

The project requires assigning a new subscriber to a cluster by manually standardising the input features and calculating the Euclidean distance to every fitted centroid.

The new subscriber has the following characteristics:

| Feature | Value |
|---|---:|
| tenure_months | 4 |
| hours_watched_per_week | 15 |
| monthly_recharge_inr | 520 |

The existing fitted StandardScaler was reused without refitting it on the new subscriber.

##### Step 1. Retrieve Fitted Scaler Statistics

| Feature | Fitted mean | Fitted population standard deviation |
|---|---:|---:|
| tenure_months | 22.460000 | 15.303351 |
| hours_watched_per_week | 18.359208 | 10.413543 |
| monthly_recharge_inr | 557.301250 | 261.045940 |

##### Step 2. Manually Standardise the New Subscriber

The standardisation formula is:

`z = (x - mean) / standard deviation`

Tenure:

`z1 = (4 - 22.460000) / 15.303351`

`z1 = -1.206271712`

Weekly viewing hours:

`z2 = (15 - 18.359208) / 10.413543`

`z2 = -0.322580727`

Monthly recharge:

`z3 = (520 - 557.301250) / 261.045940`

`z3 = -0.142891515`

The resulting standardised subscriber vector was:

`[-1.206271712, -0.322580727, -0.142891515]`

The displayed scaler statistics are rounded to six decimal places, while the calculations in the Python implementation use the full fitted precision.

I independently compared the manually standardised vector with the output of `scaler.transform()`.

The two results agreed within the numerical tolerance of 1e-12.

##### Step 3. Retrieve the Fitted Cluster Centroids

I retrieved the standardised cluster centroids from the fitted model using `kmeans.cluster_centers_`.

| Segment ID | Segment name | Tenure centroid | Weekly viewing centroid | Recharge centroid |
|---:|---|---:|---:|---:|
| 0 | Budget | 0.073413583 | -1.083410551 | -0.980577541 |
| 1 | Established | 0.762851927 | 0.372674807 | 0.007458119 |
| 2 | Premium | 0.767288352 | 1.467295974 | 1.474919189 |
| 3 | At-Risk | -1.055969492 | -0.337898730 | -0.166712575 |

The fitted centroids represent the positions of the cluster centres in standardised feature space.

For additional interpretation, I converted the centroids back to their original units using `scaler.inverse_transform()`.

| Segment ID | Tenure (months) | Weekly viewing (hours) | Monthly recharge (INR) |
|---:|---:|---:|---:|
| 0 | 23.583474 | 7.077066 | 301.325464 |
| 1 | 34.134191 | 22.240074 | 559.248162 |
| 2 | 34.202083 | 33.638958 | 942.322917 |
| 3 | 6.300128 | 14.840485 | 513.781609 |

The fitted centroids and final group means differ slightly for segments 1 and 3. K-means can terminate when its convergence criterion is satisfied and then reassign labels to the final centres.

The distance calculations therefore use the actual fitted centroids rather than substituting the descriptive group means.

##### Step 4. Calculate Euclidean Distances by Hand

The Euclidean distance between the standardised new subscriber and a cluster centroid is calculated using:

`d = sqrt((z1 - c1)^2 + (z2 - c2)^2 + (z3 - c3)^2)`

Here, z1, z2 and z3 are the standardised subscriber features, while c1, c2 and c3 are the coordinates of the cluster centroid.

**Segment 0 — Budget**

`d0 = sqrt((-1.206271712 - 0.073413583)^2 + (-0.322580727 - (-1.083410551))^2 + (-0.142891515 - (-0.980577541))^2)`

Squared differences:

`1.637594455, 0.578862021, 0.701717877`

Sum of squares:

`2.918174352`

Euclidean distance:

`d0 = 1.708266476`

**Segment 1 — Established**

`d1 = sqrt((-1.206271712 - 0.762851927)^2 + (-0.322580727 - 0.372674807)^2 + (-0.142891515 - 0.007458119)^2)`

Squared differences:

`3.877447909, 0.483380257, 0.022605013`

Sum of squares:

`4.383433178`

Euclidean distance:

`d1 = 2.093665011`

**Segment 2 — Premium**

`d2 = sqrt((-1.206271712 - 0.767288352)^2 + (-0.322580727 - 1.467295974)^2 + (-0.142891515 - 1.474919189)^2)`

Squared differences:

`3.894939326, 3.203658603, 2.617311475`

Sum of squares:

`9.715909403`

Euclidean distance:

`d2 = 3.117035355`

**Segment 3 — At-Risk**

`d3 = sqrt((-1.206271712 - (-1.055969492))^2 + (-0.322580727 - (-0.337898730))^2 + (-0.142891515 - (-0.166712575))^2)`

Squared differences:

`0.022590758, 0.000234641, 0.000567443`

Sum of squares:

`0.023392842`

Euclidean distance:

`d3 = 0.152947186`

All intermediate calculations use full floating-point precision. Displayed values are rounded, so the final decimal places may differ slightly when recalculated using the displayed numbers.

##### Complete Manual Distance Comparison

| Segment ID | Segment | Tenure squared difference | Hours squared difference | Recharge squared difference | Sum of squares | Euclidean distance |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Budget | 1.637594455 | 0.578862021 | 0.701717877 | 2.918174352 | 1.708266476 |
| 1 | Established | 3.877447909 | 0.483380257 | 0.022605013 | 4.383433178 | 2.093665011 |
| 2 | Premium | 3.894939326 | 3.203658603 | 2.617311475 | 9.715909403 | 3.117035355 |
| 3 | At-Risk | 0.022590758 | 0.000234641 | 0.000567443 | 0.023392842 | 0.152947186 |

##### Step 5. Select the Nearest Centroid

The distances in ascending order were:

| Rank | Segment ID | Segment name | Euclidean distance |
| --- | --- | --- | --- |
| 1 | 3 | At-Risk | 0.152947186 |
| 2 | 0 | Budget | 1.708266476 |
| 3 | 1 | Established | 2.093665011 |
| 4 | 2 | Premium | 3.117035355 |

The minimum Euclidean distance was 0.152947186, corresponding to segment 3.

Therefore, the new subscriber was manually assigned to the At-Risk segment.

The short tenure, moderate viewing hours and monthly recharge amount are consistent with the characteristics of this segment.

##### Step 6. Verify Against K-means Prediction

After completing the manual calculations, I supplied the standardised subscriber features to kmeans.predict().

| Verification | Result |
| --- | --- |
| Manual segment ID | 3 |
| Manual segment name | At-Risk |
| K-means predicted segment ID | 3 |
| K-means predicted segment name | At-Risk |
| Manual assignment agrees with predict | Pass |

The manual assignment was calculated directly using the Euclidean distance formula rather than using kmeans.predict() to obtain the answer.

The prediction method was used only to confirm the manually calculated assignment.

##### Assignment Reference Verification

| Checkpoint | Approximate reference | Actual | Result |
| --- | --- | --- | --- |
| Nearest segment | At-Risk | At-Risk | Pass |
| Nearest distance | 0.15 | 0.152947186 | Pass |
| Second-nearest distance | 1.7 | 1.708266476 | Pass |
| Manual and model assignments agree | Yes | Yes | Pass |

The assignment results matched the official K=4 reference checkpoints.

#### C2(d). Generate the Subscriber Segment File

I created the required subscriber segmentation file at:

outputs/segments.csv

The file contains one record for every cleaned subscriber.

The required columns are:

| Column | Description |
| --- | --- |
| subscriber_id | Unique subscriber identifier |
| segment_id | Cluster label assigned by K-means |
| segment_name | Business name assigned to the cluster |

The CSV was written without the pandas index.

After saving the file, I loaded it again and verified the number of records, column names, unique subscriber IDs, missing values and number of segments.

I also confirmed that the saved subscriber IDs matched the cleaned subscriber dataset and that the saved records matched the generated segmentation table.

#### Saved Segment Distribution

| Segment ID | Segment name | Number of records |
| --- | --- | --- |
| 0 | Budget | 593 |
| 1 | Established | 543 |
| 2 | Premium | 480 |
| 3 | At-Risk | 784 |
| Total |  | 2400 |

#### First Five Saved Segment Records

| subscriber_id | segment_id | segment_name |
| --- | --- | --- |
| TP01119 | 0 | Budget |
| TP01122 | 3 | At-Risk |
| TP01077 | 3 | At-Risk |
| TP00183 | 3 | At-Risk |
| TP01992 | 3 | At-Risk |

#### Segment File Verification

| Checkpoint | Expected | Actual | Result |
| --- | --- | --- | --- |
| Total records | 2400 | 2400 | Pass |
| Number of columns | 3 | 3 | Pass |
| Unique subscriber IDs | 2400 | 2400 | Pass |
| Missing values | 0 | 0 | Pass |
| Number of segment IDs | 4 | 4 | Pass |
| Number of business segment names | 4 | 4 | Pass |

The file existence, record count and segment distribution were also independently checked using PowerShell.

The generated segment file will be used in C4 to attach subscriber segment names to the revenue-at-risk priority list and in Part D to support subscriber-specific recommendations.

#### C2 Conclusion

I successfully profiled and named four subscriber segments using their tenure, television viewing activity, monthly recharge amount and observed churn rate.

The Premium segment contained 480 subscribers with a mean monthly recharge of INR 942.323. The At-Risk segment contained 784 subscribers and had the highest observed churn rate of 32.781%.

The manual standardisation and Euclidean distance calculations assigned the new subscriber to the At-Risk segment with a distance of 0.152947186. This assignment agreed with the prediction generated by the fitted K-means model.

Finally, I generated and verified the required segments.csv file containing all 2400 cleaned subscribers.

All C2 implementation and reference verification checks passed.

### C3. Collinearity and a Spend Model with Ridge and Lasso

#### Objective

The objective of this task is to investigate relationships between subscriber viewing features and develop regression models that predict the next-cycle recharge amount.

While the churn prediction model developed in Part B estimates the probability of a subscriber leaving, the spend model estimates how much the subscriber would recharge if they remained subscribed.

This spending estimate will later be combined with the churn probability to calculate revenue at risk.

The implementation is available in `scripts/spend_prediction.py`.

#### C3(a). Correlation Analysis

I examined the Pearson correlation between the following four viewing-related features:

- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched

The correlation analysis included all 2400 cleaned subscribers.

Pearson correlation measures the strength and direction of a linear relationship between two numerical variables. Its values range from -1 to +1.

##### Actual Correlation Matrix

| Feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---:|---:|---:|---:|
| hours_watched_per_week | 1.000000 | 0.978803 | 0.946901 | 0.937840 |
| hd_hours_per_week | 0.978803 | 1.000000 | 0.926689 | 0.920845 |
| sports_hours_per_week | 0.946901 | 0.926689 | 1.000000 | 0.891373 |
| channels_watched | 0.937840 | 0.920845 | 0.891373 | 1.000000 |

The diagonal values are one because each feature is perfectly correlated with itself.

The matrix is symmetric because the correlation between two variables does not depend on their order.

##### Unique Feature Pair Analysis

I examined the six unique feature pairs and checked whether their absolute correlation exceeded 0.9.

| Feature 1 | Feature 2 | Actual correlation | Absolute correlation above 0.9 |
|---|---|---:|---|
| hours_watched_per_week | hd_hours_per_week | 0.978803 | Yes |
| hours_watched_per_week | sports_hours_per_week | 0.946901 | Yes |
| hours_watched_per_week | channels_watched | 0.937840 | Yes |
| hd_hours_per_week | sports_hours_per_week | 0.926689 | Yes |
| hd_hours_per_week | channels_watched | 0.920845 | Yes |
| sports_hours_per_week | channels_watched | 0.891373 | No |

Exactly five unique feature pairs had absolute correlation above 0.9.

The correlation between sports viewing hours and channels watched was 0.891373, which is below the specified threshold.

##### Reference Verification

| Feature pair | Reference correlation | Actual correlation | Result |
|---|---:|---:|---|
| Hours and HD | 0.979 | 0.978803 | Pass |
| Hours and sports | 0.947 | 0.946901 | Pass |
| Hours and channels | 0.938 | 0.937840 | Pass |
| HD and sports | 0.927 | 0.926689 | Pass |
| HD and channels | 0.921 | 0.920845 | Pass |
| Sports and channels | 0.891 | 0.891373 | Pass |

All correlation values were consistent with the official reference checkpoints.

##### Business and Modelling Interpretation

Subscribers who spend more time watching television also tend to spend more time watching HD and sports content and watch a greater number of channels.

These strong relationships indicate that several viewing features contain overlapping information.

When correlated predictors are included together in an ordinary linear regression model, their individual coefficients can become sensitive to small changes in the training data.

This motivates the comparison of Linear Regression, Ridge and Lasso models.

#### C3(b). Spend Prediction Model

##### Problem Definition

| Component | Configuration |
|---|---|
| Learning type | Supervised learning |
| Problem type | Regression |
| Target variable | next_cycle_recharge_inr |
| Eligible subscribers | churned = 0 |
| Target unit | INR |
| Input features | Seven numerical features |
| Evaluation metrics | R-squared, MAE and RMSE |

The spend model was developed using only subscribers who remained subscribed during the next cycle.

The target is therefore interpreted as expected next-cycle recharge conditional on retention.

Churned subscribers were excluded from regression training rather than replacing their missing next-cycle recharge values with zero.

##### Feature Selection

I used the seven input features specified in the project requirements.

| Feature | Business meaning |
|---|---|
| monthly_recharge_inr | Current monthly subscriber spending |
| tenure_months | Length of the subscriber relationship |
| hours_watched_per_week | Overall weekly television viewing |
| hd_hours_per_week | Weekly HD content viewing |
| sports_hours_per_week | Weekly sports content viewing |
| channels_watched | Number of channels watched |
| support_calls_90d | Number of support calls during the previous 90 days |

The churn label was used only to select the eligible regression population.

Neither churned nor next_cycle_recharge_inr was included among the regression input features.

##### Regression Dataset Verification

| Checkpoint | Actual result |
|---|---:|
| Total cleaned subscribers | 2400 |
| Retained subscribers | 1886 |
| Excluded churned subscribers | 514 |
| Missing retained target values | 0 |
| Regression input features | 7 |

All retained subscribers had valid next-cycle recharge targets.

##### Train-Test Split

I divided the retained subscriber dataset using:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The resulting dataset sizes were:

| Dataset | Actual records |
|---|---:|
| Training set | 1508 |
| Test set | 378 |
| Total | 1886 |

The training and test sizes matched the reference checkpoints exactly.

This regression split is separate from the classification train-validation-test split used in Part B.

##### Regression Pipeline Design

I created three regression pipelines.

Each pipeline contains StandardScaler followed by its corresponding regression model.

| Pipeline | Preprocessing | Model |
|---|---|---|
| Linear Regression | StandardScaler | LinearRegression |
| Ridge | StandardScaler | Ridge |
| Lasso | StandardScaler | Lasso(max_iter=10000) |

Standardisation ensures that features measured in different units are placed on comparable scales.

This is especially important for Ridge and Lasso because regularisation penalties operate on model coefficients.

The preprocessing and model fitting were performed using training data only. During cross-validation, the scaler was fitted separately within each training fold.

The regression test set was used only for inference and final metric calculation.

##### Model Differences

Linear Regression minimises the squared prediction errors without applying a regularisation penalty.

Ridge adds an L2 penalty that discourages large coefficients and can improve coefficient stability when predictors are correlated.

Lasso adds an L1 penalty that can shrink some coefficients exactly to zero, allowing the model to eliminate features that provide limited additional predictive information.

##### Hyperparameter Tuning

I used GridSearchCV to select the best alpha values for Ridge and Lasso.

The configuration was:

| Parameter | Value |
|---|---|
| Cross-validation folds | 5 |
| Scoring metric | r2 |
| Eligible training records | 1508 |
| Alpha candidates per model | 10 |
| CV fits per regularised model | 50 |

The alpha values evaluated were:

```python
[0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
```

Both regularised models were tuned using only the regression training set.

Linear Regression does not have an alpha hyperparameter, but its cross-validated R-squared was also calculated using five folds for comparison.

##### Ridge Grid Search Results

| Alpha | Mean CV R-squared | CV standard deviation | Rank |
|---:|---:|---:|---:|
| 0.001 | 0.994115 | 0.000737 | 3 |
| 0.01 | 0.994115 | 0.000737 | 1 |
| 0.1 | 0.994115 | 0.000736 | 2 |
| 0.5 | 0.994114 | 0.000736 | 4 |
| 1 | 0.994113 | 0.000735 | 5 |
| 2 | 0.994109 | 0.000734 | 6 |
| 3 | 0.994102 | 0.000733 | 7 |
| 10 | 0.993991 | 0.000723 | 8 |
| 30 | 0.993203 | 0.000727 | 9 |
| 100 | 0.986712 | 0.001206 | 10 |

The best Ridge alpha was 0.01.

The best mean cross-validated R-squared was 0.994115.

Some displayed scores appear equal because they are rounded to six decimal places. GridSearchCV selected the best configuration using the full numerical precision.

Larger alpha values gradually reduced the cross-validation performance because stronger regularisation placed greater restrictions on the coefficients.

##### Lasso Grid Search Results

| Alpha | Mean CV R-squared | CV standard deviation | Rank |
|---:|---:|---:|---:|
| 0.001 | 0.994115 | 0.000737 | 4 |
| 0.01 | 0.994115 | 0.000738 | 3 |
| 0.1 | 0.994121 | 0.000742 | 1 |
| 0.5 | 0.994118 | 0.000729 | 2 |
| 1 | 0.994106 | 0.000716 | 5 |
| 2 | 0.994073 | 0.000698 | 6 |
| 3 | 0.994011 | 0.000681 | 7 |
| 10 | 0.992884 | 0.000630 | 8 |
| 30 | 0.982967 | 0.000834 | 9 |
| 100 | 0.875750 | 0.001166 | 10 |

The best Lasso alpha was 0.1.

The best mean cross-validated R-squared was 0.994121.

Very large alpha values caused a substantial reduction in performance because excessive regularisation restricted the model too strongly.

##### Regression Evaluation Metrics

I evaluated the three fitted regression models on the same held-out regression test set.

The metrics used were:

**R-squared**

R-squared measures the proportion of target variation explained by the regression model.

R-squared = 1 - (Residual sum of squares / Total sum of squares)

Higher values generally indicate better predictive performance on the evaluated dataset.

**Mean Absolute Error (MAE)**

MAE = mean(abs(actual - predicted))

MAE represents the average absolute difference between the actual and predicted recharge amounts.

**Root Mean Squared Error (RMSE)**

RMSE = sqrt(mean((actual - predicted)^2))

RMSE measures prediction error while placing greater emphasis on larger errors.

Both MAE and RMSE are expressed in INR.

##### Final Regression Model Comparison

| Model | Best alpha | Mean CV R-squared | Test R-squared | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.994115 | 0.992995 | 20.156735 | 24.701481 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.156357 | 24.701032 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.113494 | 24.648755 |

All three models achieved a test R-squared of approximately 0.993.

The average absolute prediction error was approximately INR 20, and the root mean squared error was approximately INR 25.

Lasso achieved marginally better test results than the other two models. However, the performance differences were very small.

The high R-squared values indicate that the selected features explain most of the variation in next-cycle recharge amounts in this synthetic dataset.

##### Regression Reference Verification

| Checkpoint | Reference | Actual | Result |
|---|---|---|---|
| Training records | 1508 | 1508 | Pass |
| Test records | 378 | 378 | Pass |
| Ridge best alpha | 0.01 | 0.01 | Pass |
| Lasso best alpha | 0.1 | 0.1 | Pass |
| Linear Regression test R-squared | Approximately 0.993 | 0.992995 | Pass |
| Ridge test R-squared | Approximately 0.993 | 0.992995 | Pass |
| Lasso test R-squared | Approximately 0.993 | 0.993025 | Pass |
| MAE | Approximately INR 20 | INR 20.11 to 20.16 | Pass |
| RMSE | Approximately INR 25 | INR 24.65 to 24.70 | Pass |

All regression results were consistent with the project reference checkpoints.

##### Spend Model for Revenue at Risk

For the revenue-at-risk calculation in C4, I will use the best Ridge pipeline with alpha=0.01, as specified in the project requirements.

This model was selected through cross-validation on the retained subscriber training set.

The Ridge model with alpha=30 used in the later stability experiment is a separate experimental configuration and will not replace the tuned Ridge spend model.

#### C3(c). Lasso Feature Elimination

After fitting the three regression models, I extracted their coefficients from the fitted pipeline estimators.

Since StandardScaler was applied before each model, the coefficients correspond to standardised input features.

##### Standardised Feature Coefficients

| Feature | Linear Regression | Ridge (alpha=0.01) | Lasso (alpha=0.1) |
|---|---:|---:|---:|
| monthly_recharge_inr | 269.901862 | 269.897828 | 269.599989 |
| tenure_months | 0.008462 | 0.008374 | 0.000000 |
| hours_watched_per_week | -5.194177 | -5.181962 | -0.000000 |
| hd_hours_per_week | 33.833358 | 33.825955 | 30.980261 |
| sports_hours_per_week | 25.160080 | 25.158235 | 23.867188 |
| channels_watched | 0.981151 | 0.980963 | 0.000000 |
| support_calls_90d | -1.025967 | -1.025946 | -0.930926 |

The current monthly recharge amount had the largest coefficient in all three models.

This indicates that current spending is a strong predictor of next-cycle recharge in the fitted models.

##### Features Removed by Lasso

I identified eliminated features by checking whether their fitted coefficients were exactly zero.

| Feature | Lasso coefficient | Result |
|---|---:|---|
| tenure_months | 0.000000 | Eliminated |
| hours_watched_per_week | -0.000000 | Eliminated |
| channels_watched | 0.000000 | Eliminated |

The negative zero displayed for hours_watched_per_week is a floating-point representation of zero and was correctly identified as an exact zero coefficient.

##### Features Retained by Lasso

| Feature | Lasso coefficient |
|---|---:|
| monthly_recharge_inr | 269.599989 |
| hd_hours_per_week | 30.980261 |
| sports_hours_per_week | 23.867188 |
| support_calls_90d | -0.930926 |

| Feature selection summary | Count |
|---|---:|
| Original features | 7 |
| Retained features | 4 |
| Eliminated features | 3 |

All three eliminated features matched the official reference.

##### Why Lasso Removes Redundant Features

When two or more predictors contain similar information, Lasso can retain one predictor and set another redundant predictor's coefficient to zero. Its L1 regularisation penalty encourages a sparse solution by removing features that provide limited additional predictive improvement.

In this dataset, overall viewing hours and channels watched are strongly correlated with HD and sports viewing hours, which helps explain why Lasso can eliminate them while maintaining strong predictive performance.

The eliminated tenure feature also provides limited additional predictive value in the fitted model.

The selected coefficients should not be interpreted as proof that the eliminated features have no business relevance or causal relationship with spending.

#### C3(d). Coefficient Stability Experiment

##### Objective

The purpose of this experiment was to examine whether Ridge produces more stable individual coefficients than ordinary Linear Regression when the input features are strongly correlated.

I focused on the coefficient of hours_watched_per_week because it had strong correlations with the other viewing features.

##### Experimental Configuration

| Component | Configuration |
| --- | --- |
| Original regression training records | 1508 |
| Number of subsamples | 5 |
| Subsample fraction | 0.8 |
| Random states | 0, 1, 2, 3, 4 |
| Records per subsample | 1206 |
| Coefficient examined | hours_watched_per_week |
| Model 1 | StandardScaler + LinearRegression |
| Model 2 | StandardScaler + Ridge(alpha=30) |
| Standard deviation definition | Population, ddof=0 |

For every random state, I selected an 80% subsample of the regression training rows using:

```python
X_train.sample(frac=0.8, random_state=k)
```

The corresponding target values were selected using the sampled row indices.

For each subsample, both models were trained on exactly the same records.

Each pipeline fitted its own StandardScaler using the selected subsample rather than using scaling statistics from the complete dataset.

I extracted the coefficient of hours_watched_per_week from both fitted models after every iteration.

##### Actual Coefficient Stability Results

| Random state | Subsample records | Linear Regression coefficient | Ridge coefficient (alpha=30) |
| --- | --- | --- | --- |
| 0 | 1206 | -5.731495 | 13.259816 |
| 1 | 1206 | -1.712164 | 15.553740 |
| 2 | 1206 | -4.838557 | 13.581189 |
| 3 | 1206 | -7.736449 | 13.023673 |
| 4 | 1206 | -4.733469 | 13.786055 |

The Linear Regression coefficients varied considerably across the five training subsamples.

The Ridge coefficients remained more closely grouped.

##### Population Standard Deviation

I calculated the population standard deviation of the five coefficients using:

```python
np.std(coefficients, ddof=0)
```

The population standard deviation was used explicitly rather than the sample standard deviation.

| Model | Actual population SD | Reference population SD | Result |
| --- | --- | --- | --- |
| Linear Regression | 1.945144 | Approximately 1.95 | Pass |
| Ridge (alpha=30) | 0.895522 | Approximately 0.90 | Pass |

The reduction in coefficient standard deviation was calculated as:

Reduction (%) = (1.945144 - 0.895522) / 1.945144 * 100

Reduction = approximately 53.96%

Ridge reduced the observed coefficient standard deviation by approximately 53.96% compared with Linear Regression.

This demonstrates that the Ridge coefficient was more stable across the five sampled training datasets.

##### Interpretation of Coefficient Stability

When predictors are strongly correlated, ordinary Linear Regression may distribute their effects differently following small changes in the training data. Ridge reduces this sensitivity by penalising large coefficients, which can produce more stable coefficient estimates even when overall predictive performance is similar.

The different coefficient signs between Linear Regression and Ridge also demonstrate why an individual coefficient should be interpreted carefully when predictors contain overlapping information.

The stability experiment supports using regularisation when individual coefficients are sensitive to changes in the training sample.

It does not establish a causal relationship between viewing hours and future spending.

#### C3 Acceptance Criteria Verification

| Requirement | Actual result | Status |
| --- | --- | --- |
| Four-feature correlation matrix | Generated | Pass |
| All pairs above absolute correlation 0.9 | Five pairs identified | Pass |
| Correct retained subscriber population | 1886 | Pass |
| Correct regression training size | 1508 | Pass |
| Correct regression test size | 378 | Pass |
| Three regression pipelines | Implemented | Pass |
| Five-fold cross-validation | Completed | Pass |
| Ridge best alpha | 0.01 | Pass |
| Lasso best alpha | 0.1 | Pass |
| Test R-squared, MAE and RMSE | Reported for all models | Pass |
| Exact zero Lasso coefficients | Three expected features | Pass |
| Five 80% training subsamples | Completed | Pass |
| Population standard deviation | ddof=0 | Pass |
| Ridge coefficient SD smaller | 0.895522 versus 1.945144 | Pass |

#### C3 Conclusion

I identified five highly correlated feature pairs among the subscriber viewing variables, confirming the presence of substantial collinearity.

I trained Linear Regression, Ridge and Lasso models to predict next-cycle recharge amounts using 1886 retained subscribers.

All three models achieved a test R-squared of approximately 0.993, with an average absolute prediction error of approximately INR 20.

Cross-validation selected alpha=0.01 for Ridge and alpha=0.1 for Lasso.

Lasso eliminated tenure_months, hours_watched_per_week and channels_watched by assigning their coefficients exactly zero while maintaining strong predictive performance.

The stability experiment showed that Ridge reduced the population standard deviation of the weekly viewing-hours coefficient from 1.945144 to 0.895522.

This represents an approximate 53.96% reduction in coefficient variability across the five subsamples.

All C3 numerical reference checkpoints were satisfied.

The tuned Ridge spend prediction pipeline will be reused in C4 to estimate next-cycle recharge amounts and calculate subscriber-level revenue at risk.

### C4. Revenue at Risk

#### Objective

The objective of this task is to prioritise subscriber retention activities by considering both the probability of churn and the expected next-cycle recharge amount.

A subscriber with a high probability of leaving may not necessarily represent the largest potential revenue loss. Combining churn probability with predicted spending allows the retention team to identify subscribers whose departure could have a greater financial impact.

The implementation is available in `scripts/revenue_at_risk.py`.

#### C4(a). Input Data Sources

I combined the outputs generated in the previous parts of the project.

| Input file | Records | Purpose |
|---|---:|---|
| data/clean/subscribers.csv | 2400 | Provides the numerical features required for spend prediction |
| outputs/test_scores.csv | 480 | Provides subscriber-level churn probabilities and actual churn outcomes |
| outputs/segments.csv | 2400 | Provides subscriber segment names |

The datasets were joined using subscriber_id as the common identifier.

The revenue-at-risk calculation was restricted to the 480 test subscribers from Part B.

#### C4(b). Selected Spend Prediction Pipeline

I reused the Ridge regression pipeline developed in C3.

The pipeline consists of StandardScaler followed by Ridge regression.

The best alpha was selected using five-fold cross-validation on the regression training dataset.

| Configuration | Actual result |
|---|---|
| Spend prediction model | Ridge |
| Preprocessing | StandardScaler |
| Selected alpha | 0.01 |
| Regression training records | 1508 |
| Regression test records | 378 |
| Mean cross-validated R-squared | 0.994115 |
| Test R-squared | 0.992995 |
| Test MAE (INR) | 20.156357 |
| Test RMSE (INR) | 24.701032 |

The Ridge model was reproduced using the same feature selection, training split and hyperparameter search implemented in C3.

The selected alpha remained 0.01, confirming the consistency of the regression results.

The Ridge model with alpha=30 from the coefficient stability experiment was not used for revenue-at-risk calculations.

#### C4(c). Predict Next-Cycle Recharge

I generated spend predictions for all 480 Part B test subscribers, including subscribers who actually churned.

The seven regression input features were:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

The actual next-cycle recharge amount and churn outcome were not used as regression input features.

The predicted recharge represents an estimate of how much a subscriber would recharge if they remained subscribed.

This makes it possible to estimate potential revenue exposure even for subscribers whose actual next-cycle recharge amount is unavailable because they churned.

##### Scoring Population Verification

| Checkpoint | Actual result |
|---|---:|
| Part B test subscribers | 480 |
| Actual churners | 103 |
| Actual retained subscribers | 377 |
| Subscribers receiving spend predictions | 480 |
| Part B test churn rate | 21.46% |

All 480 subscribers received a spend prediction.

#### C4(d). Calculate Revenue at Risk

I calculated subscriber-level revenue at risk using the following formula:

`revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`

The churn probability was obtained from the selected Random Forest classification model developed in Part B.

The predicted recharge amount was obtained from the tuned Ridge regression model developed in C3.

The resulting value represents the estimated next-cycle recharge revenue exposed to subscriber churn under the assumptions of the two models.

It is a prioritisation score rather than a guaranteed financial loss or guaranteed retention saving.

##### Worked Example

The highest-priority subscriber was TP00798.

| Component | Value |
|---|---:|
| Subscriber ID | TP00798 |
| Churn probability | 0.817617089 |
| Predicted next-cycle recharge (INR) | 973.554847 |
| Revenue at risk (INR) | 795.995081 |
| Subscriber segment | Premium |

The calculation was:

`Revenue at risk = 0.817617089 * 973.554847`

`Revenue at risk = approximately INR 795.995081`

This subscriber had the highest estimated revenue at risk among the 480 scored subscribers.

#### C4(e). Retention Priority Ranking

I sorted all 480 subscribers by revenue_at_risk_inr in descending order and selected the highest 15 records.

The ranking was calculated using full numerical precision rather than rounded display values.

The actual churn outcome was not used to determine the ranking. It was included in the final output only to support retrospective evaluation.

##### Top 15 Retention Priorities

| Rank | subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---:|---|---:|---:|---:|---|---:|
| 1 | TP00798 | 0.817617 | 973.554847 | 795.995081 | Premium | 1 |
| 2 | TP02346 | 0.727023 | 1012.064509 | 735.794623 | Premium | 1 |
| 3 | TP02228 | 0.582773 | 1194.095738 | 695.887071 | Premium | 1 |
| 4 | TP00923 | 0.531902 | 1298.758453 | 690.812431 | Premium | 1 |
| 5 | TP00986 | 0.704551 | 908.657380 | 640.195030 | At-Risk | 1 |
| 6 | TP00453 | 0.575806 | 1037.071781 | 597.151877 | At-Risk | 1 |
| 7 | TP00061 | 0.688686 | 866.387163 | 596.668485 | At-Risk | 1 |
| 8 | TP01620 | 0.653276 | 893.394469 | 583.632892 | At-Risk | 1 |
| 9 | TP00188 | 0.657227 | 784.090183 | 515.325203 | Established | 1 |
| 10 | TP02317 | 0.442878 | 1116.044798 | 494.271429 | Premium | 1 |
| 11 | TP01548 | 0.366243 | 1320.746015 | 483.713757 | Premium | 0 |
| 12 | TP01015 | 0.402137 | 1195.126443 | 480.604011 | Premium | 0 |
| 13 | TP00834 | 0.651290 | 726.822378 | 473.372024 | At-Risk | 1 |
| 14 | TP00447 | 0.443485 | 1059.248092 | 469.761113 | At-Risk | 0 |
| 15 | TP02113 | 0.745417 | 621.592520 | 463.345670 | Established | 1 |

The rank column is included in this README table for readability. The generated CSV contains only the six columns specified in the project requirements.

All displayed numerical values are rounded to six decimal places. The underlying calculations and saved CSV retain greater numerical precision.

#### C4(f). Total Revenue at Risk

The total revenue at risk was calculated by summing the individual revenue-at-risk values for the highest-ranked 15 subscribers.

`Total revenue at risk = sum(revenue_at_risk_inr for top 15 subscribers)`

The actual result was:

**Total top-15 revenue at risk = INR 8716.530696**

Rounded to two decimal places, this is INR 8716.53.

This amount represents the estimated next-cycle revenue exposure associated with the selected subscribers.

It should not be interpreted as the actual realised revenue loss or the amount that a retention campaign would necessarily recover.

#### C4(g). Retrospective Priority List Evaluation

I examined the actual churn outcomes after constructing the priority list.

| Metric | Actual result |
|---|---:|
| Total Part B test subscribers | 480 |
| Actual churners in Part B test population | 103 |
| Test population churn rate | 21.46% |
| Priority list subscribers | 15 |
| Actual churners in priority list | 12 |
| Retained subscribers in priority list | 3 |
| Observed priority list churn rate | 80.00% |

The observed churn rate among the highest-priority subscribers was calculated as:

`12 / 15 * 100 = 80.00%`

The selected priority list therefore contained a substantially higher concentration of actual churners than the overall Part B test population.

##### Reference Verification

| Checkpoint | Reference or requirement | Actual | Result |
|---|---|---|---|
| Scored subscribers | 480 | 480 | Pass |
| Priority list size | 15 | 15 | Pass |
| Reference actual churners | 12 | 12 | Pass |
| Minimum actual churners | At least 9 | 12 | Pass |
| Minimum observed priority churn rate | 60% | 80% | Pass |

The priority list contained three more actual churners than the minimum required count.

It also matched the reference result of 12 actual churners for the Random Forest classification model.

#### C4(h). Priority Subscribers by Segment

I examined the distribution of subscriber segments within the top-15 retention priority list.

| Segment | Priority subscribers | Percentage of priority list | Actual churners |
|---|---:|---:|---:|
| Premium | 7 | 46.67% | 5 |
| At-Risk | 6 | 40.00% | 5 |
| Established | 2 | 13.33% | 2 |
| Budget | 0 | 0.00% | 0 |
| Total | 15 | 100.00% | 12 |

Although the Premium segment had the lowest overall observed churn rate in C2, it contributed the largest number of subscribers to the revenue-at-risk priority list.

This is because revenue at risk considers individual churn probability together with predicted spending.

Higher-value subscribers can represent substantial financial exposure even when their churn probability is lower than that of some other subscribers.

The At-Risk segment also contributed six priority subscribers, supporting the importance of proactive onboarding and retention support for newer subscribers.

The two Established subscribers demonstrate that retention priorities should not be determined solely by the segment name.

#### Business Interpretation

Ranking subscribers by churn probability alone would focus primarily on the likelihood of departure.

Ranking by revenue at risk incorporates the expected financial value associated with each subscriber.

This provides an additional perspective for allocating limited retention resources.

The segment names help the retention team choose suitable actions after identifying the priority subscribers.

For example, Premium subscribers may benefit from priority support, while newer At-Risk subscribers may benefit from proactive onboarding and assistance.

The priority score does not establish whether a particular retention intervention will succeed or be cost-effective.

#### C4(i). Generate the Retention Priority File

I generated the required output file:

`outputs/retention_priority.csv`

The file contains exactly 15 records with the following six columns in the specified order.

| Column | Description |
|---|---|
| subscriber_id | Unique subscriber identifier |
| churn_probability | Predicted probability of subscriber churn |
| predicted_next_recharge_inr | Next-cycle recharge predicted by the Ridge pipeline |
| revenue_at_risk_inr | Product of churn probability and predicted recharge |
| segment_name | Subscriber business segment from C2 |
| churned | Actual churn outcome used for retrospective evaluation |

The CSV was saved without the pandas index.

The file is sorted by revenue at risk in descending order.

##### Output File Verification

| Checkpoint | Expected | Actual | Result |
|---|---|---|---|
| Output file exists | Yes | Yes | Pass |
| Record count | 15 | 15 | Pass |
| Number of columns | 6 | 6 | Pass |
| Required column order | Correct | Correct | Pass |
| Missing values | 0 | 0 | Pass |
| Actual churners | At least 9 | 12 | Pass |

I also checked the generated file using PowerShell to independently confirm its existence, record count, column names and number of actual churners.

The independent churn count verification returned 12.

The generated retention priority file will be used in Part D to support subscriber-specific recommendations and retention decisions.

#### C4(j). Methodological Limitations

This list is built from test-set subscribers whose outcomes are already known, so it illustrates the method and is not a forward-looking evaluation.

The regression training split and the Part B churn prediction split were created separately according to the project requirements.

The overlap between the regression training population and the Part B scoring population was measured as follows:

| Population | Records |
|---|---:|
| Regression training population | 1508 |
| Part B scoring population | 480 |
| Overlapping subscriber records | 377 |

Therefore, the combined revenue-at-risk analysis should not be treated as a fully independent holdout evaluation of the complete modelling workflow.

The Ridge model was trained exclusively on retained subscribers. Its predictions for churned subscribers estimate their potential spending conditional on retention rather than directly observed future payments.

The results are based on synthetic subscriber data and may not represent the behaviour of real Tata Play subscribers.

A production implementation would require independently held-out or future subscriber data, calibrated churn probabilities, monitoring of spend prediction performance and evaluation of actual retention intervention outcomes.

#### C4 Conclusion

I successfully calculated revenue at risk for all 480 Part B test subscribers using the selected Random Forest churn probabilities and the tuned Ridge spend prediction pipeline.

The Ridge model retained its cross-validation-selected alpha of 0.01.

The highest-ranked 15 subscribers had a combined estimated revenue at risk of INR 8716.53.

Twelve of the fifteen priority subscribers actually churned, giving an observed churn rate of 80%, compared with the Part B test population churn rate of 21.46%.

The actual churner count matched the reference result and exceeded the minimum acceptance requirement of nine.

The required retention_priority.csv file was generated and verified successfully.

All C4 numerical and output file acceptance criteria were satisfied.

### Part C Acceptance Criteria Summary

| Task | Requirement | Actual result | Status |
|---|---|---|---|
| C1 | Evaluate K from 2 to 8 | Seven configurations evaluated | Pass |
| C1 | Inertia and silhouette reference checks | All within tolerance | Pass |
| C1 | Select K using multiple criteria | K=4 selected | Pass |
| C2 | Profile and name all segments | Four business segments | Pass |
| C2 | Identify Premium segment | Segment 2, 480 subscribers | Pass |
| C2 | Identify At-Risk segment | Segment 3, 784 subscribers | Pass |
| C2 | Manually assign new subscriber | At-Risk | Pass |
| C2 | Manual distance matches reference | 0.152947186 | Pass |
| C2 | Manual assignment agrees with predict | Yes | Pass |
| C2 | Generate segments.csv | 2400 records | Pass |
| C3 | Identify highly correlated feature pairs | Five pairs | Pass |
| C3 | Train three regression models | Linear Regression, Ridge and Lasso | Pass |
| C3 | Select Ridge alpha | 0.01 | Pass |
| C3 | Select Lasso alpha | 0.1 | Pass |
| C3 | Test R-squared reference | Approximately 0.993 for all models | Pass |
| C3 | Identify exact zero Lasso coefficients | Three expected features | Pass |
| C3 | Compare coefficient stability | Ridge SD 0.895522 versus Linear SD 1.945144 | Pass |
| C4 | Score all Part B test subscribers | 480 | Pass |
| C4 | Generate retention_priority.csv | 15 records | Pass |
| C4 | Report top-15 revenue at risk | INR 8716.530696 | Pass |
| C4 | At least nine actual churners | 12 | Pass |

### Part C Conclusion

Part C extended the subscriber churn analysis developed in Part B by incorporating customer segmentation, spend prediction and revenue-based retention prioritisation.

K-means clustering identified four interpretable subscriber groups. The Premium segment had the highest average monthly recharge, while the At-Risk segment had the highest observed churn rate.

The manual assignment of a new subscriber agreed with the fitted K-means prediction, demonstrating how subscriber segmentation can be applied to new records.

The correlation analysis identified substantial collinearity among viewing-related features. Linear Regression, Ridge and Lasso achieved similar predictive performance, while Lasso eliminated three features and Ridge demonstrated greater coefficient stability.

Combining churn probabilities with predicted recharge amounts produced a prioritised retention list containing 12 actual churners among the highest-ranked 15 subscribers.

The total estimated revenue exposure for these subscribers was INR 8716.53.

The two required output files were generated:

| Output file | Records | Purpose |
|---|---:|---|
| outputs/segments.csv | 2400 | Subscriber segmentation |
| outputs/retention_priority.csv | 15 | Revenue-based retention priorities |

These outputs provide structured subscriber information for the support copilot implementation in Part D.

All numerical and output file acceptance criteria for Part C were satisfied.

## Part D — Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

Part D extends the data analysis and machine learning components developed in Parts A, B and C by introducing a language-model-based support and retention copilot.

The support copilot is designed to classify customer tickets, extract structured information, answer policy questions using retrieved context and generate subscriber-specific retention briefs.

The implementation uses the supplied offline mock chat API, LangChain Core, Pydantic and ChromaDB.

The supplied mock_llm.py and generate_data.py files remain unchanged.

### D1. A Reliable Client for the Chat API

#### Objective

The objective of this task is to build a reusable chat API client that handles authentication, request construction, successful responses, rate limiting, invalid requests and response truncation.

I implemented the client in `llm_client.py` in the project root.

The client uses the supplied offline mock API by default, allowing the project to run without a paid API subscription, real credentials or network access for chat completion requests.

#### D1(a). Client Configuration and Implementation

The main client function has the following signature:

```python
call_llm(messages, temperature=0.0, max_tokens=300)
```

The function accepts a list of chat messages and returns the generated response text when the request succeeds.

##### Client Configuration

| Parameter | Configuration |
|---|---|
| Default execution mode | Mock |
| Model | openai/gpt-4o-mini |
| Default temperature | 0.0 |
| Default max_tokens | 300 |
| Content-Type | application/json |
| Authorization format | Bearer authentication |
| Base retry delay | 0.05 seconds |
| Maximum retries | 3 |
| Retryable HTTP status | 429 only |

The request headers contain the Authorization and Content-Type fields.

The request payload contains the model name, messages, temperature and max_tokens.

In offline mode, the client calls `mock_llm.post()` using `mock_llm.URL`.

The offline authentication value is a non-secret placeholder accepted by the supplied mock. It is not a real API credential.

##### HTTP Response Handling

| HTTP status | Meaning | Client behaviour |
|---:|---|---|
| 200 | Successful request | Return generated response text |
| 400 | Invalid request | Raise an error without retrying |
| 401 | Authentication failure | Raise an error without retrying |
| 404 | Endpoint not found | Raise an error without retrying |
| 429 | Rate limit exceeded | Retry with exponential backoff |
| Other non-200 statuses | Unexpected API failure | Raise an error without retrying |

The generated response text is extracted from:

```python
response.json()["choices"][0]["message"]["content"]
```

The client checks the HTTP status before attempting to return the generated text.

##### Exponential Backoff

I configured the following retry constants:

```python
BASE_DELAY = 0.05
MAX_RETRIES = 3
```

The waiting time before each retry is calculated using:

```python
BASE_DELAY * 2 ** n
```

Here, n represents the retry number starting from zero.

| Retry | n | Waiting time |
|---|---:|---:|
| First retry | 0 | 0.05 seconds |
| Second retry | 1 | 0.10 seconds |
| Third retry | 2 | 0.20 seconds |

Only HTTP 429 responses trigger this retry mechanism.

If the initial request and all three retries fail because of rate limiting, the client raises an error rather than retrying indefinitely.

The client maintains request and rate-limit counters to support reproducible experiments in subsequent tasks.

Every function in llm_client.py contains a docstring describing its purpose.

#### D1(b). Authentication and Endpoint Error Demonstrations

I reset the mock counter before each independent demonstration using:

```python
mock_llm.reset()
```

##### Missing Authorization Header

I submitted a request without the Authorization header.

Actual result:

```text
Missing Authorization: 401
```

The mock returned HTTP 401 because the request did not contain valid Bearer authentication.

##### Incorrect Endpoint URL

I submitted a request to an incorrect endpoint URL after resetting the mock.

Actual result:

```text
Wrong URL: 404
```

The mock returned HTTP 404 because the requested endpoint did not match the configured URL.

##### Reference Verification

| Demonstration | Reference status | Actual status | Result |
| --- | --- | --- | --- |
| Missing Authorization header | 401 | 401 | Pass |
| Incorrect endpoint URL | 404 | 404 | Pass |

Both responses matched the official reference values.

Authentication and endpoint errors are not retryable because repeating an incorrectly configured request would not resolve the underlying problem.

#### D1(c). Response Truncation Demonstration

I reset the mock and submitted a chat request with max_tokens set to 3.

The client checks the finish_reason field in the API response.

When finish_reason is length, the client issues a RuntimeWarning to indicate that the response was truncated by the token limit.

Actual result:

```text
Truncated text: I am
Finish reason: length
```

The following warning was also produced:

```text
RuntimeWarning: LLM response truncated: finish_reason=length
```

| Checkpoint | Expected | Actual | Result |
| --- | --- | --- | --- |
| max_tokens | 3 | 3 | Pass |
| Finish reason | length | length | Pass |
| Truncation warning | Generated | Generated | Pass |

The warning is intentional and does not indicate that the Python script failed.

Although the request returned HTTP 200, the generated response was incomplete. This demonstrates why checking the HTTP status alone is insufficient to determine whether a generated answer is complete.

#### D1(d). Demonstration of Stateless Conversation Behaviour

I conducted two independent experiments to demonstrate that the chat API does not automatically retain conversation history.

The mock counter was reset before each experiment.

##### Experiment 1: Without Conversation History

The user message was:

```text
What is my name?
```

No previous conversation messages were included in the request.

Actual response:

```text
I do not know your name.
```

##### Experiment 2: With Conversation History

The second request included the earlier user message stating:

```text
My name is Asha.
```

An assistant reply and the subsequent question were included in the same messages list.

The final user question was:

```text
What is my name?
```

Actual response:

```text
Your name is Asha.
```

##### Conversation History Verification

| Experiment | Expected response | Actual response | Result |
| --- | --- | --- | --- |
| Without history | I do not know your name. | I do not know your name. | Pass |
| With history | Your name is Asha. | Your name is Asha. | Pass |

Both responses matched the official reference exactly.

The experiment demonstrates that conversation context must be explicitly included in the request messages.

The application is responsible for maintaining and supplying relevant conversation history rather than assuming that the API remembers earlier requests.

#### D1(e). Rate-Limit Recovery Experiment

I reset the mock and client counters before executing a loop of 30 simple chat requests.

The supplied mock counts every invocation of post(), including unsuccessful requests.

Every ninth POST request receives an HTTP 429 response.

The client detects the rate-limit response, waits for the appropriate exponential backoff delay and retries the request.

##### Actual Experiment Results

| Metric | Reference | Actual | Result |
| --- | --- | --- | --- |
| Requested successful calls | 30 | 30 | Pass |
| Recovered rate-limited responses | 3 | 3 | Pass |
| Total POST requests | 33 | 33 | Pass |

The observed relationship between successful requests and POST attempts was:

30 successful calls + 3 rate-limited attempts = 33 POST requests

The rate-limited POST request positions were 9, 18 and 27.

Each rate-limited request was successfully recovered on its first retry.

Consequently, the first retry delay of 0.05 seconds was sufficient for each rate-limit event in this experiment.

The client was still configured to permit up to three retries if necessary.

All 30 requested chat completions were completed successfully.

#### D1(f). Live API Configuration

The client supports both offline and live execution without requiring changes to its source code.

Mock mode is the default execution mode.

The following environment variables configure live execution:

| Environment variable | Purpose |
| --- | --- |
| LLM_MODE | Selects mock or live execution |
| LLM_API_KEY | Live API credential |
| OPENROUTER_API_KEY | Alternative environment variable for the live credential |
| LLM_URL | Optional endpoint override |

When LLM_MODE is set to live, the client uses requests.post() instead of mock_llm.post().

The live API credential is read from the environment.

The default live endpoint is the OpenRouter-compatible endpoint specified by the supplied mock, unless an alternative endpoint is configured.

For offline reproduction in PowerShell, the execution mode can be set using:

```powershell
$env:LLM_MODE = "mock"
python llm_client.py
```

To configure live mode, LLM_MODE must be set to live and a valid API credential must be supplied through the supported environment variables.

No real API credentials are hardcoded in the source code or committed to the repository.

Live API execution was not tested because the project requires offline grading using the deterministic mock.

All reported results were obtained using offline mock mode.

#### D1(g). Reusable Client Components

The API client also provides functions that support the later Part D tasks.

| Function | Purpose |
| --- | --- |
| call_llm() | Sends chat requests, handles responses and retries rate limits |
| reset_stats() | Resets client-side experiment counters |
| reset_experiment() | Resets both mock and client experiment state |
| prompt_to_text() | Converts LangChain prompt messages into API-compatible messages and returns generated text |
| demonstrate() | Executes the reproducible D1 demonstrations |

The LangChain adapter allows the same API client to be reused in the ticket classification and structured extraction pipelines.

Centralising request handling avoids implementing separate authentication and rate-limit logic for every copilot component.

#### D1 Actual Execution Output

```text
PART D1 - RELIABLE CHAT API CLIENT
Missing Authorization: 401
Wrong URL: 404
RuntimeWarning: LLM response truncated: finish_reason=length
Truncated text: I am
Finish reason: length
Without history: I do not know your name.
With history: Your name is Asha.
Successful calls: 30
Rate limits recovered: 3
Total POST calls: 33
All D1 demonstrations passed.
```

Python syntax validation was also completed successfully using:

```powershell
python -m py_compile llm_client.py
```

#### D1 Acceptance Criteria Summary

| Requirement | Actual result | Status |
| --- | --- | --- |
| Required call_llm signature | Implemented | Pass |
| Authorization and Content-Type headers | Implemented | Pass |
| Required payload fields | Implemented | Pass |
| Default offline execution | Verified | Pass |
| HTTP 200 response handling | Implemented | Pass |
| Retry HTTP 429 only | Implemented | Pass |
| Maximum three retries | Implemented | Pass |
| Exponential backoff | Implemented | Pass |
| Non-retryable HTTP error handling | Implemented | Pass |
| Missing Authorization demonstration | 401 | Pass |
| Incorrect endpoint demonstration | 404 | Pass |
| Token-limit demonstration | length | Pass |
| Conversation without history | Exact reference response | Pass |
| Conversation with history | Exact reference response | Pass |
| Successful calls | 30 | Pass |
| Recovered rate limits | 3 | Pass |
| Total POST requests | 33 | Pass |
| Live configuration switch | Implemented | Pass |
| Real API credentials excluded from source | Yes | Pass |
| Function docstrings | Included | Pass |

#### D1 Limitations

The offline mock provides deterministic responses and predictable rate-limit behaviour. A real hosted language model may introduce variable response quality, network failures, different rate-limit policies and additional operational costs.

The experiment verified recovery from individual rate-limit events. It did not reproduce every possible production API failure or prolonged service outage.

Live endpoint execution remains untested.

#### D1 Conclusion

I implemented a reusable offline-first chat API client that handles authentication, payload construction, response validation, rate-limit recovery and truncated responses.

The authentication and endpoint demonstrations returned HTTP 401 and HTTP 404 respectively.

The token-limit experiment returned finish_reason length, and the conversation history experiment demonstrated the stateless behaviour of the API.

The rate-limit experiment completed all 30 requested chat completions, recovered three HTTP 429 responses and recorded a total of 33 POST requests.

All required offline demonstration results matched the official reference checkpoints.

The client will be reused in the classification, structured extraction, policy assistant and retention brief components developed in the remaining Part D tasks.

### D2. Prompt Design and Few-Shot Classification

#### Objective and dataset

I compared three prompt designs using the same offline mock and reusable D1 API client. The implementation is in `ticket_classifier.py`.

| Input | Records | Purpose |
|---|---:|---|
| data/raw/tickets.csv | 150 | Evaluation tickets |
| data/raw/few_shot_examples.csv | 13 | Labelled examples |
| Unreadable tickets containing only `...` | 4 | Excluded from D2, retained for D3 |
| Readable tickets | 146 | Evaluated in original order |

The ticket columns are `ticket_id`, `subscriber_id`, `text`, and `true_category`; the example columns are `text` and `label`. The four allowed labels are `billing`, `signal`, `plan_change`, and `cancellation`. Only an exact match to an allowed label counts as valid.

#### LangChain pipeline

I used `ChatPromptTemplate.from_messages` with system and human messages, the D1 adapter and the output parser:

```python
prompt | prompt_to_text | StrOutputParser()
```

The adapter maps LangChain system, human and ai messages to API system, user and assistant roles. The parser returns text; exact-label validity and accuracy are evaluated separately. The human message contains the ticket text. I reset the mock and client counters before each independent run.

#### Weak prompt

```text
TICKET CLASSIFIER. Classify the ticket.
```

Actual example response:

```text
This looks like a cancellation ticket because the customer mentions cancel.
```

The response contains a category but fails the exact-label requirement. Zero valid labels does not mean that every explanatory sentence identified the wrong underlying category.

#### Strong zero-shot prompt

```text
TICKET CLASSIFIER. You are a Tata Play customer support classifier. Classify the customer's ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.
```

The prompt specifies the role, task, allowed labels and output constraint. The actual example response was `cancellation`. No labelled examples were included.

#### Few-shot prompt

The few-shot prompt uses the complete strong zero-shot system prompt followed by all 13 supplied examples, in their original order:

```text
Ticket: Money was debited for my recharge but the balance did not update.
Label: billing

Ticket: I see two charges for one recharge and need a refund.
Label: billing

Ticket: The bill has an extra add-on pack charge that I did not order.
Label: billing

Ticket: Payment went through yesterday but the connection is still off.
Label: billing

Ticket: The screen shows no signal and the box keeps restarting.
Label: signal

Ticket: Pixelation and freezing on all channels in the evening.
Label: signal

Ticket: The picture goes black on the sports channels.
Label: signal

Ticket: I would like to upgrade my pack to the Premium plan.
Label: plan_change

Ticket: Please remove the add-on pack from my plan next month.
Label: plan_change

Ticket: Can I get the HD channels on my current plan?
Label: plan_change

Ticket: Please close my account, I am moving to another city.
Label: cancellation

Ticket: I want to cancel the subscription and return the box.
Label: cancellation

Ticket: Kindly stop the service and disconnect the connection.
Label: cancellation
```

There are four billing examples and three examples for each other category. The mock adds weight to words associated with exactly one label in these examples. The actual example response was `cancellation`.

#### Actual prompt comparison

| Metric | Weak | Strong zero-shot | Few-shot |
|---|---:|---:|---:|
| Tickets evaluated | 146 | 146 | 146 |
| Valid labels | 0 | 146 | 146 |
| Valid-label percentage | 0.00% | 100.00% | 100.00% |
| Correct predictions | 0 | 123 | 142 |
| Incorrect predictions | 146 | 23 | 4 |
| Accuracy | 0.0000% | 84.2466% | 97.2603% |
| Recovered rate limits | 18 | 18 | 18 |
| POST requests | 164 | 164 | 164 |

Accuracy is calculated as correct predictions divided by 146, multiplied by 100. Few-shot prompting added 19 correct classifications, improved accuracy by 13.0137 percentage points and reduced the number of errors by 82.61% (`(23 - 4) / 23 * 100`). The strong prompt fixed output-format compliance, while the examples improved classification accuracy.

The three independent experiments completed 438 successful requests, recovered 54 rate limits and made 492 POST requests. Each run required 146 + 18 = 164 POST attempts. All reference counts matched exactly.

#### Few-shot misclassification analysis

| Ticket ID | True category | Zero-shot | Few-shot |
|---|---|---|---|
| T0041 | plan_change | billing | billing |
| T0094 | cancellation | signal | signal |
| T0110 | signal | signal | cancellation |
| T0136 | signal | signal | cancellation |

**T0041**

> Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.

The recharge was successful and is only background information. The actual request is to change the plan, but both prompts prioritised billing-related language.

**T0094**

> I want to cancel my subscription because the picture keeps freezing.

The signal problem is the reason for cancellation. Both prompts focused on the technical issue instead of the primary requested action.

**T0110**

> Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.

The customer explicitly rejects cancellation and requests help with the signal. The few-shot prediction failed to handle negation, although the zero-shot prediction was correct.

**T0136**

> Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.

This shows the same negation problem as T0110. The requested assistance is technical, not cancellation.

All four errors involve multiple possible intents. The mock's keyword and example-based scoring does not reliably distinguish the requested action from background details, reasons for a request or negated intentions. Few-shot prompting improved overall accuracy but made two previously correct predictions incorrect.

I would instruct a real classifier to prioritise the requested action and ignore negated intentions, and add examples covering these cases before evaluating on a separate dataset. These are proposed improvements, not changes made to the supplied 13-example experiment or mock.

#### Chain-of-thought prompting

Additional reasoning can be worth the token cost for complex multi-step tasks, such as interpreting conflicting policy conditions. It is unnecessary for this simple four-label output task, where few-shot prompting already achieves 97.26% accuracy.

#### Output file and verification

The script saves `outputs/ticket_classification.csv` without the pandas index. The required header is:

```text
ticket_id,true_category,zero_shot,few_shot
```

| Verification | Actual | Status |
|---|---|---|
| File exists | Yes | Pass |
| Records | 146 | Pass |
| Unique ticket IDs | 146 | Pass |
| Columns | 4, in required order | Pass |
| Few-shot errors | 4 | Pass |
| Weak reference counts | 0 valid, 0 correct, 18 recovered, 164 POSTs | Pass |
| Zero-shot reference counts | 146 valid, 123 correct, 18 recovered, 164 POSTs | Pass |
| Few-shot reference counts | 146 valid, 142 correct, 18 recovered, 164 POSTs | Pass |

PowerShell independently confirmed the file existence, row count, header and four error records. The Python script also reloads the CSV and checks that the saved records match its generated predictions.

#### D2 Limitations and Conclusion

These results describe a synthetic dataset and a deterministic mock, not real customer support accuracy. A production classifier would need representative data, independent evaluation and a fallback for ambiguous requests.

Strong zero-shot prompting produced valid labels for all 146 readable tickets and correctly classified 123. Few-shot prompting increased the correct count to 142 while preserving exact-label compliance. All D2 numerical reference checks passed, and the required CSV was generated. D3 extends this work with structured extraction.
### D3. Validated Structured Extraction

#### Objective and schema

I implemented `ticket_extractor.py` to turn unstructured support tickets into validated records using the D1 client, LangChain Core and Pydantic v2. Unlike D2, all 150 tickets were processed in their original file order, including the four unreadable tickets.

```python
class TicketRecord(BaseModel):
    subscriber_id: Optional[str]
    category: Literal['billing', 'signal', 'plan_change', 'cancellation', 'other']
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool
```

The subscriber ID field is required in the record but may contain null when no identifier is present in the ticket. The category is restricted to five permitted values, urgency must be an integer between 1 and 5, and wants_refund is a Boolean.

#### D3(a). Hand-written validation examples

I used `TicketRecord.model_validate()` to test compatible type conversion and invalid values without making API requests. The actual results were:

| Input | Result | Error field | Error type |
|---|---|---|---|
| urgency="3" | Converted to integer 3 | None | None |
| urgency=9 | Rejected | urgency | less_than_equal |
| category="refund" | Rejected | category | literal_error |

Pydantic converts compatible input types but rejects values that violate the schema. A refund request is represented by the wants_refund field, not by adding a new category.

#### D3(b). Prompt and output parser

I created `PydanticOutputParser(pydantic_object=TicketRecord)` and inserted its generated format instructions into the system prompt using `prompt.partial(format_instructions=parser.get_format_instructions())`.

The system prompt starts with:

```text
TICKET EXTRACTOR. Extract the support ticket fields. Return one JSON object only. Use null for an unknown subscriber ID.
```

The generated format instructions follow this text. The human message is exactly the original ticket text, including any subscriber ID embedded in it. The separate subscriber_id column in the input CSV is not supplied to the model.

The chain is `prompt | generate | parser`. The generate function calls the existing `prompt_to_text()` adapter and captures the raw reply before the Pydantic parser runs. A MessagesPlaceholder holds validation retry history while leaving the initial human message unchanged.

#### D3(c). Validation retries and failure handling

I reset both mock and client counters before processing the dataset. When the parser raises OutputParserException, the script retains the invalid response as an assistant message and appends a human message beginning `VALIDATION ERROR:` followed by the parser error. The original ticket remains in the prompt on each retry.

Each ticket has at most three extraction attempts: one initial request and up to two validation retries. If all attempts fail, the script saves a manual_review record with a null record value and continues processing the remaining tickets. The HTTP 429 retries handled by D1 are independent of these validation retries.

First-attempt failures are inspected using `json.loads()` and Pydantic validation to distinguish malformed JSON from valid JSON with invalid field values.

#### D3(d). Actual extraction results

| Metric | Reference | Actual | Result |
|---|---:|---:|---|
| Tickets processed | 150 | 150 | Pass |
| Valid on first attempt | 118 | 118 | Pass |
| Valid after one retry | 28 | 28 | Pass |
| Valid after two retries | 0 | 0 | Pass |
| Manual review | 4 | 4 | Pass |
| First-attempt failures | 32 | 32 | Pass |
| Total valid records | 146 | 146 | Pass |
| Refund requests among valid records | 31 | 31 | Pass |
| Null subscriber IDs among valid records | 75 | 75 | Pass |
| Recovered rate limits | 23 | 23 | Pass |
| Successful API extraction requests | 186 | 186 | Pass |
| Total POST calls | 209 | 209 | Pass |

Initial extraction success was 118/150 = 78.67%. Final extraction success was 146/150 = 97.33%, an increase of 18.67 percentage points using unrounded values. Validation retries recovered 28/32 = 87.50% of initial failures.

The 186 successful API responses comprise 150 initial requests, 32 first retries and 4 second retries. Including 23 recovered HTTP 429 responses gives 209 POST attempts. A successful HTTP response does not necessarily contain a valid extraction.

##### First-attempt failure breakdown

| Failure group | Specific failure | Count |
|---|---|---:|
| Invalid JSON | Chatty prose with malformed JSON | 12 |
| Invalid JSON | Unreadable tickets | 4 |
| Schema violation | Urgency outside allowed range | 6 |
| Schema violation | Category outside permitted literals | 10 |
| Total | | 32 |

Malformed JSON accounts for 16 failures and schema violations account for another 16, each representing 50% of first-attempt failures. The 28 readable failures were recovered on the first retry; the four unreadable tickets remained invalid.

##### Manual review cases

| Ticket ID | Status | Attempts | Record |
|---|---|---:|---|
| T0018 | manual_review | 3 | null |
| T0059 | manual_review | 3 | null |
| T0104 | manual_review | 3 | null |
| T0141 | manual_review | 3 | null |

The script verifies that these IDs correspond exactly to the unreadable tickets. In production I would send these cases to a human support agent, who could request clarification from the customer, instead of inventing fields or retrying indefinitely.

#### D3(e). JSONL output and verification

The required output is `outputs/ticket_extractions.jsonl`, containing one JSON object per original ticket. Each object has ticket_id, status, attempts and record fields. Valid records are serialised using `model_dump_json()` and embedded as JSON objects; manual review records contain JSON null.

Actual first two output records:

```json
{"ticket_id": "T0001", "status": "valid", "attempts": 1, "record": {"subscriber_id": "TP02169", "category": "cancellation", "urgency": 5, "wants_refund": false}}
{"ticket_id": "T0002", "status": "valid", "attempts": 1, "record": {"subscriber_id": "TP01419", "category": "billing", "urgency": 5, "wants_refund": true}}
```

Actual first manual review record:

```json
{"ticket_id": "T0018", "status": "manual_review", "attempts": 3, "record": null}
```

| Output check | Actual result |
|---|---|
| File exists | Yes |
| JSONL lines | 150 |
| Valid records | 146 |
| Manual review records | 4 |
| Original ticket order preserved | Pass |
| Saved records match generated records | Pass |
| Valid records revalidated against TicketRecord | Pass |
| Manual review records have three attempts and null record | Pass |

PowerShell independently confirmed the file existence, line count, first two records and status distribution. The script finished with `All D3 reference checks passed.`

#### D3 Limitations and Conclusion

The deterministic mock corrects its predefined errors when it receives validation feedback. A real model may continue producing invalid responses, or return syntactically valid records with incorrect semantic content. Schema validation therefore does not establish that every extracted category, urgency or refund flag is factually correct.

The bounded retry strategy recovered 28 initial failures and produced 146 valid records from 150 tickets, while routing four unreadable tickets for manual review. All numerical reference checks matched exactly. The same validation and retry principles will be reused for retention briefs in D5. D5 will reuse these validation principles.

### D4. Retrieval-Augmented Policy Assistant

#### D4(a) Chunking

`policy_assistant.py` reads the five synthetic policy files as UTF-8 text. The function `chunk_text(text, size=400, overlap=60)` returns exact character slices starting at 0, 340, 680 and subsequent positions while `start + overlap < len(text)`. This avoids a final chunk consisting entirely of previously covered text.

```python
return [text[start:start + size]
        for start in range(0, len(text) - overlap, size - overlap)]
```

| Policy file | 400/60 chunks | 200/30 chunks |
|---|---:|---:|
| cancellation_policy.txt | 2 | 4 |
| plan_change_policy.txt | 3 | 5 |
| recharge_and_refund_policy.txt | 3 | 6 |
| retention_offers_policy.txt | 3 | 5 |
| technical_support_policy.txt | 2 | 5 |
| Total | 13 | 25 |

#### D4(b) Embeddings and vector storage

I used `embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`, not the ONNX alternative. The ChromaDB collection uses `chromadb.Client()` in memory and explicitly sets `configuration={"hnsw": {"space": "cosine"}}`. Each chunk has a unique filename-and-index ID and metadata fields `source` and `chunk`. `retrieve(query, k=3)` returns ranked dictionaries containing source, similarity (`1 - distance`) and original chunk text.

The first successful run downloaded the pretrained model (90.9 MB weights) to the local Hugging Face cache. Internet access is needed for the initial model download, but no hosted LLM or paid API key is required. The unauthenticated-download and Windows symlink warnings did not prevent execution. Model weights and vector indexes are not required in the repository.

#### D4(c) Retrieval evaluation

The evaluation file `data/raw/policy_eval.csv` contains 16 questions with columns `question`, `expected_file`, `expected_fact`. Twelve are answerable and four have blank expected values. The keyword baseline extracts unique lowercase words using `re.findall(r"[a-z]+", text.lower())`, subtracts `mock_llm.STOP`, counts shared words against each full policy file and breaks ties alphabetically.

| Metric | Actual | Reference |
|---|---:|---:|
| Semantic top-1 correct file | 12/12 (100%) | 12/12 |
| Semantic top-3 correct file | 12/12 (100%) | 12/12 |
| Keyword top-1 correct file | 9/12 (75%) | 9/12 |
| Expected fact present in top-3 chunks | 12/12 | 12/12 |

Meaning-based retrieval captures paraphrases such as top-up money and failed automatic payments even when their wording differs from the policy text. Keyword overlap misses these relationships and can rank an unrelated policy higher, as happened for three questions (a 25 percentage-point difference).

| Question (short description) | Expected file | Top-1 similarity | Expected fact | Keyword top-1 file |
|---|---|---:|---|---|
| Deducted top-up money | recharge_and_refund_policy.txt | 0.636555 | 5 working days | cancellation_policy.txt |
| Cash refund | recharge_and_refund_policy.txt | 0.574501 | 10 working days | recharge_and_refund_policy.txt |
| Wrong subscriber ID | recharge_and_refund_policy.txt | 0.438548 | 24 hours | recharge_and_refund_policy.txt |
| Failed automatic payment | recharge_and_refund_policy.txt | 0.453095 | twice | cancellation_policy.txt |
| Cheaper pack | plan_change_policy.txt | 0.491950 | next billing cycle | retention_offers_policy.txt |
| Extra channel packs | plan_change_policy.txt | 0.407243 | maximum of 3 | plan_change_policy.txt |
| HD box cost | plan_change_policy.txt | 0.616881 | INR 250 | plan_change_policy.txt |
| Long-term subscriber discount | retention_offers_policy.txt | 0.611945 | 15 percent | retention_offers_policy.txt |
| Consecutive offers | retention_offers_policy.txt | 0.482157 | 180 days | retention_offers_policy.txt |
| Freezing picture | technical_support_policy.txt | 0.333993 | 2 hours | technical_support_policy.txt |
| Premium engineer visit | technical_support_policy.txt | 0.539771 | 24 hours | technical_support_policy.txt |
| Box non-return fee | cancellation_policy.txt | 0.575731 | INR 1,000 | cancellation_policy.txt |

For every answerable question the semantic top-1 source equals the expected file and the expected fact is present in the retrieved context and grounded answer.

| Unanswerable question | Semantic top-1 source | Similarity | Keyword top-1 source |
|---|---|---:|---|
| Cricket World Cup winner | recharge_and_refund_policy.txt | 0.069392 | cancellation_policy.txt |
| Paneer butter masala recipe | plan_change_policy.txt | -0.046615 | cancellation_policy.txt |
| Student discount | retention_offers_policy.txt | 0.295445 | retention_offers_policy.txt |
| International roaming on mobile app | plan_change_policy.txt | 0.303702 | cancellation_policy.txt |

International roaming comes closest to being mistaken for an answerable question, with similarity 0.303702 to the plan change policy. It concerns a service feature, making it semantically closer to the policy domain despite the absence of the requested information.

#### D4(d) Threshold calibration and grounded answers

| Top-1 similarity statistic | Answerable | Unanswerable |
|---|---:|---:|
| Minimum | 0.333993 | -0.046615 |
| Maximum | 0.636555 | 0.303702 |
| Mean | 0.513531 | 0.155481 |

The exact lowest answerable similarity was 0.33399319648742676 and the highest unanswerable similarity was 0.3037024736404419. Their midpoint is **0.3188478350639343**, with a separation gap of 0.030291 (approximately 0.015145 on either side). A different embedding build or unseen question could cross this narrow threshold. Calibration and reporting use the same 16 questions, so this result is not an independent estimate of generalization.

`answer(question)` retrieves three chunks and returns the exact fallback `I don't have enough information to answer that.` with an empty source list when the best similarity is below the threshold, without calling the LLM. Otherwise the system prompt starts with `POLICY ASSISTANT` and instructs the model to use only the context. The human message uses `CONTEXT:` followed by three filename-tagged chunks separated by blank lines, then `QUESTION:` and the original question. The LangChain pipeline uses `ChatPromptTemplate | prompt_to_text | StrOutputParser()` and the D1 client. The ungrounded comparison uses `POLICY ASSISTANT. Answer the question.` without threshold or policy context.

| Question (short description) | Grounded answer (actual fact and conditions) |
|---|---|
| Deducted top-up money | Returned to original payment method within 5 working days if debited but recharge fails. |
| Cash refund | Paid to subscriber bank account after verification within 10 working days. |
| Wrong subscriber ID | Transfer within 24 hours only if amount has not been used. |
| Failed automatic payment | Retried twice, 24 hours apart, before suspension. |
| Cheaper pack | Downgrade next billing cycle; only once every 90 days. |
| Extra channel packs | Maximum of 3 add-on packs at a time. |
| HD box cost | Swap free for Premium; INR 250 for other plans. |
| Long-term subscriber discount | High risk, tenure at least 12 months: 15 percent on next three recharges. |
| Consecutive offers | No new offer if one accepted in last 180 days. |
| Freezing picture | Remote refresh attempted within 2 hours of call. |
| Premium engineer visit | Within 48 hours if problem continues, or 24 hours for Premium and Premium Plus. |
| Box non-return fee | Return within 15 days of closure or INR 1,000 charge. |
| Cricket World Cup winner | I don't have enough information to answer that. |
| Paneer butter masala recipe | I don't have enough information to answer that. |
| Student discount | I don't have enough information to answer that. |
| International roaming on mobile app | I don't have enough information to answer that. |

All 12 answerable responses contained the expected fact and all four unanswerable responses returned the exact fallback. All 16 ungrounded responses were identical: `As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.` This invented statement is not grounded in the supplied context and is not a real Tata Play policy. Grounded answer sources identify retrieved documents, not necessarily a verified citation for each individual claim.

#### D4(e) Chunk-size experiment

The collection was rebuilt with size 200 and overlap 30 using the same embedding function. The original threshold was retained, and all 12 answerable questions were evaluated again. Correctness checks use case-insensitive whitespace-normalized fact containment, allowing sentence fragments with stray line breaks.

| Question (short description) | 200/30 top-1 similarity | Fact in top 3 | Grounded fact correct |
|---|---:|---|---|
| Deducted top-up money | 0.627476 | Yes | Yes |
| Cash refund | 0.602214 | Yes | No |
| Wrong subscriber ID | 0.488037 | Yes | Yes |
| Failed automatic payment | 0.444253 | No | No |
| Cheaper pack | 0.494806 | Yes | No |
| Extra channel packs | 0.422160 | Yes | Yes |
| HD box cost | 0.567098 | Yes | Yes |
| Long-term subscriber discount | 0.546512 | Yes | No |
| Consecutive offers | 0.529232 | Yes | Yes |
| Freezing picture | 0.417208 | Yes | Yes |
| Premium engineer visit | 0.581767 | Yes | Yes |
| Box non-return fee | 0.596425 | Yes | Yes |

| Metric | 400/60 | 200/30 |
|---|---:|---:|
| Total chunks | 13 | 25 |
| Correct fact in top-3 chunks | 12/12 (100%) | 11/12 (91.67%) |
| Correct grounded answer | 12/12 (100%) | 8/12 (66.67%) |

Smaller chunks cut sentences and separate relevant conditions from the facts, reducing the context available to the model. Even when the expected fact is somewhere in the top three chunks, the model can select an incomplete or unrelated fragment instead; this explains the additional three answer failures beyond the one retrieval failure.

The failed automatic-payment question returned the fallback despite passing the similarity threshold. The other three incorrect responses involved cash refund timing, downgrade timing and the loyalty discount. I retained 400/60 for the retention copilot because it recovered every expected fact with fewer chunks.

#### API reliability and output verification

| Metric | Main 400/60 experiment | 200/30 experiment |
|---|---:|---:|
| Successful model requests | 28 | 12 |
| Rate-limited responses | 3 | 1 |
| Recovered rate limits | 3 | 1 |
| Total POST calls | 31 | 13 |
| Length responses | 0 | 0 |
| Last finish reason | stop | stop |

The main experiment makes 12 grounded calls and 16 ungrounded calls; the four threshold-based refusals require no model call. All rate limits were recovered.

Output: `outputs/rag_eval.csv` (16 records, seven columns).

```text
question,expected_file,top1_source,top1_similarity,hit_at_3,grounded_answer,ungrounded_answer
```

PowerShell verified file existence, row count and exact header. All eight terminal reference comparisons passed (top-1, top-3, keyword, 400/60 fact retrieval, 400/60 grounded answers, fallback, 200/30 fact retrieval and 200/30 grounded answers).

#### Reproducibility and limitations

Run `python policy_assistant.py` from the project root after generating data and installing requirements. During development, the initial file lacked its main execution guard; adding `if __name__ == "__main__": main()` resolved that issue. Windows Application Control then temporarily blocked `chromadb_rust_bindings.pyd` (Code Integrity event 3077). A subsequent standalone ChromaDB initialization and full execution succeeded without changing the required dependencies; a permanent resolution of the Windows policy issue has not been established. ChromaDB 1.5.9 and sentence-transformers 6.3.0 were installed, and `pip check` reported no broken requirements.

These results are from synthetic policies and a deterministic mock, not a production LLM or a real Tata Play policy evaluation. Fact containment does not prove complete semantic correctness, and the narrow calibrated threshold should be independently evaluated before deployment. D4 reference checks passed; D5 integration is documented below.

### D5. Integrated Retention Copilot

#### Integration and shared features

`copilot.py` exposes `build_brief(subscriber_id)` and processes the 15 subscribers from `outputs/retention_priority.csv` in their revenue-at-risk order. The shared `scripts/churn_features.py` function `build_modelling_table()` now accepts an optional SQLite connection, while retaining its original CSV default for Part B. The original trained pipeline in `outputs/churn_model.joblib` is loaded, not retrained. The same six-month window (2025-10-01 through 2026-03-31 inclusive), 16 predictor columns, missing-value treatment and split seed are preserved. SQL independently obtains tenure and failed recharge count using a left join and zero for missing counts; the shared feature builder derives successful and failed recharge counts and recency from recharge history. Missing SQLite `None` values are converted to `NaN` before scoring. Subscriber segment is read from `outputs/segments.csv` and checked against the priority file.

| Verification | Actual result |
|---|---:|
| Modelling table shape | (2400, 20) |
| Successful recharges | 11442 |
| Failed recharges | 1422 |
| Missing recency | 76 |
| Missing success and failure counts | 0 each |
| Train / validation / test rows | 1440 / 480 / 480 |
| Train / validation / test churners | 308 / 103 / 103 |
| Matching SQLite and CSV feature rows | 2400 |
| Matching saved test membership | 480 |
| Matching saved test probabilities to four decimals | 480 |
| Maximum absolute test probability difference | 0.0 |
| Matching priority probabilities to four decimals | 15 |

Risk bands are High for probability >= 0.40, Medium for probability >= 0.20 and < 0.40, and Low otherwise. These bands are separate from the Part B classification threshold of 0.30.

#### Policy retrieval and validation

The D4 retrieval implementation uses the 400-character chunks with 60-character overlap and retrieves three chunks with this query:

```text
retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges
```

The system prompt starts with `RETENTION BRIEF`, requires one JSON object only and restricts the answer to the policy context. The user prompt contains `FACTS:` followed by subscriber ID, risk band, integer tenure and failed-recharge counts, and segment; a blank line precedes `POLICY CONTEXT:` and the three retrieved chunks, each labelled with its filename in square brackets.

The LangChain prompt-to-client-to-parser pipeline uses a Pydantic `RetentionBrief` schema:

| Field | Type |
|---|---|
| subscriber_id | str |
| risk_band | Literal[High, Medium, Low] |
| recommended_action | str |
| policy_source | str |

On a parser or consistency failure, the actual previous reply and a `VALIDATION ERROR:` message are appended to the history. A maximum of two validation retries is allowed before manual review. HTTP 429 retries are handled separately by the D1 client. The returned ID and band must match the facts; the source must exist, be retrieved, and equal `retention_offers_policy.txt`. The action must match the policy rule below, evaluated in order.

| Condition | Required action | Actual count |
|---|---|---:|
| High and failed recharges >= 3 | Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Otherwise High and tenure >= 12 months | Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Otherwise High | Offer a free add-on pack for 2 months. | 6 |
| Medium or Low | No retention offer applies; keep monitoring the account. | 1 |

#### Actual results for all priority subscribers

| Subscriber | Churn probability | Risk band | Tenure (months) | Failed recharges | Segment | Action |
|---|---:|---|---:|---:|---|---|
| TP00798 | 0.817617 | High | 13 | 3 | Premium | Auto-renew and grace extension |
| TP02346 | 0.727023 | High | 52 | 4 | Premium | Auto-renew and grace extension |
| TP02228 | 0.582773 | High | 22 | 1 | Premium | 15% discount |
| TP00923 | 0.531902 | High | 46 | 1 | Premium | 15% discount |
| TP00986 | 0.704551 | High | 0 | 0 | At-Risk | Free add-on |
| TP00453 | 0.575806 | High | 6 | 1 | At-Risk | Free add-on |
| TP00061 | 0.688686 | High | 0 | 0 | At-Risk | Free add-on |
| TP01620 | 0.653276 | High | 5 | 1 | At-Risk | Free add-on |
| TP00188 | 0.657227 | High | 38 | 3 | Established | Auto-renew and grace extension |
| TP02317 | 0.442878 | High | 34 | 2 | Premium | 15% discount |
| TP01548 | 0.366243 | Medium | 34 | 2 | Premium | Monitor |
| TP01015 | 0.402137 | High | 16 | 2 | Premium | 15% discount |
| TP00834 | 0.651290 | High | 10 | 2 | At-Risk | Free add-on |
| TP00447 | 0.443485 | High | 1 | 0 | At-Risk | Free add-on |
| TP02113 | 0.745417 | High | 50 | 3 | Established | Auto-renew and grace extension |

| Risk band | Count |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |
| Total | 15 |

All 15 briefs were valid on their first attempt, with zero manual reviews and 15 correct policy sources. All rescored probabilities matched the saved values to four decimals. The illustrative reference has 13 High and 2 Medium subscribers; this run has 14 High and 1 Medium because TP01015 has probability 0.40213653840526403, above the 0.40 cutoff. The observed counts follow the actual model and policy rule rather than forcing the illustrative counts.

| API / output check | Actual |
|---|---:|
| Successful LLM requests | 15 |
| Validation retries | 0 |
| HTTP 429 responses recovered | 1 |
| Total POST requests | 16 |
| Truncated responses | 0 |
| JSONL records | 15 |
| Valid briefs | 15 |
| Manual review | 0 |

Output: `outputs/retention_briefs.jsonl`, one line per priority subscriber, containing the facts, status, attempts and validated brief. Example (first actual record):

```json
{
  "facts": {
    "subscriber_id": "TP00798",
    "churn_probability": 0.8176170892177579,
    "rescored_probability": 0.8176170892177579,
    "risk_band": "High",
    "tenure_months": 13,
    "failed_recharges_6m": 3,
    "segment": "Premium"
  },
  "status": "valid",
  "attempts": 1,
  "brief": {
    "subscriber_id": "TP00798",
    "risk_band": "High",
    "recommended_action": "Offer an auto-renew setup call and a 7 day grace extension.",
    "policy_source": "retention_offers_policy.txt"
  }
}
```

Run `python copilot.py` after the previous reproduction commands. Both updated Python files compiled successfully, and all D5 consistency and policy checks passed in mock mode. The run emitted nonfatal pandas deprecation warnings for `set_index(verify_integrity=True)` and an unauthenticated Hugging Face warning; neither affected the results. The embedding model was already cached from D4. A clean environment may need an initial internet download of the pretrained embedding model; no hosted LLM key is required in mock mode.

## Limitations and Next Steps

1. **Synthetic data and policies:** the generated subscribers, recharges, ticket text and policies are not real Tata Play records. Validate with authorized real data and current policies before operational use.
2. **Single time window:** the March 2026 snapshot and April churn outcome do not establish stability over time. Evaluate with multiple chronological snapshots and monitor drift.
3. **Deterministic mock LLM:** the measured classification, extraction, policy and brief performance is specific to the supplied mock. A real model would require independent testing, privacy safeguards, and cost and latency assessment.
4. **Retrospective priority ranking:** the top 15 are drawn from the Part B test population, with observed churn used for evaluation. This is not a prospective campaign or a causal estimate of retention uplift. Evaluate on a new untouched population and use controlled experiments to measure actual offer effectiveness.
5. **Narrow retrieval threshold margin:** the 0.030291 similarity separation was measured on the same 16 questions used for calibration. Validate on independent and adversarial questions, including near-policy but unsupported requests.
6. **Schema and policy limitations:** valid JSON and matching rule text do not establish general semantic correctness or complete offer eligibility. For example, the mock policy also restricts repeat offers within 180 days, but the brief facts do not include past offer acceptance. Check eligibility history and require human approval before contacting customers or granting offers.
7. **Environment reproducibility:** Windows Application Control intermittently blocked compiled dependencies; subsequent runs succeeded, but a permanent resolution was not established. Use an approved environment and verify a fresh clone. The pandas deprecation warning should be addressed in future maintenance by explicitly checking index uniqueness.
8. **Business assumptions:** the fixed INR 1200 and INR 300 error costs and predicted revenue at risk are modelling assumptions, not measured campaign profit. Re-estimate costs and customer responses using validated operational evidence.

## Project Conclusion

Parts A through D have been executed locally and the documented numerical and consistency checks passed or matched the allowed reference variation. The integrated prototype combines cleaned data, SQL, a saved churn pipeline, segmentation, revenue-at-risk prioritization, structured support extraction, semantic policy retrieval and validated retention recommendations. The final local execution is not an official grade or proof of production readiness. A clean-clone reproduction audit and public repository submission remain to be verified.
