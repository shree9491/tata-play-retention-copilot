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