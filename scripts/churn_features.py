
"""Shared as-of-date feature construction for Part B and the SQLite copilot."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / 'data' / 'clean'
SNAPSHOT_DATE = pd.Timestamp('2026-03-31')
WINDOW_START = pd.Timestamp('2025-10-01')
RANDOM_STATE = 42
NUMERIC_FEATURES = [
    'tenure_months', 'age', 'add_on_count', 'monthly_recharge_inr',
    'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week',
    'channels_watched', 'support_calls_90d', 'n_success_6m',
    'n_failed_6m', 'recency_days',
]
CATEGORICAL_FEATURES = ['city', 'plan_id', 'payment_mode', 'auto_renew']
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = 'churned'
LEAKAGE_COLUMNS = ['closure_request_logged', 'next_cycle_recharge_inr']


def build_modelling_table(connection=None):
    """Build identical snapshot features from clean CSVs or a SQLite connection."""
    if connection is None:
        subscribers = pd.read_csv(CLEAN_DIR / 'subscribers.csv')
        recharges = pd.read_csv(CLEAN_DIR / 'recharges.csv', parse_dates=['recharge_date'])
    else:
        subscribers = pd.read_sql_query('SELECT * FROM subscribers ORDER BY rowid', connection)
        recharges = pd.read_sql_query('SELECT * FROM recharges ORDER BY rowid', connection,
                                      parse_dates=['recharge_date'])
    subscribers = subscribers.replace({None: np.nan})
    recharges = recharges.replace({None: np.nan})
    assert subscribers['subscriber_id'].is_unique
    assert recharges['recharge_id'].is_unique
    dates = pd.to_datetime(recharges['recharge_date'])
    window = recharges.loc[dates.between(WINDOW_START, SNAPSHOT_DATE)].copy()
    success = window.loc[window['status'].eq('success')]
    failed = window.loc[window['status'].eq('failed')]
    ids = subscribers['subscriber_id']
    subscribers['n_success_6m'] = ids.map(success.groupby('subscriber_id').size()).fillna(0).astype(int)
    subscribers['n_failed_6m'] = ids.map(failed.groupby('subscriber_id').size()).fillna(0).astype(int)
    last_success = success.groupby('subscriber_id')['recharge_date'].max()
    subscribers['recency_days'] = (SNAPSHOT_DATE - pd.to_datetime(ids.map(last_success))).dt.days
    assert subscribers['n_success_6m'].sum() == len(success)
    assert subscribers['n_failed_6m'].sum() == len(failed)
    assert subscribers['recency_days'].dropna().ge(0).all()
    return subscribers[['subscriber_id', *FEATURES, *LEAKAGE_COLUMNS, TARGET]].copy()


def split_modelling_table(modelling):
    """Return reproducible stratified 60/20/20 train, validation and test frames."""
    development, test = train_test_split(modelling, test_size=0.2,
                                        stratify=modelling[TARGET], random_state=RANDOM_STATE)
    train, validation = train_test_split(development, test_size=0.25,
                                         stratify=development[TARGET], random_state=RANDOM_STATE)
    sets = [set(frame['subscriber_id']) for frame in (train, validation, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, sets)) == len(modelling)
    return train, validation, test


def main():
    """Report reproducible feature and split checks without training any model."""
    table = build_modelling_table()
    print('Modelling shape:', table.shape)
    print('Successful recharges:', table['n_success_6m'].sum())
    print('Failed recharges:', table['n_failed_6m'].sum())
    print('Missing recency:', table['recency_days'].isna().sum())
    print('Missing counts:', table[['n_success_6m', 'n_failed_6m']].isna().sum().to_dict())
    for name, frame in zip(('Train', 'Validation', 'Test'), split_modelling_table(table)):
        print(name, len(frame), 'retained:', int(frame[TARGET].eq(0).sum()),
              'churned:', int(frame[TARGET].eq(1).sum()), 'rate:', f'{frame[TARGET].mean():.2%}')
    print(table[['subscriber_id', 'n_success_6m', 'n_failed_6m', 'recency_days']].head().to_string(index=False))


if __name__ == '__main__':
    main()

