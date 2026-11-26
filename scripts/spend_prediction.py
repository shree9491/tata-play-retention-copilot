from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
SUBSCRIBERS_PATH = ROOT / 'data' / 'clean' / 'subscribers.csv'
RANDOM_STATE = 42
VIEWING_FEATURES = [
    'hours_watched_per_week', 'hd_hours_per_week',
    'sports_hours_per_week', 'channels_watched'
]
SPEND_FEATURES = [
    'monthly_recharge_inr', 'tenure_months',
    *VIEWING_FEATURES, 'support_calls_90d'
]
TARGET = 'next_cycle_recharge_inr'
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def print_table(table):
    print(table.to_string(index=False, float_format=lambda x: f'{x:.6f}'))


def load_subscribers():
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    required = ['subscriber_id', 'churned', TARGET, *SPEND_FEATURES]
    assert set(required).issubset(subscribers.columns)
    assert len(subscribers) == 2400
    assert subscribers['subscriber_id'].is_unique
    assert subscribers['churned'].isin([0, 1]).all()
    assert np.isfinite(subscribers[SPEND_FEATURES].to_numpy(dtype=float)).all()
    return subscribers


def analyze_correlations(subscribers):
    print('\nC3(a) - PEARSON CORRELATION ANALYSIS')
    corr = subscribers[VIEWING_FEATURES].corr(method='pearson')
    print(corr.to_string(float_format=lambda x: f'{x:.6f}'))
    rows = []
    for a, b in combinations(VIEWING_FEATURES, 2):
        r = float(corr.loc[a, b])
        rows.append({'feature_1': a, 'feature_2': b, 'correlation': r,
                     'absolute_above_0.9': abs(r) > 0.9})
    pairs = pd.DataFrame(rows)
    print('\nALL SIX UNIQUE FEATURE PAIRS')
    print_table(pairs)
    high = pairs.loc[pairs['absolute_above_0.9']]
    print('\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9')
    print_table(high)
    print('Number of highly correlated pairs:', len(high))
    print('Correlation analysis uses all 2400 subscribers.')
    return corr, high


def split_spend_data(subscribers):
    retained = subscribers.loc[subscribers['churned'] == 0].copy()
    assert len(retained) == 1886
    assert np.isfinite(retained[TARGET].to_numpy(dtype=float)).all()
    X = retained[SPEND_FEATURES]
    y = retained[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    assert len(X_train) == 1508 and len(X_test) == 378
    assert set(X_train.index).isdisjoint(X_test.index)
    print('\nSPEND DATA VERIFICATION')
    print('Retained subscribers:', len(retained))
    print('Excluded churned subscribers:', len(subscribers) - len(retained))
    print('Training rows:', len(X_train))
    print('Test rows:', len(X_test))
    print('Missing retained targets:', y.isna().sum())
    print('Input features:', ', '.join(SPEND_FEATURES))
    print('Target:', TARGET)
    return X_train, X_test, y_train, y_test


def build_pipeline(model):
    return Pipeline([('scaler', StandardScaler()), ('model', model)])


def fit_spend_models(X_train, X_test, y_train, y_test):
    print('\nC3(b) - SPEND REGRESSION MODELS')
    print('CV folds: 5; scoring: r2; alpha grid:', ALPHAS)
    linear = build_pipeline(LinearRegression())
    linear_cv = cross_val_score(linear, X_train, y_train, cv=5, scoring='r2', error_score='raise')
    linear.fit(X_train, y_train)
    models = {'Linear Regression': linear}
    cv_scores = {'Linear Regression': float(linear_cv.mean())}
    best_alphas = {'Linear Regression': None}
    for name, estimator in [('Ridge', Ridge()), ('Lasso', Lasso(max_iter=10000))]:
        search = GridSearchCV(build_pipeline(estimator), {'model__alpha': ALPHAS},
                              cv=5, scoring='r2', refit=True, error_score='raise')
        search.fit(X_train, y_train)
        models[name] = search.best_estimator_
        cv_scores[name] = float(search.best_score_)
        best_alphas[name] = search.best_params_['model__alpha']
        print(f'\n{name.upper()} GRID SEARCH')
        print_table(pd.DataFrame({
            'alpha': search.cv_results_['param_model__alpha'],
            'mean_cv_r2': search.cv_results_['mean_test_score'],
            'std_cv_r2': search.cv_results_['std_test_score'],
            'rank': search.cv_results_['rank_test_score']
        }))
        print('Best alpha:', best_alphas[name])
    results = []
    for name, pipeline in models.items():
        predictions = pipeline.predict(X_test)
        results.append({'model': name, 'best_alpha': best_alphas[name],
                        'mean_cv_r2': cv_scores[name],
                        'test_r2': r2_score(y_test, predictions),
                        'test_mae_inr': mean_absolute_error(y_test, predictions),
                        'test_rmse_inr': np.sqrt(mean_squared_error(y_test, predictions))})
    print('\nREGRESSION MODEL COMPARISON (NaN alpha means not applicable)')
    print_table(pd.DataFrame(results))
    print('All scaling and model fitting used training data only.')
    print('Cross-validation fitted scaling separately inside each fold.')
    print('Test data used only for final inference and metrics.')
    return models, pd.DataFrame(results)


def analyze_coefficients(models):
    print('\nC3(c) - STANDARDIZED FEATURE COEFFICIENTS')
    table = pd.DataFrame({'feature': SPEND_FEATURES})
    for name, pipeline in models.items():
        table[name] = pipeline.named_steps['model'].coef_
    print_table(table)
    zero_features = table.loc[table['Lasso'] == 0.0, 'feature'].tolist()
    print('\nEXACT ZERO LASSO COEFFICIENTS')
    for feature in zero_features:
        print(feature)
    print('Number of eliminated features:', len(zero_features))
    return table, zero_features


def stability_experiment(X_train, y_train):
    print('\nC3(d) - COEFFICIENT STABILITY EXPERIMENT')
    feature_index = SPEND_FEATURES.index('hours_watched_per_week')
    rows = []
    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]
        linear = build_pipeline(LinearRegression()).fit(X_sub, y_sub)
        ridge = build_pipeline(Ridge(alpha=30)).fit(X_sub, y_sub)
        rows.append({'seed': k, 'subsample_rows': len(X_sub),
                     'linear_coefficient': linear.named_steps['model'].coef_[feature_index],
                     'ridge_coefficient': ridge.named_steps['model'].coef_[feature_index]})
    table = pd.DataFrame(rows)
    print_table(table)
    linear_sd = float(np.std(table['linear_coefficient'].to_numpy(), ddof=0))
    ridge_sd = float(np.std(table['ridge_coefficient'].to_numpy(), ddof=0))
    print('\nPOPULATION STANDARD DEVIATION (ddof=0)')
    print(f'Linear Regression: {linear_sd:.6f}')
    print(f'Ridge(alpha=30): {ridge_sd:.6f}')
    print('Ridge coefficient SD smaller:', 'PASS' if ridge_sd < linear_sd else 'FAIL')
    print('Each subsample fits its own scaler; both models use identical rows.')
    return table, linear_sd, ridge_sd


def main():
    print('=' * 65)
    print('PART C3 - COLLINEARITY AND SPEND MODEL')
    print('=' * 65)
    subscribers = load_subscribers()
    analyze_correlations(subscribers)
    X_train, X_test, y_train, y_test = split_spend_data(subscribers)
    models, results = fit_spend_models(X_train, X_test, y_train, y_test)
    analyze_coefficients(models)
    stability_experiment(X_train, y_train)
    print('\nC3 numerical evaluation completed. Review against official references.')


if __name__ == '__main__':
    main()
