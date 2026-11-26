"""Part C4: rank the Part B test subscribers by estimated revenue at risk."""
import numpy as np
import pandas as pd
from spend_prediction import (
    ROOT, SPEND_FEATURES, load_subscribers, split_spend_data, fit_spend_models
)


def main():
    print('PART C4 - REVENUE AT RISK')
    subscribers = load_subscribers()
    X_train, X_test, y_train, y_test = split_spend_data(subscribers)
    models, _ = fit_spend_models(X_train, X_test, y_train, y_test)
    ridge = models['Ridge']
    print('\nSelected Ridge alpha:', ridge.named_steps['model'].alpha)

    output_dir = ROOT / 'outputs'
    scores = pd.read_csv(output_dir / 'test_scores.csv')
    segments = pd.read_csv(output_dir / 'segments.csv')
    assert scores.columns.tolist() == ['subscriber_id', 'churn_probability', 'churned']
    assert segments.columns.tolist() == ['subscriber_id', 'segment_id', 'segment_name']
    assert len(scores) == 480 and scores['subscriber_id'].is_unique
    assert len(segments) == 2400 and segments['subscriber_id'].is_unique
    assert scores.notna().all().all() and segments.notna().all().all()
    assert scores['churn_probability'].between(0, 1).all()
    assert scores['churned'].isin([0, 1]).all()
    assert set(segments['subscriber_id']) == set(subscribers['subscriber_id'])
    assert set(scores['subscriber_id']).issubset(subscribers['subscriber_id'])

    # Join by subscriber ID, not by row position.
    features = subscribers[['subscriber_id', *SPEND_FEATURES, 'churned']].rename(
        columns={'churned': 'source_churned'})
    ranked = scores.merge(features, on='subscriber_id', how='left', validate='one_to_one')
    ranked = ranked.merge(segments[['subscriber_id', 'segment_name']],
                          on='subscriber_id', how='left', validate='one_to_one')
    assert len(ranked) == 480 and ranked.notna().all().all()
    assert (ranked['churned'] == ranked['source_churned']).all()
    assert np.isfinite(ranked[SPEND_FEATURES].to_numpy(dtype=float)).all()

    # Predict conditional spend for everyone, without filtering by actual churn.
    ranked['predicted_next_recharge_inr'] = ridge.predict(ranked[SPEND_FEATURES])
    assert np.isfinite(ranked['predicted_next_recharge_inr']).all()
    assert (ranked['predicted_next_recharge_inr'] >= 0).all()
    ranked['revenue_at_risk_inr'] = (
        ranked['churn_probability'] * ranked['predicted_next_recharge_inr'])
    columns = ['subscriber_id', 'churn_probability', 'predicted_next_recharge_inr',
               'revenue_at_risk_inr', 'segment_name', 'churned']
    # Rank at full precision. Subscriber ID breaks exact ties deterministically.
    priority = ranked.sort_values(['revenue_at_risk_inr', 'subscriber_id'],
                                  ascending=[False, True]).head(15)[columns].copy()
    path = output_dir / 'retention_priority.csv'
    priority.to_csv(path, index=False)
    saved = pd.read_csv(path)
    assert saved.columns.tolist() == columns
    assert len(saved) == 15 and saved['subscriber_id'].is_unique
    assert saved.notna().all().all()
    assert saved['revenue_at_risk_inr'].is_monotonic_decreasing
    assert np.allclose(saved['revenue_at_risk_inr'],
                       saved['churn_probability'] * saved['predicted_next_recharge_inr'],
                       rtol=1e-12, atol=1e-10)
    pd.testing.assert_frame_equal(priority.reset_index(drop=True), saved,
                                  check_dtype=False, rtol=1e-12, atol=1e-10)

    print('\nSCORING VERIFICATION')
    print('Part B subscribers scored:', len(ranked))
    print('Actual churners among scored subscribers:', int(ranked['churned'].sum()))
    print('Regression training rows overlapping Part B scoring population:',
          int(subscribers.loc[X_train.index, 'subscriber_id'].isin(scores['subscriber_id']).sum()))
    print('All 480 subscribers received spend predictions.')
    print('\nTOP 15 RETENTION PRIORITIES')
    print(priority.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    churners = int(priority['churned'].sum())
    print('\nTotal top-15 revenue at risk (INR):', f"{priority['revenue_at_risk_inr'].sum():.6f}")
    print('Actual churners in top 15:', churners)
    print('Top-15 observed churn rate:', f'{churners / 15:.2%}')
    print('Part B test base churn rate:', f"{ranked['churned'].mean():.2%}")
    print('Saved file: outputs/retention_priority.csv')
    print('Rows:', len(saved))
    print('Columns:', ', '.join(saved.columns))
    print('Missing values:', int(saved.isna().sum().sum()))
    print('At least 9 actual churners:', 'PASS' if churners >= 9 else 'FAIL')
    print('This retrospective list uses subscribers whose outcomes are already known;')
    print('it illustrates the method and is not a forward-looking evaluation.')
    assert churners >= 9, 'Top-15 churn count below the required acceptance bar.'
    print('All C4 verification checks passed.')


if __name__ == '__main__':
    main()