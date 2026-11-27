"""Part D5: integrate SQL, churn scoring, retrieval and validated retention briefs."""
import json
import os
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

from llm_client import prompt_to_text, reset_experiment, STATS
from policy_assistant import retrieve, format_context
from scripts.churn_features import build_modelling_table, split_modelling_table, FEATURES, WINDOW_START, SNAPSHOT_DATE

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs'
POLICY = 'retention_offers_policy.txt'
SETUP = 'Offer an auto-renew setup call and a 7 day grace extension.'
LOYALTY = 'Offer a loyalty discount of 15 percent on the next three recharges.'
ADDON = 'Offer a free add-on pack for 2 months.'
MONITOR = 'No retention offer applies; keep monitoring the account.'


class RetentionBrief(BaseModel):
    """Required structured output from the retention assistant."""
    subscriber_id: str
    risk_band: Literal['High', 'Medium', 'Low']
    recommended_action: str
    policy_source: str


def risk_band(probability):
    """Apply the assignment's risk bands, not the Part B decision threshold."""
    if probability >= 0.40:
        return 'High'
    if probability >= 0.20:
        return 'Medium'
    return 'Low'


def expected_action(band, tenure, failed):
    """Independently check the policy rule in its specified priority order."""
    if band != 'High':
        return MONITOR
    if failed >= 3:
        return SETUP
    if tenure >= 12:
        return LOYALTY
    return ADDON


def sql_facts(connection, subscriber_id):
    """Read tenure and failed recharge count using parameterized SQL."""
    row = connection.execute('''
        SELECT s.tenure_months,
               COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0)
        FROM subscribers AS s
        LEFT JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
             AND r.recharge_date >= ? AND r.recharge_date < ?
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    ''', (WINDOW_START.date().isoformat(),
          (SNAPSHOT_DATE + pd.Timedelta(days=1)).date().isoformat(), subscriber_id)).fetchone()
    if row is None:
        raise ValueError(f'Unknown subscriber: {subscriber_id}')
    return int(row[0]), int(row[1])


@lru_cache(maxsize=1)
def load_inputs():
    """Load saved artifacts and verify shared SQL/CSV features and all saved test scores."""
    priority = pd.read_csv(OUTPUT / 'retention_priority.csv').set_index('subscriber_id', verify_integrity=True)
    segments = pd.read_csv(OUTPUT / 'segments.csv').set_index('subscriber_id', verify_integrity=True)
    scores = pd.read_csv(OUTPUT / 'test_scores.csv').set_index('subscriber_id', verify_integrity=True)
    model = joblib.load(OUTPUT / 'churn_model.joblib')
    assert len(priority) == 15 and len(scores) == 480
    assert set(priority.index).issubset(scores.index)
    with sqlite3.connect(str(ROOT / 'data' / 'tataplay.db')) as connection:
        sql_table = build_modelling_table(connection)
    csv_table = build_modelling_table()
    sql_indexed = sql_table.set_index('subscriber_id', verify_integrity=True)
    csv_indexed = csv_table.set_index('subscriber_id', verify_integrity=True)
    pd.testing.assert_frame_equal(sql_indexed.loc[csv_indexed.index, FEATURES],
                                  csv_indexed[FEATURES], check_dtype=False, rtol=1e-10, atol=1e-10)
    _, _, test = split_modelling_table(csv_table)
    assert set(test['subscriber_id']) == set(scores.index), 'Part B test membership changed'
    features = sql_indexed.loc[scores.index, FEATURES].replace({None: np.nan})
    class_index = list(model.classes_).index(1)
    rescored = model.predict_proba(features)[:, class_index]
    saved = scores['churn_probability'].to_numpy()
    assert np.array_equal(np.round(rescored, 4), np.round(saved, 4)), 'Saved test scores changed'
    print('Shared SQL and CSV feature rows agree:', len(sql_table))
    print('Saved Part B test membership verified:', len(test))
    print('Saved Part B test scores agree to 4 decimals:', len(scores))
    print('Maximum absolute probability difference:', float(np.max(np.abs(rescored - saved))))
    return priority, segments, model, sql_indexed


def build_chain():
    """Construct a LangChain prompt/parser pipeline that captures invalid replies."""
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages([
        ('system', 'RETENTION BRIEF. Reply with one JSON object only. Use only the policy context.\n{format_instructions}'),
        ('human', '{message}'),
        MessagesPlaceholder('history'),
    ]).partial(format_instructions=parser.get_format_instructions())
    captured = {}

    def generate(prompt_value):
        """Preserve the original reply for validation feedback."""
        captured['raw'] = prompt_to_text(prompt_value)
        return captured['raw']

    return prompt | generate | parser, captured


def build_brief(subscriber_id):
    """Re-score one priority subscriber and generate a validated policy-backed brief."""
    priority, segments, model, features = load_inputs()
    if subscriber_id not in priority.index:
        raise ValueError(f'Not a priority subscriber: {subscriber_id}')
    with sqlite3.connect(str(ROOT / 'data' / 'tataplay.db')) as connection:
        tenure, failed = sql_facts(connection, subscriber_id)
    row = features.loc[[subscriber_id], FEATURES].replace({None: np.nan})
    assert tenure == int(row['tenure_months'].iloc[0])
    assert failed == int(row['n_failed_6m'].iloc[0])
    saved = float(priority.loc[subscriber_id, 'churn_probability'])
    probability = float(model.predict_proba(row)[0, list(model.classes_).index(1)])
    assert round(saved, 4) == round(probability, 4), f'Probability mismatch for {subscriber_id}'
    band = risk_band(saved)
    segment = str(segments.loc[subscriber_id, 'segment_name'])
    assert segment == priority.loc[subscriber_id, 'segment_name']
    facts = {'subscriber_id': subscriber_id, 'churn_probability': saved,
             'rescored_probability': probability, 'risk_band': band,
             'tenure_months': tenure, 'failed_recharges_6m': failed, 'segment': segment}
    query = f'retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges'
    hits = retrieve(query, k=3)
    sources = {hit['source'] for hit in hits}
    message = (f'FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\n'
               f'tenure_months: {tenure}\nfailed_recharges_6m: {failed}\nsegment: {segment}\n\n'
               'POLICY CONTEXT:\n' + format_context(hits))
    chain, captured = build_chain()
    history = []
    real_sources = {p.name for p in (ROOT / 'data' / 'policies').glob('*.txt')}
    error = ''
    for attempt in range(1, 4):
        try:
            brief = chain.invoke({'message': message, 'history': history})
            if brief.subscriber_id != subscriber_id or brief.risk_band != band:
                raise ValueError('Subscriber ID or risk band differs from supplied facts')
            if brief.policy_source not in real_sources or brief.policy_source not in sources or brief.policy_source != POLICY:
                raise ValueError('Policy source must be retrieved retention_offers_policy.txt')
            if brief.recommended_action != expected_action(band, tenure, failed):
                raise ValueError('Recommended action does not follow the retention rule')
            return {'facts': facts, 'status': 'valid', 'attempts': attempt,
                    'brief': brief.model_dump(mode='json')}
        except (OutputParserException, ValueError) as exc:
            error = str(exc)
            if attempt < 3:
                history.extend([AIMessage(content=captured['raw']),
                                HumanMessage(content='VALIDATION ERROR: ' + error)])
    return {'facts': facts, 'status': 'manual_review', 'attempts': 3, 'brief': None, 'error': error}


def main():
    """Generate, save and independently verify the 15 priority retention briefs."""
    if os.getenv('LLM_MODE', 'mock').lower() != 'mock':
        raise RuntimeError('D5 evaluation must run in mock mode')
    print('PART D5 - INTEGRATED RETENTION COPILOT')
    priority, _, _, _ = load_inputs()
    reset_experiment()
    records = []
    for subscriber_id in priority.index:
        record = build_brief(subscriber_id)
        records.append(record)
        print(json.dumps(record, ensure_ascii=False))
    path = OUTPUT / 'retention_briefs.jsonl'
    with path.open('w', encoding='utf-8') as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + '\n')
    with path.open(encoding='utf-8') as file:
        saved = [json.loads(line) for line in file]
    assert saved == records and len(saved) == 15
    assert [r['facts']['subscriber_id'] for r in saved] == priority.index.tolist()
    valid = [r for r in saved if r['status'] == 'valid']
    bands = Counter(r['facts']['risk_band'] for r in saved)
    actions = Counter(r['brief']['recommended_action'] for r in valid)
    print('\nVERIFICATION')
    print('Valid briefs:', len(valid), '/15')
    print('Manual review:', len(saved) - len(valid))
    print('Risk bands:', {band: bands[band] for band in ('High', 'Medium', 'Low')})
    print('Actions:', dict(actions))
    print('Validation attempts:', dict(Counter(r['attempts'] for r in saved)))
    print('API statistics:', STATS)
    print('Saved file:', path)
    for record in valid:
        facts = record['facts']
        brief = RetentionBrief.model_validate(record['brief'])
        assert brief.subscriber_id == facts['subscriber_id']
        assert brief.risk_band == risk_band(facts['churn_probability']) == facts['risk_band']
        assert brief.policy_source == POLICY
        assert brief.recommended_action == expected_action(brief.risk_band, facts['tenure_months'], facts['failed_recharges_6m'])
    assert len(valid) == 15, 'At least one brief requires manual review; inspect JSONL'
    print('All D5 consistency and policy checks passed.')


if __name__ == '__main__':
    main()

