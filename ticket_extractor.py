"""Part D3: validated ticket extraction with bounded retries and manual review."""
import json
import os
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import AIMessage, HumanMessage

from llm_client import prompt_to_text, reset_experiment, STATS

ROOT = Path(__file__).resolve().parent
MAX_VALIDATION_RETRIES = 2


class TicketRecord(BaseModel):
    """Validated support ticket fields."""
    subscriber_id: Optional[str]
    category: Literal['billing', 'signal', 'plan_change', 'cancellation', 'other']
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_validation():
    """Show coercion and two schema violations without calling the API."""
    sample = dict(subscriber_id=None, category='billing', urgency='3', wants_refund=False)
    record = TicketRecord.model_validate(sample)
    print(f'urgency="3" -> {record.urgency} ({type(record.urgency).__name__})')
    for field, value in [('urgency', 9), ('category', 'refund')]:
        try:
            TicketRecord.model_validate({**sample, field: value})
        except ValidationError as exc:
            for error in exc.errors():
                print(f'Invalid {field}={value!r}: field={error["loc"][0]}, type={error["type"]}')
        else:
            raise AssertionError(f'Invalid {field} unexpectedly accepted')


def failure_kind(raw):
    """Distinguish malformed JSON from valid JSON that violates the schema."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        if raw.startswith('Sure!'):
            return 'invalid_json_chatty'
        return 'invalid_json_other'
    try:
        TicketRecord.model_validate(data)
    except ValidationError as exc:
        fields = {error['loc'][0] for error in exc.errors() if error['loc']}
        if fields == {'urgency'}:
            return 'schema_urgency'
        if fields == {'category'}:
            return 'schema_category'
    return 'other_parser_failure'


def build_chain():
    """Build the required LangChain chain and retain each raw reply for retries."""   
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ('system', 'TICKET EXTRACTOR. Extract the support ticket fields. '
         'Return one JSON object only. Use null for an unknown subscriber ID.\n{format_instructions}'),
        ('human', '{ticket}'),
        MessagesPlaceholder('history'),
    ]).partial(format_instructions=parser.get_format_instructions())
    captured = {}

    def generate(prompt_value):
        """Call the shared client and capture the unmodified response text."""
        captured['raw'] = prompt_to_text(prompt_value)
        return captured['raw']

    return prompt | generate | parser, captured


def extract_ticket(ticket, chain, captured, failures):
    """Retry parser failures twice, retaining the original ticket verbatim."""
    history = []
    for attempt in range(1, MAX_VALIDATION_RETRIES + 2):
        try:
            record = chain.invoke({'ticket': ticket, 'history': history})
            return 'valid', attempt, record
        except OutputParserException as exc:
            raw = captured['raw']
            if attempt == 1:
                failures[failure_kind(raw)] += 1
            if attempt <= MAX_VALIDATION_RETRIES:
                history.extend([AIMessage(content=raw),
                                HumanMessage(content='VALIDATION ERROR: ' + str(exc))])
    return 'manual_review', MAX_VALIDATION_RETRIES + 1, None


def main():
    """Process all tickets in file order and report reproducible checkpoints."""
    os.environ['LLM_MODE'] = 'mock'
    print('PART D3 - VALIDATED STRUCTURED EXTRACTION')
    demonstrate_validation()
    tickets = pd.read_csv(ROOT / 'data/raw/tickets.csv', keep_default_na=False)
    assert len(tickets) == 150 and tickets['ticket_id'].is_unique
    chain, captured = build_chain()
    reset_experiment()
    failures, outcomes = Counter(), Counter()
    rows, manual_ids = [], []
    refunds = null_ids = 0
    for row in tickets.itertuples(index=False):
        status, attempts, record = extract_ticket(row.text, chain, captured, failures)
        if record is None:
            outcomes['manual_review'] += 1
            manual_ids.append(row.ticket_id)
        else:
            outcomes[f'valid_attempt_{attempts}'] += 1
            refunds += int(record.wants_refund)
            null_ids += int(record.subscriber_id is None)
        rows.append(dict(ticket_id=row.ticket_id, status=status, attempts=attempts,
                         record=json.loads(record.model_dump_json()) if record else None))
    output = ROOT / 'outputs/ticket_extractions.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    print('\nOUTCOMES')
    checks = {
        'Tickets processed': (len(rows), 150),
        'Valid on first attempt': (outcomes['valid_attempt_1'], 118),
        'Valid after one retry': (outcomes['valid_attempt_2'], 28),
        'Valid after two retries': (outcomes['valid_attempt_3'], 0),
        'Manual review': (outcomes['manual_review'], 4),
        'First-attempt failures': (sum(failures.values()), 32),
        'Invalid JSON - chatty prose': (failures['invalid_json_chatty'], 12),
        'Invalid JSON - other': (failures['invalid_json_other'], 4),
        'Schema failures - urgency': (failures['schema_urgency'], 6),
        'Schema failures - category': (failures['schema_category'], 10),
        'Recovered rate limits': (STATS['recovered_rate_limits'], 23),
        'Valid records': (sum(r['record'] is not None for r in rows), 146),
        'Refund requests': (refunds, 31),
        'Null subscriber IDs': (null_ids, 75),
        'Successful extraction requests': (sum(r['attempts'] for r in rows), 186),
        'Total POST calls': (STATS['post_calls'], 209),
    }
    for name, (actual, expected) in checks.items():
        print(f'{name}: {actual} (reference {expected}) {"PASS" if actual == expected else "FAIL"}')
    print('Manual review ticket IDs:', manual_ids)
    print('First-attempt failure breakdown:', dict(failures))
    print('Saved file:', output.relative_to(ROOT))
    saved = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
    assert saved == rows
    assert [r['ticket_id'] for r in saved] == tickets['ticket_id'].tolist()
    assert set(manual_ids) == set(tickets.loc[tickets['text'].str.strip().eq('...'), 'ticket_id'])
    for row in saved:
        if row['status'] == 'valid':
            TicketRecord.model_validate(row['record'])
        else:
            assert row['record'] is None and row['attempts'] == 3
    print('First valid output:', next(r for r in saved if r['status'] == 'valid'))
    print('First manual review output:', next(r for r in saved if r['status'] == 'manual_review'))
    assert all(actual == expected for actual, expected in checks.values()), 'Reference mismatch; inspect actual results.'
    print('All D3 reference checks passed.')


if __name__ == '__main__':
    main()
