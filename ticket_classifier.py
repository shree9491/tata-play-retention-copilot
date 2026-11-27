"""Part D2: compare three ticket classification prompts offline."""
from pathlib import Path
import os

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import prompt_to_text, reset_experiment, STATS

ROOT = Path(__file__).resolve().parent
LABELS = ("billing", "signal", "plan_change", "cancellation")
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = (
    "TICKET CLASSIFIER. You are a Tata Play customer support classifier. "
    "Classify the customer's ticket into exactly one of these four labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)


def find_column(frame, candidates):
    """Identify a supported CSV column without changing its contents."""
    for name in candidates:
        if name in frame.columns:
            return name
    raise ValueError(f"Expected one of {candidates}; found {list(frame.columns)}")


def load_inputs():
    """Load readable tickets and all thirteen labelled examples."""
    tickets = pd.read_csv(ROOT / "data/raw/tickets.csv", keep_default_na=False)
    examples = pd.read_csv(ROOT / "data/raw/few_shot_examples.csv", keep_default_na=False)
    text_names = ("ticket_text", "text", "ticket", "message", "example_text", "example")
    ticket_text = find_column(tickets, text_names)
    example_text = find_column(examples, text_names)
    example_label = find_column(examples, ("label", "category", "true_category", "example_label"))
    assert len(tickets) == 150 and tickets["ticket_id"].is_unique
    readable = tickets.loc[tickets[ticket_text].str.strip().ne("...")].copy()
    assert len(readable) == 146
    assert readable["true_category"].isin(LABELS).all()
    assert len(examples) == 13 and examples[example_label].isin(LABELS).all()
    print("Ticket columns:", list(tickets.columns))
    print("Example columns:", list(examples.columns))
    print("Total tickets:", len(tickets))
    print("Excluded unreadable tickets:", len(tickets) - len(readable))
    print("Readable tickets:", len(readable))
    print("Few-shot examples:", len(examples))
    example_block = "\n\n".join(
        f"Ticket: {text}\nLabel: {label}"
        for text, label in zip(examples[example_text], examples[example_label])
    )
    return readable, ticket_text, example_block


def classify_run(tickets, text_column, system_text, name):
    """Run one prompt design independently and measure exact label accuracy."""
    reset_experiment()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_text}"), ("human", "{ticket_text}")
    ]).partial(system_text=system_text)
    chain = prompt | prompt_to_text | StrOutputParser()
    predictions = [chain.invoke({"ticket_text": text}) for text in tickets[text_column]]
    predicted = pd.Series(predictions, index=tickets.index)
    valid = int(predicted.isin(LABELS).sum())
    correct = int(predicted.eq(tickets["true_category"]).sum())
    metrics = {"prompt": name, "valid_labels": valid, "correct": correct,
               "accuracy_pct": 100 * correct / len(tickets),
               "rate_limits_recovered": STATS["recovered_rate_limits"],
               "post_calls": STATS["post_calls"]}
    print(f"\n{name.upper()} SYSTEM PROMPT\n{system_text}")
    print("Example response:", predictions[0])
    print("Run metrics:", metrics)
    return predicted, metrics


def main():
    """Execute D2, save predictions, and compare actual reference counts."""
    if os.getenv("LLM_MODE", "mock").lower() != "mock":
        raise RuntimeError("D2 reference evaluation requires LLM_MODE=mock.")
    print("PART D2 - PROMPT DESIGN AND FEW-SHOT CLASSIFICATION")
    tickets, text_column, examples = load_inputs()
    prompts = [("weak", WEAK), ("zero_shot", STRONG),
               ("few_shot", STRONG + "\n\n" + examples)]
    results = {}
    metrics = []
    for name, system in prompts:
        results[name], row = classify_run(tickets, text_column, system, name)
        metrics.append(row)
    table = pd.DataFrame(metrics)
    print("\nPROMPT COMPARISON")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    output = tickets[["ticket_id", "true_category"]].copy()
    output["zero_shot"] = results["zero_shot"]
    output["few_shot"] = results["few_shot"]
    wrong = output["few_shot"].ne(output["true_category"])
    print("\nFEW-SHOT MISCLASSIFICATIONS")
    errors = output.loc[wrong].copy()
    errors["ticket_text"] = tickets.loc[wrong, text_column]
    print(errors.to_string(index=False))
    print("Total few-shot errors:", len(errors))
    path = ROOT / "outputs/ticket_classification.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    saved = pd.read_csv(path, keep_default_na=False)
    pd.testing.assert_frame_equal(saved, output.reset_index(drop=True), check_dtype=False)
    print("\nOUTPUT VERIFICATION")
    print("Saved file: outputs/ticket_classification.csv")
    print("Rows:", len(saved))
    print("Columns:", ", ".join(saved.columns))
    print("Unique ticket IDs:", saved["ticket_id"].nunique())
    expected = [(0, 0, 18, 164), (146, 123, 18, 164), (146, 142, 18, 164)]
    passed = True
    for row, reference in zip(metrics, expected):
        actual = tuple(row[key] for key in ("valid_labels", "correct", "rate_limits_recovered", "post_calls"))
        match = actual == reference
        passed = passed and match
        print(f"{row['prompt']} reference: {'PASS' if match else 'FAIL'}; actual={actual}; expected={reference}")
    print("All D2 reference checks passed." if passed else "D2 reference differences require review.")


if __name__ == "__main__":
    main()
