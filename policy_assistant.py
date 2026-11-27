"""Part D4: cosine retrieval and grounded policy answers."""
import os
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from uuid import uuid4

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from llm_client import prompt_to_text, reset_experiment, STATS

ROOT = Path(__file__).resolve().parent
FALLBACK = "I don't have enough information to answer that."
SYSTEM = ("POLICY ASSISTANT. Answer using only the context below. "
          "If the context does not contain the answer, say: " + FALLBACK)
GROUNDED = ChatPromptTemplate.from_messages([
    ("system", SYSTEM), ("human", "{message}")
]) | prompt_to_text | StrOutputParser()
UNGROUNDED = ChatPromptTemplate.from_messages([
    ("system", "POLICY ASSISTANT. Answer the question."), ("human", "{question}")
]) | prompt_to_text | StrOutputParser()


def chunk_text(text, size=400, overlap=60):
    """Return exact overlapping character slices using the specified stopping rule."""
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    return [text[start:start + size] for start in range(0, len(text) - overlap, size - overlap)]


def load_policies():
    """Read the five policy documents without changing their content."""
    policies = {p.name: p.read_text(encoding="utf-8")
                for p in sorted((ROOT / "data/policies").glob("*.txt"))}
    assert len(policies) == 5
    return policies


class PolicyStore:
    """An in-memory cosine collection, reusable by the retention copilot."""

    def __init__(self, policies, size=400, overlap=60, embedding=None):
        """Index exact chunks with source and chunk metadata."""
        self.client = chromadb.Client()
        if embedding is None:
            embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2")
        self.embedding = embedding
        self.collection = self.client.create_collection(
            name="policies_" + uuid4().hex,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=embedding)
        ids, documents, metadata = [], [], []
        for source, text in policies.items():
            for i, chunk in enumerate(chunk_text(text, size, overlap)):
                ids.append(f"{source}:{i}")
                documents.append(chunk)
                metadata.append({"source": source, "chunk": i})
        self.collection.add(ids=ids, documents=documents, metadatas=metadata)
        self.counts = Counter(m["source"] for m in metadata)
        assert self.collection.count() == len(ids)

    def retrieve(self, query, k=3):
        """Return source, cosine similarity and original text in ranked order."""
        result = self.collection.query(query_texts=[query], n_results=k,
                                       include=["documents", "metadatas", "distances"])
        return [{"source": m["source"], "similarity": 1.0 - float(d), "text": t}
                for m, d, t in zip(result["metadatas"][0], result["distances"][0],
                                   result["documents"][0])]


def format_context(hits):
    """Format retrieved chunks exactly as required by the mock."""
    return "\n\n".join(f'[{h["source"]}]\n{h["text"]}' for h in hits)


def grounded_answer(question, hits, threshold):
    """Reject low similarity without an API call; otherwise use only retrieved context."""
    if not hits or hits[0]["similarity"] < threshold:
        return FALLBACK, []
    message = "CONTEXT:\n" + format_context(hits) + "\nQUESTION:\n" + question
    return GROUNDED.invoke({"message": message}), list(dict.fromkeys(h["source"] for h in hits))


_default_store = None
_default_threshold = None


def retrieve(query, k=3):
    """Retrieve from the default 400/60 policy index."""
    global _default_store
    if _default_store is None:
        _default_store = PolicyStore(load_policies())
    return _default_store.retrieve(query, k)


def answer(question):
    """Return grounded answer and sources using the calibrated default threshold."""
    global _default_threshold
    hits = retrieve(question)
    if _default_threshold is None:
        rows = load_eval()
        scores = [(r, retrieve(r["question"])[0]["similarity"]) for r in rows]
        _default_threshold = calibrate(scores)
    return grounded_answer(question, hits, _default_threshold)


def load_eval():
    """Load evaluation questions and preserve blank expected values as empty strings."""
    frame = pd.read_csv(ROOT / "data/raw/policy_eval.csv", keep_default_na=False)
    print("Evaluation columns:", list(frame.columns))
    fact_col = next((c for c in ("expected_fact", "fact", "expected_answer", "answer_contains", "expected_contains", "answer", "must_contain") if c in frame.columns), None)
    if fact_col is None:
        raise ValueError(f"Cannot identify expected fact column: {list(frame.columns)}")
    rows = frame.rename(columns={fact_col: "expected_fact"}).to_dict("records")
    for r in rows:
        r["expected_file"] = str(r["expected_file"]).strip()
        r["answerable"] = r["expected_file"].endswith(".txt")
    assert len(rows) == 16 and sum(r["answerable"] for r in rows) == 12
    return rows


def calibrate(scores):
    """Choose midpoint of lowest answerable and highest unanswerable score."""
    low = min(s for r, s in scores if r["answerable"])
    high = max(s for r, s in scores if not r["answerable"])
    print(f"Threshold calibration: low={low:.6f}, high={high:.6f}, gap={low-high:.6f}")
    return (low + high) / 2


def words(text):
    """Return lowercase alphabetic words excluding the mock stopwords."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_top1(question, policies):
    """Rank whole files by shared unique words with alphabetical tie-breaking."""
    q = words(question)
    return min(policies, key=lambda source: (-len(q & words(policies[source])), source))


def contains_fact(text, fact):
    """Check the expected fact, ignoring case and whitespace differences."""
    norm = lambda s: " ".join(str(s).lower().split())
    return bool(norm(fact)) and norm(fact) in norm(text)


def main():
    """Run both chunk configurations and report actual retrieval and answer metrics."""
    global _default_store, _default_threshold
    if os.getenv("LLM_MODE", "mock").lower() != "mock":
        raise RuntimeError("D4 evaluation must use mock mode")
    policies = load_policies()
    rows = load_eval()
    _default_store = PolicyStore(policies)
    print("400/60 chunk counts:", dict(_default_store.counts))
    assert sum(_default_store.counts.values()) == 13
    hits_list = [retrieve(r["question"]) for r in rows]
    _default_threshold = calibrate([(r, h[0]["similarity"]) for r, h in zip(rows, hits_list)])
    print("Selected threshold:", _default_threshold)
    reset_experiment()
    records = []
    top1 = top3 = keyword = fact3 = grounded_correct = rejected = 0
    for r, hits in zip(rows, hits_list):
        q, expected, fact = r["question"], r["expected_file"], r["expected_fact"]
        hit = r["answerable"] and any(h["source"] == expected for h in hits)
        kb = keyword_top1(q, policies)
        response, sources = grounded_answer(q, hits, _default_threshold)
        invented = UNGROUNDED.invoke({"question": q})
        if r["answerable"]:
            top1 += hits[0]["source"] == expected
            top3 += hit
            keyword += kb == expected
            fact3 += any(contains_fact(h["text"], fact) for h in hits)
            grounded_correct += contains_fact(response, fact)
        else:
            rejected += response == FALLBACK
        print(f"\nQuestion: {q}\nExpected file: {expected}; fact: {fact}\n"
              f"Top 3: {[(h['source'], round(h['similarity'], 6)) for h in hits]}\n"
              f"Keyword top1: {kb}\nGrounded: {response}\nSources: {sources}\nUngrounded: {invented}")
        records.append(dict(question=q, expected_file=expected, top1_source=hits[0]["source"],
                            top1_similarity=hits[0]["similarity"], hit_at_3=bool(hit),
                            grounded_answer=response, ungrounded_answer=invented))
    for flag in (True, False):
        values = [h[0]["similarity"] for r, h in zip(rows, hits_list) if r["answerable"] == flag]
        print(f"Answerable={flag}: similarities={values}; min={min(values):.6f}; max={max(values):.6f}; mean={mean(values):.6f}")
    print("400/60 top1, top3, keyword, fact in top3, grounded correct, unanswerable fallback:",
          top1, top3, keyword, fact3, grounded_correct, rejected)
    print("Distinct ungrounded answers:", len({r["ungrounded_answer"] for r in records}))
    print("400/60 API stats:", STATS)
    out = ROOT / "outputs/rag_eval.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(out, index=False)
    print("Saved:", out, "rows:", len(records))
    small = PolicyStore(policies, 200, 30, embedding=_default_store.embedding)
    print("200/30 chunk counts:", dict(small.counts))
    assert sum(small.counts.values()) == 25
    reset_experiment()
    small_fact = small_correct = 0
    for r in rows:
        if not r["answerable"]:
            continue
        hits = small.retrieve(r["question"])
        response, _ = grounded_answer(r["question"], hits, _default_threshold)
        found = any(contains_fact(h["text"], r["expected_fact"]) for h in hits)
        correct = contains_fact(response, r["expected_fact"])
        small_fact += found
        small_correct += correct
        print(f"200/30: {r['question']} | similarity={hits[0]['similarity']:.6f} | fact retrieved={found} | correct={correct} | answer={response}")
    print("200/30 fact in top3:", small_fact, "/12; grounded correct:", small_correct, "/12")
    print("200/30 API stats:", STATS)
    print("Reference comparison (actual, expected):")
    for name, actual, expected in [("top1", top1, 12), ("top3", top3, 12),
                                   ("keyword", keyword, 9), ("400/60 fact3", fact3, 12),
                                   ("400/60 grounded", grounded_correct, 12), ("fallback", rejected, 4),
                                   ("200/30 fact3", small_fact, 11), ("200/30 grounded", small_correct, 8)]:
        print(name, actual, expected, "PASS" if abs(actual-expected) <= (1 if name == "keyword" else 0) else "REVIEW")

if __name__ == "__main__":
    main()