"""Offline-first chat client and reproducible Part D1 demonstrations."""
import os
import time
import warnings
from unittest.mock import patch

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
STATS = {"post_calls": 0, "rate_limits": 0, "recovered_rate_limits": 0,
         "length_responses": 0, "last_finish_reason": None}


class LLMError(RuntimeError):
    """A chat API request failed."""


def reset_stats():
    """Clear client counters before an independent experiment."""
    STATS.update(post_calls=0, rate_limits=0, recovered_rate_limits=0,
                 length_responses=0, last_finish_reason=None)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return chat text, retrying only HTTP 429 up to three times."""
    mode = os.getenv("LLM_MODE", "mock").lower()
    if mode == "live":
        import requests
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        if not key or not key.strip():
            raise LLMError("Live mode requires LLM_API_KEY or OPENROUTER_API_KEY.")
        url = os.getenv("LLM_URL", mock_llm.URL)
        post = requests.post
    elif mode == "mock":
        # A non-secret placeholder: the offline mock accepts any nonempty text.
        key = "offline-placeholder"
        url = mock_llm.URL
        post = mock_llm.post
    else:
        raise LLMError(f"Unknown LLM_MODE: {mode}; use mock or live.")

    headers = {"Authorization": f"Bearer {key}",
               "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    pending_limits = 0
    STATS["last_finish_reason"] = None
    for n in range(MAX_RETRIES + 1):
        STATS["post_calls"] += 1
        if mode == "live":
            response = post(url, headers=headers, json=payload, timeout=30)
        else:
            response = post(url, headers=headers, json=payload)
        status = response.status_code
        if status == 200:
            choice = response.json()["choices"][0]
            finish = choice["finish_reason"]
            STATS["last_finish_reason"] = finish
            STATS["recovered_rate_limits"] += pending_limits
            if finish == "length":
                STATS["length_responses"] += 1
                warnings.warn("LLM response truncated: finish_reason=length", RuntimeWarning)
            return choice["message"]["content"]
        if status == 429:
            STATS["rate_limits"] += 1
            pending_limits += 1
            if n < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError("HTTP 429: rate limit persisted after 3 retries.")
        try:
            detail = response.json().get("error", {}).get("message", "Unknown error")
        except (ValueError, AttributeError):
            detail = "Non-JSON error response"
        raise LLMError(f"HTTP {status}: {detail} (not retried)")


def prompt_to_text(prompt_value):
    """Adapt a LangChain chat prompt value to the chat API message format."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [{"role": roles[m.type], "content": m.content}
                for m in prompt_value.to_messages()]
    return call_llm(messages)


def reset_experiment():
    """Reset both the supplied mock and the local client counters."""
    mock_llm.reset()
    reset_stats()


def demonstrate():
    """Run the four required D1 demonstrations entirely offline."""
    messages = [{"role": "user", "content": "Hello"}]
    payload = {"model": MODEL, "messages": messages,
               "temperature": 0.0, "max_tokens": 300}
    headers = {"Authorization": "Bearer offline-placeholder",
               "Content-Type": "application/json"}
    print("PART D1 - RELIABLE CHAT API CLIENT")
    # Never make a live call during the demonstrations.
    with patch.dict(os.environ, {"LLM_MODE": "mock"}):
        reset_experiment()
        response = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=payload)
        print("Missing Authorization:", response.status_code)
        assert response.status_code == 401
        reset_experiment()
        response = mock_llm.post(mock_llm.URL + "/wrong", headers=headers, json=payload)
        print("Wrong URL:", response.status_code)
        assert response.status_code == 404
        reset_experiment()
        text = call_llm(messages, max_tokens=3)
        print("Truncated text:", text)
        print("Finish reason:", STATS["last_finish_reason"])
        assert STATS["last_finish_reason"] == "length"
        reset_experiment()
        question = {"role": "user", "content": "What is my name?"}
        text = call_llm([question])
        print("Without history:", text)
        assert text == "I do not know your name."
        reset_experiment()
        text = call_llm([{"role": "user", "content": "My name is Asha."},
                         {"role": "assistant", "content": "Nice to meet you, Asha."}, question])
        print("With history:", text)
        assert text == "Your name is Asha."
        reset_experiment()
        for _ in range(30):
            call_llm(messages)
        print("Successful calls: 30")
        print("Rate limits recovered:", STATS["recovered_rate_limits"])
        print("Total POST calls:", mock_llm._state["calls"])
        assert STATS["recovered_rate_limits"] == 3
        assert STATS["post_calls"] == mock_llm._state["calls"] == 33
    print("All D1 demonstrations passed.")


if __name__ == "__main__":
    demonstrate()
