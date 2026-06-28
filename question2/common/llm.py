import logging
import time

import ollama

log = logging.getLogger("llm")

MODEL = "mistral:7b"

_calls = 0


def reset_calls():
    global _calls
    _calls = 0


def call_count():
    return _calls


def chat(prompt, system=None, model=MODEL, temperature=0.0, num_predict=None):
    global _calls
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    options = {"temperature": temperature}
    if num_predict is not None:
        options["num_predict"] = num_predict
    response = ollama.chat(model=model, messages=messages, options=options)
    _calls += 1
    return response["message"]["content"].strip()


def timed_chat(prompt, system=None, model=MODEL, temperature=0.0, num_predict=None):
    start = time.perf_counter()
    text = chat(prompt, system=system, model=model, temperature=temperature, num_predict=num_predict)
    return text, time.perf_counter() - start
