import re

from common.llm import timed_chat

SYSTEM = "You are a helpful assistant. Answer using only the provided context."
PROMPT = (
    "Context: {context}\n\n"
    "Question: {query}\n\n"
    "Think step-by-step:\n"
    "1) What is the user asking?\n"
    "2) What does the context say?\n"
    "3) Now give your final answer."
)


def extract_answer(text):
    match = re.search(r"3\)\s*(.+)", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def generate(query, context):
    raw, elapsed = timed_chat(PROMPT.format(context=context, query=query), system=SYSTEM, num_predict=256)
    return extract_answer(raw), elapsed
