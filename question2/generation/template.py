from common.llm import timed_chat

SYSTEM = "You are a helpful assistant. Answer using only the provided context. Be concise."
TEMPLATE = "Context: {context}\n\nQuestion: {query}\n\nAnswer:"


def generate(query, context):
    prompt = TEMPLATE.format(context=context, query=query)
    return timed_chat(prompt, system=SYSTEM, num_predict=128)
