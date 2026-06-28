import streamlit as st

from common.io import read_jsonl
from common.llm import chat
from intent import distilbert
from memory.summary import SummaryMemory
from retrieval.hybrid import HybridRetriever

SYSTEM = "You are a helpful travel assistant. Use the intent, conversation history, and any retrieved context to answer. Be concise."


@st.cache_resource
def get_retriever():
    return HybridRetriever()


@st.cache_resource
def get_corpus_text():
    return {d["id"]: d["text"] for d in read_jsonl("data/msmarco_corpus.jsonl")}


def build_prompt(intent, history, context, query):
    parts = [f"Intent: {intent}"]
    if history:
        parts.append(f"Conversation so far:\n{history}")
    if context:
        parts.append(f"Retrieved knowledge:\n{context}")
    parts.append(f"User: {query}\nAssistant:")
    return "\n\n".join(parts)


def respond(query):
    intent, confidence = distilbert.predict(query)
    context = ""
    used_retrieval = False
    if intent == "out_of_scope":
        used_retrieval = True
        hits = get_retriever().retrieve(query, k=3)
        texts = get_corpus_text()
        context = "\n\n".join(texts[i] for i, _ in hits)
    history = st.session_state.memory.build_context()
    reply = chat(build_prompt(intent, history, context, query), system=SYSTEM, num_predict=200)
    st.session_state.memory.add(query, reply)
    return reply, intent, confidence, used_retrieval


st.set_page_config(page_title="GenAI Q2 Chatbot", page_icon="💬")
st.title("GenAI Q2 — Domain Chatbot")
st.caption("intent (DistilBERT) → summary memory → hybrid retrieval fallback → response")

if "memory" not in st.session_state:
    st.session_state.memory = SummaryMemory()
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])

if prompt := st.chat_input("Ask about hotels, trains, restaurants — or anything else"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("thinking..."):
            reply, intent, confidence, used_retrieval = respond(prompt)
        meta = f"intent: {intent} ({confidence:.2f})" + ("  ·  used retrieval fallback" if used_retrieval else "")
        st.write(reply)
        st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": reply, "meta": meta})

with st.sidebar:
    st.subheader("Memory")
    st.text(st.session_state.memory.build_context() or "(empty)")
    if st.button("Reset conversation"):
        st.session_state.memory = SummaryMemory()
        st.session_state.messages = []
        st.rerun()
