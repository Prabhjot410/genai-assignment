import logging

from common.io import append_result, read_json, write_json
from common.llm import chat
from memory.sliding import SlidingMemory
from memory.summary import SummaryMemory

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("memory_eval")

CONVERSATIONS = "tests/memory_conversations.json"
TRANSCRIPTS_PATH = "data/memory_transcripts.json"
STEP = "Q2-Step3-memory"

ASSISTANT_SYSTEM = "You are a helpful travel assistant. Use the conversation context to stay consistent with what the user told you earlier. Keep replies short."
JUDGE_SYSTEM = "You evaluate a chatbot reply. Answer with only 'yes' or 'no'."


def build_prompt(context, user):
    if context:
        return f"Conversation so far:\n{context}\n\nUser: {user}\nAssistant:"
    return f"User: {user}\nAssistant:"


def judge(user, reply, expected):
    prompt = (
        f"User message: {user}\n"
        f"Chatbot reply: {reply}\n"
        f"Expected: {expected}\n"
        "Does the reply satisfy the expected behaviour? Answer yes or no."
    )
    return chat(prompt, system=JUDGE_SYSTEM, num_predict=5).strip().lower().startswith("y")


def run_method(conversations, make_memory):
    total_tokens = total_turns = 0
    coref = {"hit": 0, "total": 0}
    retention = {"hit": 0, "total": 0}
    transcript = []

    for conv in conversations:
        memory = make_memory()
        conv_log = {"id": conv["id"], "turns": []}
        for turn in conv["turns"]:
            user = turn["user"]
            context = memory.build_context()
            tokens = len(context.split())
            reply = chat(build_prompt(context, user), system=ASSISTANT_SYSTEM, num_predict=128)
            memory.add(user, reply)
            total_tokens += tokens
            total_turns += 1

            entry = {"user": user, "context_tokens": tokens, "reply": reply}
            probe = turn.get("probe")
            if probe:
                ok = judge(user, reply, probe["expected"])
                bucket = coref if probe["type"] == "coreference" else retention
                bucket["total"] += 1
                bucket["hit"] += int(ok)
                entry["probe_type"] = probe["type"]
                entry["expected"] = probe["expected"]
                entry["pass"] = ok
            conv_log["turns"].append(entry)
        transcript.append(conv_log)

    return {
        "avg_context_tokens": total_tokens / total_turns,
        "coreference_accuracy": coref["hit"] / coref["total"] if coref["total"] else 0.0,
        "retention_accuracy": retention["hit"] / retention["total"] if retention["total"] else 0.0,
    }, transcript


def main():
    conversations = read_json(CONVERSATIONS)

    log.info("running sliding window (Method A)")
    a, a_tr = run_method(conversations, lambda: SlidingMemory(maxlen=5))
    log.info("running progressive summary (Method B)")
    b, b_tr = run_method(conversations, lambda: SummaryMemory(summarize_every=5, keep_recent=2))

    log.info("sliding: tokens/turn=%.1f coref=%.2f retention=%.2f",
             a["avg_context_tokens"], a["coreference_accuracy"], a["retention_accuracy"])
    log.info("summary: tokens/turn=%.1f coref=%.2f retention=%.2f",
             b["avg_context_tokens"], b["coreference_accuracy"], b["retention_accuracy"])

    rows = [
        ("avg_context_tokens_per_turn", a["avg_context_tokens"], b["avg_context_tokens"], False),
        ("coreference_accuracy", a["coreference_accuracy"], b["coreference_accuracy"], True),
        ("retention_accuracy", a["retention_accuracy"], b["retention_accuracy"], True),
    ]
    for metric, va, vb, higher_better in rows:
        winner = "tie"
        if va != vb:
            a_wins = va > vb if higher_better else va < vb
            winner = "Method A" if a_wins else "Method B"
        append_result(STEP, metric, round(va, 4), round(vb, 4), winner)

    write_json(TRANSCRIPTS_PATH, {"sliding": a_tr, "summary": b_tr})
    log.info("appended %d rows to results_q2.csv, transcripts -> %s", len(rows), TRANSCRIPTS_PATH)


if __name__ == "__main__":
    main()
