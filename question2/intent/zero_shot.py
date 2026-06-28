from common.llm import timed_chat

INTENTS = ["restaurant", "hotel", "train", "attraction", "taxi", "hospital", "police", "bus"]
OUT_OF_SCOPE = "out_of_scope"
LABELS = INTENTS + [OUT_OF_SCOPE]

SYSTEM = (
    "You are an intent classifier for a task-oriented assistant. "
    "Classify the user message into exactly one of these intents: "
    + ", ".join(LABELS) + ". "
    "Use 'out_of_scope' if it fits none of the others. "
    "Reply with only the single intent word, nothing else."
)


def parse_intent(text):
    t = text.lower()
    for label in LABELS:
        if label in t:
            return label
    return OUT_OF_SCOPE


def predict(message):
    text, elapsed = timed_chat(message, system=SYSTEM)
    return parse_intent(text), elapsed
