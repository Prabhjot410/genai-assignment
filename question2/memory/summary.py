from common.llm import chat

SUMMARIZE = "Summarize this conversation in 3 sentences, keeping all key facts and user preferences:\n\n{history}"


class SummaryMemory:
    def __init__(self, summarize_every=5, keep_recent=2):
        self.summarize_every = summarize_every
        self.keep_recent = keep_recent
        self.summary = ""
        self.recent = []
        self._since = 0

    def add(self, user, assistant):
        self.recent.append((user, assistant))
        self._since += 1
        if self._since >= self.summarize_every:
            self._compress()
            self._since = 0

    def _compress(self):
        block = []
        if self.summary:
            block.append("Summary so far: " + self.summary)
        block += [f"User: {u}\nAssistant: {a}" for u, a in self.recent]
        self.summary = chat(SUMMARIZE.format(history="\n".join(block)), num_predict=150)
        self.recent = self.recent[-self.keep_recent:]

    def build_context(self):
        parts = []
        if self.summary:
            parts.append("Summary: " + self.summary)
        parts += [f"User: {u}\nAssistant: {a}" for u, a in self.recent[-self.keep_recent:]]
        return "\n".join(parts)
