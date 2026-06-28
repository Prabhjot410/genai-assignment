from collections import deque


class SlidingMemory:
    def __init__(self, maxlen=5):
        self.history = deque(maxlen=maxlen)

    def add(self, user, assistant):
        self.history.append((user, assistant))

    def build_context(self):
        return "\n".join(f"User: {u}\nAssistant: {a}" for u, a in self.history)
