import time
from contextvars import ContextVar

_usage: ContextVar = ContextVar("llm_usage", default=None)


def record_tokens(n: int) -> None:
    box = _usage.get()
    if box is not None:
        box["tokens"] += n


def timed_node(name, fn):
    """Wrap a graph node so its latency and token use are recorded in state["metrics"]."""
    def wrapper(state):
        box = {"tokens": 0}
        token = _usage.set(box)
        start = time.time()
        try:
            update = fn(state)
        finally:
            _usage.reset(token)
        update = dict(update or {})
        update["metrics"] = {name: {"latency_s": round(time.time() - start, 3), "tokens": box["tokens"]}}
        return update
    return wrapper
