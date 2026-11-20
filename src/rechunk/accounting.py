"""Count physical native commands, including disposable verification and replay."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_counter = ContextVar("physical_command_counter", default=None)


@contextmanager
def physical_budget(limit):
    state = {"steps": 0, "limit": limit}
    token = _counter.set(state)
    try:
        yield state
    finally:
        _counter.reset(token)


def counted_step(fn):
    @wraps(fn)
    def invoke(self, *args, **kwargs):
        state = _counter.get()
        if state is not None:
            if state["limit"] == 0:
                raise RuntimeError("physical stepping is forbidden in this fitting stage")
            if state["steps"] >= state["limit"]:
                raise RuntimeError("stage would exceed remaining simulator budget")
        result = fn(self, *args, **kwargs)
        if state is not None:
            state["steps"] += 1
        return result

    return invoke
