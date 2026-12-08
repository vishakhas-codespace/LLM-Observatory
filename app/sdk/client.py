"""The @observe decorator.

It wraps a function that returns an AI answer (a string). After the function
returns, the prompt and answer are sent to the Observatory API (POST /ingest)
from a background thread, so the wrapped app is never slowed down and never
breaks if the Observatory is offline.

Uses only the standard library, so any project can copy this one file.

    from app.sdk import observe

    @observe(project="my-chatbot", prompt_arg="question")
    def answer(question: str) -> str:
        ...
"""
from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import threading
import urllib.request
from typing import Any, Callable, Optional

DEFAULT_URL = "http://127.0.0.1:8000/ingest"
URL_ENV_VAR = "OBSERVATORY_INGEST_URL"
TIMEOUT_S = 5

log = logging.getLogger("observatory.sdk")


def _send(url: str, payload: dict) -> None:
    """POST the payload. Never raises: the host app must not be affected."""
    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            response.read()
    except Exception as exc:  # noqa: BLE001 - deliberately swallow everything
        log.warning("Observatory ingest failed (your app is unaffected): %s", exc)


def send_in_background(url: str, payload: dict) -> threading.Thread:
    """Fire and forget. The thread is not a daemon, so a short script still
    delivers its last message before the interpreter exits (at most TIMEOUT_S wait)."""
    thread = threading.Thread(target=_send, args=(url, payload), name="observatory-ingest")
    thread.start()
    return thread


def _find_prompt(fn: Callable, args: tuple, kwargs: dict, prompt_arg: str) -> Optional[str]:
    """Take the prompt from the argument called `prompt_arg`, else the first string argument."""
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs).arguments
    except TypeError:
        return None
    value = bound.get(prompt_arg)
    if value is None:
        value = next((v for v in bound.values() if isinstance(v, str)), None)
    return value if isinstance(value, str) else None


def observe(
    func: Optional[Callable] = None,
    *,
    project: Optional[str] = None,
    model_name: Optional[str] = None,
    prompt_arg: str = "prompt",
    url: Optional[str] = None,
):
    """Decorator. Works as `@observe` or `@observe(project="...")`, on sync and async functions.

    Only string return values are sent. Anything else is ignored.
    """

    def decorator(fn: Callable) -> Callable:
        def report(args: tuple, kwargs: dict, result: Any) -> None:
            try:
                if not isinstance(result, str) or not result.strip():
                    log.debug("observe: %s did not return text, nothing sent", fn.__name__)
                    return
                send_in_background(
                    url or os.getenv(URL_ENV_VAR, DEFAULT_URL),
                    {
                        "response": result,
                        "prompt": _find_prompt(fn, args, kwargs, prompt_arg),
                        "project": project,
                        "model_name": model_name,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("observe: could not report (your app is unaffected): %s", exc)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                result = await fn(*args, **kwargs)
                report(args, kwargs, result)
                return result

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            result = fn(*args, **kwargs)
            report(args, kwargs, result)
            return result

        return wrapper

    return decorator(func) if func is not None else decorator
