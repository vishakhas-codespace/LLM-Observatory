import json
import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

MAIN_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
_client = None


def get_client() -> Groq:
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
        _client = Groq(api_key=key)
    return _client


def chat_json(system: str, user: str, model: str = MAIN_MODEL, temperature: float = 0.0) -> dict:
    """Call Groq in JSON mode. Returns {"data": dict, "tokens": int, "latency_s": float}."""
    start = time.time()
    last_err = None
    for _ in range(2):
        resp = get_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content
        try:
            data = json.loads(text)
            tokens = resp.usage.total_tokens if resp.usage else 0
            return {"data": data, "tokens": tokens, "latency_s": time.time() - start}
        except json.JSONDecodeError as e:
            last_err = e
    raise ValueError(f"Model returned invalid JSON twice: {last_err}")

