"""Sample chatbot connected to LLM Observatory through @observe (the demo's step 1).

Run from the project root, with the backend running:

    python -m examples.sample_chatbot "Tell me about the Eiffel Tower."
    python -m examples.sample_chatbot --offline      # canned answer with a planted error, no API key needed

The answer is printed as usual. In the background it is also sent to
POST /ingest, verified, and saved under the project name "sample-chatbot".
"""
from __future__ import annotations

import argparse
import os

from app.sdk import observe

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

OFFLINE_ANSWER = (
    "The Eiffel Tower is in Paris, France. It was completed in 1925 for the World's Fair. "
    "It is about 330 metres tall including its antennas."
)


def _ask_groq(question: str) -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    from groq import Groq  # reads GROQ_API_KEY from the environment

    reply = Groq().chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": question}]
    )
    return reply.choices[0].message.content or ""


@observe(project="sample-chatbot", model_name=MODEL, prompt_arg="question")
def chatbot(question: str, offline: bool = False) -> str:
    return OFFLINE_ANSWER if offline else _ask_groq(question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample chatbot watched by LLM Observatory")
    parser.add_argument("question", nargs="?", default="Tell me about the Eiffel Tower.")
    parser.add_argument("--offline", action="store_true", help="use a canned answer (no API key)")
    args = parser.parse_args()

    print(chatbot(args.question, offline=args.offline))
    print("\nSent to LLM Observatory (project: sample-chatbot). The report appears in GET /runs after ~15 s.")


if __name__ == "__main__":
    main()
