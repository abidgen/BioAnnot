"""Conversational interface over past runs (plan Step 7).

    python agent_cli.py

Ask about finished runs ("why is FGFR4 penalized?", "top 5 in the last NB
run?"). The model chooses tools itself (``tool_choice: auto`` with strict
schemas — the one place this codebase uses real tool calling). Starting a new
run is the only action with side effects and always asks you first.
"""

from __future__ import annotations

import logging
from typing import Callable

from dotenv import load_dotenv

load_dotenv()

from src.agent_tools import build_tools, execute  # noqa: E402
from src.config import config  # noqa: E402
from src.llm import get_client  # noqa: E402
from src.untrusted import with_untrusted_clause, wrap_source  # noqa: E402

SYSTEM = (
    "You help a cancer-biology lab explore results of a target-prioritization "
    "pipeline. Answer from tool results only; say when data is missing. Starting a "
    "run costs money: call run_pipeline_for_genes only when the user asks for a "
    "new run."
)
SYSTEM = with_untrusted_clause(SYSTEM)
MAX_TOOL_ROUNDS = 8

log = logging.getLogger("bio_annot.agent_cli")


def ask_user(summary: str) -> bool:
    return input(f"\n{summary}\nProceed? [y/N] ").strip().lower() in ("y", "yes")


def respond(client, messages: list[dict], tools, model: str) -> str:
    """Run model ↔ tool rounds until the model answers in text."""
    definitions = [t.definition() for t in tools.values()]
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.messages.create(
            model=model, max_tokens=2048,
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            tools=definitions, tool_choice={"type": "auto"}, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            return "(The model declined to answer this.)"
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            text, is_error = execute(tools, block.name, dict(block.input))
            # Tool results carry stored run data (retrieved evidence): untrusted.
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": wrap_source(f"tool:{block.name}", text),
                            "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return "(Stopped after too many tool rounds.)"


def main(confirm: Callable[[str], bool] = ask_user) -> None:
    client, tools, messages = get_client(), build_tools(confirm), []
    print("BioAnnot assistant — ask about your runs. Ctrl-D to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        messages.append({"role": "user", "content": question})
        print(respond(client, messages, tools, config.chat_model))


if __name__ == "__main__":
    main()
