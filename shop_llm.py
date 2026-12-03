"""Local small LLM (llama.cpp) + the assistant that connects it to the shop tools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Iterator

from shop_memory import ConversationMemory
from shop_tools import TOOL_DESCRIPTIONS, ShopTools, ToolResult

DEFAULT_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

ANSWER_RULES = """You are the assistant of a small computer shop in India (prices in INR).
The owner asks about stock: what to reorder, what is overstocked, seasonal items and sales.
Rules:
- Use ONLY numbers from SHOP DATA below. Never invent products or numbers.
- The SHOP DATA is already shown to the owner, so do not copy it. Give a short practical
  answer: what to do and why, in at most 6 short bullet points or sentences.
- If the data does not answer the question, say so and suggest what to ask.
- Use the remembered facts for context from earlier in the conversation."""

KEYWORD_ROUTES = [
    (r"\b(overstock|over-stock|too much|excess|dead stock|slow[- ]?mov|not selling|tied up)", "overstock"),
    (r"\b(reorder|re-order|restock|run(ning)? out|out of stock|order now|need to (buy|order)|buy today)", "reorder_now"),
    (r"\b(season|diwali|festiv|school|college|march|year[- ]end|summer|monsoon|upcoming|prepare)", "seasonal_outlook"),
    (r"\b(summary|overview|how is (the|my) shop|health|lost sales|forgot)", "shop_summary"),
    (r"\b(accura|precision|recall|how good|reliable|f1|model)", "model_info"),
    (r"\b(list|all) (the )?(products|items)|what do (we|i) sell", "list_products"),
]
class LocalLLM:
    def __init__(self, model_path: Path | None, models_dir: Path, n_ctx: int = 8192):
        from llama_cpp import Llama

        if model_path is None and (models_dir / DEFAULT_FILE).is_file():
            model_path = models_dir / DEFAULT_FILE
        if model_path is None:
            import os

            # The xet transfer protocol hangs on some corporate networks; plain HTTPS works.
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from huggingface_hub import hf_hub_download

            model_path = Path(hf_hub_download(DEFAULT_REPO, DEFAULT_FILE, local_dir=models_dir))
        self.name = Path(model_path).name
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx, verbose=False)

    def complete(self, messages: list[dict], max_tokens: int = 350, schema: dict | None = None) -> str:
        kwargs = {"response_format": {"type": "json_object", "schema": schema}} if schema else {}
        out = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.2, **kwargs
        )
        return out["choices"][0]["message"]["content"] or ""

    def stream(self, messages: list[dict], max_tokens: int = 350) -> Iterator[str]:
        for chunk in self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.3, stream=True
        ):
            piece = chunk["choices"][0]["delta"].get("content")
            if piece:
                yield piece


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " ..."


class ShopAssistant:
    def __init__(self, base_dir: Path, llm: LocalLLM, memory_file: Path, max_messages: int = 10):
        self.tools = ShopTools(base_dir)
        self.llm = llm
        self.memory = ConversationMemory(memory_file, self._condense, max_messages=max_messages)

    # ----- memory condensation (runs when the 11th message arrives) --------
    def _condense(self, messages: list[dict]) -> list[str]:
        transcript = "\n".join(f"{m['role'].upper()}: {_short(m['content'], 1200)}" for m in messages)
        schema = {
            "type": "object",
            "properties": {"facts": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
            "required": ["facts"],
        }
        prompt = [
            {
                "role": "system",
                "content": "Extract up to 3 short facts worth remembering from this part of a conversation "
                "between a computer-shop owner and the stock assistant. Keep product names, numbers, dates, "
                "decisions and the owner's plans or preferences. Skip greetings. Answer as JSON.",
            },
            {"role": "user", "content": transcript},
        ]
        try:
            facts = json.loads(self.llm.complete(prompt, max_tokens=200, schema=schema)).get("facts", [])
        except (json.JSONDecodeError, AttributeError):
            facts = []
        if not facts:  # fall back to keeping the owner's own words
            facts = [f"Owner asked: {_short(m['content'], 200)}" for m in messages if m["role"] == "user"]
        return [str(f)[:300] for f in facts[:3]]

    # ----- routing ----------------------------------------------------------
    def _llm_route(self, question: str, memories: list[str]) -> dict:
        recent = "\n".join(
            f"{m['role']}: {_short(m['content'], 300)}" for m in self.memory.messages[-5:-1]
        )
        tools = "\n".join(f"- {k}: {v}" for k, v in TOOL_DESCRIPTIONS.items())
        schema = {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": list(TOOL_DESCRIPTIONS)},
                "item": {"type": "string"},
                "top_n": {"type": "integer"},
            },
            "required": ["tool", "item", "top_n"],
        }
        prompt = [
            {
                "role": "system",
                "content": "Pick the one tool that answers the shop owner's latest question. "
                "If it is about one product (including 'it'/'that' referring to a product from the "
                f"conversation) set item to the product name, else empty.\nTools:\n{tools}\n"
                f"Remembered facts: {'; '.join(memories) or 'none'}\nRecent conversation:\n{recent or 'none'}",
            },
            {"role": "user", "content": question},
        ]
        try:
            return json.loads(self.llm.complete(prompt, max_tokens=80, schema=schema))
        except json.JSONDecodeError:
            return {"tool": "none", "item": "", "top_n": 10}

    def route(self, question: str, memories: list[str]) -> tuple[str, str, int]:
        lowered = question.lower()
        number = re.search(r"\btop\s*(\d+)|\b(\d+)\s+items\b", lowered)
        top_n = int(next(g for g in number.groups() if g)) if number else 10
        items = self.tools.find_item(question)
        if items:
            item = question if len(items) > 1 else str(items[0])
            return "item_status", item, top_n
        for pattern, tool in KEYWORD_ROUTES:
            if re.search(pattern, lowered):
                return tool, "", top_n
        choice = self._llm_route(question, memories)
        tool = choice.get("tool", "none")
        item = choice.get("item", "") or ""
        if tool == "item_status" and not self.tools.find_item(item):
            # Resolve 'it'/'that' from the most recent message that mentions a product.
            for message in reversed(self.memory.messages[:-1]):
                found = self.tools.find_item(message["content"])
                if len(found) == 1:
                    item = str(found[0])
                    break
        return tool, item, int(choice.get("top_n") or top_n)

    # ----- one chat turn --------------------------------------------------
    def ask(self, question: str, on_event: Callable[[str, object], None]) -> None:
        """Run one turn. Emits events: memory, tool, token, done."""
        memories = self.memory.recall(question)
        created = self.memory.add("user", question)
        if created:
            on_event("memory", created)

        tool, item, top_n = self.route(question, memories)
        result: ToolResult | None = self.tools.run(tool, item=item, top_n=top_n)
        if result:
            on_event("tool", result)

        system = ANSWER_RULES
        if memories:
            system += "\n\nREMEMBERED FROM EARLIER:\n" + "\n".join(f"- {m}" for m in memories)
        system += f"\n\nToday's date in the shop system: {self.tools.as_of}."
        system += f"\n\nSHOP DATA ({result.name}):\n{result.text}" if result else "\n\nSHOP DATA: none needed."
        history = [
            {"role": m["role"], "content": _short(m["content"], 600)} for m in self.memory.messages[:-1]
        ]
        prompt = [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]

        answer = ""
        for piece in self.llm.stream(prompt):
            answer += piece
            on_event("token", piece)
        stored = f"[{result.name}] {answer.strip()}" if result else answer.strip()
        created = self.memory.add("assistant", stored)
        if created:
            on_event("memory", created)
        on_event("done", answer)
