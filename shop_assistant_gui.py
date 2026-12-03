"""Desktop chat window for the computer-shop restock assistant (runs fully offline).

    python shop_assistant_gui.py [--model-path path\\to\\model.gguf]
"""

from __future__ import annotations

import argparse
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

from shop_llm import ShopAssistant, LocalLLM

BASE_DIR = Path(__file__).resolve().parent
QUICK_QUESTIONS = [
    ("What should I reorder?", "What should I reorder today?"),
    ("Overstock", "Which items are overstocked and how much money is stuck?"),
    ("Seasons", "Which seasons are coming up and what should I prepare?"),
    ("Shop summary", "Give me a summary of the shop."),
    ("Model accuracy", "How accurate is the model?"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with the restock judge model.")
    parser.add_argument("--model-path", type=Path, help="Local GGUF file (default: download Qwen2.5-1.5B).")
    parser.add_argument("--memory-file", type=Path, default=BASE_DIR / "memory" / "chat_memory.json")
    parser.add_argument("--max-messages", type=int, default=10, help="Messages kept verbatim (default: 10).")
    return parser.parse_args()


class App:
    def __init__(self, root: tk.Tk, args: argparse.Namespace):
        self.root = root
        self.args = args
        self.assistant: ShopAssistant | None = None
        self.events: queue.Queue = queue.Queue()
        self.busy = False

        root.title("Shop Stock Assistant (offline)")
        root.geometry("1150x720")
        root.minsize(900, 560)
        self._build()
        self._poll()
        threading.Thread(target=self._load, daemon=True).start()

    # ----- layout -----------------------------------------------------
    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(8, 6))
        top.pack(fill="x")
        ttk.Label(top, text="Shop Stock Assistant", font=("Segoe UI", 13, "bold")).pack(side="left")
        self.status = ttk.Label(top, text="Loading model...", foreground="#a15c00")
        self.status.pack(side="left", padx=16)
        self.date_var = tk.StringVar()
        ttk.Label(top, textvariable=self.date_var).pack(side="right", padx=4)
        ttk.Label(top, text="Stock snapshot date:").pack(side="right")

        body = ttk.PanedWindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(body)
        body.add(left, weight=3)
        self.chat = scrolledtext.ScrolledText(left, wrap="word", state="disabled", font=("Segoe UI", 10), padx=8, pady=6)
        self.chat.pack(fill="both", expand=True)
        self.chat.tag_config("user", foreground="#0b4f9c", font=("Segoe UI", 10, "bold"), spacing1=10)
        self.chat.tag_config("assistant", foreground="#1b1b1b", spacing1=4)
        self.chat.tag_config("label", foreground="#2e7d32", font=("Segoe UI", 9, "bold"), spacing1=8)
        self.chat.tag_config("tool", foreground="#555555", background="#f3f3f3", font=("Consolas", 9),
                             lmargin1=12, lmargin2=12)
        self.chat.tag_config("memory", foreground="#6a1b9a", font=("Segoe UI", 9, "italic"))
        self.chat.tag_config("info", foreground="#777777", font=("Segoe UI", 9, "italic"))
        self.chat.tag_config("error", foreground="#b00020")

        quick = ttk.Frame(left)
        quick.pack(fill="x", pady=(6, 2))
        self.quick_buttons = []
        for label, question in QUICK_QUESTIONS:
            button = ttk.Button(quick, text=label, command=lambda q=question: self._send(q))
            button.pack(side="left", padx=2)
            self.quick_buttons.append(button)

        entry_row = ttk.Frame(left)
        entry_row.pack(fill="x", pady=(2, 0))
        self.entry = ttk.Entry(entry_row, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda _e: self._send())
        self.send_button = ttk.Button(entry_row, text="Send", command=self._send)
        self.send_button.pack(side="left", padx=(6, 0))

        right = ttk.Frame(body, padding=(8, 0, 0, 0))
        body.add(right, weight=1)
        self.short_label = ttk.Label(right, text="Recent messages (kept word-for-word)", font=("Segoe UI", 9, "bold"))
        self.short_label.pack(anchor="w")
        self.short_list = tk.Listbox(right, height=10, font=("Segoe UI", 9), activestyle="none")
        self.short_list.pack(fill="both", expand=True)
        self.long_label = ttk.Label(right, text="Long-term memory (RAG facts)", font=("Segoe UI", 9, "bold"))
        self.long_label.pack(anchor="w", pady=(8, 0))
        self.long_list = tk.Listbox(right, height=12, font=("Segoe UI", 9), activestyle="none")
        self.long_list.pack(fill="both", expand=True)
        buttons = ttk.Frame(right)
        buttons.pack(fill="x", pady=6)
        ttk.Button(buttons, text="New chat", command=self._new_chat).pack(side="left")
        ttk.Button(buttons, text="Forget everything", command=self._forget).pack(side="left", padx=6)
        self._set_ready(False)

    # ----- helpers ------------------------------------------------------
    def _write(self, text: str, tag: str) -> None:
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _set_ready(self, ready: bool) -> None:
        state = "normal" if ready else "disabled"
        for widget in (self.send_button, *self.quick_buttons):
            widget.configure(state=state)

    def _refresh_memory(self) -> None:
        if not self.assistant:
            return
        memory = self.assistant.memory
        self.short_label.configure(
            text=f"Recent messages (word-for-word): {len(memory.messages)}/{memory.max_messages}"
        )
        self.short_list.delete(0, "end")
        for m in memory.messages:
            self.short_list.insert("end", f"{'You' if m['role'] == 'user' else 'AI'}: {m['content'][:90]}")
        self.long_label.configure(text=f"Long-term memory (RAG facts): {len(memory.long_term)}")
        self.long_list.delete(0, "end")
        for fact in memory.long_term:
            self.long_list.insert("end", fact["text"])
        self.long_list.see("end")

    # ----- background work ----------------------------------------------
    def _load(self) -> None:
        try:
            llm = LocalLLM(self.args.model_path, BASE_DIR / "models")
            assistant = ShopAssistant(BASE_DIR, llm, self.args.memory_file, self.args.max_messages)
            self.events.put(("loaded", assistant))
        except Exception as exc:  # shown to the user in the window
            self.events.put(("fatal", f"{type(exc).__name__}: {exc}"))

    def _worker(self, question: str) -> None:
        try:
            self.assistant.ask(question, lambda kind, data: self.events.put((kind, data)))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll(self) -> None:
        try:
            while True:
                kind, data = self.events.get_nowait()
                self._handle(kind, data)
        except queue.Empty:
            pass
        self.root.after(40, self._poll)

    def _handle(self, kind: str, data) -> None:
        if kind == "loaded":
            self.assistant = data
            self.date_var.set(data.tools.as_of)
            self.status.configure(text=f"Ready - {data.llm.name} (local)", foreground="#2e7d32")
            memory = data.memory
            if memory.messages or memory.long_term:
                self._write(
                    f"Continuing earlier conversation: {len(memory.messages)} recent messages and "
                    f"{len(memory.long_term)} remembered facts. Press 'New chat' to start fresh.\n", "info")
                for m in memory.messages:
                    tag = "user" if m["role"] == "user" else "assistant"
                    self._write(("You: " if tag == "user" else "") + m["content"] + "\n", tag)
            else:
                self._write("Ask about stock, e.g. 'what should I reorder?', 'why is the UPS flagged?', "
                            "'how is the budget laptop doing?'.\n", "info")
            self._refresh_memory()
            self._set_ready(True)
            self.entry.focus_set()
        elif kind == "fatal":
            self.status.configure(text="Failed to load", foreground="#b00020")
            self._write(f"Could not start: {data}\n", "error")
        elif kind == "memory":
            self._write("Memory: older messages condensed into facts -> " + " | ".join(data) + "\n", "memory")
            self._refresh_memory()
        elif kind == "tool":
            self._write(f"Data from model ({data.name}):\n", "label")
            self._write(data.text + "\n", "tool")
            self._write("Assistant:\n", "label")
        elif kind == "token":
            self._write(data, "assistant")
        elif kind in ("done", "error"):
            if kind == "error":
                self._write(f"\nError: {data}\n", "error")
            else:
                self._write("\n", "assistant")
            self.busy = False
            self._set_ready(True)
            self.status.configure(text=f"Ready - {self.assistant.llm.name} (local)", foreground="#2e7d32")
            self._refresh_memory()

    # ----- actions ------------------------------------------------------
    def _send(self, question: str | None = None) -> None:
        if self.busy or not self.assistant:
            return
        question = (question or self.entry.get()).strip()
        if not question:
            return
        self.entry.delete(0, "end")
        self.busy = True
        self._set_ready(False)
        self.status.configure(text="Thinking (local CPU)...", foreground="#a15c00")
        self._write(f"You: {question}\n", "user")
        threading.Thread(target=self._worker, args=(question,), daemon=True).start()

    def _new_chat(self) -> None:
        if self.assistant and not self.busy:
            self.assistant.memory.clear(long_term=False)
            self._write("New chat started (long-term facts kept).\n", "info")
            self._refresh_memory()

    def _forget(self) -> None:
        if self.assistant and not self.busy and messagebox.askyesno("Forget everything", "Delete all memory?"):
            self.assistant.memory.clear(long_term=True)
            self._write("All memory cleared.\n", "info")
            self._refresh_memory()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("vista")
    except tk.TclError:
        pass
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
