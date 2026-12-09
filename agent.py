"""Tool-calling agent that combines RAG (documents) with analytics tools (data).

With ANTHROPIC_API_KEY set  -> Claude decides which tools to call (real tool-calling loop).
Without a key               -> a keyword router picks the tools, so the demo still runs offline.
"""
from __future__ import annotations

import json
import os

from .rag_engine import MODEL_NAME, RAGEngine
from .tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

SYSTEM = ("You are a service-desk analytics assistant. Use search_knowledge_base for policy and "
          "troubleshooting questions and the analytics tools for numbers. Never invent figures; "
          "quote tool results. Keep answers short and mention which tools you used.")


class ServiceDeskAgent:
    def __init__(self, engine: RAGEngine | None = None, max_steps: int = 5):
        self.engine = engine or RAGEngine()
        self.max_steps = max_steps
        self.trace: list[dict] = []   # (tool, args, result) log for debugging / README demo

    # ---- tool dispatch
    def _call_tool(self, name: str, args: dict):
        if name == "search_knowledge_base":
            result = self.engine.retrieve(args["query"], k=3)
        elif name in TOOL_FUNCTIONS:
            result = TOOL_FUNCTIONS[name](**args)
        else:
            result = {"error": f"unknown tool {name}"}
        self.trace.append({"tool": name, "args": args, "result": result})
        return result

    # ---- public entry point
    def ask(self, question: str) -> str:
        self.trace = []
        if os.getenv("ANTHROPIC_API_KEY"):
            return self._ask_llm(question)
        return self._ask_offline(question)

    # ---- real agent loop (Claude tool use)
    def _ask_llm(self, question: str) -> str:
        import anthropic
        client = anthropic.Anthropic()
        messages = [{"role": "user", "content": question}]
        for _ in range(self.max_steps):
            resp = client.messages.create(model=MODEL_NAME, max_tokens=800, system=SYSTEM,
                                          tools=TOOL_SCHEMAS, messages=messages)
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text")
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    out = self._call_tool(block.name, block.input)
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(out, default=str)})
            messages.append({"role": "user", "content": results})
        return "Stopped: reached the maximum number of reasoning steps."

    # ---- offline fallback: keyword router
    def _ask_offline(self, q: str) -> str:
        ql = q.lower()
        parts = []
        if "rout" in ql and any(w in ql for w in ["impact", "effect", "compare", "slower", "data"]):
            parts.append(("Routing impact", self._call_tool("misrouting_impact", {})))
        if any(w in ql for w in ["by priority", "per priority"]):
            parts.append(("SLA by priority", self._call_tool("sla_summary", {"group_by": "priority"})))
        if any(w in ql for w in ["by team", "assignment group", "by group", "which team"]):
            parts.append(("SLA by team", self._call_tool("sla_summary", {"group_by": "assignment_group"})))
        if "breach" in ql and "categor" in ql:
            parts.append(("Top breach categories", self._call_tool("top_breach_categories", {})))
        if "month" in ql or "trend" in ql:
            parts.append(("Monthly volume", self._call_tool("monthly_volume", {})))
        if not parts and any(w in ql for w in ["sla", "met", "percentage", "overall"]) and \
                not any(w in ql for w in ["policy", "target", "clock"]):
            parts.append(("Overall SLA", self._call_tool("sla_summary", {})))
        if not parts:
            res = self.engine.answer(q)
            self.trace.append({"tool": "search_knowledge_base", "args": {"query": q},
                               "result": [s["source"] for s in res["sources"]]})
            return res["answer"]
        return "\n\n".join(f"{title}: {json.dumps(r, default=str)}" for title, r in parts)
