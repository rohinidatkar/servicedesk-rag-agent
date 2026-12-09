import pytest

from src.agent import ServiceDeskAgent
from src.rag_engine import RAGEngine
from src.tools import misrouting_impact, sla_summary

EVAL_SET = [  # (question, expected source file)
    ("What is the SLA target for a P2 ticket?", "01_sla_policy.md"),
    ("How do I fix VPN error 809?", "04_kb_vpn_issues.md"),
    ("user clicked phishing link what do I do", "06_kb_phishing.md"),
    ("account locked after failed attempts", "03_kb_password_reset.md"),
    ("Which team handles database performance tickets?", "02_routing_guide.md"),
    ("how to reduce SLA breaches", "07_staffing_and_improvement.md"),
    ("application shows HTTP 500", "05_kb_application_errors.md"),
    ("when is the SLA clock paused?", "01_sla_policy.md"),
]


@pytest.fixture(scope="module")
def engine():
    return RAGEngine()


def test_chunks_created(engine):
    assert len(engine.chunks) >= 15


def test_retrieval_hit_at_1(engine):
    hits = sum(engine.retrieve(q, 1)[0]["source"] == src for q, src in EVAL_SET)
    assert hits / len(EVAL_SET) >= 0.85


def test_out_of_scope_returns_nothing(engine):
    assert engine.retrieve("recipe for chocolate cake", 3) == []


def test_sla_summary_overall():
    r = sla_summary()
    assert r["tickets"] == 5000 and 0 < r["sla_met_pct"] < 100


def test_sla_summary_rejects_bad_column():
    assert "error" in sla_summary("not_a_column")


def test_misrouted_tickets_are_worse():
    rows = {r["routing"]: r for r in misrouting_impact()}
    assert rows["misrouted"]["sla_met_pct"] < rows["correctly_routed"]["sla_met_pct"]


def test_agent_picks_data_tool_for_numbers(engine):
    a = ServiceDeskAgent(engine)
    a.ask("What is the overall SLA met percentage?")
    assert a.trace[0]["tool"] == "sla_summary"


def test_agent_picks_rag_for_policy(engine):
    a = ServiceDeskAgent(engine)
    a.ask("How do I fix VPN error 809?")
    assert a.trace[0]["tool"] == "search_knowledge_base"


def test_llm_tool_loop_with_mock(engine, monkeypatch):
    """Simulate Claude: first asks for a tool, then returns a final text answer."""
    from types import SimpleNamespace as NS

    class FakeMessages:
        def __init__(self):
            self.calls = 0

        def create(self, **kw):
            self.calls += 1
            if self.calls == 1:
                block = NS(type="tool_use", id="t1", name="sla_summary", input={"group_by": "priority"})
                return NS(stop_reason="tool_use", content=[block])
            # second call must contain the tool_result we produced
            last = kw["messages"][-1]["content"][0]
            assert last["type"] == "tool_result" and last["tool_use_id"] == "t1"
            return NS(stop_reason="end_turn", content=[NS(type="text", text="done")])

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: NS(messages=FakeMessages()))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    a = ServiceDeskAgent(engine)
    assert a.ask("SLA by priority?") == "done"
    assert a.trace[0]["tool"] == "sla_summary"
