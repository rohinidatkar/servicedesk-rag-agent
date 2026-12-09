"""Analytics tools the agent can call. Each returns plain JSON-serialisable data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "service_records.csv"
_df: pd.DataFrame | None = None


def df() -> pd.DataFrame:
    global _df
    if _df is None:
        _df = pd.read_csv(DATA, parse_dates=["opened_at"])
    return _df


VALID_DIMS = ["priority", "impact", "category", "assignment_group", "channel"]


def sla_summary(group_by: str | None = None) -> dict:
    """Overall SLA met %, or SLA met % and mean resolution hours grouped by a column."""
    d = df()
    if group_by is None:
        return {"tickets": len(d), "sla_met_pct": round(d.sla_met.mean() * 100, 1),
                "mean_resolution_hours": round(d.resolution_hours.mean(), 1)}
    if group_by not in VALID_DIMS:
        return {"error": f"group_by must be one of {VALID_DIMS}"}
    g = d.groupby(group_by).agg(tickets=("ticket_id", "count"),
                                sla_met_pct=("sla_met", lambda s: round(s.mean() * 100, 1)),
                                mean_resolution_hours=("resolution_hours", lambda s: round(s.mean(), 1)))
    return g.sort_values("sla_met_pct").reset_index().to_dict("records")


def misrouting_impact() -> dict:
    """Compare SLA performance of correctly routed vs mis-routed tickets."""
    g = df().groupby("misrouted").agg(tickets=("ticket_id", "count"),
                                      sla_met_pct=("sla_met", lambda s: round(s.mean() * 100, 1)),
                                      mean_resolution_hours=("resolution_hours", lambda s: round(s.mean(), 1)))
    g.index = g.index.map({False: "correctly_routed", True: "misrouted"})
    return g.reset_index().rename(columns={"misrouted": "routing"}).to_dict("records")


def monthly_volume() -> list[dict]:
    d = df()
    m = d.groupby(d.opened_at.dt.to_period("M").astype(str)).agg(
        tickets=("ticket_id", "count"), sla_met_pct=("sla_met", lambda s: round(s.mean() * 100, 1)))
    return m.reset_index().rename(columns={"opened_at": "month"}).to_dict("records")


def top_breach_categories(n: int = 3) -> list[dict]:
    d = df()
    b = d[~d.sla_met].groupby("category").size().sort_values(ascending=False).head(n)
    return [{"category": k, "breached_tickets": int(v)} for k, v in b.items()]


TOOL_FUNCTIONS = {
    "sla_summary": sla_summary,
    "misrouting_impact": misrouting_impact,
    "monthly_volume": monthly_volume,
    "top_breach_categories": top_breach_categories,
}

# JSON schemas in Anthropic tool-use format
TOOL_SCHEMAS = [
    {"name": "search_knowledge_base",
     "description": "Search policies, routing rules and troubleshooting articles. Use for 'how do I', 'what is the policy' questions.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "sla_summary",
     "description": "SLA met percentage and mean resolution hours from ticket data, optionally grouped by a column.",
     "input_schema": {"type": "object", "properties": {"group_by": {"type": "string", "enum": VALID_DIMS}}}},
    {"name": "misrouting_impact",
     "description": "Compare SLA performance and resolution time for correctly routed vs mis-routed tickets.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "monthly_volume",
     "description": "Monthly ticket counts and SLA met percentage.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "top_breach_categories",
     "description": "Ticket categories with the most SLA breaches.",
     "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
]
