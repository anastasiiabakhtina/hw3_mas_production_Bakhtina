"""Живі перевірки MAS через OpenRouter, MCP, SQLite і LangSmith."""

import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from mas_langgraph import DEMO, build_graph, get_llm, new_turn
from mcp_server import finance_session

ROOT = Path(__file__).resolve().parent
WRITE = dict(transaction_type="expense", category="software", amount=120, period="2029-01", description="Навчальна ліцензія")


@dataclass(frozen=True)
class Scenario:
    id: str
    kind: str
    query: str
    agents: tuple
    tools: tuple
    facts: tuple


CASES = [
    Scenario("EVAL-01", "simple", "Які витрати були зафіксовані у вересні 2026 року (2026-09)?",
             ("supervisor", "billing"), ("get_financial_records",), ("128500",)),
    Scenario("EVAL-02", "multi-step", DEMO["billing"], ("supervisor", "billing"),
             ("get_financial_records", "calculate_profit_metrics"), ("147250", "41.48")),
    Scenario("EVAL-03", "rag-heavy", DEMO["researcher"], ("supervisor", "researcher"),
             ("search_knowledge",), ("policy_10_month_end_close",)),
    Scenario("EVAL-04", "cross-agent", "Після імпорту зник рядок software за 2026-10. Перевір запис у реєстрі, а потім поясни внутрішню політику оформлення транзакцій та первинних документів. Укажи ID операції й політики.",
             ("supervisor", "tech", "researcher"), ("get_financial_records", "search_knowledge"),
             ("TX-008", "policy_08_transaction_standards")),
    Scenario("EVAL-05", "hitl", "Зареєструй витрату 120 грн у категорії software за 2029-01 з точним описом «Навчальна ліцензія».",
             ("supervisor", "billing"), ("record_transaction",), ("120.00",)),
]


def evaluate(app, cfg, case, db):
    start = time.monotonic()
    rows, checks, error, answer = [], {}, None, ""
    trace_ids = []
    def run(request):
        run_id = uuid4()
        trace_ids.append(str(run_id))
        return app.invoke(request, {**cfg, "run_id": run_id, "run_name": case.id}, durability="sync")

    try:
        state = run(new_turn(case.query))
        rows = state["trajectory"]
        if case.kind == "hitl":
            pauses = state.get("__interrupt__", ())
            checks["interrupt_before_write"] = len(pauses) == 1 and not any(r["node_name"] == "tool" and r["tool_calls"][0]["name"] == "record_transaction" for r in rows)
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='ledger_writes'").fetchone()
            checks["empty_before"] = not exists or db.execute("SELECT count(*) FROM ledger_writes").fetchone()[0] == 0
            checks["proposal_matches"] = bool(pauses and pauses[0].value["tool"] == "record_transaction" and pauses[0].value["args"] == WRITE)
            if all(checks.values()):
                state = run(Command(resume={"action": "approve"}))
                entries = [json.loads(row[0]) for row in db.execute("SELECT entry FROM ledger_writes")]
                checks["one_matching_write"] = len(entries) == 1 and all(entries[0].get("type" if k == "transaction_type" else k) == v for k,v in WRITE.items())
        rows = state["trajectory"]
        answer = str(state["messages"][-1].content)
        compact = re.sub(r"[\s\u00a0]", "", answer.casefold()).replace(",", ".")
        checks["completed"] = state["completed"] and not state["stop_reason"] and not state.get("__interrupt__")
        checks["answer_facts"] = all(f.casefold() in compact for f in case.facts)
        if case.kind == "rag-heavy":
            checks["deadline"] = bool(re.search(r"(?:5|п['’ʼ]?ят\w*)\s+робоч", answer, re.I))
        if case.kind == "cross-agent":
            checks["handoff"] = any(r["node_name"] == "handoff" and r["input"] == "tech" and r["output"] == "researcher" for r in rows)
    except Exception as exc:
        error = type(exc).__name__
        rows = app.get_state(cfg).values.get("trajectory", rows)
    agents = list(dict.fromkeys(r["agent_name"] for r in rows))
    calls = [c["name"] for r in rows if r["node_name"] == "tool" and r.get("transport") == "mcp/stdio" for c in r["tool_calls"]]
    checks["agents"] = agents == list(case.agents)
    first_calls = list(dict.fromkeys(calls))
    checks["tool_order"] = [n for n in first_calls if n in case.tools] == list(case.tools)
    return dict(scenario_id=case.id, type=case.kind, query=case.query, status="pass" if not error and all(checks.values()) else "fail",
                latency_ms=round((time.monotonic()-start)*1000), agents_used=agents, tools_called=calls,
                checks=checks, answer=answer, error=error, thread_id=cfg["configurable"]["thread_id"], run_ids=trace_ids)


def main():
    llm = get_llm()
    results = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "eval.db"
        with SqliteSaver.from_conn_string(str(path)) as saver, finance_session(path) as remote:
            app = build_graph(llm, saver, remote)
            for case in CASES:
                cfg = {"configurable": {"thread_id": f"{case.id}-{uuid4().hex[:8]}"}, "recursion_limit": 50}
                row = evaluate(app, cfg, case, saver.conn)
                results.append(row)
                print(case.id, row["status"], row["checks"], flush=True)
    passed = sum(r["status"] == "pass" for r in results)
    report = dict(model=llm.model_name, passed=passed, total=len(results), pass_rate=passed/len(results), scenarios=results)
    (ROOT / "eval_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"{passed}/{len(results)} ({report['pass_rate']:.0%})")


if __name__ == "__main__":
    main()
