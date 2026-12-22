"""Шлюз погодження фінансової операції та відтворювана демонстрація MAS."""

from langgraph.types import interrupt
from pydantic import ValidationError

from guardrails import input_guardrail, tool_guardrail
from tools_legacy import RecordTransactionInput


def approval_decision(state):
    """Зупиняє граф до рішення оператора. Повертає лише перевірені аргументи."""
    proposal = state["proposal"]
    name = proposal["name"]
    if state["current_agent"] != "billing" or name != "record_transaction" or not tool_guardrail("billing", name):
        return None, "Неприпустимий агент або інструмент у шлюзі."
    decision = interrupt({"agent_name": "billing", "tool": name, "args": proposal["args"],
                          "message": "Погодити фінансову операцію?", "actions": ["approve", "reject", "edit"]})
    if not isinstance(decision, dict):
        return None, "Некоректне рішення оператора."
    action = decision.get("action")
    if action == "reject":
        return None, "Оператор відхилив операцію."
    if action == "approve" and set(decision) == {"action"}:
        args = proposal["args"]
    elif action == "edit" and isinstance(decision.get("args"), dict) and decision["args"] and set(decision) == {"action", "args"}:
        args = {**proposal["args"], **decision["args"]}
    else:
        return None, "Некоректне рішення оператора."
    try:
        validated = RecordTransactionInput.model_validate(args).model_dump()
    except ValidationError:
        return None, "Параметри операції не пройшли валідацію."
    safe, description = input_guardrail(validated["description"])
    if not safe:
        return None, "Опис операції відхилено вхідною перевіркою."
    validated["description"] = description
    return validated, action


def demo(trace=False):
    import os
    import tempfile
    from uuid import uuid4
    from pathlib import Path

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command
    from langsmith import tracing_context
    from dotenv import load_dotenv

    from mas_langgraph import Plan, RouteDecision, build_graph, new_turn
    from mcp_server import finance_session

    args = {"transaction_type": "expense", "category": "software", "period": "2029-01",
            "amount": 120, "description": "Навчальна ліцензія"}

    class DemoModel:
        """Фіксує тільки рішення LLM для демонстрації механіки шлюзу."""
        def with_structured_output(self, schema, **kwargs):
            def reply(messages):
                if schema is RouteDecision:
                    return RouteDecision(action="billing", reasoning="Запис операції")
                assert schema is Plan
                return Plan(steps=["Записати витрату"])
            return RunnableLambda(reply)

        def bind_tools(self, tools, **kwargs):
            return RunnableLambda(lambda _: AIMessage(content="", tool_calls=[
                {"id": "demo-call", "name": "record_transaction", "args": args}]))

    decisions = [{"action": "approve"}, {"action": "reject"}, {"action": "edit", "args": {"amount": 75}}]
    if trace:
        load_dotenv(Path(__file__).with_name(".env"))
        os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
        os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")
    batch = uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as folder, tracing_context(enabled=trace):
        path = Path(folder) / "demo.db"
        for decision in decisions:
            cfg = {"configurable": {"thread_id": f"hitl-{batch}-{decision['action']}"},
                   "run_name": f"hitl-{decision['action']}"}
            with SqliteSaver.from_conn_string(str(path)) as saver, finance_session(path) as remote:
                app = build_graph(DemoModel(), saver, remote)
                catalog, invoke = remote
                before = invoke(catalog["get_financial_records"], {"period": args["period"]})
                paused = app.invoke(new_turn("Запиши навчальну витрату"), cfg)
                assert paused["__interrupt__"][0].value["args"] == args
                assert before == invoke(catalog["get_financial_records"], {"period": args["period"]})
            # Нові граф і stdio-процес використовують ту саму SQLite-контрольну точку.
            with SqliteSaver.from_conn_string(str(path)) as saver, finance_session(path) as remote:
                app = build_graph(DemoModel(), saver, remote)
                result = app.invoke(Command(resume=decision), cfg)
                after = remote[1](remote[0]["get_financial_records"], {"period": args["period"]})
                receipt = result["messages"][-1].content
                if decision["action"] == "reject":
                    assert before == after and "відхилив" in receipt
                else:
                    expected = "75.00" if decision["action"] == "edit" else "120.00"
                    assert before != after and expected in receipt and expected in after
                assert result["completed"] and not result["pending_approval"]
                print(f"{decision['action']}: {receipt}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="Надіслати трасування демонстрації до LangSmith")
    demo(trace=parser.parse_args().trace)
