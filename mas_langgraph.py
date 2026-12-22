"""Мультиагентний фінансовий асистент. Run Python File запускає три демонстрації."""

from contextlib import closing

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph, add_messages
from pydantic import BaseModel, Field, ValidationError

from guardrails import RateLimiter, input_guardrail, output_guardrail, redact, tool_guardrail
from hitl import approval_decision
from tools_legacy import RecordTransactionInput, record_transaction
from observability import configure_tracing
from mcp_server import finance_session
from safety import SafetyGuard
from tools_legacy import analyze_expense_budget, calculate_profit_metrics, get_financial_records, search_knowledge
from trajectory_logger import TrajectoryLogger

ROOT = Path(__file__).resolve().parent
Agent = Literal["billing", "tech", "researcher", "general"]


def get_llm(model_name: str | None = None) -> ChatOpenAI:
    configure_tracing()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Заповніть OPENROUTER_API_KEY у .env.")
    return ChatOpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", timeout=30,
                      model=model_name or os.getenv("OPENROUTER_MODEL") or "google/gemini-3.8-flash")


class MASState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    needs_policy: bool
    handoff_context: str
    current_agent: str
    plan: list[str]
    current_step: int
    results: list[str]
    step_count: int
    trajectory: list[dict]
    completed: bool
    proposal: dict
    pending_approval: bool
    stop_reason: str
    mode: str


class RouteDecision(BaseModel):
    """Рішення супервізора про спеціалізацію запиту."""
    needs_policy: bool = Field(default=False, description="Для tech: чи треба після перевірки запису передати окреме питання про політику researcher?")
    action: Agent
    reasoning: str = Field(description="Коротка підстава для вибору спеціаліста")


class Plan(BaseModel):
    """План обробки фінансового запиту з ДЗ2."""
    steps: list[str] = Field(min_length=1, max_length=5, description="Послідовні дії з конкретними інструментами")


class ReplanDecision(BaseModel):
    """Рішення контролера з ДЗ2 після одного виконаного кроку."""
    action: Literal["continue", "replan", "finish"]
    updated_steps: list[str] = Field(description="Новий залишок плану або порожній список")
    reasoning: str = Field(description="Обґрунтування або готова відповідь українською при finish")


TOOLS = {
    "billing": [get_financial_records, calculate_profit_metrics, analyze_expense_budget, record_transaction],
    "tech": [get_financial_records, analyze_expense_budget],
    "researcher": [search_knowledge, get_financial_records],
    "general": [get_financial_records],
}
PROMPTS = {
    "tech": (
        "Звіряй фінансові операції з поточним реєстром. Назви ID, період і суму знайденої операції. "
        "Твої інструменти бачать реєстр, але не бачать сам звіт, його параметри чи журнал імпорту. "
        "Якщо користувач повідомляє про розбіжність зі звітом, прямо скажи, що за реєстром причину "
        "встановити неможливо. Наявність запису не підтверджує успішність імпорту. "
        "Запропонуй одну-дві перевірки та попроси конкретний фрагмент звіту або його налаштування."
    ),
    "researcher": "Ти дослідник корпоративних політик. Для правил обов’язково шукай у search_knowledge. Посилайся на ID знайдених документів.",
    "general": "Ти помічник фінансової команди. Вітайся або уточнюй незрозумілі запити. За потреби можеш переглянути реєстр.",
}
SUPERVISOR = """Маршрутизуй останній запит у фінансовій MAS.
billing — запис транзакцій, фактичні суми, бюджет і розрахунки прибутку;
tech — діагностика помилок імпорту, відображення або роботи фінансового реєстру;
researcher — довідки про внутрішні правила й процедури;
general — вітання, уточнення та інші теми.
Якщо потрібні і діагностика реєстру, і внутрішній регламент, обери tech та needs_policy=true.
Приклади вибору за метою:
«Скільки витратили на software?» → billing.
«Чому витрата software зникла з імпортованого звіту?» → tech.
«Які правила документування витрат software?» → researcher.
«Вітаю!» → general."""
DEMO = {
    "billing": "Обчисли чистий прибуток за 2026-10 за реєстром при ставці 5% на операційний прибуток.",
    "tech": "Після імпорту зник рядок software за 2026-10 у звіті. Перевір, чи є витрата у реєстрі, та підкажи, що перевірити у відображенні.",
    "researcher": "За внутрішньою політикою, коли закривають фінансовий місяць і що має перевірити контролер?",
}


def current_turn(state):
    messages = state["messages"]
    start = next(i for i in reversed(range(len(messages))) if isinstance(messages[i], HumanMessage))
    return messages[start:]


class AgentStep:
    """Відновлює бюджет активного часу та історію повторів з контрольної точки."""

    def __init__(self, state, agent):
        self.agent = agent
        self.history = list(state["trajectory"])
        self.logger = TrajectoryLogger()
        self.logger.start_time -= sum(r["duration_ms"] for r in self.history) / 1000
        previous = [r for r in self.history if r["agent_name"] == agent]
        self.guard = SafetyGuard()
        self.guard.start_time -= sum(r["duration_ms"] for r in previous) / 1000
        for row in previous:
            if row["node_name"] == "tool":
                for call in row["tool_calls"]:
                    self.guard.loop_detector.check(call["name"], call["args"])
        self.count = len(previous)
        self.started = time.monotonic()

    def record(self, node, data, result, calls=None):
        now = time.monotonic()
        self.history.append(self.logger.log_step(
            self.agent, len(self.history) + 1, node, redact(data), redact(result), redact(calls),
            duration_ms=round((now - self.started) * 1000),
        ))
        self.started = now
        self.count += 1

    def check(self):
        stopped, reason = self.guard.check_before_step(self.count)
        if stopped:
            raise BudgetExceeded(reason)

    def execute(self, call, available, invoke, *, approval_id=None):
        self.check()
        name, args = call["name"], call["args"]
        if not tool_guardrail(self.agent, name) or (name == "record_transaction" and not approval_id):
            raise BudgetExceeded(f"Виклик {name} заблоковано для агента {self.agent}.")
        stopped, reason = self.guard.check_tool_execution(name, args)
        if stopped:
            raise BudgetExceeded(reason)
        available = {t.name: t for t in available}
        status = "success"
        try:
            payload = {**args, "request_id": approval_id} if approval_id else args
            result = invoke(available[name], payload)
        except (KeyError, ValidationError, ToolException) as exc:
            status = "error"
            result = f"Інструмент {name} повідомив про помилку: {exc}"
        safe, checked = input_guardrail(result, max_len=50000)
        if not safe:
            raise BudgetExceeded("Заблоковано підозрілий результат інструмента.")
        result = output_guardrail(checked)[0]
        self.record("tool", args, result, [call])
        self.history[-1]["status"] = status
        if name in available and (available[name].metadata or {}).get("mas_transport") == "mcp/stdio":
            self.history[-1]["transport"] = "mcp/stdio"
        return ToolMessage(content=result, status=status, tool_call_id=call["id"])


class BudgetExceeded(Exception):
    """Вичерпано бюджет агента або знайдено цикл."""


def tracked(agent, action):
    def node(state):
        step = AgentStep(state, agent)
        try:
            step.check()
            update = action(state, step)
            if step.guard.is_timed_out():
                raise BudgetExceeded("Перевищено ліміт часу агента.")
        except BudgetExceeded as exc:
            step.record("stop", "", str(exc))
            reason = output_guardrail(str(exc))[0]
            update = {"messages": [AIMessage(content=reason)], "completed": True, "stop_reason": reason,
                      "pending_approval": False, "proposal": {}}
        return {**update, "trajectory": step.history, "step_count": len(step.history)}
    return node


def build_graph(llm, saver, remote=None, limiter=None):
    limiter = limiter if limiter is not None else RateLimiter()
    agent_tools = TOOLS
    if remote is None:
        def invoke(tool, args):
            return tool.invoke(args)
    else:
        catalog, invoke = remote
        agent_tools = {name: [catalog[t.name] for t in tools] for name, tools in TOOLS.items()}

    def structured(schema):
        return llm.with_structured_output(schema, method="function_calling")

    router, planner, replanner = map(structured, (RouteDecision, Plan, ReplanDecision))
    # request_id для запису додає лише шлюз після погодження.
    models = {name: llm.bind_tools([record_transaction if t.name == "record_transaction" else t for t in tools])
              for name, tools in agent_tools.items()}

    def admission(state, config: RunnableConfig):
        session = config["configurable"].get("session_id") or config["configurable"]["thread_id"]
        allowed, reason = limiter.check(session)
        message = current_turn(state)[0]
        if allowed:
            allowed, reason = input_guardrail(message.content)
        if not allowed:
            step = AgentStep(state, "supervisor")
            step.record("admission_denied", "", reason)
            return {"messages": [AIMessage(content=reason)], "completed": True, "stop_reason": reason,
                    "trajectory": step.history, "step_count": len(step.history)}
        return {"messages": [message.model_copy(update={"content": output_guardrail(reason)[0]})]}

    def supervise(state, step):
        query = current_turn(state)[0].content
        decision = router.invoke([("system", SUPERVISOR), ("user", query)])
        step.record("route", query, decision.model_dump())
        return {"current_agent": decision.action, "needs_policy": decision.action == "tech" and decision.needs_policy}

    def react(state, step):
        agent = step.agent
        history = current_turn(state)
        model = models[agent]
        if agent == "researcher" and state.get("handoff_context"):
            boundary = next(i for i, m in enumerate(history) if m.id == state["handoff_context"])
            summary = history[boundary].content
            history = [HumanMessage(content=f"Запит: {history[0].content}\nВисновок tech: {summary}\nДодай регламент із джерелом і дай об’єднану відповідь."), *history[boundary + 1:]]
        if agent == "researcher" and len(history) == 1:
            model = llm.bind_tools(agent_tools[agent], tool_choice="search_knowledge")
        reply = model.invoke([SystemMessage(content=PROMPTS[agent] + " Відповідай українською."), *history])
        reply = reply.model_copy(update={"content": redact(reply.content)})
        step.record("react", history[-1].content, reply.content, reply.tool_calls)
        messages = [reply]
        for call in reply.tool_calls:
            messages.append(step.execute(call, agent_tools[agent], invoke))
        return {"messages": messages, "completed": not reply.tool_calls}

    def make_plan(state, step):
        query = current_turn(state)[0].content
        prompt = ("Ти фінансовий планувальник. Склади короткий план для запиту. "
                  "Кожен крок виконує один інструмент: get_financial_records, "
                  "calculate_profit_metrics, analyze_expense_budget або record_transaction. Запис плануй лише за прямим запитом. Не додавай окремий крок для підсумку.")
        plan = planner.invoke([("system", prompt), ("user", query)])
        step.record("planner", query, plan.steps)
        return {"plan": plan.steps, "current_step": 0, "results": []}

    def execute_plan(state, step):
        index = state["current_step"]
        task = state["plan"][index]
        prompt = f"Запит: {current_turn(state)[0].content}\nКрок: {task}\nПопередні результати: {state['results']}"
        reply = models["billing"].invoke([("system", "Виконай тільки поточний крок через фінансові інструменти."), ("user", prompt)])
        step.record("executor", task, reply.content, reply.tool_calls)
        if any(call["name"] == "record_transaction" for call in reply.tool_calls):
            if remote is None or len(reply.tool_calls) != 1:
                raise BudgetExceeded("Для запису потрібен окремий виклик MCP з погодженням.")
            call = reply.tool_calls[0]
            try:
                args = RecordTransactionInput.model_validate(redact(call["args"])).model_dump()
            except ValidationError:
                raise BudgetExceeded("Некоректні параметри запропонованого запису.")
            return {"pending_approval": True, "proposal": {"name": call["name"], "args": args,
                    "id": uuid4().hex}, "current_step": index + 1}
        results = [step.execute(call, agent_tools["billing"], invoke).content for call in reply.tool_calls]
        observation = "\n".join(results) or "Інструмент не викликано; крок не підтверджено."
        return {"current_step": index + 1, "results": [*state["results"], observation]}

    def review(state, step):
        idx = state["current_step"]
        remaining = state["plan"][idx:]
        evidence = {"запит": current_turn(state)[0].content, "залишок": remaining, "результати": state["results"]}
        decision = replanner.invoke([("system", "Перевір виконання плану. За браку даних переплануй, "
                                      "за наявності відповіді поверни finish і підсумок з числами українською."),
                                     ("user", json.dumps(evidence, ensure_ascii=False))])
        step.record("replanner", evidence, decision.model_dump())
        if decision.action == "replan" and decision.updated_steps:
            return {"plan": state["plan"][:idx] + decision.updated_steps}
        if decision.action == "finish" or not remaining:
            return {"messages": [AIMessage(content=output_guardrail(decision.reasoning)[0])], "completed": True}
        return {}

    def gate(state, step):
        args, action = approval_decision(state)
        step.record("approval_gate", state["proposal"]["name"], action)
        if args is None:
            receipt = action
        else:
            call = {**state["proposal"], "args": args}
            message = step.execute(call, agent_tools["billing"], invoke, approval_id=call["id"])
            receipt = message.content
            if message.status == "error":
                return {"messages": [AIMessage(content=receipt)], "completed": True, "stop_reason": receipt,
                        "pending_approval": False, "proposal": {}}
        return {"messages": [AIMessage(content=receipt)], "results": [*state["results"], receipt],
                "pending_approval": False, "proposal": {}, "completed": True}

    billing = StateGraph(MASState)
    for name, action in [("planner", make_plan), ("executor", execute_plan), ("replanner", review)]:
        billing.add_node(name, tracked("billing", action))
    billing.add_edge(START, "planner")
    for source, dest in [("planner", "executor"), ("executor", "replanner"), ("replanner", "executor")]:
        billing.add_conditional_edges(source, lambda s: s["completed"] or s.get("pending_approval", False), {True: END, False: dest})

    def after_react(state):
        if not state["completed"]:
            return state["current_agent"]
        if state.get("needs_policy") and state["current_agent"] == "tech" and not state["stop_reason"]:
            return "handoff"
        return END

    def handoff(state, step):
        summary = state["messages"][-1]
        step.record("handoff", "tech", "researcher")
        return {"current_agent": "researcher", "needs_policy": False, "handoff_context": summary.id,
                "completed": False}

    graph = StateGraph(MASState)
    graph.add_node("handoff", tracked("supervisor", handoff))
    graph.add_conditional_edges("handoff", lambda s: s["completed"], {True: END, False: "researcher"})
    graph.add_node("admission", admission)
    graph.add_node("approval_gate", tracked("billing", gate))
    graph.add_edge("approval_gate", END)
    graph.add_node("supervisor", tracked("supervisor", supervise))
    graph.add_node("billing", billing.compile())
    graph.add_conditional_edges("billing", lambda s: s["pending_approval"], {True: "approval_gate", False: END})
    for agent in PROMPTS:
        graph.add_node(agent, tracked(agent, react))
        graph.add_conditional_edges(agent, after_react, {agent: agent, END: END, "handoff": "handoff"})
    graph.add_edge(START, "admission")
    graph.add_conditional_edges("admission", lambda s: s["completed"], {True: END, False: "supervisor"})
    graph.add_conditional_edges("supervisor", lambda s: END if s["completed"] else s["current_agent"],
                                {name: name for name in [*TOOLS, END]})
    return graph.compile(checkpointer=saver)


def new_turn(query, mode="openrouter"):
    return {"needs_policy": False, "handoff_context": "", "mode": mode, "messages": [HumanMessage(content=query)], "current_agent": "", "plan": [],
            "current_step": 0, "results": [], "step_count": 0, "trajectory": [],
            "completed": False, "pending_approval": False, "proposal": {}, "stop_reason": ""}


def export_log(app, saver):
    # Беремо останній стан кожного запуску. CLI використовує один thread_id на запит.
    runs = []
    threads = saver.conn.execute("SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''").fetchall()
    for (tid,) in sorted(threads):
        snap = app.get_state({"configurable": {"thread_id": tid}})
        if snap.values.get("trajectory"):
            runs.append({"thread_id": tid, "mode": snap.values.get("mode", "openrouter"), "query": redact(current_turn(snap.values)[0].content),
                         "completed": snap.values["completed"], "stop_reason": snap.values["stop_reason"],
                         "trajectory": snap.values["trajectory"]})
    with NamedTemporaryFile("w", encoding="utf-8", dir=ROOT, delete=False) as f:
        json.dump(runs, f, ensure_ascii=False, indent=2)
    os.replace(f.name, ROOT / "trajectory.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--query")
    group.add_argument("--resume", metavar="THREAD_ID")
    parser.add_argument("--decision", help='JSON для --resume, наприклад {"action":"approve"}')
    parser.add_argument("--session", default="local", help="Сесія для ліміту нових запитів")
    parser.add_argument("--thread")
    parser.add_argument("--pause", action="store_true", help="Зупинити після маршрутизації")
    args = parser.parse_args()
    if (args.thread or args.pause) and not args.query:
        parser.error("--thread та --pause використовуються з --query")
    if args.decision and not args.resume:
        parser.error("--decision потребує --resume")
    with (closing(RateLimiter(database=ROOT / "agent_state.db")) as limiter,
          SqliteSaver.from_conn_string(str(ROOT / "agent_state.db")) as saver,
          finance_session() as remote):
        mode = "openrouter"
        app = build_graph(get_llm(), saver, remote, limiter)
        jobs = [(None, args.query)] if args.query or args.resume else list(DEMO.items())
        for expected, query in jobs:
            tid = args.resume or args.thread or f"{expected or 'query'}-{uuid4().hex[:10]}"
            config = {"configurable": {"thread_id": tid, "session_id": args.session}, "recursion_limit": 50}
            snapshot = app.get_state(config)
            if args.resume and not snapshot.next:
                parser.error("Немає незавершеної контрольної точки для цього thread_id.")
            if args.resume and snapshot.values.get("mode", "openrouter") != mode:
                parser.error("Для відновлення використайте той самий режим запуску.")
            if not args.resume and snapshot.values:
                parser.error("Цей thread_id уже зайнятий. Задайте новий або скористайтеся --resume.")
            if args.decision and not snapshot.interrupts:
                parser.error("У цьому потоці немає запиту на погодження.")
            request = Command(resume=json.loads(args.decision)) if args.decision else None
            print(f"\n[{tid}] {redact(query) or 'Відновлення з SQLite'}", flush=True)
            try:
                result = app.invoke(request if args.resume else new_turn(query, mode), config,
                                    interrupt_after=["supervisor"] if args.pause else None,
                                    durability="sync")
            finally:
                export_log(app, saver)
            print(f"Агент: {result['current_agent']}, кроків: {result['step_count']}")
            if result.get("__interrupt__"):
                print(result["__interrupt__"][0].value)
                print(f"Для рішення: --resume {tid} --decision '{{\"action\":\"approve\"}}' (або reject / edit)")
            elif args.pause and not result["completed"]:
                print(f"Збережено. Для відновлення: python {Path(sys.argv[0]).name} --resume {tid}")
            else:
                print(result["messages"][-1].content)
                if expected and (result["current_agent"] != expected or result["stop_reason"]):
                    raise RuntimeError(f"Демонстрація {expected} не пройшла.")


if __name__ == "__main__":
    main()
