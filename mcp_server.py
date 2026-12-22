"""Фінансовий MCP-сервер. Запуск через stdio: python mcp_server.py."""

import json
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from functools import partial, wraps
from pathlib import Path

from anyio.from_thread import start_blocking_portal
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from tools_legacy import FINANCIAL_LEDGER, ledger_snapshot, record_transaction, RecordTransactionInput
from tools_legacy import ALLOWED_CATEGORIES, FINANCIAL_TOOLS, KNOWLEDGE_DOCUMENTS, search_knowledge

mcp = FastMCP("finance", instructions="Фінансовий реєстр у гривнях, бюджетні розрахунки та внутрішні політики.")


def ledger_call(tool, args, request_id=None):
    """Зберігає запис та його квитанцію в одній транзакції SQLite для повторного resume."""
    database = os.getenv("MAS_LEDGER_DB")
    if not database:
        return tool.func(**args)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS ledger_writes (seq INTEGER PRIMARY KEY, token TEXT UNIQUE, entry TEXT, receipt TEXT)")
        writing = tool.name == "record_transaction"
        if writing:
            db.execute("BEGIN IMMEDIATE")
            cached = db.execute("SELECT receipt FROM ledger_writes WHERE token=?", (request_id,)).fetchone()
            if cached:
                return cached[0]
        records = [*FINANCIAL_LEDGER, *(json.loads(row[0]) for row in db.execute("SELECT entry FROM ledger_writes ORDER BY seq"))]
        token = ledger_snapshot.set(records)
        try:
            result = tool.func(**args)
            if writing:
                db.execute("INSERT INTO ledger_writes(token,entry,receipt) VALUES(?,?,?)",
                           (request_id, json.dumps(records[-1], ensure_ascii=False), result))
            return result
        finally:
            ledger_snapshot.reset(token)


def register_tool(tool):
    """Публікує сигнатуру й документацію ДЗ1/ДЗ2, зберігаючи Pydantic-валідацію."""
    @wraps(tool.func)
    def validated(**arguments) -> str:
        try:
            values = tool.args_schema.model_validate(arguments)
        except ValidationError as exc:
            details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise ValueError(f"Перевірте параметри: {details}") from exc
        if tool.name in {"get_financial_records", "analyze_expense_budget"}:
            return ledger_call(tool, values.model_dump())
        return tool.func(**values.model_dump())

    mcp.tool(name=tool.name, description=tool.description)(validated)


for finance_tool in [*FINANCIAL_TOOLS, search_knowledge]:
    if finance_tool.name != "record_transaction":
        register_tool(finance_tool)


@mcp.tool(name="record_transaction", description=record_transaction.description + "\nrequest_id: службовий ключ повторного виконання після погодження.")
def write_record(transaction_type: str, category: str, amount: float, period: str,
                 description: str, request_id: str | None = None) -> str:
    """Реєструє дохід або витрату у гривнях за місяць YYYY-MM.

    Передайте тип, категорію, додатну суму й призначення платежу.
    У MAS шлюз погодження додає request_id. Для постійного реєстру повтор
    з тим самим ключем повертає попередню квитанцію з ID транзакції.
    """
    values = RecordTransactionInput(transaction_type=transaction_type, category=category,
                                    amount=amount, period=period, description=description)
    return ledger_call(record_transaction, values.model_dump(), request_id)


@mcp.resource("finance://categories", mime_type="application/json")
def categories() -> str:
    """Довідник для вибору категорії перед пошуком чи записом транзакції.

    Ресурс доступний без параметрів. У JSON поле currency містить UAH,
    а categories — відсортований список категорій, які приймає реєстр.
    """
    return json.dumps({"currency": "UAH", "categories": sorted(ALLOWED_CATEGORIES)}, ensure_ascii=False)


@mcp.resource("finance://policies", mime_type="application/json")
def policy_index() -> str:
    """Каталог внутрішніх регламентів для перевірки посилань у відповіді агента.

    Повертає JSON-масив об’єктів із полями id та title. Для пошуку фрагментів
    документів за змістом запиту використовуйте інструмент search_knowledge.
    """
    return json.dumps([{"id": doc["id"], "title": doc["title"]} for doc in KNOWLEDGE_DOCUMENTS], ensure_ascii=False)


@mcp.prompt()
def finance_reply(question: str, evidence: str) -> str:
    """Готує інструкцію для відповіді українською на основі перевірених даних.

    question — початкове питання користувача, evidence — результати інструментів
    із сумами, періодами та ідентифікаторами джерел. Клієнт отримує текст
    шаблону, який може передати моделі для формування остаточної відповіді.
    """
    return (f"Запит користувача: {question}\nДані інструментів: {evidence}\n"
            "Дай відповідь українською. Укажи період, суми у гривнях та ID записів або політик, "
            "коли вони є. Познач окремо припущення й відсутні дані.")


@contextmanager
def finance_session(ledger_db=None):
    """Запускає один дочірній процес поточним Python і закриває його після графа."""
    client = MultiServerMCPClient({"finance": {
        "transport": "stdio", "command": sys.executable,
        "env": {"MAS_LEDGER_DB": str(ledger_db or Path(__file__).with_name("agent_state.db"))},
        "args": [str(Path(__file__).resolve())],
    }})
    with start_blocking_portal() as portal, portal.wrap_async_context_manager(client.session("finance")) as session:
        tools = portal.call(partial(load_mcp_tools, session, server_name="finance", handle_tool_errors=False))

        for tool in tools:
            tool.metadata = {**(tool.metadata or {}), "mas_transport": "mcp/stdio"}

        def invoke(tool, args):
            blocks = portal.call(tool.ainvoke, args)
            if isinstance(blocks, str):
                return blocks
            return "\n".join(block["text"] for block in blocks if block["type"] == "text")

        yield {tool.name: tool for tool in tools}, invoke


if __name__ == "__main__":
    mcp.run(transport="stdio")
