"""Асинхронні тести фінансового MCP. Запуск: python test_mcp_server.py."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp.server.fastmcp.exceptions import ToolError
from langchain_mcp_adapters.client import MultiServerMCPClient

from mcp_server import mcp
from tools_legacy import FINANCIAL_LEDGER


async def call(name, **args):
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    return blocks[0].text


class FinanceMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_catalog(self):
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        self.assertEqual(set(tools), {"get_financial_records", "calculate_profit_metrics",
                                      "analyze_expense_budget", "record_transaction", "search_knowledge"})
        self.assertEqual(tools["get_financial_records"].inputSchema["required"], ["period"])
        self.assertTrue(all(tool.description for tool in tools.values()))

    async def test_lookup(self):
        report = await call("get_financial_records", period="2026-10", category=" SOFTWARE ")
        self.assertIn("TX-008", report)
        self.assertNotIn("TX-007", report)

    async def test_empty_period(self):
        self.assertIn("не знайдено", await call("get_financial_records", period="2029-01"))

    async def test_invalid_period(self):
        with self.assertRaisesRegex(ToolError, "YYYY-MM"):
            await call("get_financial_records", period="2026-13")

    async def test_profit(self):
        report = await call("calculate_profit_metrics", total_revenue=355000, total_expenses=200000)
        self.assertIn("Чистий прибуток: 147250.00 UAH", report)

    async def test_budget(self):
        report = await call("analyze_expense_budget", period="2026-10", category="software", budget_limit_uah=20000)
        self.assertIn("ПЕРЕВИТРАТА БЮДЖЕТУ на 3000.00 UAH", report)

    async def test_write_then_read(self):
        with patch("tools_legacy.FINANCIAL_LEDGER", FINANCIAL_LEDGER.copy()):
            await call("record_transaction", transaction_type="expense", period="2029-01",
                       category="software", amount=300, description="Тест MCP")
            self.assertIn("Тест MCP", await call("get_financial_records", period="2029-01"))

    async def test_invalid_write(self):
        with patch("tools_legacy.FINANCIAL_LEDGER", []) as ledger:
            with self.assertRaises(ToolError):
                await call("record_transaction", transaction_type="expense", period="2029-01",
                           category="software", amount=-15, description="Тест MCP")
            self.assertEqual(ledger, [])

    async def test_search_validation(self):
        with self.assertRaises(ToolError):
            await call("search_knowledge", query="")

    async def test_resources(self):
        resources = {str(r.uri): r for r in await mcp.list_resources()}
        self.assertEqual(set(resources), {"finance://categories", "finance://policies"})
        for uri, expected in [("finance://categories", "software"), ("finance://policies", "policy_10_month_end_close")]:
            blocks = list(await mcp.read_resource(uri))
            data = json.loads(blocks[0].content)
            entries = data["categories"] if isinstance(data, dict) else [doc["id"] for doc in data]
            self.assertIn(expected, entries)

    async def test_prompt(self):
        self.assertIn("finance_reply", [p.name for p in await mcp.list_prompts()])
        result = await mcp.get_prompt("finance_reply", {"question": "Які витрати?", "evidence": "TX-008"})
        self.assertIn("Які витрати?", result.messages[0].content.text)
        self.assertIn("TX-008", result.messages[0].content.text)


    async def test_stdio_roundtrip(self):
        client = MultiServerMCPClient({"finance": {
            "transport": "stdio", "command": sys.executable,
            "args": [str(Path(__file__).with_name("mcp_server.py").resolve())],
        }})
        async with client.session("finance") as session:
            report = await session.call_tool("get_financial_records", {"period": "2026-10", "category": "software"})
            self.assertFalse(report.isError)
            self.assertIn("TX-008", report.content[0].text)
            invalid = await session.call_tool("get_financial_records", {"period": "2026-13"})
            self.assertTrue(invalid.isError)
            resource = await session.read_resource("finance://categories")
            self.assertIn("software", json.loads(resource.contents[0].text)["categories"])
            prompt = await session.get_prompt("finance_reply", {"question": "Витрати?", "evidence": "TX-008"})
            self.assertIn("TX-008", prompt.messages[0].content.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
