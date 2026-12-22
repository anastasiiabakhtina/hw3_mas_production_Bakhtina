"""
Модуль фінансових інструментів (tools) для ReAct-агента з Pydantic v2 валідацією.
Домен: контроль доходів, витрат, розрахунок прибутку та бюджетний аудит.
"""

from contextvars import ContextVar
import math
import re
import os
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from openai import OpenAI
from dotenv import load_dotenv
from typing import Literal, Optional
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# Дозволені категорії фінансових операцій
ALLOWED_CATEGORIES = {
    "sales",        # Продажі / виручка від клієнтів
    "consulting",   # Консалтинг та послуги
    "investments",  # Інвестиційний дохід
    "salaries",     # Зарплати та підрядники
    "software",     # ПЗ, хмарні сервіси, API
    "marketing",    # Маркетинг та реклама
    "office",       # Офісні та операційні витрати
    "taxes",        # Податки та збори
}

# Імітація бази даних фінансових транзакцій (у гривнях, UAH)
FINANCIAL_LEDGER: list[dict] = [
    {"id": "TX-001", "period": "2026-09", "type": "income", "category": "sales", "amount": 240000.0, "description": "Оплата від клієнта Alpha"},
    {"id": "TX-002", "period": "2026-09", "type": "expense", "category": "salaries", "amount": 110000.0, "description": "Виплати команді розробки"},
    {"id": "TX-003", "period": "2026-09", "type": "expense", "category": "software", "amount": 18500.0, "description": "Хмарна інфраструктура AWS та LLM API"},
    {"id": "TX-004", "period": "2026-10", "type": "income", "category": "sales", "amount": 310000.0, "description": "Контракт з клієнтом Beta"},
    {"id": "TX-005", "period": "2026-10", "type": "income", "category": "consulting", "amount": 45000.0, "description": "Аудит AI-процесів"},
    {"id": "TX-006", "period": "2026-10", "type": "expense", "category": "salaries", "amount": 135000.0, "description": "Зарплатний фонд за жовтень"},
    {"id": "TX-007", "period": "2026-10", "type": "expense", "category": "marketing", "amount": 42000.0, "description": "Таргетована реклама B2B"},
    {"id": "TX-008", "period": "2026-10", "type": "expense", "category": "software", "amount": 23000.0, "description": "Підписки SaaS та OpenRouter"},
    {"id": "TX-009", "period": "2026-11", "type": "income", "category": "sales", "amount": 280000.0, "description": "Передплата за листопад"},
    {"id": "TX-010", "period": "2026-11", "type": "expense", "category": "salaries", "amount": 140000.0, "description": "Зарплати за листопад"},
]


# Сервер може підставити транзакційний знімок реєстру на час одного виклику.
ledger_snapshot = ContextVar("ledger_snapshot", default=None)


def current_ledger():
    snapshot = ledger_snapshot.get()
    return FINANCIAL_LEDGER if snapshot is None else snapshot


def _validate_period_format(value: str) -> str:
    """Допоміжна функція перевірки формату періоду YYYY-MM."""
    if not re.match(r"^\d{4}-(0[1-9]|1[0-2])$", value):
        raise ValueError(
            f"Некоректний формат періоду '{value}'. Очікується YYYY-MM (наприклад, '2026-10')."
        )
    year = int(value.split("-")[0])
    if not (2020 <= year <= 2030):
        raise ValueError("Рік періоду має бути в діапазоні 2020–2030.")
    return value


# ══════════════════════════════════════════════════════════════════════════════
# 1. Інструмент отримання фінансових записів
# ══════════════════════════════════════════════════════════════════════════════
class FinancialRecordsInput(BaseModel):
    """Параметри пошуку фінансових операцій у реєстрі."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    period: str = Field(
        description="Звітний місяць у форматі YYYY-MM (наприклад, '2026-10')."
    )
    record_type: Literal["all", "income", "expense"] = Field(
        default="all",
        description="Тип операцій: 'income' (доходи), 'expense' (витрати) або 'all' (усі).",
    )
    category: Optional[str] = Field(
        default=None,
        description=(
            "Опціональна категорія для фільтрації: sales, consulting, investments, "
            "salaries, software, marketing, office, taxes."
        ),
    )

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        return _validate_period_format(v)

    @field_validator("category")
    @classmethod
    def check_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        normalized = v.lower()
        if normalized not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Невідома категорія '{v}'. Дозволені: {sorted(ALLOWED_CATEGORIES)}."
            )
        return normalized


@tool(args_schema=FinancialRecordsInput)
def get_financial_records(
    period: str,
    record_type: Literal["all", "income", "expense"] = "all",
    category: Optional[str] = None,
) -> str:
    """Отримати список фінансових операцій (доходів та витрат) за вказаний місяць.

    Коли використовувати:
    - Потрібно дізнатися фактичні доходи, витрати або список транзакцій за конкретний місяць.
    - Потрібно зібрати вихідні суми перед розрахунком чистого прибутку чи аналізом бюджету.

    Коли НЕ використовувати:
    - Для математичного обчислення маржі або податків (для цього є calculate_profit_metrics).
    - Для додавання нової транзакції (для цього є record_transaction).

    Приклад виклику:
        get_financial_records(period="2026-10", record_type="expense")

    Args:
        period: Місяць у форматі YYYY-MM (наприклад, '2026-10').
        record_type: Фільтр типу ('all', 'income', 'expense').
        category: Опціональна назва категорії.

    Returns:
        Структурований звіт зі списком знайдених операцій та підсумковими сумами у UAH.
    """
    filtered = [
        tx for tx in current_ledger()
        if tx["period"] == period
        and (record_type == "all" or tx["type"] == record_type)
        and (category is None or tx["category"] == category)
    ]

    if not filtered:
        return f"За період {period} (тип={record_type}, категорія={category}) транзакцій не знайдено."

    total_income = sum(tx["amount"] for tx in filtered if tx["type"] == "income")
    total_expense = sum(tx["amount"] for tx in filtered if tx["type"] == "expense")

    lines = [f"Фінансові записи за {period} (знайдено {len(filtered)}):"]
    for tx in filtered:
        sign = "+" if tx["type"] == "income" else "-"
        lines.append(
            f"- [{tx['id']}] {tx['type'].upper()} | {tx['category']}: "
            f"{sign}{tx['amount']:.2f} UAH ({tx['description']})"
        )
    lines.append(f"Разом доходи: {total_income:.2f} UAH | Разом витрати: {total_expense:.2f} UAH")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Інструмент розрахунку прибутку та рентабельності
# ══════════════════════════════════════════════════════════════════════════════
class ProfitMetricsInput(BaseModel):
    """Параметри для обчислення показників прибутку та маржинальності."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    total_revenue: float = Field(
        description="Загальний дохід (виручка) у UAH. Має бути >= 0."
    )
    total_expenses: float = Field(
        description="Загальні операційні витрати у UAH. Має бути >= 0."
    )
    tax_rate_percent: float = Field(
        default=5.0,
        description="Ставка податку у відсотках від доходу або прибутку (0–100%, за замовчуванням 5%).",
    )

    @field_validator("total_revenue", "total_expenses")
    @classmethod
    def non_negative_amount(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Сума доходу або витрат не може бути від'ємною.")
        if v > 1_000_000_000:
            raise ValueError("Сума перевищує максимально допустимий ліміт (1 млрд UAH).")
        return round(v, 2)

    @field_validator("tax_rate_percent")
    @classmethod
    def valid_tax_rate(cls, v: float) -> float:
        if not (0.0 <= v <= 100.0):
            raise ValueError("Податкова ставка має бути в межах від 0 до 100%.")
        return round(v, 2)


@tool(args_schema=ProfitMetricsInput)
def calculate_profit_metrics(
    total_revenue: float,
    total_expenses: float,
    tax_rate_percent: float = 5.0,
) -> str:
    """Обчислити операційний прибуток, податки, чистий прибуток та рентабельність (маржу).

    Коли використовувати:
    - Коли відомі суми доходів і витрат та потрібно точно порахувати прибуток, податок і маржу у %.
    - Після отримання даних через get_financial_records для фінансового підсумку.

    Коли НЕ використовувати:
    - Якщо ви ще не знаєте суми доходів і витрат за період (спершу викличте get_financial_records).

    Приклад виклику:
        calculate_profit_metrics(total_revenue=355000, total_expenses=200000, tax_rate_percent=5.0)

    Args:
        total_revenue: Загальний дохід у UAH (>= 0).
        total_expenses: Загальні витрати у UAH (>= 0).
        tax_rate_percent: Ставка податку у відсотках (0..100).

    Returns:
        Деталізований фінансовий розрахунок прибутку, податків та маржинальності.
    """
    operating_profit = total_revenue - total_expenses
    # Податок нараховується на додатний операційний прибуток (або 0, якщо збиток)
    tax_amount = round(max(operating_profit, 0.0) * (tax_rate_percent / 100.0), 2)
    net_profit = round(operating_profit - tax_amount, 2)
    net_margin = round((net_profit / total_revenue * 100.0), 2) if total_revenue > 0 else 0.0
    expense_ratio = round((total_expenses / total_revenue * 100.0), 2) if total_revenue > 0 else 0.0

    status = "ПРИБУТКОВИЙ" if net_profit > 0 else ("ЗБИТКОВИЙ" if net_profit < 0 else "ТОЧКА БЕЗЗБИТКОВОСТІ")

    return (
        f"Фінансовий розрахунок ({status}):\n"
        f"- Валовий дохід: {total_revenue:.2f} UAH\n"
        f"- Операційні витрати: {total_expenses:.2f} UAH ({expense_ratio}% від доходу)\n"
        f"- Операційний прибуток (до податків): {operating_profit:.2f} UAH\n"
        f"- Податок ({tax_rate_percent}%): {tax_amount:.2f} UAH\n"
        f"- Чистий прибуток: {net_profit:.2f} UAH\n"
        f"- Чиста маржинальність (Net Margin): {net_margin}%"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3. Інструмент додавання нової транзакції
# ══════════════════════════════════════════════════════════════════════════════
class RecordTransactionInput(BaseModel):
    """Параметри для реєстрації нової фінансової операції."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    transaction_type: Literal["income", "expense"] = Field(
        description="Тип операції: 'income' (надходження коштів) або 'expense' (витрата)."
    )
    category: str = Field(
        description=(
            "Категорія операції: sales, consulting, investments, "
            "salaries, software, marketing, office або taxes."
        )
    )
    amount: float = Field(
        description="Сума операції у UAH. Повинна бути строго більшою за 0."
    )
    period: str = Field(
        description="Місяць проведення операції у форматі YYYY-MM (наприклад, '2026-11')."
    )
    description: str = Field(
        description="Короткий опис призначення платежу (мінімум 3 символи)."
    )

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str) -> str:
        normalized = v.lower()
        if normalized not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Неприпустима категорія '{v}'. Дозволені: {sorted(ALLOWED_CATEGORIES)}."
            )
        return normalized

    @field_validator("amount")
    @classmethod
    def positive_amount(cls, v: float) -> float:
        if not math.isfinite(v) or round(v, 2) <= 0:
            raise ValueError("Сума транзакції має бути строго більшою за 0.")
        return round(v, 2)

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        return _validate_period_format(v)

    @field_validator("description")
    @classmethod
    def valid_description(cls, v: str) -> str:
        if len(v) < 3:
            raise ValueError("Опис транзакції повинен містити щонайменше 3 символи.")
        return v


@tool(args_schema=RecordTransactionInput)
def record_transaction(
    transaction_type: Literal["income", "expense"],
    category: str,
    amount: float,
    period: str,
    description: str,
) -> str:
    """Зареєструвати нову фінансову транзакцію (дохід або витрату) у реєстрі.

    Коли використовувати:
    - Користувач просить додати, записати або зафіксувати новий дохід чи витрату.

    Коли НЕ використовувати:
    - Для перегляду існуючих записів або розрахунку аналітики без додавання даних.

    Приклад виклику:
        record_transaction(
            transaction_type="expense",
            category="software",
            amount=12500,
            period="2026-11",
            description="Оплата ліцензій GitHub Copilot"
        )

    Args:
        transaction_type: 'income' або 'expense'.
        category: Дозволена фінансова категорія.
        amount: Додатна сума у UAH (> 0).
        period: Період YYYY-MM.
        description: Призначення платежу.

    Returns:
        Підтвердження запису з присвоєним ID транзакції.
    """
    new_id = f"TX-{len(current_ledger()) + 1:03d}"
    entry = {
        "id": new_id,
        "period": period,
        "type": transaction_type,
        "category": category,
        "amount": amount,
        "description": description,
    }
    current_ledger().append(entry)
    return (
        f"Транзакцію успішно збережено: [{new_id}] {transaction_type.upper()} | "
        f"категорія={category} | сума={amount:.2f} UAH | період={period} | опис='{description}'"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 4. Інструмент контролю бюджету витрат
# ══════════════════════════════════════════════════════════════════════════════
class BudgetAnalysisInput(BaseModel):
    """Параметри для перевірки дотримання ліміту витрат."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    period: str = Field(
        description="Звітний місяць у форматі YYYY-MM (наприклад, '2026-10')."
    )
    budget_limit_uah: float = Field(
        description="Затверджений ліміт витрат у UAH. Має бути > 0."
    )
    category: Optional[str] = Field(
        default=None,
        description="Опціональна категорія витрат для перевірки (якщо не вказано — перевіряються всі витрати).",
    )

    @field_validator("period")
    @classmethod
    def check_period(cls, v: str) -> str:
        return _validate_period_format(v)

    @field_validator("budget_limit_uah")
    @classmethod
    def positive_limit(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Ліміт бюджету має бути строго більшим за 0 UAH.")
        return round(v, 2)

    @field_validator("category")
    @classmethod
    def check_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        normalized = v.lower()
        if normalized not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Невідома категорія '{v}'. Дозволені: {sorted(ALLOWED_CATEGORIES)}."
            )
        return normalized


@tool(args_schema=BudgetAnalysisInput)
def analyze_expense_budget(
    period: str,
    budget_limit_uah: float,
    category: Optional[str] = None,
) -> str:
    """Перевірити фактичні витрати за період проти встановленого ліміту бюджету.

    Коли використовувати:
    - Потрібно оцінити, чи вкладаються витрати (загальні або по конкретній категорії) у бюджет.
    - Потрібно виявити перевитрату (overspend) або залишок бюджету.

    Коли НЕ використовувати:
    - Для розрахунку доходів або чистого прибутку (використовуйте calculate_profit_metrics).

    Приклад виклику:
        analyze_expense_budget(period="2026-10", budget_limit_uah=180000)

    Args:
        period: Місяць у форматі YYYY-MM.
        budget_limit_uah: Плановий ліміт витрат у UAH (> 0).
        category: Опціональна категорія витрат.

    Returns:
        Звіт про виконання бюджету: факт, ліміт, відхилення та відсоток використання.
    """
    expenses = [
        tx for tx in current_ledger()
        if tx["period"] == period
        and tx["type"] == "expense"
        and (category is None or tx["category"] == category)
    ]
    actual_spent = round(sum(tx["amount"] for tx in expenses), 2)
    diff = round(budget_limit_uah - actual_spent, 2)
    utilization = round((actual_spent / budget_limit_uah) * 100.0, 2)
    scope = f"категорія '{category}'" if category else "усі витрати"

    if diff >= 0:
        verdict = f"У МЕЖАХ БЮДЖЕТУ (залишок: {diff:.2f} UAH)"
    else:
        verdict = f"ПЕРЕВИТРАТА БЮДЖЕТУ на {abs(diff):.2f} UAH!"

    return (
        f"Бюджетний аудит за {period} ({scope}):\n"
        f"- Ліміт бюджету: {budget_limit_uah:.2f} UAH\n"
        f"- Фактичні витрати: {actual_spent:.2f} UAH\n"
        f"- Використання бюджету: {utilization}%\n"
        f"- Статус: {verdict}"
    )


# Список усіх інструментів для передачі в LangGraph-агент
FINANCIAL_TOOLS = [
    get_financial_records,
    calculate_profit_metrics,
    record_transaction,
    analyze_expense_budget,
]




EMBEDDING_MODEL = "baai/bge-m3"


# ══════════════════════════════════════════════════════════════════════════════
# 1. Мультимовна embedding-функція для ChromaDB через OpenRouter API
# ══════════════════════════════════════════════════════════════════════════════
class OpenRouterEmbeddingFunction(EmbeddingFunction[Documents]):
    """Обгортка для генерації векторних ембедінгів через OpenRouter API."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("Не знайдено OPENROUTER_API_KEY у файлі .env.")
        self.model_name = model_name
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=30, max_retries=0,
        )

    def __call__(self, input: Documents) -> Embeddings:
        texts = [text.replace("\n", " ") for text in input]
        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
        )
        # Сортуємо за індексом, щоб гарантувати відповідність порядку вхідних документів
        sorted_data = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in sorted_data]

    @staticmethod
    def name() -> str:
        return "openrouter_embedding"

    def get_config(self) -> dict:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict) -> "OpenRouterEmbeddingFunction":
        return OpenRouterEmbeddingFunction(
            model_name=config.get("model_name", EMBEDDING_MODEL)
        )

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]


# ══════════════════════════════════════════════════════════════════════════════
# 2. Корпоративна база знань у домені фінансового контролю (10 документів)
# ══════════════════════════════════════════════════════════════════════════════
KNOWLEDGE_DOCUMENTS = [
    {
        "id": "policy_01_approval_limits",
        "title": "Політика погодження витрат та ліміти підпису (Approval Policy)",
        "content": (
            "У компанії діє трирівнева матриця погодження фінансових витрат. "
            "Витрати до 20 000 UAH затверджує керівник профільного відділу, а від 20 000 до 100 000 UAH — "
            "фінансовий директор (CFO). Будь-яка разова транзакція понад 100 000 UAH потребує обов'язкового "
            "подвійного погодження (CEO та CFO) перед проведенням платежу в реєстрі."
        ),
    },
    {
        "id": "policy_02_budget_overrun",
        "title": "Регламент дій при перевитраті місячного бюджету (Budget Overrun Policy)",
        "content": (
            "Допустиме технічне відхилення від затвердженого місячного бюджету витрат становить не більше 5%. "
            "Якщо фактична перевитрата перевищує 5% або 15 000 UAH, фінансовий контролер зобов'язаний "
            "підготувати службову записку з аналізом причин відхилення. У такому разі тимчасово заморожуються "
            "нові необов'язкові витрати на маркетинг і переглядаються ліміти на наступний звітний місяць."
        ),
    },
    {
        "id": "policy_03_software_expenses",
        "title": "Правила обліку витрат на ПЗ та хмарну інфраструктуру (категорія software)",
        "content": (
            "До категорії витрат 'software' відносяться регулярні підписки на SaaS-платформи, хмарні сервери "
            "(AWS, Google Cloud), LLM API-провайдери (OpenRouter, OpenAI) та ліцензії для розробників. "
            "Разові закупівлі фізичного обладнання, ноутбуків чи моніторів не відносяться до 'software' — "
            "їх необхідно обліковувати у категорії 'office' як матеріальне забезпечення."
        ),
    },
    {
        "id": "policy_04_tax_rules",
        "title": "Податкова політика та ставки оподаткування для IT-консалтингу (категорія taxes)",
        "content": (
            "Для консалтингових та сервісних доходів компанії застосовується базова розрахункова ставка "
            "єдиного податку 5% від валового доходу (для резидентів Дія.City ставка податку на виведений "
            "капітал становить 9%). Податкові зобов'язання розраховуються наприкінці кожного місяця після "
            "підписання актів виконаних робіт у категоріях 'sales' та 'consulting'."
        ),
    },
    {
        "id": "policy_05_marketing_limits",
        "title": "Регламент маркетингових бюджетів та B2B-лідогенерації (категорія marketing)",
        "content": (
            "Витрати на таргетовану B2B-рекламу, профільні конференції та контент-просування фіксуються "
            "у категорії 'marketing'. Максимальний рекомендований обсяг витрат на маркетинг не повинен "
            "перевищувати 15% від валового доходу компанії за відповідний місяць. Перевищення цього порогу "
            "вимагає надання звіту щодо ROMI та вартості залучення клієнта (CAC)."
        ),
    },
    {
        "id": "policy_06_payroll_priority",
        "title": "Порядок виплати заробітної плати та пріоритетність платежів (категорія salaries)",
        "content": (
            "Винагорода команді розробки та адміністративному персоналу обліковується у категорії 'salaries'. "
            "Виплати здійснюються двічі на місяць: аванс 15-го числа поточного місяця та основний розрахунок "
            "до 5-го числа наступного місяця. Зарплатний фонд має найвищий платіжний пріоритет і резервується "
            "на рахунках до початку інших операційних виплат."
        ),
    },
    {
        "id": "policy_07_margin_kpi",
        "title": "Цільові показники рентабельності та маржинальності бізнесу (KPI Margin Policy)",
        "content": (
            "Мінімально прийнятна чиста маржинальність (Net Margin) для проєктів компанії становить 25% "
            "після сплати всіх операційних витрат і податків. Якщо за підсумками місяця чиста маржинальність "
            "перевищує 35%, фінансовий комітет рекомендує спрямувати 20% чистого прибутку на поповнення "
            "резервного фонду компанії."
        ),
    },
    {
        "id": "policy_08_transaction_standards",
        "title": "Стандарти оформлення транзакцій та первинних документів",
        "content": (
            "Кожна фінансова операція у реєстрі повинна мати унікальний ідентифікатор формату 'TX-XXX', "
            "звітний період у форматі 'YYYY-MM' та змістовний опис призначення платежу. Транзакції без "
            "підтвердженого рахунку-фактури (інвойсу) або акту виконаних робіт відхиляються під час "
            "внутрішнього аудиту та не враховуються у податкових витратах."
        ),
    },
    {
        "id": "policy_09_reserve_investments",
        "title": "Політика управління резервним фондом та інвестиціями (категорія investments)",
        "content": (
            "Вільні грошові кошти компанії розміщуються у низькоризикових інструментах (військові ОВДП або "
            "короткострокові депозити) із відображенням у категорії 'investments'. Використання коштів із "
            "резервного фонду допускається виключно для покриття тимчасових касових розривів або фінансування "
            "затверджених R&D-ініціатив."
        ),
    },
    {
        "id": "policy_10_month_end_close",
        "title": "Процедура закриття фінансового місяця (Month-End Close)",
        "content": (
            "Закриття звітного періоду проводиться протягом перших 5 робочих днів наступного місяця. "
            "Фінансовий контролер звіряє всі надходження та списання, розраховує чистий прибуток і маржу, "
            "перевіряє виконання бюджетних лімітів і формує підсумковий управлінський звіт для керівництва."
        ),
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# 3. Ініціалізація ChromaDB та завантаження документів
# ══════════════════════════════════════════════════════════════════════════════
@lru_cache(maxsize=1)
def init_knowledge_base(collection_name: str = "finance_domain_knowledge"):
    """Створює постійну колекцію ChromaDB з мультимовними ембедінгами baai/bge-m3."""
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    return seed_collection(collection_name, OpenRouterEmbeddingFunction(model_name=EMBEDDING_MODEL))


def seed_collection(collection_name, embedding_fn):
    """Заповнює окрему колекцію десятьма документами ДЗ2."""
    client = chromadb.PersistentClient(path=str(Path(__file__).resolve().parent / "chroma_db"))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        collection.add(
            ids=[doc["id"] for doc in KNOWLEDGE_DOCUMENTS],
            documents=[f"{doc['title']}. {doc['content']}" for doc in KNOWLEDGE_DOCUMENTS],
            metadatas=[{"title": doc["title"]} for doc in KNOWLEDGE_DOCUMENTS],
        )

    return collection





# ══════════════════════════════════════════════════════════════════════════════
# 4. RAG-інструмент search_knowledge
# ══════════════════════════════════════════════════════════════════════════════
class KnowledgeSearchInput(BaseModel):
    """Pydantic-схема вхідних параметрів для пошуку у базі знань."""

    query: str = Field(
        min_length=2,
        description=(
            "Пошуковий запит для пошуку корпоративних правил, фінансових політик, "
            "податкових ставок, лімітів погодження або регламентів у базі знань."
        ),
    )


@tool("search_knowledge", args_schema=KnowledgeSearchInput)
def search_knowledge(query: str) -> str:
    """Пошук довідкової інформації, регламентів і фінансових політик компанії у базі знань (ChromaDB).

    Використовуйте цей інструмент, коли потрібні внутрішні правила компанії:
    - ліміти погодження витрат;
    - дії при перевитраті бюджету;
    - податкові ставки та правила класифікації категорій;
    - цільові показники маржинальності та правила закриття місяця.
    НЕ використовуйте цей інструмент для отримання фактичних транзакцій, обчислення прибутку чи запису операцій.

    Args:
        query: Пошуковий запит користувача.

    Returns:
        Топ-3 найрелевантніших документи з бази знань.
    """
    results = init_knowledge_base().query(query_texts=[query], n_results=3)
    docs = results.get("documents", [[]])[0]
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not docs:
        return "У базі знань не знайдено релевантних документів за вашим запитом."

    formatted_chunks: list[str] = []
    for idx, (doc_id, text, dist) in enumerate(zip(ids, docs, distances), start=1):
        similarity = max(0.0, 1.0 - float(dist))
        formatted_chunks.append(
            f"[Документ {idx} | ID: {doc_id} | Релевантність: {similarity:.2f}]\n{text}"
        )

    return "\n---\n".join(formatted_chunks)
