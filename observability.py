"""Налаштування трасування LangSmith у workspace проєкту."""

import os
from pathlib import Path

from dotenv import load_dotenv


def configure_tracing():
    load_dotenv(Path(__file__).with_name(".env"))
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", "hw3-mas")
    os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
    os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")


if __name__ == "__main__":
    configure_tracing()
    print(f"Проєкт {os.environ['LANGSMITH_PROJECT']}, tracing={os.environ['LANGSMITH_TRACING']}")
