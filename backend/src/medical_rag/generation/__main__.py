"""Command line: `python -m medical_rag.generation "What is cradle cap?"`."""

import argparse
import sys
import time
from io import TextIOWrapper

from medical_rag.core.settings import get_settings
from medical_rag.generation.factory import create_answer_service


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m medical_rag.generation")
    parser.add_argument("question")
    question = parser.parse_args().question
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    service, scope = create_answer_service(get_settings())
    started = time.perf_counter()
    answer = service.answer(question, scope)
    if answer.message:
        print(answer.message)
    for statement in answer.statements:
        print(statement.text, "".join(f"[{source}]" for source in statement.sources))
    if answer.citations:
        print("\nSources")
    for number, passage in enumerate(answer.citations, 1):
        print(f"[{number}] {passage.reference}")
    print(f"\n{answer.status}, {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
