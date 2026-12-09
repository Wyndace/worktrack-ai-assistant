"""Single entry point: ``python -m ai <scenario>``."""

import argparse
import json
import sys

from ai.config import AISettings

SCENARIOS = ("assess", "crew", "rag")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai",
        description=(
            "WorkTrack AI assistant: analysis of task readiness and backend code."
        ),
    )
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument(
        "request",
        nargs="?",
        default=None,
        help="Текст постановки (assess/crew) или запрос к документации (rag).",
    )
    args = parser.parse_args(argv)

    if args.scenario == "rag":
        from ai.tools.rag_pipeline import search_docs

        query = args.request or "Как запустить приложение и проверить здоровье?"
        print(search_docs(query, AISettings()))
        return 0

    if args.scenario == "assess":
        from ai.run_agent import DEFAULT_REQUEST, run

        result, trace_path = run(args.request or DEFAULT_REQUEST)
        print(result)
        print(f"Trace: {trace_path}")
        return 0

    from ai.crew_process import CrewTimeoutError, CrewWorkerError
    from ai.run_crew import DEFAULT_REQUEST, run_crew

    try:
        crew_run = run_crew(args.request or DEFAULT_REQUEST)
    except (CrewTimeoutError, CrewWorkerError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(crew_run.result.model_dump(), ensure_ascii=False, indent=2))
    if crew_run.contract_error:
        print(f"Contract error: {crew_run.contract_error}", file=sys.stderr)
    print(f"Trace: {crew_run.trace_path}")
    return 0 if crew_run.contract_error is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
