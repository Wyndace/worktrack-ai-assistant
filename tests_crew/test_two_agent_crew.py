"""Exercise the actual sequential Crew and tool with a scripted, offline LLM."""

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from ai.config import AISettings
from ai.contract import parse_crew_result
from ai.gigachat_llm import GigaChatCrewLLM
from ai.run_crew import build_crew
from ai.tools.crew_tools import assess_work_item


class ScriptedClient:
    def __init__(self) -> None:
        self.messages: list[list[Any]] = []
        self.answers = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "assess_work_item",
                        "args": {"work_item_json": json.dumps({"title": "x"})},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="ANALYST_EVIDENCE: missing acceptance criteria"),
            AIMessage(
                content=json.dumps(
                    {
                        "verdict": "needs_rework",
                        "score": 20,
                        "summary": "Missing acceptance criteria",
                        "findings": [],
                        "recommendations": [],
                        "changed_files": [],
                        "sources": [],
                    }
                )
            ),
        ]

    def bind_tools(
        self, tools: list[dict[str, Any]], **kwargs: Any
    ) -> "ScriptedClient":
        return self

    def invoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        self.messages.append(messages)
        return self.answers.pop(0)


def test_two_actual_agents_share_context_and_use_actual_tool(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("WORKTRACK_TRACE_FILE", str(tmp_path / "tool.jsonl"))
    client = ScriptedClient()
    llm = GigaChatCrewLLM(
        credentials="not-used",
        model="GigaChat-2-Pro",
        scope="GIGACHAT_API_PERS",
        verify_ssl_certs=True,
        client=client,
    )
    crew = build_crew(
        "Проверь задачу", AISettings(_env_file=None), llm=llm, tools=[assess_work_item]
    )
    result = parse_crew_result(str(crew.kickoff()))
    assert result.verdict == "needs_rework"
    assert len(client.messages) == 3
    assert "ANALYST_EVIDENCE" in str(client.messages[-1])
    event = json.loads((tmp_path / "tool.jsonl").read_text().splitlines()[0])
    assert event["tool"] == "assess_work_item"
    assert event["output"]["ready"] is False
