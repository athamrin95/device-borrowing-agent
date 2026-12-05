from __future__ import annotations

from typing import Any
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
import pytest

import agen_langgraph as agen_lg
import asisten_app


class FakeLangGraphBorrowAgent:
  def __init__(self) -> None:
    self.scripted_responses: list[dict[str, Any]] = []
    self.chat_calls: list[dict[str, str]] = []
    self.confirmation_calls: list[dict[str, Any]] = []
    # Tracks active thread interrupts: {session_id: list[dict[str, Any]]}
    self.pending_interrupts: dict[str, list[dict[str, Any]]] = {}

  def queue_response(self, response: dict[str, Any]) -> None:
    self.scripted_responses.append(response)

  def pop_response(self) -> dict[str, Any]:
    if not self.scripted_responses:
      raise AssertionError(
          "FakeLangGraphBorrowAgent ran out of scripted responses."
      )
    return self.scripted_responses.pop(0)

  def run_chat(self, session_id: str, query: str) -> dict[str, Any]:
    self.chat_calls.append({"session_id": session_id, "query": query})
    resp = self.pop_response()

    confirmations = resp.get("confirmation") or []
    if confirmations:
      self.pending_interrupts[session_id] = list(confirmations)
    return resp

  def run_confirmation(self, session_id: str, interrupt_id: str | None, confirmation: bool) -> dict[str, Any] | None:
    self.confirmation_calls.append({
        "session_id": session_id,
        "interrupt_id": interrupt_id,
        "confirmation": confirmation,
    })
    if session_id not in self.pending_interrupts:
      return None

    resp = self.pop_response()
    new_confirmations = resp.get("confirmation") or []
    if new_confirmations:
      self.pending_interrupts[session_id] = list(new_confirmations)
    else:
      self.pending_interrupts.pop(session_id, None)
    return resp


@pytest.fixture()
def fake_agent() -> FakeLangGraphBorrowAgent:
    return FakeLangGraphBorrowAgent()


@pytest.fixture()
def client(fake_agent: FakeLangGraphBorrowAgent) -> TestClient:
    """Build FastAPI app wired to FakeLangGraphBorrowAgent for /chat and /konfirmasi."""

    def fake_chat(agent: FakeLangGraphBorrowAgent, session_id: str, query: str) -> dict[str, Any]:
        return agent.run_chat(session_id, query)

    def fake_confirmation(agent: FakeLangGraphBorrowAgent, session_id: str, interrupt_id: str | None, approved: bool) -> dict[str, Any] | None:
        return agent.run_confirmation(session_id, interrupt_id, approved)

    app = asisten_app.build_app(fake_agent, fake_chat, fake_confirmation)
    with TestClient(app) as test_client:
        yield test_client


def test_langgraph_borrow_interrupt_and_approve(client: TestClient, fake_agent: FakeLangGraphBorrowAgent) -> None:
    fake_agent.queue_response({
        "answer": None,
        "confirmation": [
            {
                "text": (
                    "Do you wish to borrow LP-01 under the name Budi at"
                    " 2026-12-10 for 2 days?"
                )
            }
        ],
    })
    fake_agent.queue_response({
        "answer": (
            "Peminjaman perangkat LP-01 atas nama Budi berhasil diproses."
        ),
        "confirmation": None,
    })

    chat_res = client.post(
        "/chat",
        json={
            "session_id": "lg-session-1",
            "query": "Pinjam LP-01 atas nama Budi mulai 2026-12-10 selama 2 hari",
        },
    )
    assert chat_res.status_code == 200
    chat_body = chat_res.json()
    assert chat_body["answer"] is None
    assert isinstance(chat_body["confirmation"], list)
    assert len(chat_body["confirmation"]) == 1

    # interrupt_id is omitted because LangGraph resumes by session/thread
    confirm_res = client.post(
        "/konfirmasi",
        json={
            "session_id": "lg-session-1",
            "confirmation": True,
        },
    )
    assert confirm_res.status_code == 200
    confirm_body = confirm_res.json()
    assert confirm_body["confirmation"] is None
    assert "LP-01" in confirm_body["answer"]
    assert fake_agent.confirmation_calls == [{
        "session_id": "lg-session-1",
        "interrupt_id": None,
        "confirmation": True,
    }]


def test_langgraph_borrow_interrupt_and_reject(client: TestClient, fake_agent: FakeLangGraphBorrowAgent) -> None:
    fake_agent.queue_response({
        "answer": None,
        "confirmation": [
            {
                "text": (
                    "Do you wish to borrow PR-01 under the name Sari at"
                    " 2026-12-12 for 3 days?"
                )
            }
        ],
    })
    fake_agent.queue_response({
        "answer": "Konfirmasi peminjaman perangkat PR-01 dibatalkan.",
        "confirmation": None,
    })

    chat_res = client.post(
        "/chat",
        json={
            "session_id": "lg-session-2",
            "query": "Pinjam PR-01 untuk Sari mulai 2026-12-12 selama 3 hari",
        },
    )
    assert chat_res.status_code == 200

    confirm_res = client.post(
        "/konfirmasi",
        json={
            "session_id": "lg-session-2",
            "confirmation": False,
        },
    )
    assert confirm_res.status_code == 200
    confirm_body = confirm_res.json()
    assert confirm_body["confirmation"] is None
    assert "dibatalkan" in confirm_body["answer"].lower()


def test_langgraph_konfirmasi_without_pending_interrupt(client: TestClient) -> None:
    res = client.post(
        "/konfirmasi",
        json={
            "session_id": "unknown-session",
            "confirmation": True,
        },
    )
    assert res.status_code == 404


def test_call_model_trims_history_beyond_max_message_round(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_invocations: list[list[Any]] = []

    class FakeChatModel:
        def bind_tools(self, tools: Any) -> "FakeChatModel":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            captured_invocations.append(list(messages))
            return AIMessage(content="OK")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(agen_lg, "ChatOpenAI", lambda **kwargs: FakeChatModel())
    monkeypatch.setattr(agen_lg, "MAX_MESSAGE_ROUND", 2)

    graph = agen_lg.create_agent_langgraph_openai_openrouter()
    call_model_node = graph.builder.nodes["call_model"].runnable

    # Build 5 rounds of HumanMessage + AIMessage (10 messages total).
    # With MAX_MESSAGE_ROUND = 2, index -3 (the 2nd HumanMessage, "q3") is kept.
    h1 = HumanMessage(content="q1")
    a1 = AIMessage(content="a1")
    h2 = HumanMessage(content="q2")
    a2 = AIMessage(content="a2")
    h3 = HumanMessage(content="q3")
    a3 = AIMessage(content="a3")
    h4 = HumanMessage(content="q4")
    a4 = AIMessage(content="a4")
    h5 = HumanMessage(content="q5")
    a5 = AIMessage(content="a5")

    original_messages = [h1, a1, h2, a2, h3, a3, h4, a4, h5, a5]
    state = {
        "messages": list(original_messages),
        "confirmation": None,
        "validation_error": None,
    }

    output = call_model_node.invoke(state)

    assert len(output["messages"]) == 1
    assert output["messages"][0].content == "OK"
    # Original state list was not mutated
    assert state["messages"] == original_messages

    assert len(captured_invocations) == 1
    sent = captured_invocations[0]
    assert isinstance(sent[0], SystemMessage)
    assert [m.content for m in sent[1:]] == [
        "q3",
        "a3",
        "q4",
        "a4",
        "q5",
        "a5",
    ]


def test_call_model_does_not_trim_when_within_max_message_round(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_invocations: list[list[Any]] = []

    class FakeChatModel:
        def bind_tools(self, tools: Any) -> "FakeChatModel":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            captured_invocations.append(list(messages))
            return AIMessage(content="OK")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(agen_lg, "ChatOpenAI", lambda **kwargs: FakeChatModel())
    monkeypatch.setattr(agen_lg, "MAX_MESSAGE_ROUND", 3)

    graph = agen_lg.create_agent_langgraph_openai_openrouter()
    call_model_node = graph.builder.nodes["call_model"].runnable

    messages = [
        HumanMessage(content="q1"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
        AIMessage(content="a2"),
    ]
    state = {
        "messages": list(messages),
        "confirmation": None,
        "validation_error": None,
    }

    call_model_node.invoke(state)

    sent = captured_invocations[0]
    assert isinstance(sent[0], SystemMessage)
    assert [m.content for m in sent[1:]] == ["q1", "a1", "q2", "a2"]


def test_borrow_a_device_validation_error(monkeypatch: pytest.MonkeyPatch,) -> None:
    """
    When periksa_argumen_pinjam rejects borrow arguments (e.g., duration out of 1..7),
    request_confirmation records confirmation=False and validation_error, and run_tools
    emits a ToolMessage with status='error' containing the validation error.
    """
    invocations: list[list[Any]] = []

    class FakeToolCallingModel:
        def __init__(self) -> None:
         self.turn = 0

        def bind_tools(self, tools: Any) -> "FakeToolCallingModel":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            invocations.append(list(messages))
            self.turn += 1
            if self.turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "call_borrow_invalid",
                        "name": "borrow_a_device",
                        "args": {
                            "device_code_name": "LP-01",
                            "borrower_name": "Budi",
                            "start_date": "2026-12-10",
                            "borrow_duration_in_days": 14,  # Invalid: > 7 days
                        },
                    }],
                )
            return AIMessage(content="Durasi peminjaman tidak valid.")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(agen_lg, "ChatOpenAI", lambda **kwargs: FakeToolCallingModel())

    graph = agen_lg.create_agent_langgraph_openai_openrouter()
    config = {"configurable": {"thread_id": "validation-error-thread"}}

    final_state = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Pinjam LP-01 atas nama Budi mulai 2026-12-10 selama 14"
                    " hari"
                )
            ]
        },
        config=config,
    )

    tool_messages = [
        m for m in final_state["messages"] if isinstance(m, ToolMessage)
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "call_borrow_invalid"
    assert tool_messages[0].status == "error"
    assert "between 1 - 7 days" in tool_messages[0].content
    assert final_state["messages"][-1].content == (
        "Durasi peminjaman tidak valid."
    )


def test_chat_model_failure_returns_502(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    When the underlying model raises an unexpected exception during chat execution,
    run_chat returns an exception error dict and /chat responds with HTTP 502.
    """

    class FailingModel:
        def bind_tools(self, tools: Any) -> "FailingModel":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            raise RuntimeError("Upstream OpenRouter failure")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(agen_lg, "ChatOpenAI", lambda **kwargs: FailingModel())

    agent = agen_lg.create_agent_langgraph_openai_openrouter()

    def lg_chat(lg_agent: Any, session_id: str, query: str) -> dict[str, Any]:
        config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": agen_lg.RECURSION_LIMIT,
        }
        try:
            result = lg_agent.invoke(
                {"messages": [HumanMessage(content=query)]}, config=config
            )
            last_msg = result["messages"][-1]
            return {
                "answer": last_msg.content or None,
                "confirmation": None,
            }
        except GraphRecursionError:
            return {
                "answer": (
                    "Sorry but the query is too complex for us to process all at"
                    " once."
                ),
                "confirmation": None,
            }
        except Exception:
            return {"error": "Exception error caught!"}

    def lg_confirmation(lg_agent: Any, session_id: str, interrupt_id: str | None, approved: bool) -> dict[str, Any] | None:
        return None

    app = asisten_app.build_app(agent, lg_chat, lg_confirmation)
    with TestClient(app) as test_client:
        res = test_client.post(
            "/chat",
            json={"session_id": "err-session", "query": "Cek perangkat LP-01"},
        )
    assert res.status_code == 502
    assert res.json()["detail"] == "Encountered errors from the AI agent side!"


def test_recursion_limit_exceeded(monkeypatch: pytest.MonkeyPatch,) -> None:
    """
    With RECURSION_LIMIT set to 4, a cyclic tool loop that keeps requesting
    find_existing_devices exceeds the limit and raises GraphRecursionError.
    """
    call_counter = 0

    class LoopForeverModel:
        def bind_tools(self, tools: Any) -> "LoopForeverModel":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            nonlocal call_counter
            call_counter += 1
            return AIMessage(
                content="",
                tool_calls=[{
                    "id": f"call_loop_{call_counter}",
                    "name": "find_existing_devices",
                    "args": {"text": "laptop"},
                }],
            )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(agen_lg, "RECURSION_LIMIT", 4)
    monkeypatch.setattr(agen_lg, "ChatOpenAI", lambda **kwargs: LoopForeverModel())

    graph = agen_lg.create_agent_langgraph_openai_openrouter()
    config = {
        "configurable": {"thread_id": "recursion-thread"},
        "recursion_limit": agen_lg.RECURSION_LIMIT,
    }

    with pytest.raises(GraphRecursionError):
        graph.invoke(
            {"messages": [HumanMessage(content="Cari semua laptop")]},
            config=config,
        )


def test_different_thread_ids_maintain_isolated_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Each thread_id in checkpointer state should store and retrieve its own
    independent message history.
    """

    class EchoByLastQueryModel:
        def bind_tools(self, tools: Any) -> "EchoByLastQueryModel":
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            last_human = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            )
            return AIMessage(content=f"Reply to: {last_human}")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(
        agen_lg, "ChatOpenAI", lambda **kwargs: EchoByLastQueryModel()
    )

    graph = agen_lg.create_agent_langgraph_openai_openrouter()
    config_a = {"configurable": {"thread_id": "thread-alpha"}}
    config_b = {"configurable": {"thread_id": "thread-beta"}}

    graph.invoke({"messages": [HumanMessage(content="Alpha query 1")]}, config=config_a)
    graph.invoke({"messages": [HumanMessage(content="Beta query 1")]}, config=config_b)
    graph.invoke({"messages": [HumanMessage(content="Alpha query 2")]}, config=config_a)

    state_a = graph.get_state(config_a)
    state_b = graph.get_state(config_b)

    contents_a = [m.content for m in state_a.values["messages"]]
    contents_b = [m.content for m in state_b.values["messages"]]

    assert contents_a == [
        "Alpha query 1",
        "Reply to: Alpha query 1",
        "Alpha query 2",
        "Reply to: Alpha query 2",
    ]
    assert contents_b == [
        "Beta query 1",
        "Reply to: Beta query 1",
    ]