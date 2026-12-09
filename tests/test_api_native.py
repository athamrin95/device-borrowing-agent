from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

import agen_native
import asisten_app


def make_text_response(text: str) -> SimpleNamespace:
    """Build a fake OpenAI Responses API object with plain text output."""
    return SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
        output_text=text,
    )


def make_function_call_response(call_id: str, name: str, arguments: dict[str, Any], output_text: str = "") -> SimpleNamespace:
    """Build a fake OpenAI Responses API object requesting a function_call."""
    return SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                call_id=call_id,
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
        output_text=output_text,
    )


class FakeNativeResponsesClient:
    """Fake OpenAI client implementing `client.responses.create(...)`."""

    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Any:
        # Snapshot input list so later mutations don't alter recorded call history
        snapshot = dict(kwargs)
        if "input" in snapshot and isinstance(snapshot["input"], list):
            snapshot["input"] = list(snapshot["input"])
        self.calls.append(snapshot)
        return self._handler(snapshot)


class FakeNativeBorrowAgent:
    """Fake agent for testing FastAPI /chat and /konfirmasi HTTP contracts."""

    def __init__(self) -> None:
        self.scripted_responses: list[dict[str, Any]] = []
        self.chat_calls: list[dict[str, str]] = []
        self.confirmation_calls: list[dict[str, Any]] = []
        # Tracks active interrupts per session_id: {session_id: confirmation_dict}
        self.pending_interrupts: dict[str, dict[str, Any]] = {}

    def queue_response(self, response: dict[str, Any]) -> None:
        self.scripted_responses.append(response)

    def pop_response(self) -> dict[str, Any]:
        if not self.scripted_responses:
            raise AssertionError(
                "FakeNativeBorrowAgent ran out of scripted responses."
            )
        return self.scripted_responses.pop(0)

    def run_chat(self, session_id: str, query: str) -> dict[str, Any]:
        self.chat_calls.append({"session_id": session_id, "query": query})
        if session_id in self.pending_interrupts:
            return {
                "answer": None,
                "confirmation": self.pending_interrupts[session_id],
            }

        resp = self.pop_response()
        confirmation = resp.get("confirmation")
        if confirmation:
            self.pending_interrupts[session_id] = confirmation
        return resp

    def run_confirmation(self, session_id: str, interrupt_id: str | None, confirmation: bool) -> dict[str, Any] | None:
        self.confirmation_calls.append(
            {
                "session_id": session_id,
                "interrupt_id": interrupt_id,
                "confirmation": confirmation,
            }
        )
        if not interrupt_id:
            return {"error": "Empty interrupt_id!"}

        pending = self.pending_interrupts.get(session_id)
        if not pending or pending.get("interrupt_id") != interrupt_id:
            return None

        resp = self.pop_response()
        new_confirmation = resp.get("confirmation")
        if new_confirmation:
            self.pending_interrupts[session_id] = new_confirmation
        else:
            self.pending_interrupts.pop(session_id, None)
        return resp


@pytest.fixture(autouse=True)
def reset_native_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure global ALL_MESSAGES and MODEL are isolated between tests."""
    monkeypatch.setattr(agen_native, "ALL_MESSAGES", {})
    monkeypatch.setattr(agen_native, "MODEL", "test-model")


@pytest.fixture()
def fake_agent() -> FakeNativeBorrowAgent:
    return FakeNativeBorrowAgent()


@pytest.fixture()
def client(fake_agent: FakeNativeBorrowAgent) -> TestClient:
    """Build FastAPI app wired to FakeNativeBorrowAgent for /chat and /konfirmasi."""

    def fake_chat(
        agent: FakeNativeBorrowAgent, session_id: str, query: str
    ) -> dict[str, Any]:
        return agent.run_chat(session_id, query)

    def fake_confirmation(
        agent: FakeNativeBorrowAgent,
        session_id: str,
        interrupt_id: str | None,
        approved: bool,
    ) -> dict[str, Any] | None:
        return agent.run_confirmation(session_id, interrupt_id, approved)

    app = asisten_app.build_app(fake_agent, fake_chat, fake_confirmation)
    with TestClient(app) as test_client:
        yield test_client


def test_native_borrow_interrupt_and_approve(client: TestClient, fake_agent: FakeNativeBorrowAgent) -> None:
    interrupt_id = "call_native_001"
    fake_agent.queue_response(
        {
            "answer": None,
            "confirmation": {
                "interrupt_id": interrupt_id,
                "tool_name": "borrow_a_device",
            },
        }
    )
    fake_agent.queue_response(
        {
            "answer": (
                "Peminjaman perangkat LP-01 atas nama Budi berhasil diproses."
            ),
            "confirmation": None,
        }
    )

    chat_res = client.post(
        "/chat",
        json={
            "session_id": "native-session-1",
            "query": "Pinjam LP-01 atas nama Budi mulai 2026-12-10 selama 2 hari",
        },
    )
    assert chat_res.status_code == 200
    chat_body = chat_res.json()
    assert chat_body["answer"] is None
    assert chat_body["confirmation"] == {
        "interrupt_id": interrupt_id,
        "tool_name": "borrow_a_device",
    }

    confirm_res = client.post(
        "/konfirmasi",
        json={
            "session_id": "native-session-1",
            "interrupt_id": interrupt_id,
            "confirmation": True,
        },
    )
    assert confirm_res.status_code == 200
    confirm_body = confirm_res.json()
    assert confirm_body["confirmation"] is None
    assert "LP-01" in confirm_body["answer"]
    assert fake_agent.confirmation_calls == [
        {
            "session_id": "native-session-1",
            "interrupt_id": interrupt_id,
            "confirmation": True,
        }
    ]


def test_native_borrow_interrupt_and_reject(client: TestClient, fake_agent: FakeNativeBorrowAgent) -> None:
    interrupt_id = "call_native_002"
    fake_agent.queue_response(
        {
            "answer": None,
            "confirmation": {
                "interrupt_id": interrupt_id,
                "tool_name": "borrow_a_device",
            },
        }
    )
    fake_agent.queue_response(
        {
            "answer": "Konfirmasi peminjaman perangkat PR-01 dibatalkan.",
            "confirmation": None,
        }
    )

    chat_res = client.post(
        "/chat",
        json={
            "session_id": "native-session-2",
            "query": "Pinjam PR-01 untuk Sari mulai 2026-12-12 selama 3 hari",
        },
    )
    assert chat_res.status_code == 200
    assert chat_res.json()["confirmation"]["interrupt_id"] == interrupt_id

    confirm_res = client.post(
        "/konfirmasi",
        json={
            "session_id": "native-session-2",
            "interrupt_id": interrupt_id,
            "confirmation": False,
        },
    )
    assert confirm_res.status_code == 200
    confirm_body = confirm_res.json()
    assert confirm_body["confirmation"] is None
    assert "dibatalkan" in confirm_body["answer"].lower()


def test_native_konfirmasi_without_pending_interrupt(client: TestClient) -> None:
    res = client.post(
        "/konfirmasi",
        json={
            "session_id": "unknown-session",
            "interrupt_id": "call_missing",
            "confirmation": True,
        },
    )
    assert res.status_code == 404


def test_native_konfirmasi_with_missing_interrupt_id_returns_400() -> None:
    """In agen_native, omitting interrupt_id returns 'Empty interrupt_id!' -> HTTP 400."""
    dummy_client = FakeNativeResponsesClient(lambda kwargs: make_text_response("OK"))
    app = asisten_app.build_app(
        dummy_client, agen_native.run_chat, agen_native.run_confirmation
    )
    with TestClient(app) as test_client:
        res = test_client.post(
            "/konfirmasi",
            json={
                "session_id": "native-session-1",
                "confirmation": True,
            },
        )
    assert res.status_code == 400
    assert res.json()["detail"] == "Empty interrupt_id!"


def test_run_chat_trims_history_beyond_max_message_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    With MAX_MESSAGE_ROUND = 2 and 4 prior user turns in ALL_MESSAGES,
    trim_messages keeps the last 2 prior user rounds before appending the new query.
    """
    monkeypatch.setattr(agen_native, "MAX_MESSAGE_ROUND", 2)

    session_id = "trim-session"
    agen_native.ALL_MESSAGES[session_id] = [
        {"role": "user", "content": "q1"},
        SimpleNamespace(type="message", role="assistant", content="a1"),
        {"role": "user", "content": "q2"},
        SimpleNamespace(type="message", role="assistant", content="a2"),
        {"role": "user", "content": "q3"},
        SimpleNamespace(type="message", role="assistant", content="a3"),
        {"role": "user", "content": "q4"},
        SimpleNamespace(type="message", role="assistant", content="a4"),
    ]

    fake_client = FakeNativeResponsesClient(lambda kwargs: make_text_response("a5"))

    result = agen_native.run_chat(fake_client, session_id, "q5")

    assert result == {"answer": "a5", "confirmation": None}
    assert len(fake_client.calls) == 1
    sent_input = fake_client.calls[0]["input"]

    # Last 2 prior rounds (q3, a3, q4, a4) + new user query (q5)
    user_queries_sent = [
        m["content"] for m in sent_input if isinstance(m, dict) and m.get("role") == "user"
    ]
    assert user_queries_sent == ["q3", "q4", "q5"]
    assert len(sent_input) == 5


def test_run_chat_does_not_trim_when_within_max_message_round(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agen_native, "MAX_MESSAGE_ROUND", 3)

    session_id = "no-trim-session"
    agen_native.ALL_MESSAGES[session_id] = [
        {"role": "user", "content": "q1"},
        SimpleNamespace(type="message", role="assistant", content="a1"),
        {"role": "user", "content": "q2"},
        SimpleNamespace(type="message", role="assistant", content="a2"),
    ]

    fake_client = FakeNativeResponsesClient(lambda kwargs: make_text_response("a3"))

    result = agen_native.run_chat(fake_client, session_id, "q3")

    assert result == {"answer": "a3", "confirmation": None}
    sent_input = fake_client.calls[0]["input"]
    user_queries_sent = [
        m["content"] for m in sent_input if isinstance(m, dict) and m.get("role") == "user"
    ]
    assert user_queries_sent == ["q1", "q2", "q3"]
    assert len(sent_input) == 5


def test_borrow_a_device_validation_error_skips_confirmation() -> None:
    """
    When borrow arguments fail periksa_argumen_pinjam (e.g., duration > 7),
    tool_confirmation_checker returns False so run_chat executes borrow_a_device directly,
    appends the error function_call_output, and continues to the model's final reply.
    """
    turn = 0

    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        nonlocal turn
        turn += 1
        if turn == 1:
            return make_function_call_response(
                call_id="call_borrow_invalid",
                name="borrow_a_device",
                arguments={
                    "device_code_name": "LP-01",
                    "borrower_name": "Budi",
                    "start_date": "2026-12-10",
                    "borrow_duration_in_days": 14,  # Invalid: > 7 days
                },
            )
        return make_text_response("Durasi peminjaman tidak valid.")

    fake_client = FakeNativeResponsesClient(handler)
    session_id = "validation-error-session"

    result = agen_native.run_chat(
        fake_client,
        session_id,
        "Pinjam LP-01 atas nama Budi mulai 2026-12-10 selama 14 hari",
    )

    assert result == {
        "answer": "Durasi peminjaman tidak valid.",
        "confirmation": None,
    }
    assert len(fake_client.calls) == 2

    tool_outputs = [
        m
        for m in agen_native.ALL_MESSAGES[session_id]
        if isinstance(m, dict) and m.get("type") == "function_call_output"
    ]
    assert len(tool_outputs) == 1
    assert tool_outputs[0]["call_id"] == "call_borrow_invalid"
    parsed_output = json.loads(tool_outputs[0]["output"])
    assert "between 1 - 7 days" in parsed_output["error"]


def test_native_end_to_end_interrupt_and_konfirmasi_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Full integration through asisten_app + agen_native:
    1. /chat triggers borrow_a_device with valid args -> pauses and stores function_call in ALL_MESSAGES.
    2. /konfirmasi with matching interrupt_id executes the tool and returns the final response.
    """
    # Stub DB insert/conflict check so no real SQLite file is touched
    monkeypatch.setattr("aturan.check_conflict", lambda *args: None)
    monkeypatch.setattr(
        "tools_native.insert_record",
        lambda db, code, name, start, end: {
            "success": f"The item {code} has been successfully borrowed under the name of {name} from {start} to {end}!"
        },
    )

    turn = 0

    def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        nonlocal turn
        turn += 1
        if turn == 1:
            return make_function_call_response(
                call_id="call_valid_borrow",
                name="borrow_a_device",
                arguments={
                    "device_code_name": "LP-01",
                    "borrower_name": "Budi",
                    "start_date": "2026-12-10",
                    "borrow_duration_in_days": 2,
                },
            )
        return make_text_response(
            "Peminjaman perangkat LP-01 atas nama Budi berhasil dikonfirmasi."
        )

    fake_client = FakeNativeResponsesClient(handler)
    app = asisten_app.build_app(
        fake_client, agen_native.run_chat, agen_native.run_confirmation
    )

    with TestClient(app) as test_client:
        chat_res = test_client.post(
            "/chat",
            json={
                "session_id": "e2e-native-1",
                "query": "Pinjam LP-01 atas nama Budi mulai 2026-12-10 selama 2 hari",
            },
        )
        assert chat_res.status_code == 200
        assert chat_res.json() == {
            "answer": None,
            "confirmation": {
                "interrupt_id": "call_valid_borrow",
                "tool_name": "borrow_a_device",
            },
        }

        # Wrong interrupt_id should return 404
        wrong_id_res = test_client.post(
            "/konfirmasi",
            json={
                "session_id": "e2e-native-1",
                "interrupt_id": "wrong_call_id",
                "confirmation": True,
            },
        )
        assert wrong_id_res.status_code == 404

        # Matching interrupt_id approves and finishes the chain
        ok_res = test_client.post(
            "/konfirmasi",
            json={
                "session_id": "e2e-native-1",
                "interrupt_id": "call_valid_borrow",
                "confirmation": True,
            },
        )
        assert ok_res.status_code == 200
        assert ok_res.json() == {
            "answer": "Peminjaman perangkat LP-01 atas nama Budi berhasil dikonfirmasi.",
            "confirmation": None,
        }


def test_chat_model_failure_returns_502() -> None:
    """
    When client.responses.create raises an unexpected exception,
    run_chat returns an exception error dict and /chat responds with HTTP 502.
    """

    def failing_handler(kwargs: dict[str, Any]) -> Any:
        raise RuntimeError("Upstream OpenRouter failure")

    failing_client = FakeNativeResponsesClient(failing_handler)
    app = asisten_app.build_app(
        failing_client, agen_native.run_chat, agen_native.run_confirmation
    )

    with TestClient(app) as test_client:
        res = test_client.post(
            "/chat",
            json={"session_id": "err-session", "query": "Cek perangkat LP-01"},
        )
    assert res.status_code == 502
    assert res.json()["detail"] == "Encountered errors from the AI agent side!"


def test_recursion_limit_exceeded(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    With RECURSION_LIMIT set to 4, a cyclic tool loop requesting find_existing_devices
    stops after 4 iterations and returns the complexity fallback message.
    """
    monkeypatch.setattr(agen_native, "RECURSION_LIMIT", 4)
    call_counter = 0

    def loop_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        nonlocal call_counter
        call_counter += 1
        return make_function_call_response(
            call_id=f"call_loop_{call_counter}",
            name="find_existing_devices",
            arguments={"text": "laptop"},
        )

    loop_client = FakeNativeResponsesClient(loop_handler)
    result = agen_native.run_chat(
        loop_client, "recursion-session", "Cari semua laptop"
    )

    assert call_counter == 4
    assert result == {
        "answer": (
            "Sorry but your query is too complex for us to process all at"
            " once. Please simplify the query."
        ),
        "confirmation": None,
    }


def test_different_session_ids_maintain_isolated_messages() -> None:
    """
    Each session_id in ALL_MESSAGES should store and retrieve its own
    independent message history.
    """

    def echo_handler(kwargs: dict[str, Any]) -> SimpleNamespace:
        last_user = next(
            (
                m["content"]
                for m in reversed(kwargs["input"])
                if isinstance(m, dict) and m.get("role") == "user"
            ),
            "",
        )
        return make_text_response(f"Reply to: {last_user}")

    echo_client = FakeNativeResponsesClient(echo_handler)

    agen_native.run_chat(echo_client, "session-alpha", "Alpha query 1")
    agen_native.run_chat(echo_client, "session-beta", "Beta query 1")
    agen_native.run_chat(echo_client, "session-alpha", "Alpha query 2")

    alpha_history = agen_native.ALL_MESSAGES["session-alpha"]
    beta_history = agen_native.ALL_MESSAGES["session-beta"]

    alpha_user_msgs = [
        m["content"] for m in alpha_history if isinstance(m, dict) and m.get("role") == "user"
    ]
    beta_user_msgs = [
        m["content"] for m in beta_history if isinstance(m, dict) and m.get("role") == "user"
    ]

    assert alpha_user_msgs == ["Alpha query 1", "Alpha query 2"]
    assert beta_user_msgs == ["Beta query 1"]
    assert len(alpha_history) == 4
    assert len(beta_history) == 2

def test_concurrent_sessions_messages() -> None:
  def handler(kwargs: dict[str, Any]) -> SimpleNamespace:
    last_user = next(
        (
            m["content"]
            for m in reversed(kwargs["input"])
            if isinstance(m, dict) and m.get("role") == "user"
        ),
        "",
    )
    return make_text_response(f"Ack: {last_user}")

  client = FakeNativeResponsesClient(handler)
  errors: list[Exception] = []

  def worker(worker_idx: int) -> None:
    try:
      sid = f"concurrent-session-{worker_idx % 4}"
      for step in range(5):
        res = agen_native.run_chat(client, sid, f"w{worker_idx}-q{step}")
        assert res["confirmation"] is None
        assert res["answer"] == f"Ack: w{worker_idx}-q{step}"
    except Exception as exc:
      errors.append(exc)

  threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
  for t in threads:
    t.start()
  for t in threads:
    t.join()

  assert not errors
  assert len(agen_native.ALL_MESSAGES) == 4