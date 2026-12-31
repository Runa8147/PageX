"""Headless MVP presenter tests (no Qt imports needed)."""
from __future__ import annotations

from types import SimpleNamespace

from pagex.presenters import (ChatPresenter, LibraryPresenter,
                              ReaderPresenter, SettingsPresenter)
from pagex.core.config import ConfigError


class _FakeChatService:
    def __init__(self):
        self.created = 0
        self.sessions = []

    def new_session(self):
        self.created += 1
        return f"sess-{self.created}"


def _result(answer="The answer [doc:Physics p.1].", seconds=1.25,
            session_id="sess-9"):
    cit = SimpleNamespace(to_dict=lambda: {
        "doc_id": "d1", "title": "Physics", "page_no": 1,
        "snippet": "torque", "score": 0.9, "source": "vector"})
    return SimpleNamespace(answer=answer, citations=[cit], seconds=seconds,
                           session_id=session_id)


def test_chat_presenter_ask_stream_answer_flow():
    service = _FakeChatService()
    p = ChatPresenter(service)
    events: list[str] = []
    for name in ("busy", "message", "stage", "token", "answer", "session"):
        p.subscribe(name, lambda *_a, n=name: events.append(n))

    req = p.begin_ask("  what is torque?  ", ["d1"])
    assert req == {"query": "what is torque?",
                   "session_id": "sess-1", "doc_ids": ["d1"]}
    assert p.busy is True and p.stage == "thinking"
    assert p.messages == [("you", "what is torque?", False)]
    # second ask while busy is ignored
    assert p.begin_ask("again") is None

    p.on_stage("searching")
    p.on_stage("generating")
    p.on_token("The answer ")
    p.on_token("[doc:Physics p.1].")
    assert p.streaming_text == "The answer [doc:Physics p.1]."
    assert p.tokens_received == 2
    assert p.status_text.startswith("Writing answer")
    assert "2 tokens" in p.status_text

    p.complete_answer(_result())
    assert p.busy is False
    assert p.streaming_text == ""
    assert p.messages[-1] == ("pagex", "The answer [doc:Physics p.1].", False)
    assert p.citations[0]["title"] == "Physics"
    assert p.elapsed == 1.25
    assert p.session_id == "sess-9"
    assert "token" in events and "answer" in events
    assert "busy" in events and "stage" in events


def test_chat_presenter_search_mode_and_failure():
    p = ChatPresenter()
    p.set_mode("find")
    assert p.mode == "find"
    req = p.begin_search("angular momentum")
    assert req == {"query": "angular momentum"}
    assert p.busy is True and p.stage == "searching"
    p.complete_search(SimpleNamespace(query="angular momentum", citations=[]))
    assert p.busy is False
    assert p.results is not None

    p.set_mode("answer")
    errs = []
    p.subscribe("error", errs.append)
    p.begin_ask("boom")
    p.fail("model crashed")
    assert p.busy is False
    assert p.error == "model crashed"
    assert errs == ["model crashed"]
    assert p.messages[-1][0] == "pagex" and p.messages[-1][2] is True


def test_chat_presenter_load_session_restores_messages_and_citations():
    p = ChatPresenter()
    p.load_session("sess-abc", [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello",
         "citations": [{"title": "Physics", "page_no": 2}]},
    ])
    assert p.session_id == "sess-abc"
    assert p.messages == [("you", "hi", False), ("pagex", "hello", False)]
    assert p.citations == [{"title": "Physics", "page_no": 2}]
    assert p.busy is False


def test_chat_presenter_new_session_resets_state():
    p = ChatPresenter(_FakeChatService())
    p.begin_ask("q")
    p.on_token("draft")
    p.new_session()
    assert p.session_id is None
    assert p.messages == [] and p.citations == [] and p.busy is False
    assert p.streaming_text == ""


def test_library_presenter_filter_stats_and_status():
    p = LibraryPresenter()
    events = []
    p.subscribe("changed", lambda *_a: events.append("changed"))
    docs = [{"doc_id": "a", "title": "Physics Notes", "status": "ready"},
            {"doc_id": "b", "title": "Calculus", "status": "indexing"}]
    p.load(docs, {"documents": 2, "chunks": 14, "kg_nodes": 4, "kg_edges": 9})
    assert p.stats["chunks"] == 14
    assert not p.is_empty
    assert "2 document(s)" in p.subtitle
    p.set_filter("phys")
    assert [d["doc_id"] for d in p.filtered_docs()] == ["a"]
    assert "1 of 2" in p.hint_text()
    p.set_filter("")
    p.update_status("b", "ready")
    assert p.find("b")["status"] == "ready"
    assert events


def test_library_presenter_empty_and_selection():
    p = LibraryPresenter()
    p.load([])
    assert p.is_empty
    assert p.subtitle == "Your offline document workspace"
    p.select("x")
    p.load([{"doc_id": "y", "title": "Y"}])
    assert p.selected is None


class _FakeReaderService:
    def __init__(self):
        self.blocks_by_page = {"p1": [{"block_id": "b1", "text": "hi"}]}

    def document(self, doc_id):
        if doc_id != "d1":
            return None
        return {"doc_id": "d1", "title": "Physics", "status": "ready"}

    def pages(self, doc_id):
        return [{"page_id": "p1", "page_no": 1}]

    def blocks(self, *, doc_id=None, page_id=None):
        if page_id:
            return self.blocks_by_page.get(page_id, [])
        return self.blocks_by_page.get("p1", []) if doc_id == "d1" else []

    def annotated_tex(self, doc_id):
        return "%PX:block=b1 hi"


def test_reader_presenter_open_refresh_clear():
    p = ReaderPresenter(_FakeReaderService())
    assert p.open("missing") is False
    assert p.open("d1") is True
    assert p.title == "Physics"
    assert p.pages and p.blocks and "%PX" in p.source
    assert p.meta_text() == "1 page(s) · 1 block(s)"
    p.clear()
    assert p.doc_id is None and p.pages == [] and p.source == ""


class _FakeSettingsService:
    def __init__(self):
        self.saved = None

    def snapshot(self):
        return {"top_k": 5}

    def validate(self, values):
        return ["top_k: 0 is outside [1, 100]"] if values.get("top_k") == 0 else []

    def apply(self, values):
        errors = self.validate(values)
        if errors:
            raise ConfigError("\n".join(errors))
        self.saved = dict(values)
        return "/tmp/pagex.toml"


def test_settings_presenter_validation_save_and_error():
    svc = _FakeSettingsService()
    p = SettingsPresenter(svc)
    assert p.snapshot() == {"top_k": 5}
    assert p.validate({"top_k": 0}) == ["top_k: 0 is outside [1, 100]"]
    assert p.save({"top_k": 0}) is False
    assert p.errors and "outside" in p.errors[0]
    assert p.save({"top_k": 8}) is True
    assert svc.saved == {"top_k": 8}
    assert p.saved_path.endswith("pagex.toml")
    assert p.errors == []
    assert "wrote" in p.message


def test_emitter_isolates_failing_listener():
    p = ChatPresenter()

    def bad(*_a):
        raise RuntimeError("listener exploded")

    seen = []
    p.subscribe("mode", bad)
    p.subscribe("mode", seen.append)
    p.set_mode("find")
    assert seen == ["find"]
