"""GUI streaming/latency feedback: tokens, stages and busy state stay alive."""
from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui


def _spin_until(app, predicate, deadline: float = 8.0) -> bool:
    end = time.time() + deadline
    while time.time() < end:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


@pytest.fixture(scope="module")
def qapp():
    from pagex.gui.app import make_app
    return make_app([])


def test_ask_streams_tokens_and_stage_updates_into_ui(qapp, tmp_path,
                                                      monkeypatch):
    from pagex.core import rag
    from pagex.core.models import GenResult
    from pagex.core.store import Citation, Store
    from pagex.gui.main_window import MainWindow

    store = Store(tmp_path / "stream.db")
    win = MainWindow(store)
    try:
        citation = Citation(doc_id="d1", title="Physics", page_no=2,
                            chunk_id="c1", block_ids=[], bboxes=[],
                            snippet="torque", score=0.9)
        stages_seen: list[str] = []

        def fake_answer(store, query, **kw):
            progress = kw.get("progress")
            on_token = kw.get("on_token")
            if progress:
                progress("searching")
                progress("model")
            for piece in ("Torque ", "equals ", "r cross F. "):
                if progress:
                    progress("generating")
                if on_token:
                    on_token(piece)
                time.sleep(0.01)
            return rag.RagResult(
                query=query,
                answer="Torque equals r cross F. [doc:Physics p.2]",
                citations=[citation], session_id="sess-stream",
                grounded=True, seconds=0.3,
                gen=GenResult(text="", tokens=3, seconds=0.3, tok_per_s=10.0))

        monkeypatch.setattr(rag, "answer_query", fake_answer)
        win.chat._set_mode("answer")
        win.chat.input.setText("define torque")
        win.chat._ask()

        assert win.chat._busy is True
        assert win.chat.send_btn.isEnabled() is False
        assert not win.chat.thinking_pill.isHidden()

        seen_stage = []

        def watch_stage(stage):
            seen_stage.append(stage)

        win.chat.presenter.subscribe("stage", watch_stage)
        ok = _spin_until(qapp, lambda: not win.chat._busy, deadline=10.0)
        assert ok, "streaming ask never completed"
        assert "searching" in seen_stage
        assert "generating" in seen_stage
        assert "Torque equals r cross F." in win.chat.transcript.toPlainText()
        assert win.chat.sources.count() == 1
        assert win.chat.send_btn.isEnabled() is True
        assert win.chat.thinking_pill.isHidden()
        assert not win.chat.actions_row.isHidden()
        assert win.chat.history_list.count() >= 1
        # persisted into the Recent chats list by presenter/service
        assert win.chat.presenter.session_id == "sess-stream"
    finally:
        win.close()
        from pagex.gui.workers import wait_all
        wait_all(4000)
        store.close_all()
