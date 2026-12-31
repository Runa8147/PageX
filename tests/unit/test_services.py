"""Service-layer tests: GUI-facing use-cases without any Qt."""
from __future__ import annotations

import tempfile
from pathlib import Path

from pagex.core.config import Config
from pagex.core.store import Chunk
from pagex.services import (ChatService, LibraryService, ReaderService,
                            RuntimeService, SettingsService)


def _seed(store):
    store.put_document("d1", "Physics", "/tmp/phys.png", "image", 1, "ready")
    store.put_page("p1", "d1", 1, None, 1000, 1400)
    store.put_blocks([{
        "block_id": "b1", "page_id": "p1", "doc_id": "d1", "seq": 0,
        "kind": "paragraph", "bbox": [0, 0, 100, 100],
        "text": "Angular momentum is conserved.", "latex": "",
    }])
    store.put_chunks([Chunk(
        chunk_id="c1", doc_id="d1", page_id="p1", block_ids=["b1"],
        content="Angular momentum is conserved.", visual_desc="",
        vec=None, vec_dim=0, token_count=5)])


def test_library_service_listing_stats_delete_and_scan(tmp_store, tmp_path):
    _seed(tmp_store)
    svc = LibraryService(tmp_store)
    docs = svc.list_documents()
    assert [d["title"] for d in docs] == ["Physics"]
    stats = svc.stats()
    assert stats == {"documents": 1, "chunks": 1, "kg_nodes": 0, "kg_edges": 0}
    assert svc.expand_paths([tmp_store.db_path]) == [tmp_store.db_path.resolve()]
    svc.delete_document("d1")
    assert svc.list_documents() == []
    assert svc.stats()["chunks"] == 0
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x")
    assert [p.name for p in svc.scan_folder(folder)] == ["a.png"]


def test_chat_service_sessions_history_and_search(tmp_store):
    _seed(tmp_store)
    svc = ChatService(tmp_store)
    sid = svc.new_session()
    assert sid.startswith("sess")
    tmp_store.add_message(sid, "user", "hello")
    tmp_store.add_message(sid, "assistant", "hi")
    assert [m["content"] for m in svc.history(sid)] == ["hello", "hi"]
    sessions = svc.sessions()
    assert sessions and sessions[0]["session_id"] == sid
    assert sessions[0]["title"] == "hello"
    result = svc.search("angular momentum", embedder=lambda texts: [])
    assert result.citations


def test_reader_service_document_and_annotated_tex(tmp_store):
    _seed(tmp_store)
    svc = ReaderService(tmp_store)
    assert svc.document("missing") is None
    assert svc.document("d1")["title"] == "Physics"
    assert len(svc.pages("d1")) == 1
    assert svc.blocks(doc_id="d1")[0]["block_id"] == "b1"
    assert svc.blocks(page_id="p1")[0]["block_id"] == "b1"
    tex = svc.annotated_tex("d1")
    assert "%PX:block=b1" in tex
    assert svc.annotated_tex("missing") == ""


def test_settings_service_snapshot_validate_and_apply(tmp_path):
    path = tmp_path / "pagex.toml"
    cfg = Config(path=path, base=tmp_path)
    svc = SettingsService(cfg)
    snap = svc.snapshot()
    assert snap["top_k"] == 5
    assert "llama_cpp" in snap["providers"]
    assert snap["errors"] == []
    assert svc.validate({"top_k": 0}) == ["top_k: 0 is outside [1, 100]"]
    saved = svc.apply({"top_k": 9, "provider": "llama_cpp"})
    assert saved == path
    assert cfg.top_k == 9
    assert Config.load(path).top_k == 9


def test_settings_service_apply_does_not_mutate_on_error(tmp_path):
    cfg = Config(path=tmp_path / "pagex.toml", base=tmp_path)
    svc = SettingsService(cfg)
    try:
        svc.apply({"top_k": 0, "provider": ""})
    except Exception as exc:
        assert "top_k" in str(exc)
    else:                                          # pragma: no cover
        raise AssertionError("invalid settings were accepted")
    assert cfg.top_k == 5
    assert not (tmp_path / "pagex.toml").exists()


def test_runtime_service_status_shape():
    svc = RuntimeService(Config())
    status = svc.model_status()
    assert {"state", "rss_gb", "tier", "threads"} <= set(status)
    assert "tier" in svc.status_text()
    assert "offline" in svc.sidebar_status_text()
    assert svc.db_name() == "pagex.db"
    assert isinstance(svc.missing_models(), list)


def test_settings_service_model_manifest_operations(tmp_path, monkeypatch):
    from pagex.services import settings as settings_module

    cfg = Config(path=tmp_path / "pagex.toml", base=tmp_path)
    svc = SettingsService(cfg)
    entries = svc.model_entries()
    assert entries
    assert all({"key", "state", "detail", "size_bytes"} <= set(e)
               for e in entries)
    keys = [e["key"] for e in entries]
    assert "embed" in keys
    assert svc.summarize_model_results(
        [{"status": "ok"}, {"status": "ok"}, {"status": "missing"}]
    ) == {"ok": 2, "missing": 1}

    seen: dict = {}

    def fake_download(selected, dest_dir=None, progress=None):
        seen["download"] = ([e.key for e in selected], dest_dir)
        return []

    def fake_verify(selected, dest_dir=None, hash_files=True, progress=None):
        seen["verify"] = ([e.key for e in selected], dest_dir, hash_files)
        return []

    monkeypatch.setattr(settings_module._mm, "download", fake_download)
    monkeypatch.setattr(settings_module._mm, "verify", fake_verify)
    svc.download_models(["embed"])
    assert seen["download"] == (["embed"], cfg.models_dir)
    svc.verify_models(None, hash_files=True)
    assert seen["verify"][1] == cfg.models_dir
    assert seen["verify"][2] is True
    assert len(seen["verify"][0]) == len(entries)
