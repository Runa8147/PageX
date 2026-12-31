"""Schema validation for ``pagex.toml`` - clear errors, no silent corruption."""
from __future__ import annotations

import pytest

from pagex.core.config import Config, ConfigError


def _write(tmp_path, body: str):
    path = tmp_path / "pagex.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_defaults_are_valid_and_schema_fields_exist():
    cfg = Config()
    assert cfg.validate() == []
    # named constants for previously magic numbers
    assert cfg.rrf_k == 60
    assert cfg.nms_iou == 0.5
    assert cfg.chunk_tokens == 400
    assert cfg.context_chars == 4000
    assert cfg.snippet_chars == 240
    assert cfg.max_turns == 6
    assert cfg.max_history_tokens == 1500
    assert cfg.embed_ctx == 512
    assert cfg.embed_batch == 256
    assert cfg.provider == "llama_cpp"


def test_valid_toml_overrides_values(tmp_path):
    path = _write(tmp_path, """
[quality]
top_k = 9
nms_iou = 0.35
snippet_chars = 300

[runtime]
n_threads = 4
kv_q8 = false

[models]
provider = "llama_cpp"
""")
    cfg = Config.load(path)
    assert cfg.top_k == 9
    assert cfg.nms_iou == pytest.approx(0.35)
    assert cfg.snippet_chars == 300
    assert cfg.n_threads == 4
    assert cfg.kv_q8 is False


def test_unknown_key_is_rejected_with_location(tmp_path):
    path = _write(tmp_path, "[quality]\ntop_k = 5\nmystery_knob = 1\n")
    with pytest.raises(ConfigError) as err:
        Config.load(path)
    msg = str(err.value)
    assert "[quality] mystery_knob: unknown option" in msg
    assert str(path) in msg


def test_wrong_types_are_rejected(tmp_path):
    path = _write(tmp_path, """
[runtime]
n_threads = "many"
kv_q8 = "maybe"

[quality]
nms_iou = "high"
""")
    with pytest.raises(ConfigError) as err:
        Config.load(path)
    msg = str(err.value)
    assert "n_threads" in msg and "expected an integer" in msg
    assert "kv_q8" in msg and "expected a boolean" in msg
    assert "nms_iou" in msg and "expected a number" in msg


def test_out_of_range_and_choice_errors(tmp_path):
    path = _write(tmp_path, """
[runtime]
n_threads = 9999
tier = "9"
[quality]
top_k = 0
nms_iou = 1.5
""")
    with pytest.raises(ConfigError) as err:
        Config.load(path)
    msg = str(err.value)
    assert "n_threads: 9999 is outside" in msg
    assert "top_k: 0 is outside" in msg
    assert "nms_iou: 1.5 is outside" in msg
    assert "tier: '9' must be one of" in msg


def test_malformed_toml_raises_clear_error(tmp_path):
    path = _write(tmp_path, "[quality\ntop_k = 5\n")
    with pytest.raises(ConfigError) as err:
        Config.load(path)
    assert "malformed TOML" in str(err.value)


def test_save_refuses_invalid_config(tmp_path):
    cfg = Config(path=tmp_path / "pagex.toml", base=tmp_path)
    cfg.top_k = 0
    with pytest.raises(ConfigError):
        cfg.save()
    assert not (tmp_path / "pagex.toml").exists()


def test_save_roundtrip(tmp_path):
    path = tmp_path / "pagex.toml"
    cfg = Config(path=path, base=tmp_path)
    cfg.top_k = 7
    cfg.provider = "llama_cpp"
    saved = cfg.save()
    assert saved == path
    again = Config.load(path)
    assert again.top_k == 7
