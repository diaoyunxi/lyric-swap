from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lyric_swap.config import ConfigError, load_config, validate_config
from lyric_swap.utils.schema import (SlotFormatError, assert_slot_count,
                                     validate_new_slots, validate_slots)
from tests.helpers import make_slots


def test_slots_valid_and_monotonic():
    slots = make_slots(5)
    assert validate_slots(slots) == slots
    for a, b in zip(slots, slots[1:]):
        assert a["start"] < a["end"]
        assert a["end"] <= b["start"]


def test_slots_reject_bad_time():
    slots = make_slots(3)
    slots[1]["end"] = slots[1]["start"]
    with pytest.raises(SlotFormatError) as exc:
        validate_slots(slots)
    assert "start" in str(exc.value)


def test_slots_reject_non_monotonic():
    slots = make_slots(3)
    slots[2]["start"] = slots[0]["start"]
    with pytest.raises(SlotFormatError):
        validate_slots(slots)


def test_slot_count_mismatch_mentions_both_counts():
    with pytest.raises(SlotFormatError) as exc:
        assert_slot_count(3, 7, 6, "新的词")
    msg = str(exc.value)
    assert "第 3 句" in msg and "7" in msg and "6" in msg


def test_new_slots_must_keep_timing():
    a = make_slots(2)
    b = make_slots(2)
    b[0]["start"] += 0.01
    with pytest.raises(SlotFormatError):
        validate_new_slots(a, b)


def _base_cfg(tmp_path: Path):
    song = tmp_path / "song.wav"
    lyr = tmp_path / "lyrics.txt"
    new = tmp_path / "new.txt"
    ref = tmp_path / "ref.wav"
    for p in (song, lyr, new, ref):
        p.write_bytes(b"x")
    return {
        "input": {"song": str(song), "lyrics": str(lyr), "new_lyrics": str(new),
                  "reference_voice": str(ref)},
        "work_dir": "work",
        "sr": 44100,
        "backends": {
            "separate": {"backend": "command", "command": "sep --src {src} --dst {instrumental}"},
            "align": {"backend": "builtin"},
            "f0": {"backend": "builtin"},
            "tts": {"backend": "command", "command": "tts --out {out_wav}"},
            "svc": {"backend": "command", "command": "svc --src {src} --dst {dst} --f0 {f0}",
                    "supports_external_f0": True},
        },
    }


def test_config_valid(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(_base_cfg(tmp_path), allow_unicode=True), encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.get("sr") == 44100
    assert cfg.work_dir.exists()


def test_config_missing_file_reports_path(tmp_path):
    data = _base_cfg(tmp_path)
    data["input"]["song"] = str(tmp_path / "nope.wav")
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(cfg_path)
    assert "不存在" in str(exc.value)


def test_config_type_error_readable(tmp_path):
    data = _base_cfg(tmp_path)
    data["sr"] = "forty-four-one"
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(cfg_path)
    assert "sr" in str(exc.value) and "整数" in str(exc.value)


def test_config_missing_required_key(tmp_path):
    data = _base_cfg(tmp_path)
    del data["backends"]["svc"]
    with pytest.raises(ConfigError) as exc:
        validate_config(data, base_dir=tmp_path, check_paths=False)
    assert "backends.svc.backend" in str(exc.value)
