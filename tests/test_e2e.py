from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from qupai.config import load_config
from qupai.pipeline import run

SR = 44100


def _write_song(path: Path):
    # 3 句 × 3 字，每字 0.35s，句间 0.1s 静音
    pieces = []
    for line in range(3):
        for i in range(3):
            t = np.arange(int(0.35 * SR)) / SR
            f = 220.0 + 20 * i + 10 * line
            pieces.append(0.25 * np.sin(2 * np.pi * f * t))
        pieces.append(np.zeros(int(0.1 * SR)))
    x = np.concatenate(pieces).astype(np.float32)
    sf.write(path, x, SR, subtype="PCM_24")


def test_full_pipeline_with_fake_backends(tmp_path):
    song = tmp_path / "song.wav"
    _write_song(song)
    (tmp_path / "lyrics.txt").write_text("1|一二三\n2|四五六\n3|七八九\n", encoding="utf-8")
    (tmp_path / "new.txt").write_text("2|你好吗\n", encoding="utf-8")
    (tmp_path / "ref.wav").write_text("ref", encoding="utf-8")

    cfg_data = {
        "input": {"song": str(song), "lyrics": str(tmp_path / "lyrics.txt"),
                  "new_lyrics": str(tmp_path / "new.txt"),
                  "reference_voice": str(tmp_path / "ref.wav")},
        "work_dir": str(tmp_path / "work"),
        "sr": 44100,
        "params": {"p1": {"allow_vocals_as_dry": True},
                   "p6": {"mix_ratio": 0.0}},
        "backends": {
            "separate": {"backend": "python", "module": "tests.fake_backends:separate"},
            "align": {"backend": "builtin"},
            "f0": {"backend": "builtin"},
            "tts": {"backend": "python", "module": "tests.fake_backends:tts"},
            "svc": {"backend": "python", "module": "tests.fake_backends:svc",
                    "supports_external_f0": True},
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data, allow_unicode=True), encoding="utf-8")
    cfg = load_config(cfg_path)
    run(cfg, all_stages=True, force=True)

    work = tmp_path / "work"
    for name in ("instrumental.wav", "vocals.wav", "vocals_dry.wav", "slots.json",
                 "slots_new.json", "review.json", "tts_dry.wav", "aligned_dry.wav",
                 "vocals_new.wav", "final.wav", "ab_compare.wav"):
        assert (work / name).exists(), name
    data, sr = sf.read(work / "final.wav")
    assert sr == 44100
    assert len(data) == len(sf.read(work / "instrumental.wav")[0])
    assert np.max(np.abs(data)) < 1.0

    # A3：字长统计必须取自最终 slots.json，而不是 coarse 中间态
    import json

    slots = json.loads((work / "slots.json").read_text(encoding="utf-8"))
    cd = json.loads((work / "char_durations.json").read_text(encoding="utf-8"))
    durs = np.asarray([s["end"] - s["start"] for s in slots])
    assert cd["count"] == len(slots)
    assert abs(cd["cv"] - round(float(np.std(durs) / np.mean(durs)), 4)) < 1e-4
    assert "monotonic_corrections" in cd
    assert cd["mode"] in ("energy", "uniform", "exact_override")

    # A1：边界产物必须是可审计的实测记录，不能再把名义值抄成 realized_*
    boundaries = json.loads((work / "align_boundaries.json").read_text(encoding="utf-8"))
    assert boundaries
    for b in boundaries:
        assert "onset_error_ms" in b and "realized_start" in b
        assert "onset_measurable" in b
        assert "error_ms" in b and abs(b["error_ms"] - abs(b["cut_shift_ms"])) < 1e-6
        if b["onset_measurable"]:
            assert b["realized_start"] is not None and b["onset_error_ms"] is not None
        else:
            # 不可测时如实标 None，不伪装成实测值
            assert b["realized_start"] is None and b["onset_error_ms"] is None
