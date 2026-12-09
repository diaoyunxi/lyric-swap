"""通用质量保障自检：不依赖任何模型权重，也不针对任何具体歌曲。

覆盖上一轮真实歌曲实跑暴露的失真：前奏吃字、整段一致倍频、
按字数造嗡嗡声、复制冒充 SVC、无权重兜底被当成品。
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from qupai.adapters.builtin import (BuiltinF0Adapter, BuiltinSeparateAdapter)
from qupai.utils.align import (align_chars_in_regions, detect_vocal_regions,
                               load_char_timestamps_override,
                               load_vocal_regions_override)
from qupai.utils.log import QupaiError
from qupai.utils.quality import (build_quality_report, check_svc_acoustic_change,
                                 check_tts_dry_content)

SR = 44100


def _tone(freq: float, dur: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def _fake_cfg(backends: dict | None = None, extra: dict | None = None,
              source: Path | None = None):
    data = {"backends": backends or {}}
    if extra:
        data.update(extra)

    def get(key, default=None):
        cur = data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, source=source or Path("."))


# ---------------------------------------------------------------- VAD / 时间轴

def test_vad_skips_long_silence_and_regions_do_not_eat_chars():
    """2s 前奏 + 有声 + 1.5s 间奏 + 有声：前奏/间奏不占字时间。"""
    audio = np.concatenate([
        np.zeros(int(2.0 * SR)), _tone(220, 3.0),
        np.zeros(int(1.5 * SR)), _tone(330, 3.0),
    ])
    regions = detect_vocal_regions(audio, SR)
    assert len(regions) >= 2, regions
    assert regions[0][0] >= 1.8, f"前奏静音被算成人声：{regions}"
    total = sum(b - a for a, b in regions)
    assert total < 7.0, f"长静音被塞进活跃段：{regions}"

    chars = list("春风又绿江南岸畔")
    out = align_chars_in_regions(audio, chars, SR, regions)
    assert len(out) == len(chars)
    assert all(x["start"] < x["end"] for x in out)
    assert min(x["start"] for x in out) >= 1.7, "仍有字落在前奏静音里"
    assert all(out[i]["end"] <= out[i + 1]["start"] + 1e-6
               for i in range(len(out) - 1)), "字边界非单调"


def test_vocal_regions_override_validation(tmp_path):
    p = tmp_path / "regions.json"
    p.write_text(json.dumps([[24.0, 48.5], [62.0, 90.0]]), encoding="utf-8")
    cfg = _fake_cfg(extra={"input": {"vocal_regions": str(p)}}, source=tmp_path / "cfg.yaml")
    assert load_vocal_regions_override(cfg, 180.0) == [(24.0, 48.5), (62.0, 90.0)]

    p.write_text(json.dumps([[30.0, 10.0]]), encoding="utf-8")
    with pytest.raises(QupaiError) as e:
        load_vocal_regions_override(cfg, 180.0)
    assert "非法" in str(e.value) and "start < end" in (e.value.hint or "")

    p.write_text("not json", encoding="utf-8")
    with pytest.raises(QupaiError) as e2:
        load_vocal_regions_override(cfg, 180.0)
    assert "JSON" in str(e2.value)


# ---------------------------------------------------------------- f0 倍频

def test_octave_suppress_recovers_fundamental_from_half_period():
    """直接对自相关曲线选基频：确定性覆盖「整段一致倍频」这一根因。

    ac[100]=0.60（argmax 落在半个真周期）、ac[200]=0.95（真周期）、
    ac[400]=0.94（纯周期信号在 2T 处 ac 近似相等，不应被误降）。
    """
    ac = np.zeros(900)
    ac[100], ac[200], ac[400] = 0.60, 0.95, 0.94
    lag_on, c_on = BuiltinF0Adapter._pick_fundamental_lag(ac, 100, 800, True)
    lag_off, _ = BuiltinF0Adapter._pick_fundamental_lag(ac, 100, 800, False)
    assert lag_on == 200 and c_on > 0.9, "半周期误选应回落到真周期"
    assert lag_off == 100, "关闭抑制应保留 argmax"

    # 正确基频（lag=200）不能被误降到低八度 400
    lag_keep, _ = BuiltinF0Adapter._pick_fundamental_lag(ac, 200, 800, True)
    assert lag_keep == 200

    # 端到端：纯 220Hz 正弦不应被折半成 110Hz
    x = _tone(220, 0.6)
    f, c = BuiltinF0Adapter._autocorr_f0(x, SR, 0.01, octave_suppress=True)
    voiced = f[c > 0.5]
    assert voiced.size > 10
    assert 200 <= float(np.median(voiced)) <= 245


# ---------------------------------------------------------------- P4 / P6 假成功

def test_tts_content_flags_silence_and_identical_segments():
    chars = [{"start": i * 0.2, "end": (i + 1) * 0.2} for i in range(4)]
    silent = np.zeros(int(0.8 * SR))
    r = check_tts_dry_content([(1, chars, silent)], SR)
    assert r["ok"] is False
    assert any("全静音" in f for f in r["flags"])

    clone = np.tile(_tone(300, 0.2), 4)
    r2 = check_tts_dry_content([(1, chars, clone)], SR)
    assert r2["ok"] is False
    assert any("雷同" in f or "嗡嗡声" in f for f in r2["flags"]), r2["flags"]

    varied = np.concatenate([_tone(220 + 180 * i, 0.2) for i in range(4)])
    r3 = check_tts_dry_content([(1, chars, varied)], SR)
    assert r3["ok"] is True, r3["flags"]


def test_svc_passthrough_detected():
    seg = _tone(300, 1.0)
    aligned = np.concatenate([np.zeros(SR), seg, np.zeros(SR)])
    same = aligned.copy()
    r = check_svc_acoustic_change(aligned, same, [(1.0, 2.0)], SR)
    assert r["passthrough"] is True
    assert r["identical_ratio"] > 0.98

    changed = aligned.copy()
    changed[SR:2 * SR] = _tone(470, 1.0) * 0.6
    r2 = check_svc_acoustic_change(aligned, changed, [(1.0, 2.0)], SR)
    assert r2["passthrough"] is False
    assert r2["changed"] is True


# ---------------------------------------------------------------- 内置分离 / 体检

def test_builtin_separate_writes_quality_note(tmp_path):
    v = _tone(220, 2.0, 0.4)
    s = _tone(95, 2.0, 0.3)
    stereo = np.stack([v + s, v - s], axis=1)
    src = tmp_path / "song.wav"
    sf.write(str(src), stereo, SR, subtype="PCM_24")
    work = tmp_path / "work"
    work.mkdir()
    cfg = _fake_cfg(backends={"separate": {"backend": "builtin"}})
    ad = BuiltinSeparateAdapter(cfg, "separate", work)
    out = ad.run({"src": str(src),
                  "instrumental": str(work / "instrumental.wav"),
                  "vocals": str(work / "vocals.wav")}, {})
    a, b = sf.read(out["instrumental"]), sf.read(out["vocals"])
    assert len(a[0]) == len(b[0]) == len(stereo)
    note = json.loads((work / "separation_quality.json").read_text(encoding="utf-8"))
    assert "warning" in note and "两轨互相泄漏" in note["warning"]
    assert "inst_voc_correlation" in note


def test_energy_mode_gives_varying_char_durations_but_keeps_contract():
    """段内能量衰减（模拟拖长音）时字长不该全相等；uniform 仍可做 A/B。

    还要保证：单调、总和守恒、每字完整落在活跃段内。
    """
    n = int(3.0 * SR)
    t = np.arange(n) / SR
    env = np.where(t < 1.2, 1.0, np.clip(1.0 - (t - 1.2) / 1.8, 0.08, 1.0))
    audio = (0.5 * env * np.sin(2 * np.pi * 220 * t)).astype(np.float64)
    regions = [(0.0, 3.0)]
    chars = list("春风又绿江南岸畔")

    e = align_chars_in_regions(audio, chars, SR, regions, mode="energy",
                               min_ratio=0.45, max_ratio=2.2)
    u = align_chars_in_regions(audio, chars, SR, regions, mode="uniform")
    de = np.array([x["end"] - x["start"] for x in e])
    du = np.array([x["end"] - x["start"] for x in u])
    assert len(e) == len(u) == len(chars)
    assert float(np.std(de)) > 0.02, f"energy 模式字长仍几乎全相等：{de}"
    assert float(np.std(du)) < 0.02, f"uniform 应近似等分：{du}"
    assert all(x["start"] < x["end"] for x in e)
    assert all(e[i]["end"] <= e[i + 1]["start"] + 1e-6 for i in range(len(e) - 1))
    assert abs(float(np.sum(de)) - 3.0) < 0.02
    assert min(x["start"] for x in e) >= 0.0 and max(x["end"] for x in e) <= 3.01


def test_char_timestamps_override_validation(tmp_path):
    p = tmp_path / "chars.json"
    p.write_text(json.dumps({"chars": [
        {"char": "春", "start": 1.0, "end": 1.45},
        {"char": "风", "start": 1.45, "end": 2.30},
    ]}), encoding="utf-8")
    cfg = _fake_cfg(extra={"input": {"char_timestamps": str(p)}},
                    source=tmp_path / "cfg.yaml")
    got = load_char_timestamps_override(cfg, 2, 10.0)
    durs = [round(g["end"] - g["start"], 4) for g in got]
    assert durs == [0.45, 0.85], durs

    with pytest.raises(QupaiError) as e1:
        load_char_timestamps_override(cfg, 3, 10.0)
    assert "数量必须严格相等" in (e1.value.hint or "")

    p.write_text(json.dumps([[1.0, 2.0], [1.5, 2.5]]), encoding="utf-8")
    with pytest.raises(QupaiError) as e2:
        load_char_timestamps_override(cfg, 2, 10.0)
    assert "倒退/重叠" in str(e2.value)

    p.write_text("oops", encoding="utf-8")
    with pytest.raises(QupaiError) as e3:
        load_char_timestamps_override(cfg, 2, 10.0)
    assert "JSON" in str(e3.value)


def test_tts_duration_hint_is_not_mistaken_for_pitch():
    """逐字时长是「时长」不是音高：不得被 TTS 禁令误拦。"""
    from qupai.config_constraints import _check_tts

    resolved = {"backends.tts.command":
                "python tts.py --out {out_wav} --durations {char_durations_json}"}
    flat = {"backends.tts.params.char_durations_s": "[0.3, 0.5]"}
    problems: list[str] = []
    _check_tts(resolved, flat, problems)
    assert problems == [], problems

    resolved2 = {"backends.tts.command": "python tts.py --out {out_wav} --pitch {pitch}"}
    problems2: list[str] = []
    _check_tts(resolved2, {}, problems2)
    assert problems2 and "音高" in problems2[0]


def test_quality_report_marks_weightless_as_demo_only(tmp_path):
    backends = {k: {"backend": "builtin"} for k in ("separate", "align", "f0")}
    backends["tts"] = {"backend": "command"}
    backends["svc"] = {"backend": "python"}
    (tmp_path / "svc_effect_check.json").write_text(
        json.dumps({"passthrough": True, "ok": False}), encoding="utf-8")
    rep = build_quality_report(_fake_cfg(backends=backends), tmp_path)
    assert rep["verdict"] == "demo_only"
    assert set(rep["weightless_backends"]) == {"separate", "align", "f0"}
    assert "svc_passthrough" in rep["blocking"]
    assert rep["stages"]["align"]["fix"]
    assert "逐格" in rep["recommendation"]
