"""C 组修复的防回归测试：上游输出契约、产物结构契约、错误处理与 f0 帧对齐。

A 组修「自检能不能信」，B 组修「配置说了算不算」，C 组修
「上游交回脏数据 / 没写产物时，框架会不会静默放行」。
全部零权重、自包含，不依赖真实模型或外部音频素材。
"""
from __future__ import annotations

import json
import re
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

import qupai.p4_tts as p4_tts
import qupai.p5_align as p5_align
import qupai.p6_svc as p6_svc
import qupai.p7_mix as p7_mix
from qupai import lyric_edit
from qupai.adapters.python_mod import PythonAdapter
from qupai.config import load_config
from qupai.p3_lyrics import apply_new_lyrics
from qupai.runtime import Context
from qupai.utils.align import validate_tts_char_timestamps
from qupai.utils.log import AdapterError, QupaiError, get_logger
from qupai.utils.schema import require_changed_lines
from qupai.utils.text import tokenize
from tests.helpers import make_slots, tone

SR = 44100


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _cfg(work: Path, data: dict | None = None):
    values = {"sr": SR, "backends": {}, "params": {}}
    values.update(data or {})

    def get(key, default=None):
        cur = values
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, work_dir=work, source=work / "cfg.yaml")


def _ctx(work: Path, cfg) -> Context:
    return Context(cfg=cfg, work=work, logger=get_logger("test_group_c"))


def _wave(dur: float = 1.0, amp: float = 0.2) -> np.ndarray:
    return np.asarray(tone(220.0, dur, amp=amp), dtype=np.float32)


# ---------------------------------------------------------------- C1 上游输出契约

def test_python_adapter_enforces_expected_outputs(tmp_path):
    """python 后端退出码 0 但没写产物：必须在 adapter.run 里就拦下。"""
    cfg = _cfg(tmp_path, {"backends": {"demo": {
        "backend": "python", "module": "tests.fake_backends:lyric_edit_no_output"}}})
    adapter = PythonAdapter(cfg, "demo", tmp_path)
    dst = tmp_path / "never.wav"
    with pytest.raises(AdapterError) as exc:
        adapter.run({"dst": str(dst), "src": str(tmp_path / "in.wav")},
                    {"expected_outputs": ["dst"]})
    assert "没有生成预期产物" in str(exc.value)
    assert "dst" in str(exc.value)


def test_expected_outputs_not_gated_by_command_adapter():
    """必须落盘的阶段不能再把 expected_outputs 只给 command 后端。"""
    root = Path(__file__).resolve().parents[1]
    for name in ("p1_separate.py", "p4_tts.py", "p6_svc.py",
                 "p7_mix.py", "lyric_edit.py"):
        text = (root / "qupai" / name).read_text(encoding="utf-8")
        assert "expected_outputs" in text, name
        assert 'expected_outputs"]} if isinstance(' not in text, name
        assert not re.search(r'expected_outputs"\]\s*=\s*\["dst"\]\}\s*if\s+isinstance',
                             text), name


def test_p2_inline_return_exception_is_documented():
    """align/f0 的 python 后端允许内联返回：这两处保留条件式，且写明原因。"""
    root = Path(__file__).resolve().parents[1]
    text = (root / "qupai" / "p2_slots.py").read_text(encoding="utf-8")
    assert "python 对齐后端允许" in text
    assert "python 后端可直接返回" in text


# ---------------------------------------------------------------- C2 外部混响不再静默失败

class _ReverbStub:
    """模拟上游 reverb 返回成功但没写 dst。"""

    def __init__(self, kind="reverb"):
        self.kind = kind
        self.calls: list[dict] = []

    def describe(self) -> str:
        return "stub:reverb"

    def run(self, inputs, params=None):
        self.calls.append({"inputs": dict(inputs), "params": dict(params or {})})
        return {}


def _p7_inputs(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    _write_json(work / "slots_new.json", make_slots(3, dur=0.3, line=1))
    _write_json(work / "changed_lines.json", [1])
    for name in ("vocals.wav", "vocals_new.wav", "instrumental.wav"):
        sf.write(work / name, _wave(1.0), SR)


def test_p7_external_reverb_missing_output_raises(monkeypatch, tmp_path):
    work = tmp_path / "work"
    _p7_inputs(work)
    cfg = _cfg(work, {"backends": {"reverb": {"backend": "python"}}})
    stub = _ReverbStub()
    monkeypatch.setattr(p7_mix, "build_adapter", lambda c, k, w: stub)
    with pytest.raises(QupaiError) as exc:
        p7_mix.run(_ctx(work, cfg))
    assert "外部混响未生成" in str(exc.value)
    assert "backends.reverb" in (exc.value.hint or "")
    assert stub.calls[0]["params"].get("expected_outputs") == ["dst"]


def _side_config(tmp_path: Path, base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    song = base / "song.wav"
    sf.write(song, _wave(1.0), SR)
    inst = base / "instrumental.wav"
    sf.write(inst, _wave(1.0, 0.1), SR)
    (base / "lyrics.txt").write_text("1|一二三\n", encoding="utf-8")
    (base / "new.txt").write_text("1|四五六\n", encoding="utf-8")
    (base / "ref.wav").write_bytes(b"ref")
    data = {
        "input": {"song": str(song), "lyrics": str(base / "lyrics.txt"),
                  "new_lyrics": str(base / "new.txt"),
                  "reference_voice": str(base / "ref.wav"),
                  "instrumental": str(inst)},
        "work_dir": str(base / "work"), "sr": SR,
        "backends": {
            "lyric_edit": {"backend": "python",
                           "module": "tests.fake_backends:lyric_edit"},
            "reverb": {"backend": "python",
                       "module": "tests.fake_backends:dereverb"},
        },
    }
    p = base / "config.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_lyric_edit_external_reverb_missing_output_raises(monkeypatch, tmp_path):
    """旁路里同一处 `if t_out.exists()` 静默跳过，也必须修掉。"""
    p = _side_config(tmp_path, tmp_path / "case")
    cfg = load_config(p, required_backends=("lyric_edit",))
    work = cfg.work_dir
    work.mkdir(parents=True, exist_ok=True)

    class _EditStub:
        def describe(self):
            return "stub:lyric_edit"

        def run(self, inputs, params=None):
            sf.write(inputs["dst"], _wave(1.0), SR)
            return {"dst": inputs["dst"]}

    reverb_stub = _ReverbStub()

    def fake_build(c, kind, w):
        return _EditStub() if kind == "lyric_edit" else reverb_stub

    monkeypatch.setattr(lyric_edit, "build_adapter", fake_build)
    with pytest.raises(QupaiError) as exc:
        lyric_edit.run(_ctx(work, cfg))
    assert "外部混响未生成" in str(exc.value)
    assert reverb_stub.calls[0]["params"].get("expected_outputs") == ["dst"]


# ---------------------------------------------------------------- C3 产物结构契约

def test_require_changed_lines_rejects_unknown_id():
    grouped = {1: [{"idx": 0}], 2: [{"idx": 1}]}
    require_changed_lines(grouped, [1, 2], "P5")
    with pytest.raises(QupaiError) as exc:
        require_changed_lines(grouped, [1, 999], "P5")
    assert "changed_lines.json" in str(exc.value)
    assert "999" in str(exc.value)
    assert "p3" in (exc.value.hint or "")
    with pytest.raises(QupaiError):
        require_changed_lines({1: []}, [1], "P6")


def _p5_inputs(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    _write_json(work / "slots_new.json", make_slots(3, dur=0.3, line=2, start0=1.0))
    _write_json(work / "review.json", [])
    sf.write(work / "vocals.wav", _wave(3.0), SR)


def test_p5_unknown_changed_line_is_qupai_error(tmp_path):
    work = tmp_path / "work"
    _p5_inputs(work)
    _write_json(work / "changed_lines.json", [999])
    _write_json(work / "tts_manifest.json", {"lines": {}})
    with pytest.raises(QupaiError) as exc:
        p5_align.run(_ctx(work, _cfg(work)))
    assert "changed_lines.json" in str(exc.value)


class _SvcStub:
    def __init__(self):
        self.f0_lengths: list[int] = []
        self.dst_written: list[Path] = []

    def describe(self):
        return "stub:svc"

    def supports_external_f0(self):
        return True

    def set_f0_curve(self, values, hop_s=0.01):
        self.f0_lengths.append(len(values))

    def run(self, inputs, params=None):
        src = sf.read(inputs["src"], always_2d=True, dtype="float32")[0]
        sf.write(inputs["dst"], src, SR)
        self.dst_written.append(Path(inputs["dst"]))
        return {"dst": inputs["dst"]}


def _p6_inputs(work: Path, slots: list[dict], aligned: np.ndarray) -> None:
    work.mkdir(parents=True, exist_ok=True)
    _write_json(work / "slots_new.json", slots)
    _write_json(work / "review.json", [])
    _write_json(work / "changed_lines.json", [1])
    sf.write(work / "aligned_dry.wav", aligned, SR)
    sf.write(work / "vocals.wav", aligned, SR)


def test_p6_unknown_changed_line_is_qupai_error(monkeypatch, tmp_path):
    work = tmp_path / "work"
    _p6_inputs(work, make_slots(2, dur=0.5, line=1), _wave(1.0))
    _write_json(work / "changed_lines.json", [999])
    monkeypatch.setattr(p6_svc, "build_adapter", lambda c, k, w: _SvcStub())
    with pytest.raises(QupaiError) as exc:
        p6_svc.run(_ctx(work, _cfg(work)))
    assert "changed_lines.json" in str(exc.value)


def test_validate_tts_char_timestamps_names_the_source():
    bad = [{"char": "你", "start": 0.0, "end": 0.3},
           {"char": "好", "start": 0.3, "end": 0.6},
           {"char": "吗"}]
    with pytest.raises(QupaiError) as exc:
        validate_tts_char_timestamps(bad, 3, 7, source="TTS adapter")
    assert "TTS adapter" in str(exc.value) or "TTS adapter" in (exc.value.hint or "")


def _bad_char_stubs():
    class TtsStub:
        def describe(self):
            return "stub:tts"

        def run(self, inputs, params=None):
            sf.write(inputs["out_wav"], _wave(0.9), SR)
            return {"chars": [
                {"char": "你", "start": 0.0, "end": 0.3},
                {"char": "好"},                       # 缺 end：脏数据
                {"char": "吗", "start": 0.6, "end": 0.9},
            ], "out_wav": inputs["out_wav"]}

    class AlignStub:
        def describe(self):
            return "stub:align"

        def run(self, inputs, params=None):
            return {"chars": [
                {"char": "你", "start": 0.0, "end": 0.3},
                {"char": "好", "start": 0.3, "end": 0.6},
                {"char": "吗", "start": 0.6, "end": 0.9},
            ]}

    return TtsStub(), AlignStub()


def test_p4_rejects_dirty_tts_timestamps_before_writing_manifest(monkeypatch, tmp_path):
    """脏 chars 不能写进 tts_manifest.json；回退后产物必须是合法的。"""
    work = tmp_path / "work"
    work.mkdir(parents=True)
    _write_json(work / "slots_new.json", make_slots(3, dur=0.3, line=1))
    _write_json(work / "changed_lines.json", [1])
    _write_json(work / "review.json", [])
    sf.write(work / "vocals.wav", _wave(3.0), SR)
    tts_stub, align_stub = _bad_char_stubs()

    def fake_build(c, kind, w):
        return tts_stub if kind == "tts" else align_stub

    monkeypatch.setattr(p4_tts, "build_adapter", fake_build)
    cfg = _cfg(work, {"input": {"reference_voice": str(tmp_path / "missing_ref.wav")}})
    p4_tts.run(_ctx(work, cfg))

    manifest = json.loads((work / "tts_manifest.json").read_text(encoding="utf-8"))
    chars = manifest["lines"]["1"]["chars"]
    assert len(chars) == 3
    assert all("start" in c and "end" in c and c["char"] for c in chars)
    review = json.loads((work / "review.json").read_text(encoding="utf-8"))
    assert any(r["type"] == "tts_char_ts_rejected" for r in review)


# ---------------------------------------------------------------- C4 只改拼音也是改词

def test_tokenize_marks_explicit_pinyin():
    toks = tokenize("重(zhong4)要")
    assert toks[0]["char"] == "重" and toks[0]["pinyin"] == "zhong4"
    assert toks[0]["pinyin_explicit"] is True
    assert toks[1]["pinyin_explicit"] is False
    over = tokenize("重要", {"重": "chong2"})
    assert over[0]["pinyin"] == "chong2" and over[0]["pinyin_explicit"] is True


def test_p3_inline_pinyin_only_change_is_detected():
    """只改读音也要进 changed_lines，否则下游完全不重合成，新读音静默失效。"""
    slots = make_slots(3, line=2)  # 全是「啊」/ pinyin "a1"
    res = apply_new_lyrics(slots, "2|啊(a3)啊啊")
    assert res["changed_lines"] == [2]
    assert res["slots_new"][0]["pinyin"] == "a3"
    # 同字、无显式拼音：保留槽位原值，不被自动拼音覆盖
    assert res["slots_new"][1]["pinyin"] == "a1"
    assert res["slots_new"][2]["pinyin"] == "a1"


def test_p3_auto_pinyin_does_not_overwrite_manual_annotation():
    slots = make_slots(3, line=2)
    slots[0]["pinyin"] = "XX9"      # 人工标注
    res = apply_new_lyrics(slots, "2|啊好吗")   # 第一个字没换、后两个换
    assert res["changed_lines"] == [2]
    assert res["slots_new"][0]["pinyin"] == "XX9"
    assert res["slots_new"][0]["char"] == "啊"


def test_p3_explicit_override_updates_pinyin():
    slots = make_slots(3, line=2)
    res = apply_new_lyrics(slots, "2|啊啊啊", pinyin_overrides={"啊": "A5"})
    assert res["slots_new"][0]["pinyin"] == "A5"


def test_p3_no_longer_rewrites_f0_suspect_with_noop():
    """旧实现有一行 `slot["f0_suspect"] = bool(slot.get(...))` 自赋值，属死代码。"""
    root = Path(__file__).resolve().parents[1]
    text = (root / "qupai" / "p3_lyrics.py").read_text(encoding="utf-8")
    assert 'slot["f0_suspect"] = bool(slot.get' not in text


# ---------------------------------------------------------------- C5 f0 曲线逐帧契约

def _run_p6_with(monkeypatch, work: Path, slots, aligned, *, split=None):
    stub = _SvcStub()
    monkeypatch.setattr(p6_svc, "build_adapter", lambda c, k, w: stub)
    if split is not None:
        monkeypatch.setattr(p6_svc, "_split_span", lambda a, s, x, y, m: split)
    _p6_inputs(work, slots, aligned)
    res = p6_svc.run(_ctx(work, _cfg(work)))
    return res, stub


def test_p6_f0_curve_is_padded_and_audited(monkeypatch, tmp_path):
    """槽位尾超出音频时，曲线不能静默截断：补齐、计数、写 review。"""
    work = tmp_path / "work"
    slots = make_slots(2, dur=0.5, line=1)
    slots[-1]["end"] = 1.4          # 音频只有 1.0s → 曲线缺 40 帧
    res, stub = _run_p6_with(monkeypatch, work, slots, _wave(1.0))
    assert stub.f0_lengths == [140], stub.f0_lengths
    c = res["f0_curve_contract"]
    assert c["expected_frames"] == 140
    assert c["from_curve_frames"] == 100
    assert c["padded_frames"] == 40
    review = json.loads((work / "review.json").read_text(encoding="utf-8"))
    assert any(r["type"] == "f0_curve_padded" for r in review)


def test_p6_f0_start_beyond_curve_raises_clear_error(monkeypatch, tmp_path):
    """分片起点超出整曲帧数：明确报配置错误，不再被静音跳过掩盖。"""
    work = tmp_path / "work"
    slots = make_slots(1, dur=0.4, line=1, start0=1.2)
    monkeypatch.setattr(p6_svc, "build_adapter", lambda c, k, w: _SvcStub())
    _p6_inputs(work, slots, _wave(1.0))
    with pytest.raises(QupaiError) as exc:
        p6_svc.run(_ctx(work, _cfg(work)))
    assert "超出整曲帧数" in str(exc.value)


def test_p6_silent_chunk_is_counted_not_silently_dropped(monkeypatch, tmp_path):
    """空/近静音分片仍要计数并写 review，不能一个 continue 无声无息丢掉。"""
    work = tmp_path / "work"
    slots = make_slots(2, dur=0.5, line=1)
    aligned = np.concatenate([_wave(0.5), np.zeros(int(0.5 * SR), dtype=np.float32)])
    res, stub = _run_p6_with(monkeypatch, work, slots, aligned,
                             split=[(0.0, 0.5), (0.5, 1.0)])
    assert stub.f0_lengths == [50]
    assert res["f0_curve_contract"]["skipped_silent_chunks"] == 1
    review = json.loads((work / "review.json").read_text(encoding="utf-8"))
    assert any(r["type"] == "svc_silent_chunk" for r in review)


def test_p6_normal_curve_has_no_padding(monkeypatch, tmp_path):
    work = tmp_path / "work"
    slots = make_slots(2, dur=0.5, line=1)
    res, stub = _run_p6_with(monkeypatch, work, slots, _wave(1.0))
    assert res["f0_curve_contract"]["padded_frames"] == 0
    assert res["f0_curve_contract"]["skipped_silent_chunks"] == 0
    assert stub.f0_lengths == [100]
