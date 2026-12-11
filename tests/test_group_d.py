"""D 组修复的防回归测试：复用一致性、SVC 有效性的诚实边界。

A 组修「自检能不能信」，B 组修「配置说了算不算」，C 组修「上游脏数据会不会静默放行」，
D 组修「换了歌词/参数却 --skip 复用旧产物」以及「P6 跑通了但成品仍是念白」的观测边界。
全部零权重、自包含，不依赖真实模型或外部音频素材。
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import qupai.p6_svc as p6_svc
import qupai.pipeline as pipeline
from qupai.runtime import Context
from qupai.utils.fingerprint import (STAGE_DEPS, config_fingerprint,
                                     stage_fingerprint)
from qupai.utils.log import get_logger
from qupai.utils.quality import build_quality_report, format_quality_report
from qupai.utils.reuse import validate_stage_artifacts
from tests.helpers import make_slots, tone

SR = 44100


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _cfg(tmp_path: Path, *, new_lyrics: Path | None = None,
         mix_ratio: float = 0.0, log_level: str = "INFO"):
    """最小 cfg：get() 按点分键查嵌套 dict。"""
    if new_lyrics is None:
        new_lyrics = tmp_path / "new.txt"
        new_lyrics.write_text("2|你好吗\n", encoding="utf-8")
    song = tmp_path / "song.wav"
    sf.write(song, tone(220.0, 1.0, amp=0.2), SR)
    data = {
        "sr": SR,
        "log_level": log_level,
        "input": {"song": str(song), "new_lyrics": str(new_lyrics),
                  "reference_voice": str(tmp_path / "ref.wav")},
        "params": {"p6": {"mix_ratio": mix_ratio}, "p3": {}, "p4": {},
                   "p5": {}, "p7": {}, "f0": {}, "p2": {}, "p1": {}, "tui": {}},
        "backends": {"svc": {"backend": "python"}, "tts": {"backend": "python"},
                     "align": {"backend": "builtin"}, "f0": {"backend": "builtin"},
                     "separate": {"backend": "builtin"}},
    }

    def get(key, default=None):
        cur = data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, source=tmp_path / "cfg.yaml",
                                 work_dir=tmp_path / "work")


def _ctx(work: Path, cfg) -> Context:
    return Context(cfg=cfg, work=work, logger=get_logger("test_group_d"))


def _seed_work(work: Path) -> None:
    """造一套最小的上游产物，让指纹的文件部分可读。"""
    work.mkdir(parents=True, exist_ok=True)
    w = tone(220.0, 1.0, amp=0.2)
    for name in ("vocals.wav", "vocals_dry.wav", "instrumental.wav",
                 "tts_dry.wav", "aligned_dry.wav", "aligned_dry.p5.wav",
                 "vocals_new.wav", "final.wav", "ab_compare.wav"):
        sf.write(work / name, w, SR)
    _write_json(work / "slots.json", make_slots(3, line=2))
    _write_json(work / "slots_new.json", make_slots(3, line=2))
    _write_json(work / "changed_lines.json", [2])
    _write_json(work / "tts_manifest.json", {"lines": {}})


# ---------------------------------------------------------------- D1/D2 指纹

def test_fingerprint_is_stable_for_same_inputs(tmp_path):
    cfg = _cfg(tmp_path)
    work = tmp_path / "work"
    _seed_work(work)
    assert stage_fingerprint("p3", cfg, work) == stage_fingerprint("p3", cfg, work)
    assert config_fingerprint(cfg) == config_fingerprint(cfg)


def test_fingerprint_changes_only_for_relevant_stage(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    cfg = _cfg(tmp_path)
    base = {s: stage_fingerprint(s, cfg, work) for s in STAGE_DEPS}

    later = tmp_path / "new2.txt"
    later.write_text("2|完全不同的新词\n", encoding="utf-8")
    cfg2 = _cfg(tmp_path, new_lyrics=later)
    changed = {s for s in STAGE_DEPS if stage_fingerprint(s, cfg2, work) != base[s]}
    assert "p3" in changed
    assert "p1" not in changed       # 换歌词不该让分离阶段重跑
    assert "p2" not in changed       # 也不该让槽位/时间轴重跑


def test_fingerprint_catches_parameter_change(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    a = stage_fingerprint("p6", _cfg(tmp_path, mix_ratio=0.0), work)
    b = stage_fingerprint("p6", _cfg(tmp_path, mix_ratio=0.3), work)
    assert a != b
    assert config_fingerprint(_cfg(tmp_path, mix_ratio=0.0)) != \
           config_fingerprint(_cfg(tmp_path, mix_ratio=0.3))


def test_fingerprint_ignores_irrelevant_config(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    a = _cfg(tmp_path, log_level="INFO")
    b = _cfg(tmp_path, log_level="DEBUG")
    assert config_fingerprint(a) == config_fingerprint(b)
    assert all(stage_fingerprint(s, a, work) == stage_fingerprint(s, b, work)
               for s in STAGE_DEPS)


def test_fingerprint_tracks_upstream_content(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    cfg = _cfg(tmp_path)
    before = {s: stage_fingerprint(s, cfg, work) for s in ("p5", "p6", "p7")}
    sf.write(work / "tts_dry.wav", tone(330.0, 1.0, amp=0.3), SR)
    after = {s: stage_fingerprint(s, cfg, work) for s in ("p5", "p6", "p7")}
    assert before["p5"] != after["p5"]   # p5 直接吃 tts_dry.wav
    # p6 依赖 aligned_dry.wav、p7 依赖 vocals_new.wav，都不直接吃 tts_dry：
    # 白名单按阶段声明，避免上游一变就全链路无谓重跑。
    assert before["p6"] == after["p6"]
    assert before["p7"] == after["p7"]


# ---------------------------------------------------------------- D1 --skip 行为

def _pipeline_cfg(tmp_path):
    return _cfg(tmp_path)


def test_skip_allows_legacy_state_without_fingerprint(monkeypatch, tmp_path):
    """向后兼容：旧 state 没指纹时不强制全量重跑，本次运行后补齐。"""
    work = tmp_path / "work"
    work.mkdir()
    _write_json(work / "state.json", {"stages": {"p3": {"status": "done"}}})
    monkeypatch.setattr(pipeline, "validate_stage_artifacts", lambda *a, **k: [])
    seen: list[bool] = []
    monkeypatch.setattr(pipeline, "run_one",
                        lambda cfg, name, skip=False, force=False: (
                            seen.append(skip), {"ok": True})[1])
    cfg = _pipeline_cfg(tmp_path)
    cfg.work_dir = work
    pipeline.run(cfg, stage="p3", skip=True)
    assert seen == [True]
    st = json.loads((work / "state.json").read_text(encoding="utf-8"))
    assert st["stages"]["p3"]["inputs_fingerprint"]
    assert st["config_fingerprint"] == config_fingerprint(cfg)


def test_skip_rejects_stale_fingerprint(monkeypatch, tmp_path):
    """改了配置后 --skip 不能再静默复用：必须自动重跑该阶段。"""
    work = tmp_path / "work"
    _seed_work(work)
    cfg = _pipeline_cfg(tmp_path)
    cfg.work_dir = work
    fp = stage_fingerprint("p3", cfg, work)
    _write_json(work / "state.json",
                {"stages": {"p3": {"status": "done", "inputs_fingerprint": fp}}})

    later = tmp_path / "new2.txt"
    later.write_text("2|另一套新词\n", encoding="utf-8")
    cfg2 = _cfg(tmp_path, new_lyrics=later)
    cfg2.work_dir = work

    monkeypatch.setattr(pipeline, "validate_stage_artifacts", lambda *a, **k: [])
    seen: list[bool] = []
    monkeypatch.setattr(pipeline, "run_one",
                        lambda c, name, skip=False, force=False: (
                            seen.append(skip), {"ok": True})[1])
    pipeline.run(cfg2, stage="p3", skip=True)
    assert seen == [False], "配置变了必须重跑，不能 skip"
    log = (work / "log.jsonl").read_text(encoding="utf-8")
    assert "reuse_fingerprint_mismatch" in log


def test_skip_keeps_matching_fingerprint(monkeypatch, tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    cfg = _pipeline_cfg(tmp_path)
    cfg.work_dir = work
    fp = stage_fingerprint("p6", cfg, work)
    _write_json(work / "state.json",
                {"stages": {"p6": {"status": "done", "inputs_fingerprint": fp}}})
    monkeypatch.setattr(pipeline, "validate_stage_artifacts", lambda *a, **k: [])
    seen: list[bool] = []
    monkeypatch.setattr(pipeline, "run_one",
                        lambda c, name, skip=False, force=False: (
                            seen.append(skip), {"skipped": True})[1])
    pipeline.run(cfg, stage="p6", skip=True)
    assert seen == [True]


# ---------------------------------------------------------------- D3 复用不掩盖念白

def _p6_artifacts(work: Path, effect: dict, usage: dict | None = None) -> None:
    work.mkdir(parents=True, exist_ok=True)
    sf.write(work / "vocals_new.wav", tone(220.0, 1.0, amp=0.2), SR)
    _write_json(work / "svc_effect_check.json", effect)
    if usage is not None:
        _write_json(work / "f0_usage_check.json", usage)


def test_reuse_rejects_svc_passthrough(tmp_path):
    work = tmp_path / "work"
    cfg = _cfg(tmp_path)
    _p6_artifacts(work, {"passthrough": True, "changed": False,
                         "message": "复制冒充 SVC"})
    problems = validate_stage_artifacts("p6", work, cfg)
    assert any("念白" in p or "复制" in p for p in problems), problems


def test_reuse_accepts_real_svc_change(tmp_path):
    work = tmp_path / "work"
    cfg = _cfg(tmp_path)
    _p6_artifacts(work, {"passthrough": False, "changed": True,
                         "message": "有声学差异"},
                  usage={"pitch_verified_by_framework": False})
    problems = validate_stage_artifacts("p6", work, cfg)
    assert not [p for p in problems if "念白" in p or "旧格式" in p], problems


def test_reuse_rejects_incomplete_f0_usage_check(tmp_path):
    work = tmp_path / "work"
    cfg = _cfg(tmp_path)
    _p6_artifacts(work, {"passthrough": False, "changed": True},
                  usage={"stage": "p6"})   # 缺 pitch_verified_by_framework
    problems = validate_stage_artifacts("p6", work, cfg)
    assert any("f0_usage_check.json" in p for p in problems)


# ---------------------------------------------------------------- D4 P6 四层证据

class _SvcStub:
    def __init__(self):
        self.curves: list[int] = []

    def describe(self):
        return "stub:svc"

    def supports_external_f0(self):
        return True

    def set_f0_curve(self, values, hop_s=0.01):
        self.curves.append(len(values))

    def run(self, inputs, params=None):
        x = sf.read(inputs["src"], always_2d=True, dtype="float32")[0]
        # 换成不同频率的波形：仅做幅度缩放 corr 仍≈1，会被判 passthrough
        sf.write(inputs["dst"], tone(440.0, len(x) / SR, amp=0.2), SR)
        return {"dst": inputs["dst"]}


def test_p6_writes_four_layer_f0_usage_check(monkeypatch, tmp_path):
    work = tmp_path / "work"
    work.mkdir(parents=True)
    _write_json(work / "slots_new.json", make_slots(2, dur=0.5, line=1))
    _write_json(work / "changed_lines.json", [1])
    _write_json(work / "review.json", [])
    w = tone(220.0, 1.0, amp=0.2)
    sf.write(work / "aligned_dry.wav", w, SR)
    sf.write(work / "vocals.wav", w, SR)
    monkeypatch.setattr(p6_svc, "build_adapter", lambda c, k, wd: _SvcStub())
    cfg = _cfg(tmp_path)
    p6_svc.run(_ctx(work, cfg))

    u = json.loads((work / "f0_usage_check.json").read_text(encoding="utf-8"))
    assert u["declared_supports_external_f0"] is True
    assert u["curve_delivered"] is True
    assert u["curve_frames"] > 0
    assert u["output_changed"] is True
    assert u["pitch_verified_by_framework"] is False
    assert len(u["verifiable"]) == 3
    assert len(u["not_verifiable"]) >= 3
    assert u["how_to_verify"]
    assert "≠" in u["note"] or "声明" in u["note"]


# ---------------------------------------------------------------- D5 doctor 排查链

def test_quality_report_exposes_fingerprint_and_singing_chain(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    cfg = _cfg(tmp_path)
    _write_json(work / "state.json", {"config_fingerprint": config_fingerprint(cfg),
                                      "stages": {}})
    _write_json(work / "svc_effect_check.json",
                {"passthrough": True, "changed": False, "message": "复制"})
    _write_json(work / "f0_usage_check.json",
                {"pitch_verified_by_framework": False,
                 "how_to_verify": ["人工试听 ab_compare.wav", "后端自检 auto_f0=False"]})
    rep = build_quality_report(cfg, work)
    assert rep["config_fingerprint"] == "match"
    assert [s["stage"] for s in rep["singing_chain"]] == ["p4", "p5", "p6", "p7"]
    text = format_quality_report(rep)
    assert "改词段念白排查链" in text
    assert "aligned_dry.wav" in text and "唯一把念白变成歌唱" in text
    assert "f0 曲线已送达 ≠ 后端已使用" in text
    assert "人工试听" in text


def test_quality_report_flags_config_mismatch(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    _write_json(work / "state.json", {"config_fingerprint": "deadbeef", "stages": {}})
    rep = build_quality_report(_cfg(tmp_path), work)
    assert rep["config_fingerprint"] == "mismatch"
    assert "旧配置跑的" in format_quality_report(rep)


def test_quality_report_detects_partial_stale_stages(tmp_path):
    """只重跑过单个阶段时，work 是混合产物：不能误报「与当前配置一致」。"""
    work = tmp_path / "work"
    _seed_work(work)
    cfg = _cfg(tmp_path)
    cur = config_fingerprint(cfg)
    _write_json(work / "state.json", {
        "config_fingerprint": cur,
        "stages": {
            "p3": {"status": "done", "config_fingerprint": cur},
            "p6": {"status": "done", "config_fingerprint": "old-config"},
        },
    })
    rep = build_quality_report(cfg, work)
    assert rep["config_fingerprint"] == "partial_mismatch"
    assert rep["stale_config_stages"] == ["p6"]
    text = format_quality_report(rep)
    assert "部分阶段由旧配置跑出" in text and "p6" in text


def test_quality_report_handles_missing_state(tmp_path):
    work = tmp_path / "work"
    _seed_work(work)
    rep = build_quality_report(_cfg(tmp_path), work)
    assert rep["config_fingerprint"] == "not_recorded"
    assert "未记录" in format_quality_report(rep)
