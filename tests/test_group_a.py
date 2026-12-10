"""A 组修复的防回归测试：边界硬契约、单调修正、断点续跑来源一致性、doctor 判定。

全部零权重、不依赖真实模型，也不依赖外部音频素材。
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import qupai.p5_align as p5_align
from qupai.runtime import Context
from qupai.utils.align import measure_onset_offsets, validate_tts_char_timestamps
from qupai.utils.log import QupaiError, get_logger
from qupai.utils.quality import build_quality_report
from qupai.utils.reuse import validate_stage_artifacts
from tests.helpers import make_slots, tone

SR = 44100


def _write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _cfg(work: Path, *, extra: dict | None = None):
    data: dict = {"sr": SR}
    if extra:
        data.update(extra)

    def get(key, default=None):
        cur = data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, work_dir=work, source=work / "cfg.yaml")


def _p5_inputs(work: Path, n_chars: int = 4) -> Path:
    """构造 P5 的最小输入：合法 slots_new / changed_lines / tts_manifest / vocals。"""
    work.mkdir(parents=True, exist_ok=True)
    slots = make_slots(n_chars, dur=0.3, line=2, start0=1.0)
    _write_json(work / "slots_new.json", slots)
    _write_json(work / "changed_lines.json", [2])
    _write_json(work / "review.json", [])
    sf.write(work / "vocals.wav", np.zeros(int(3.0 * SR), dtype=np.float32), SR)

    pieces = [tone(220.0 + 20 * i, 0.3) for i in range(n_chars)]
    tts = np.concatenate(pieces).astype(np.float32)
    tts_path = work / "tts_line_2.wav"
    sf.write(tts_path, tts, SR)
    chars = [{"char": "啊", "start": round(i * 0.3, 4),
              "end": round((i + 1) * 0.3, 4)} for i in range(n_chars)]
    _write_json(work / "tts_manifest.json",
                {"lines": {"2": {"wav": str(tts_path), "chars": chars,
                                 "line_start": 1.0}}})
    return work


def _run_p5(work: Path, cfg) -> dict:
    ctx = Context(cfg=cfg, work=work, logger=get_logger("test_group_a"))
    return p5_align.run(ctx)


# ---------------------------------------------------------------- A1 边界契约

def test_measure_onset_offsets_detects_real_delay():
    """起音确实晚了 35ms 时必须测出来，不能恒等名义值（旧自证漏洞）。"""
    x = np.zeros(int(2.0 * SR), dtype=np.float64)
    s, e = int(1.035 * SR), int(1.6 * SR)
    t = np.arange(e - s) / SR
    x[s:e] = 0.3 * np.sin(2 * np.pi * 220 * t)
    slots = [{"idx": 0, "start": 1.0, "end": 1.3}]
    rec = measure_onset_offsets(x, slots, SR, search_ms=45.0)
    assert rec[0]["onset_measurable"] is True
    assert rec[0]["onset_error_ms"] > 25.0, rec
    assert rec[0]["realized_start"] > 1.02


def test_measure_onset_offsets_marks_constant_tone_unmeasurable():
    """恒定音量的字没有起音跃变：如实标不可测，不把名义值当实测。"""
    x = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(2.0 * SR)) / SR)
    rec = measure_onset_offsets(x, [{"idx": 0, "start": 1.0, "end": 1.3}], SR)
    assert rec[0]["onset_measurable"] is False
    assert rec[0]["realized_start"] is None
    assert rec[0]["onset_error_ms"] is None


def test_validate_tts_char_timestamps_contract():
    good = [{"char": "啊", "start": i * 0.3, "end": (i + 1) * 0.3}
            for i in range(4)]
    validate_tts_char_timestamps(good, 4, 2)
    with pytest.raises(QupaiError) as e1:
        validate_tts_char_timestamps(good, 3, 2)
    assert "4" in str(e1.value)
    bad = list(good)
    bad[2] = {"char": "啊", "start": 0.5, "end": 0.8}
    with pytest.raises(QupaiError) as e2:
        validate_tts_char_timestamps(bad, 4, 2)
    assert "倒退" in str(e2.value) or "非法" in str(e2.value)
    with pytest.raises(QupaiError):
        validate_tts_char_timestamps([{"char": "啊", "start": 0.4, "end": 0.2}], 1, 2)


def test_p5_boundaries_are_measured_and_contract_is_auditable(tmp_path):
    work = _p5_inputs(tmp_path / "work")
    res = _run_p5(work, _cfg(work))
    b = json.loads((work / "align_boundaries.json").read_text(encoding="utf-8"))
    assert len(b) == 4
    for item in b:
        assert {"onset_measurable", "onset_error_ms", "realized_start",
                "error_ms", "cut_shift_ms"} <= set(item)
        assert abs(item["error_ms"] - abs(item["cut_shift_ms"])) < 1e-6
        if item["onset_measurable"]:
            assert item["realized_start"] is not None
        else:
            assert item["realized_start"] is None and item["onset_error_ms"] is None
    assert res["max_cut_shift_ms"] <= 5.0 + 1e-3
    assert res["boundary_contract"]["aggregation"] == "p90"
    manifest = json.loads((work / "aligned_manifest.json").read_text(encoding="utf-8"))
    assert manifest["boundary_contract"]["cut_shift_max_ms"] == 5.0


def test_p5_unmeasurable_onsets_are_reported_not_silently_passed(monkeypatch, tmp_path):
    """起音不可测时：写 review + 明确标注未测，不伪装成通过。"""
    monkeypatch.setattr(p5_align, "ONSET_MIN_MEASURABLE", 999)
    work = _p5_inputs(tmp_path / "work")
    res = _run_p5(work, _cfg(work))
    assert res["boundary_contract"]["onset_measured"] is False
    assert res["onset_p90_ms"] is None
    review = json.loads((work / "review.json").read_text(encoding="utf-8"))
    assert any(r.get("type") == "boundary_unmeasurable" for r in review)


def test_p5_onset_p90_hard_assertion_fires(monkeypatch, tmp_path):
    """把阈值压到极小，验证实测 P90 超限确实非 0 退出（不是恒真断言）。"""
    monkeypatch.setattr(p5_align, "ONSET_MIN_MEASURABLE", 1)
    monkeypatch.setattr(p5_align, "BOUNDARY_LIMIT_MS", 0.001)
    work = _p5_inputs(tmp_path / "work")
    with pytest.raises(QupaiError) as exc:
        _run_p5(work, _cfg(work))
    assert "P90" in str(exc.value)


# ---------------------------------------------------------------- A4 断点续跑

def _p2_artifacts(work: Path, *, mode="energy", regions_source="auto_vad"):
    work.mkdir(parents=True, exist_ok=True)
    slots = make_slots(3, dur=0.3)
    _write_json(work / "slots.json", slots)
    _write_json(work / "review.json", [])
    sf.write(work / "slots_preview.wav", np.zeros(int(0.5 * SR), dtype=np.float32), SR)
    _write_json(work / "char_durations.json",
                {"mode": mode, "source": "auto:energy", "count": 3,
                 "cv": 0.01, "monotonic_corrections": {"coarse": 0, "merged": 0}})
    _write_json(work / "vocal_regions.json",
                {"source": regions_source, "regions": [], "params": {},
                 "song_s": 1.0, "total_active_s": 0.9})


def test_reuse_rejects_missing_new_p2_artifacts(tmp_path):
    work = tmp_path / "work"
    _p2_artifacts(work)
    (work / "char_durations.json").unlink()
    (work / "vocal_regions.json").unlink()
    problems = validate_stage_artifacts("p2", work, _cfg(work))
    assert any("缺产物" in p and "char_durations.json" in p for p in problems)
    assert any("缺产物" in p and "vocal_regions.json" in p for p in problems)


def test_reuse_rejects_char_duration_mode_change(tmp_path):
    work = tmp_path / "work"
    _p2_artifacts(work, mode="uniform")
    problems = validate_stage_artifacts("p2", work, _cfg(work))
    assert any("时间轴来源" in p for p in problems)


def test_reuse_rejects_exact_state_change(tmp_path):
    """产物是自动猜测，但用户现在填了精确时间戳 → 不能静默复用旧时间轴。"""
    work = tmp_path / "work"
    _p2_artifacts(work, mode="energy")
    cfg = _cfg(work, extra={"input": {"char_timestamps": "chars.json"}})
    problems = validate_stage_artifacts("p2", work, cfg)
    assert any("exact_override" in p for p in problems)


def test_reuse_rejects_vocal_regions_source_change(tmp_path):
    work = tmp_path / "work"
    _p2_artifacts(work, regions_source="auto_vad")
    cfg = _cfg(work, extra={"input": {"vocal_regions": "regions.json"}})
    problems = validate_stage_artifacts("p2", work, cfg)
    assert any("活跃段来源" in p for p in problems)


def test_reuse_rejects_char_duration_count_mismatch(tmp_path):
    work = tmp_path / "work"
    _p2_artifacts(work)
    cd = json.loads((work / "char_durations.json").read_text(encoding="utf-8"))
    cd["count"] = 99
    _write_json(work / "char_durations.json", cd)
    problems = validate_stage_artifacts("p2", work, _cfg(work))
    assert any("记录 99 字" in p for p in problems)


def test_reuse_rejects_old_align_boundaries_format(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for n in ("aligned_dry.wav", "aligned_dry.p5.wav"):
        sf.write(work / n, np.zeros(int(0.5 * SR), dtype=np.float32), SR)
    _write_json(work / "aligned_manifest.json", {})
    _write_json(work / "align_boundaries.json",
                [{"idx": 0, "expected_start": 0.0, "expected_end": 0.3,
                  "cut_shift_ms": 1.0, "stretch_ratio": 1.0,
                  "realized_start": 0.0, "realized_end": 0.3, "error_ms": 1.0}])
    problems = validate_stage_artifacts("p5", work, _cfg(work))
    assert any("旧格式" in p for p in problems)


# ---------------------------------------------------------------- A5 doctor

def _fresh_report_cfg(backends=None, extra=None, work=None):
    data: dict = {"backends": backends or {}}
    if extra:
        data.update(extra)

    def get(key, default=None):
        cur = data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, source=Path("."),
                                 work_dir=work or Path("."))


def test_doctor_exact_override_removes_align_from_blocking(tmp_path):
    backends = {k: {"backend": "builtin"} for k in ("separate", "align", "f0")}
    backends["tts"] = {"backend": "command"}
    backends["svc"] = {"backend": "python"}
    _write_json(tmp_path / "char_durations.json",
                {"mode": "exact_override", "source": "input.char_timestamps (exact)",
                 "count": 3, "cv": 0.2})
    cfg = _fresh_report_cfg(backends, {"input": {"char_timestamps": "chars.json"}},
                            work=tmp_path)
    rep = build_quality_report(cfg, tmp_path)
    assert rep["timeline_exact_override"] is True
    assert "align" not in rep["blocking"]
    assert rep["weightless_timelines"] == []
    assert rep["stages"]["align"]["timeline_source"].startswith("input.char_timestamps")
    assert rep["stages"]["align"]["backend_weightless"] is True
    assert rep["stages"]["align"]["weightless"] is False
    assert "separate" in rep["blocking"] and "f0" in rep["blocking"]


def test_doctor_without_exact_still_blocks_align(tmp_path):
    backends = {k: {"backend": "builtin"} for k in ("separate", "align", "f0")}
    backends["tts"] = {"backend": "command"}
    backends["svc"] = {"backend": "python"}
    _write_json(tmp_path / "char_durations.json", {"mode": "energy", "count": 3})
    rep = build_quality_report(_fresh_report_cfg(backends, work=tmp_path), tmp_path)
    assert rep["timeline_exact_override"] is False
    assert "align" in rep["blocking"]
    assert rep["weightless_timelines"] == ["align"]
