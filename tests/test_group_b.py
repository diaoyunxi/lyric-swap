"""B 组修复的防回归测试：配置「只在一半路径生效」与文档漂移。

全部零权重、自包含，不依赖真实模型或外部音频素材。
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

import qupai.p2_slots as p2_slots
from qupai.adapters.builtin import BuiltinAlignAdapter
from qupai.cli import _collect_overrides, build_parser
from qupai.config import load_config
from qupai.runtime import Context
from qupai.utils.log import get_logger

SR = 44100


def _fake_cfg(values: dict, source: Path | None = None):
    def get(key, default=None):
        cur = values
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, source=source or Path("."))


def _write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _energy_signal(dur: float = 3.0) -> np.ndarray:
    """前段能量高、后段衰减，用于区分 energy / uniform 两种字长分配。"""
    t = np.arange(int(dur * SR)) / SR
    env = np.where(t < 1.2, 1.0, np.clip(1.0 - (t - 1.2) / 1.8, 0.08, 1.0))
    return (0.5 * env * np.sin(2 * np.pi * 220 * t)).astype(np.float64)


# ---------------------------------------------------------------- B1 字长参数透传

def _run_builtin_align(cfg, work: Path, audio: np.ndarray, n: int = 8) -> list[dict]:
    work.mkdir(parents=True, exist_ok=True)
    p = work / "chunk.wav"
    sf.write(p, audio, SR)
    adapter = BuiltinAlignAdapter(cfg, "align", work)
    return adapter.run({"audio": str(p), "chars": list("春风又绿江南岸畔")[:n], "sr": SR},
                       {})["chars"]


def _cv(chars: list[dict]) -> float:
    d = np.asarray([float(c["end"]) - float(c["start"]) for c in chars])
    return float(np.std(d) / max(float(np.mean(d)), 1e-9))


def _capture_align_kwargs(monkeypatch, cfg, tmp_path, audio=None) -> dict:
    """替换 builtin 模块里的 align_chars_in_regions，捕获 adapter 真正传入的参数。

    直接验证「配置项有没有接线」，不受后续低能量点吸附启发式的干扰。
    """
    import qupai.adapters.builtin as builtin_mod

    captured: dict = {}

    def spy(audio_x, chars, sr, regions, hop_s, **kwargs):
        captured.update(kwargs)
        return [{"char": c, "start": i * 0.3, "end": (i + 1) * 0.3}
                for i, c in enumerate(chars)]

    monkeypatch.setattr(builtin_mod, "align_chars_in_regions", spy)
    _run_builtin_align(cfg, tmp_path / "work", audio if audio is not None else _energy_signal())
    return captured


def test_builtin_align_passes_all_char_duration_params(monkeypatch, tmp_path):
    """P4 回退对齐必须读同一组字长配置（旧实现四个参数全没透传）。"""
    cfg = _fake_cfg({"params": {"p2": {
        "char_duration_mode": "uniform",
        "char_duration_energy_alpha": 0.8,
        "char_duration_min_ratio": 0.7,
        "char_duration_max_ratio": 1.5,
        "vad_percentile": 35.0, "vad_min_region_s": 0.4, "vad_max_gap_s": 0.35,
    }}})
    kw = _capture_align_kwargs(monkeypatch, cfg, tmp_path)
    assert kw["mode"] == "uniform"
    assert kw["energy_alpha"] == 0.8
    assert kw["min_ratio"] == 0.7
    assert kw["max_ratio"] == 1.5


def test_builtin_align_uses_defaults_when_keys_absent(monkeypatch, tmp_path):
    cfg = _fake_cfg({"params": {"p2": {
        "vad_percentile": 35.0, "vad_min_region_s": 0.4, "vad_max_gap_s": 0.35,
    }}})
    kw = _capture_align_kwargs(monkeypatch, cfg, tmp_path)
    assert kw["mode"] == "energy"
    assert kw["energy_alpha"] == 0.35
    assert kw["min_ratio"] == 0.45
    assert kw["max_ratio"] == 2.2


def test_builtin_align_uniform_differs_from_energy_end_to_end(tmp_path):
    """端到端：两种模式必须给出不同时间轴（配置不是只声明、不生效）。"""
    base = {"vad_percentile": 35.0, "vad_min_region_s": 0.4, "vad_max_gap_s": 0.35}
    u = _fake_cfg({"params": {"p2": {**base, "char_duration_mode": "uniform"}}})
    e = _fake_cfg({"params": {"p2": {**base, "char_duration_mode": "energy"}}})
    out_u = _run_builtin_align(u, tmp_path / "u", _energy_signal())
    out_e = _run_builtin_align(e, tmp_path / "e", _energy_signal())
    assert len(out_u) == len(out_e) == 8
    assert any(abs(float(a["end"]) - float(b["end"])) > 1e-3
               for a, b in zip(out_u, out_e))


# ---------------------------------------------------------------- B2 CLI --set 位置

def test_set_after_stage_is_accepted():
    args = build_parser().parse_args(["--config", "x.yaml", "p2",
                                      "--set", "params.p2.char_duration_mode=uniform"])
    assert args.stage == "p2"
    assert getattr(args, "sub_set") == ["params.p2.char_duration_mode=uniform"]
    assert _collect_overrides(args) == {"params.p2.char_duration_mode": "uniform"}


def test_set_before_and_after_stage_merges_with_later_winning():
    args = build_parser().parse_args([
        "--config", "x.yaml", "--set", "params.p2.chunk_s=30",
        "p2", "--set", "params.p2.chunk_s=45", "--set", "params.p2.overlap_s=2"])
    out = _collect_overrides(args)
    assert out == {"params.p2.chunk_s": "45", "params.p2.overlap_s": "2"}


def test_set_works_for_validate_and_doctor_subcommands():
    for stage in ("validate", "doctor"):
        args = build_parser().parse_args(["--config", "x.yaml", stage,
                                          "--set", "log_level=DEBUG"])
        assert _collect_overrides(args) == {"log_level": "DEBUG"}


def test_tui_after_all_is_accepted():
    args = build_parser().parse_args(["--config", "x.yaml", "all", "--tui"])
    assert getattr(args, "sub_tui") is True
    assert getattr(args, "tui", False) is False


def test_global_skip_still_not_overridden_by_subparser():
    """回归保护：子解析器加参数后不能把主解析器的 --skip 冲掉。"""
    args = build_parser().parse_args(["--skip", "--config", "x.yaml", "p2",
                                      "--set", "log_level=DEBUG"])
    assert args.skip is True
    assert _collect_overrides(args) == {"log_level": "DEBUG"}


def test_bad_set_value_is_rejected():
    from qupai.utils.log import QupaiError

    args = build_parser().parse_args(["--config", "x.yaml", "p2", "--set", "oops"])
    with pytest.raises(QupaiError) as exc:
        _collect_overrides(args)
    assert "KEY=VALUE" in str(exc.value)


# ---------------------------------------------------------------- P2 最小运行环境

def _p2_work(tmp_path: Path, *, exact: list[list[float]] | None = None,
             regions: list[list[float]] | None = None) -> tuple[Path, Path]:
    """构造可直接跑 p2_slots.run 的最小工作区；返回 (config路径, work目录)。"""
    d = tmp_path / "cfg"
    d.mkdir()
    work = d / "work"
    work.mkdir()
    (d / "lyrics.txt").write_text("1|一二三四\n", encoding="utf-8")
    (d / "new.txt").write_text("1|五六七八\n", encoding="utf-8")
    (d / "song.wav").write_bytes(b"")  # 仅占位，P2 不读它
    (d / "ref.wav").write_bytes(b"")
    audio = _energy_signal()
    sf.write(work / "vocals_dry.wav", audio, SR)
    sf.write(work / "instrumental.wav", audio * 0.3, SR)

    cfg: dict = {
        "input": {"song": str(d / "song.wav"), "lyrics": str(d / "lyrics.txt"),
                  "new_lyrics": str(d / "new.txt"), "reference_voice": str(d / "ref.wav")},
        "work_dir": str(work), "sr": SR,
        "backends": {
            "separate": {"backend": "builtin"},
            "align": {"backend": "builtin"},
            "f0": {"backend": "builtin"},
            "tts": {"backend": "python", "module": "tests.fake_backends:tts"},
            "svc": {"backend": "python", "module": "tests.fake_backends:svc",
                    "supports_external_f0": True},
        },
    }
    if exact is not None:
        (d / "chars.json").write_text(json.dumps(exact), encoding="utf-8")
        cfg["input"]["char_timestamps"] = str(d / "chars.json")
    if regions is not None:
        (d / "regions.json").write_text(json.dumps(regions), encoding="utf-8")
        cfg["input"]["vocal_regions"] = str(d / "regions.json")
    p = d / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p, work


def _run_p2(cfg_path: Path) -> dict:
    cfg = load_config(cfg_path)
    return p2_slots.run(Context(cfg=cfg, work=cfg.work_dir,
                                logger=get_logger("test_group_b")))


# ---------------------------------------------------------------- B3 分片决策/日志

def test_exact_override_does_not_build_align_adapter(monkeypatch, tmp_path):
    """精确注入时不应构建 align adapter，也不该打印「对齐分片 N 段」。"""
    cfg_path, work = _p2_work(tmp_path, exact=[[0.10, 0.60], [0.60, 1.10],
                                               [1.10, 1.60], [1.60, 2.10]])
    calls: list[str] = []
    real = p2_slots.build_adapter

    def spy(cfg, kind, work_dir):
        calls.append(kind)
        return real(cfg, kind, work_dir)

    monkeypatch.setattr(p2_slots, "build_adapter", spy)
    _run_p2(cfg_path)
    assert "align" not in calls, calls
    assert "f0" in calls  # f0 分片始终需要

    state = json.loads((work / "vocal_regions.json").read_text(encoding="utf-8"))
    assert state["align_adapter"]["called"] is False
    assert state["align_adapter"]["chunked"] is False
    assert state["align_adapter"]["reason"] == "精确标注优先"
    assert state["used_for_timeline"] is False


def test_builtin_align_does_not_build_align_adapter(monkeypatch, tmp_path):
    cfg_path, work = _p2_work(tmp_path)
    calls: list[str] = []
    real = p2_slots.build_adapter
    monkeypatch.setattr(p2_slots, "build_adapter",
                        lambda cfg, kind, w: (calls.append(kind), real(cfg, kind, w))[1])
    _run_p2(cfg_path)
    assert "align" not in calls, calls
    state = json.loads((work / "vocal_regions.json").read_text(encoding="utf-8"))
    assert state["align_adapter"]["reason"] == "builtin 全曲时间轴"
    assert state["used_for_timeline"] is True


# ---------------------------------------------------------------- B4 两个注入的一致性

def test_exact_and_regions_consistent_no_conflict(tmp_path):
    exact = [[0.10, 0.60], [0.60, 1.10], [1.10, 1.60], [1.60, 2.10]]
    cfg_path, work = _p2_work(tmp_path, exact=exact, regions=[[0.05, 2.20]])
    _run_p2(cfg_path)
    vr = json.loads((work / "vocal_regions.json").read_text(encoding="utf-8"))
    c = vr["char_timestamps_consistency"]
    assert c["checked"] is True
    assert c["chars_outside_regions"] == 0
    assert c["authority"] == "input.char_timestamps"
    assert c["regions_source"] == "input.vocal_regions (override)"
    review = json.loads((work / "review.json").read_text(encoding="utf-8"))
    assert not any(r["type"] == "exact_regions_conflict" for r in review)


def test_exact_and_regions_conflict_is_reported(tmp_path):
    """两者矛盾时：如实落盘明细 + 写 review，不静默、也不让日志自相矛盾。"""
    exact = [[0.10, 0.60], [0.60, 1.10], [1.10, 1.60], [1.60, 2.10]]
    cfg_path, work = _p2_work(tmp_path, exact=exact, regions=[[0.05, 0.70]])
    _run_p2(cfg_path)
    vr = json.loads((work / "vocal_regions.json").read_text(encoding="utf-8"))
    c = vr["char_timestamps_consistency"]
    assert c["checked"] is True
    assert c["chars_outside_regions"] == 3
    assert len(c["examples"]) == 3
    assert vr["used_for_timeline"] is False
    review = json.loads((work / "review.json").read_text(encoding="utf-8"))
    conflict = [r for r in review if r["type"] == "exact_regions_conflict"]
    assert len(conflict) == 1
    assert "char_timestamps" in conflict[0]["suggestion"]
    # 时间轴仍以精确标注为准
    slots = json.loads((work / "slots.json").read_text(encoding="utf-8"))
    assert [s["start"] for s in slots] == [0.1, 0.6, 1.1, 1.6]


def test_exact_without_regions_override_checks_auto_vad(tmp_path):
    exact = [[0.10, 0.60], [0.60, 1.10], [1.10, 1.60], [1.60, 2.10]]
    cfg_path, work = _p2_work(tmp_path, exact=exact)
    _run_p2(cfg_path)
    vr = json.loads((work / "vocal_regions.json").read_text(encoding="utf-8"))
    assert vr["char_timestamps_consistency"]["checked"] is True
    assert vr["char_timestamps_consistency"]["regions_source"] == "auto_vad"


# ---------------------------------------------------------------- B5 文档同步

B_KEYS = [
    "input.vocal_regions", "input.char_timestamps",
    "p2.vad_percentile", "p2.vad_min_region_s", "p2.vad_max_gap_s",
    "p2.char_duration_mode", "p2.char_duration_energy_alpha",
    "p2.char_duration_min_ratio", "p2.char_duration_max_ratio",
    "f0.octave_suppress", "p4.check_dry_content", "p4.require_distinct_syllables",
    "p6.check_acoustic_change", "p6.require_acoustic_change",
]


def test_readme_documents_all_runtime_keys():
    root = Path(__file__).resolve().parents[1]
    text = (root / "README.md").read_text(encoding="utf-8")
    missing = [k for k in B_KEYS if f"`{k}`" not in text]
    assert missing == [], f"README 配置项表格缺少：{missing}"


def test_example_config_documents_all_runtime_keys():
    root = Path(__file__).resolve().parents[1]
    text = (root / "config.example.yaml").read_text(encoding="utf-8")
    missing = [k for k in B_KEYS if k.split(".", 1)[-1] not in text]
    assert missing == [], f"config.example.yaml 缺少：{missing}"


def test_readme_states_set_position_rule():
    root = Path(__file__).resolve().parents[1]
    text = (root / "README.md").read_text(encoding="utf-8")
    assert "两边都能写" in text and "--set" in text
    assert "--config my.yaml p2 --set" in text
