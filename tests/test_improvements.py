"""针对本次加固的自检：不依赖任何模型权重。"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from lyric_swap import config_constraints
from lyric_swap.cli import build_parser
from lyric_swap.config import ConfigError, load_config
from lyric_swap.p5_align import process_line
from lyric_swap.p7_mix import build_ab, clamp_shift_to_line, replace_regions
from lyric_swap.utils.audio import find_low_energy_point
from lyric_swap.utils.log import log_event, set_event_log_dir
from lyric_swap.utils.reuse import validate_stage_artifacts
from lyric_swap.utils.schema import (ReviewBook, SlotFormatError, detect_changed_lines,
                                     line_intervals, validate_new_slots, validate_review)
from tests.helpers import make_slots, silence, tone

SR = 44100


def _base_cfg(tmp_path: Path) -> dict:
    song = tmp_path / "song.wav"
    lyr = tmp_path / "lyrics.txt"
    new = tmp_path / "new.txt"
    ref = tmp_path / "ref.wav"
    for p in (song, lyr, new, ref):
        p.write_bytes(b"x")
    return {
        "input": {"song": str(song), "lyrics": str(lyr), "new_lyrics": str(new),
                  "reference_voice": str(ref)},
        "work_dir": str(tmp_path / "work"),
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


def _load(tmp_path: Path, data: dict):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_config(p)


# ---------------------------------------------------------------- 配置硬约束

def test_config_rejects_tts_pitch_placeholder(tmp_path):
    data = _base_cfg(tmp_path)
    data["backends"]["tts"]["command"] = "tts --pitch {pitch} --out {out_wav}"
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "音高" in str(exc.value) or "TTS" in str(exc.value)


def test_config_rejects_broken_invariants(tmp_path):
    data = _base_cfg(tmp_path)
    data["params"] = {"f0": {"hop_s": 0.02}, "p5": {"stretch_max": 1.6}}
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    msg = str(exc.value)
    assert "hop_s" in msg and "核心不变量" in msg
    assert "0.8" in msg or "stretch" in msg


def test_config_rejects_missing_weight(tmp_path):
    data = _base_cfg(tmp_path)
    data["input"]["weights"] = ["nope.pt"]
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "缺权重" in str(exc.value) and "nope.pt" in str(exc.value)


def test_config_accepts_existing_weight(tmp_path):
    data = _base_cfg(tmp_path)
    w = tmp_path / "ok.pt"
    w.write_bytes(b"x")
    data["input"]["weights"] = [str(w)]
    cfg = _load(tmp_path, data)
    assert cfg.get("input.weights") == [str(w)]


def test_dependency_check_reports_missing(monkeypatch, tmp_path):
    real = config_constraints.importlib.util.find_spec
    with monkeypatch.context() as m:
        m.setattr(config_constraints.importlib.util, "find_spec",
                  lambda name: None if name == "soundfile" else real(name))
        problems = config_constraints.validate_hard_constraints({}, {}, {}, tmp_path)
    assert any("缺依赖" in p and "soundfile" in p for p in problems)


# ---------------------------------------------------------------- 数据契约

@pytest.mark.parametrize("key,value", [("idx", 99), ("line", 7), ("editable", False),
                                       ("f0_suspect", True)])
def test_new_slots_preserve_all_metadata(key, value):
    original = make_slots(3)
    new = copy.deepcopy(original)
    new[0][key] = value
    with pytest.raises(SlotFormatError) as exc:
        validate_new_slots(original, new)
    assert key in str(exc.value)


def test_review_dedup_and_structure(tmp_path):
    book = ReviewBook(tmp_path / "review.json")
    item = {"type": "f0_suspect", "idx": 3, "line": 1, "message": "八度可疑"}
    assert book.add(item) is True
    assert book.add(dict(item)) is False
    book.save()
    data = json.loads((tmp_path / "review.json").read_text(encoding="utf-8"))
    assert len(data) == 1
    assert validate_review(data) == data
    with pytest.raises(SlotFormatError):
        validate_review([{"oops": 1}])


def test_line_intervals_and_changed_lines():
    slots = make_slots(4, dur=0.3, line=1)
    for s in slots[2:]:
        s["line"] = 2
    intervals = line_intervals(slots, [2])
    assert intervals[2] == (slots[2]["start"], slots[3]["end"])
    new = copy.deepcopy(slots)
    new[2]["char"] = "新"
    assert detect_changed_lines(slots, new) == [2]


# ---------------------------------------------------------------- P5 / P7

def test_low_energy_point_shift_is_capped():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, SR * 2).astype(np.float32)
    center = SR
    idx = find_low_energy_point(x, center, SR, search_ms=20.0, max_shift_ms=5.0)
    assert abs(idx - center) <= int(0.005 * SR) + 1


def test_p5_boundaries_metadata_within_limit():
    slots = make_slots(3, dur=0.3)
    pieces = []
    for _ in slots:
        pieces.append(tone(220.0, 0.28))
        pieces.append(silence(0.02))
    tts = np.concatenate(pieces)
    char_ts, pos = [], 0.0
    for _ in slots:
        char_ts.append({"char": "啊", "start": pos, "end": pos + 0.29})
        pos += 0.3
    collected: list[dict] = []
    _buf, ratios = process_line(tts, char_ts, slots, SR, collect=collected)
    assert len(collected) == len(slots)
    assert all(abs(b["cut_shift_ms"]) <= 5.0 for b in collected)
    assert all(0.8 <= r <= 1.25 for r in ratios)


@pytest.mark.parametrize("shift_s", [0.05, -0.05])
def test_p7_boundary_shift_never_overflows_line(shift_s):
    nominal_s, nominal_e = 1.0, 1.4
    s, e = clamp_shift_to_line(nominal_s, nominal_e, shift_s)
    assert nominal_s <= s < e <= nominal_e


@pytest.mark.parametrize("shift_ms", [50.0, -50.0])
def test_p7_shift_keeps_unchanged_regions_bit_identical(shift_ms):
    rng = np.random.default_rng(7)
    vocals = (rng.normal(0, 0.05, SR * 3)).astype(np.float32)
    new = (rng.normal(0, 0.05, SR * 3)).astype(np.float32)
    nominal_s, nominal_e = 1.0, 1.4
    s, e = clamp_shift_to_line(nominal_s, nominal_e, shift_ms / 1000.0)
    regions = [(int(round(s * SR)), int(round(e * SR)))]
    out = replace_regions(vocals, new, regions, SR, fade_ms=20)
    a, b = int(round(nominal_s * SR)), int(round(nominal_e * SR))
    assert np.array_equal(out[:a], vocals[:a])
    assert np.array_equal(out[b:], vocals[b:])


def test_ab_switch_is_smoothed():
    original = np.zeros(SR * 2, dtype=np.float32)
    new = np.full(SR * 2, 0.5, dtype=np.float32)
    regions = [(0, SR * 2)]
    ab = build_ab(original, new, regions, SR, segment_s=0.5, fade_ms=20)
    # 切换点附近不应出现 0 -> 0.5 的硬跳
    boundary = int(0.5 * SR)
    hard = np.concatenate([np.zeros(boundary, dtype=np.float32),
                           np.full(len(ab) - boundary, 0.5, dtype=np.float32)])
    assert float(np.max(np.abs(np.diff(ab)))) < float(np.max(np.abs(np.diff(hard))))


# ---------------------------------------------------------------- 断点续跑 / CLI

def test_skip_reuse_rejects_corrupt_json(tmp_path):
    cfg = _load(tmp_path, _base_cfg(tmp_path))
    (cfg.work_dir / "slots.json").write_text("{ not json", encoding="utf-8")
    problems = validate_stage_artifacts("p2", cfg.work_dir, cfg)
    assert any("slots.json" in p for p in problems)


def test_skip_reuse_rejects_wrong_sample_rate(tmp_path):
    cfg = _load(tmp_path, _base_cfg(tmp_path))
    sf.write(cfg.work_dir / "aligned_dry.wav", np.zeros(1000, dtype=np.float32), 22050)
    problems = validate_stage_artifacts("p5", cfg.work_dir, cfg)
    assert any("采样率" in p for p in problems)


def test_cli_global_skip_not_overridden_by_subparser():
    args = build_parser().parse_args(["--skip", "--config", "x.yaml", "p2"])
    assert args.skip is True
    assert args.stage == "p2"


def test_log_event_writes_jsonl(tmp_path):
    set_event_log_dir(tmp_path / "work")
    log_event("p7", "warn", event="reuse_rejected", reason="bad wav")
    lines = (tmp_path / "work" / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["stage"] == "p7" and rec["level"] == "warn"
    assert rec["reason"] == "bad wav"


# ---------------------------------------------------------------- 配置键是否真接线

def test_no_phantom_config_keys():
    """所有声明的 params.* 键都必须被代码真正读取，防止「写了不生效」回归。"""
    import re
    from pathlib import Path

    import lyric_swap

    root = Path(lyric_swap.__file__).parent
    spec = (root / "config.py").read_text(encoding="utf-8")
    declared = {k[len("params."):]
                for k in re.findall(r'"(params\.[a-z0-9_.]+)"\s*:\s*\(', spec)}
    src = "\n".join(p.read_text(encoding="utf-8")
                    for p in root.rglob("*.py") if p.name != "config.py")
    used = set(re.findall(r'(?:ctx\.param|cfg\.get)\(\s*["\']([a-z0-9_.]+)["\']', src))
    used |= {u[len("params."):] for u in used if u.startswith("params.")}
    phantom = sorted(declared - used)
    assert not phantom, f"声明了但代码从不读取的假可调键：{phantom}"


def test_chunk_overlap_are_ranges_not_fixed_values(tmp_path):
    data = _base_cfg(tmp_path)
    data["params"] = {"p2": {"chunk_s": 45.0, "overlap_s": 3.0},
                      "p6": {"crossfade_ms": 8.0}}
    cfg = _load(tmp_path, data)
    assert cfg.get("params.p2.chunk_s") == 45.0
    assert cfg.get("params.p6.crossfade_ms") == 8.0
    data["params"]["p2"]["overlap_s"] = 30.0  # >= chunk_s/2，切片不再前进
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "overlap" in str(exc.value)


def test_p6_crossfade_ms_changes_fade_length():
    from lyric_swap.p6_svc import crossfade_samples

    sr = 44100
    long_buf = sr * 5
    assert crossfade_samples(12.0, sr, sr, sr, long_buf) > 0
    assert (crossfade_samples(8.0, sr, sr, sr, long_buf)
            < crossfade_samples(12.0, sr, sr, sr, long_buf))
    assert crossfade_samples(0.0, sr, sr, sr, long_buf) == 0
    assert crossfade_samples(12.0, sr, sr, 0, long_buf) == 0  # 起点在 0，无法向前淡化


def test_reverb_taps_are_configurable():
    from lyric_swap.config import SPEC
    from lyric_swap.p7_mix import DEFAULT_REVERB_TAPS, apply_builtin_reverb

    assert SPEC["params.p7.reverb_taps"][2] == DEFAULT_REVERB_TAPS
    x = np.zeros(SR, dtype=np.float32)
    x[1000:2000] = 0.5
    a = apply_builtin_reverb(x, SR, wet=0.5, taps=DEFAULT_REVERB_TAPS)
    b = apply_builtin_reverb(x, SR, wet=0.5, taps=[[10.0, 0.9]])
    c = apply_builtin_reverb(x, SR, wet=0.5, taps=[])
    assert not np.array_equal(a, b)
    assert np.all(np.isfinite(c))


def test_speech_thresholds_are_configurable(tmp_path):
    from lyric_swap.p4_tts import voice_looks_like_speech

    p = tmp_path / "ref.wav"
    t = np.arange(int(2.0 * SR)) / SR
    sf.write(p, (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), SR)
    looks_default, _ = voice_looks_like_speech(p, SR)
    looks_loose, why = voice_looks_like_speech(p, SR, f0_hz=1000.0, max_stable_s=5.0)
    assert looks_default is False      # 纯稳定音不像说话
    assert looks_loose is True         # 放宽两个阈值后判定改变
    assert "Hz" in why


# ---------------------------------------------------------------- llama.cpp / TTS 后端示范

def _llama_wrapper():
    """按路径加载 examples/ 下的示范 wrapper（它不是包，也不依赖任何权重）。"""
    import importlib.util

    p = Path(__file__).resolve().parents[1] / "examples" / "llama_cpp_tts.py"
    spec = importlib.util.spec_from_file_location("llama_cpp_tts_example", p)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _llama_env(**over):
    env = {"LLAMA_TTS_BIN": "llama-tts",
           "LLAMA_TTS_MODEL": "/w/model.gguf",
           "LLAMA_TTS_MMPROJ": "/w/mmproj.gguf",
           "LLAMA_TTS_LANG": "zh"}
    env.update(over)
    return env


def _llama_inputs(**over):
    inp = {"text": "你好 世界", "out_wav": "/w/line_2.wav", "ref": "/w/ref.wav",
           "duration_hint_s": 0.9, "line_id": 2, "attempt": 1}
    inp.update(over)
    return inp


def test_llama_tts_wrapper_builds_argv_without_pitch():
    m = _llama_wrapper()
    argv = m.build_argv(_llama_inputs(), _llama_env())
    assert argv[0] == "llama-tts"
    assert "你好 世界" in argv and "/w/ref.wav" in argv and "/w/line_2.wav" in argv
    # 核心不变量：TTS 阶段不出现任何音高/旋律参数
    joined = " ".join(str(t) for t in argv).lower()
    for word in ("pitch", "f0", "melody", "midi", "key_shift", "tune"):
        assert word not in joined


def test_llama_tts_wrapper_converts_duration_hint_to_frames():
    m = _llama_wrapper()
    argv = m.build_argv(_llama_inputs(), _llama_env(LLAMA_TTS_MS_PER_FRAME="80"))
    assert argv[-2:] == ["-n", "11"]          # 0.9s * 1000 / 80ms → 11 帧
    assert "-n" not in m.build_argv(_llama_inputs(), _llama_env())  # 不提供换算系数就不传


def test_llama_tts_wrapper_rejects_pitch_extra_args():
    m = _llama_wrapper()
    env = _llama_env(LLAMA_TTS_EXTRA_ARGS='["--pitch", "220"]')
    with pytest.raises(ValueError) as exc:
        m.build_argv(_llama_inputs(), env)
    assert "P6" in str(exc.value) or "音高" in str(exc.value)
    # 普通采样参数不受影响
    argv = m.build_argv(_llama_inputs(), _llama_env(LLAMA_TTS_EXTRA_ARGS='["--temp","0.9"]'))
    assert "--temp" in argv


def test_llama_tts_wrapper_requires_both_weight_files():
    m = _llama_wrapper()
    for missing in ("LLAMA_TTS_MODEL", "LLAMA_TTS_MMPROJ"):
        env = _llama_env()
        env.pop(missing)
        with pytest.raises(ValueError) as exc:
            m.build_argv(_llama_inputs(), env)
        assert missing in str(exc.value)


def test_llama_tts_command_passes_hard_constraints(tmp_path):
    """README 里的 wrapper 命令模板能通过启动校验：占位齐全、不含音高占位。"""
    data = _base_cfg(tmp_path)
    data["backends"]["tts"]["command"] = (
        "python llama_cpp_tts.py --text={text} --out-wav={out_wav} --ref={ref} "
        "--duration-hint-s={duration_hint_s} --line-id={line_id} "
        "--attempt={attempt} --char-json={char_json}"
    )
    cfg = _load(tmp_path, data)
    assert "{text}" in cfg.get("backends.tts.command")
    # 反向：一旦有人把音高占位塞进 TTS 命令，validate 必须拒绝
    data["backends"]["tts"]["command"] += " --f0 {f0}"
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "音高" in str(exc.value) or "TTS" in str(exc.value)


def test_command_adapter_keeps_chinese_text_as_one_argv(tmp_path, monkeypatch):
    """shlex.split 之后替换占位，中文含空格也必须保持单个 argv 元素。"""
    import subprocess

    from lyric_swap.adapters.command import CommandAdapter

    data = _base_cfg(tmp_path)
    data["backends"]["tts"]["command"] = "tts -p {text} --out {out_wav} --ref {ref}"
    cfg = _load(tmp_path, data)
    adapter = CommandAdapter(cfg, "tts", tmp_path)
    seen = {}

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(subprocess, "run",
                        lambda argv, **kw: (seen.setdefault("argv", argv), _Proc())[1])
    out = tmp_path / "line.wav"
    out.write_bytes(b"x")   # expected_outputs 留空，这里只为让 adapter 正常返回
    adapter.run({"text": "你好 世界", "out_wav": str(out), "ref": str(tmp_path / "ref.wav")}, {})
    assert "你好 世界" in seen["argv"]      # 没被拆成「你好」「世界」两个元素
