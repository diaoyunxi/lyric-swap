"""歌词编辑旁路自检：无模型权重、无网络、无 TTY。

重点验证：跨语言/字数不等不被误拦、两种 mode、segments 契约、
失败不伪装成功、以及旁路完全不触碰 P2~P6 产物。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from lyric_swap import lyric_edit, pipeline
from lyric_swap.config import ConfigError, load_config
from lyric_swap.pipeline import run
from lyric_swap.utils.log import AdapterError, LyricSwapError
from lyric_swap.utils.schema import read_json

SR = 44100

MAIN_BACKENDS = {
    "separate": {"backend": "python", "module": "tests.fake_backends:separate"},
    "align": {"backend": "builtin"},
    "f0": {"backend": "builtin"},
    "tts": {"backend": "python", "module": "tests.fake_backends:tts"},
    "svc": {"backend": "python", "module": "tests.fake_backends:svc",
            "supports_external_f0": True},
}


def _song(path: Path, dur: float = 3.45) -> None:
    t = np.arange(int(dur * SR)) / SR
    x = (0.22 * np.sin(2 * np.pi * 220 * t)
         + 0.10 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    sf.write(path, x, SR, subtype="PCM_24")


def _base(tmp_path: Path, *, module="tests.fake_backends:lyric_edit",
          with_instrumental=True, new_text="Hello world, this is a much longer English line\n2|日本語の歌詞もOK\n",
          params=None, extra_backends=None) -> tuple[Path, Path]:
    """最小旁路配置：只需四个 input + backends.lyric_edit，不要求 P1~P7 五类。"""
    base = tmp_path / "case"
    base.mkdir(parents=True, exist_ok=True)
    song = base / "song.wav"
    _song(song)
    inst = base / "instrumental.wav"
    _song(inst, 3.45)
    (base / "lyrics.txt").write_text("1|一二三\n2|四五六\n", encoding="utf-8")
    (base / "new.txt").write_text(new_text, encoding="utf-8")
    (base / "ref.wav").write_bytes(b"ref")

    data = {
        "input": {
            "song": str(song), "lyrics": str(base / "lyrics.txt"),
            "new_lyrics": str(base / "new.txt"), "reference_voice": str(base / "ref.wav"),
        },
        "work_dir": str(base / "work"),
        "sr": SR,
        "params": {"lyric_edit": params or {}},
        "backends": {"lyric_edit": {"backend": "python", "module": module}},
    }
    if with_instrumental:
        data["input"]["instrumental"] = str(inst)
    if extra_backends:
        data["backends"].update(extra_backends)
    p = base / "config.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return base, p


def _load(p: Path):
    return load_config(p, required_backends=("lyric_edit",))


def _read(path: Path):
    return sf.read(str(path), always_2d=True, dtype="float64")


# ---------------------------------------------------------------- 配置契约

def test_side_stage_does_not_require_main_five_backends(tmp_path):
    """旁路不必填 P1~P7 五类 backend；缺什么只按旁路契约报。"""
    _, p = _base(tmp_path)
    cfg = _load(p)
    assert cfg.get("backends.lyric_edit.backend") == "python"
    assert cfg.get("backends.separate.backend") is None


def test_main_pipeline_config_still_requires_five_backends(tmp_path):
    base = tmp_path / "main"
    base.mkdir()
    _song(base / "song.wav")
    for n in ("lyrics.txt", "new.txt", "ref.wav"):
        (base / n).write_bytes(b"x")
    data = {
        "input": {"song": str(base / "song.wav"), "lyrics": str(base / "lyrics.txt"),
                  "new_lyrics": str(base / "new.txt"), "reference_voice": str(base / "ref.wav")},
        "work_dir": str(base / "work"),
        "backends": {"lyric_edit": {"backend": "python",
                                    "module": "tests.fake_backends:lyric_edit"}},
    }
    p = base / "c.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(p)   # 不传 required_backends → 主链路语义
    assert "backends.separate.backend" in str(exc.value)


def test_config_rejects_bad_lyric_edit_values(tmp_path):
    _, p = _base(tmp_path, params={"mode": "magic"})
    with pytest.raises(ConfigError) as exc:
        _load(p)
    assert "lyric_edit.mode" in str(exc.value)

    _, p = _base(tmp_path, params={"segments_json": "../outside.json"})
    with pytest.raises(ConfigError) as exc:
        _load(p)
    assert "纯文件名" in str(exc.value)

    _, p = _base(tmp_path, params={"max_length_diff_s": 999.0})
    with pytest.raises(ConfigError) as exc:
        _load(p)
    assert "max_length_diff_s" in str(exc.value)


def test_config_rejects_command_missing_required_placeholders(tmp_path):
    base, p = _base(tmp_path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["backends"]["lyric_edit"] = {"backend": "command", "command": "edit --text {text}"}
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        _load(p)
    assert "{src}" in str(exc.value) and "{dst}" in str(exc.value)


def test_existing_main_config_unaffected_by_optional_side_backend(tmp_path):
    """给主链路配置额外加一个 lyric_edit 也不会改变 validate 结果。"""
    base = tmp_path / "m"
    base.mkdir()
    _song(base / "song.wav")
    for n in ("lyrics.txt", "new.txt", "ref.wav"):
        (base / n).write_bytes(b"x")
    data = {
        "input": {"song": str(base / "song.wav"), "lyrics": str(base / "lyrics.txt"),
                  "new_lyrics": str(base / "new.txt"), "reference_voice": str(base / "ref.wav")},
        "work_dir": str(base / "work"),
        "backends": {**MAIN_BACKENDS,
                     "lyric_edit": {"backend": "python",
                                    "module": "tests.fake_backends:lyric_edit"}},
    }
    p = base / "c.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    cfg = load_config(p)   # 主链路五类齐全，新增可选后端不影响
    assert cfg.get("backends.lyric_edit.backend") == "python"


# ---------------------------------------------------------------- segments 契约

def test_validate_segments_accepts_and_rejects():
    ok = lyric_edit.validate_segments(
        {"segments": [{"start": 1.2, "end": 2.3}, {"start": 2.5, "end": 3.0}]}, 3.45, "seg.json")
    assert ok == [(1.2, 2.3), (2.5, 3.0)]
    # 超出曲长的 end 会被钳到曲长，起点超出直接报错
    assert lyric_edit.validate_segments({"segments": [{"start": 3.0, "end": 9.9}]},
                                       3.45, "seg.json") == [(3.0, 3.45)]
    bad = [
        {"segments": "nope"},
        {"segments": [{"start": 2.0}]},
        {"segments": [{"start": 2.0, "end": 1.0}]},
        {"segments": [{"start": "a", "end": 1.0}]},
        {"segments": [{"start": 5.0, "end": 6.0}]},
        {"segments": [{"start": 1.0, "end": 2.0}, {"start": 1.5, "end": 2.5}]},
    ]
    for b in bad:
        with pytest.raises(LyricSwapError) as exc:
            lyric_edit.validate_segments(b, 3.45, "seg.json")
        assert "seg.json" in str(exc.value)


# ---------------------------------------------------------------- 端到端

def test_side_pipeline_cross_language_and_unequal_syllables(tmp_path):
    """核心：跨语言 + 字数完全不等，旁路不做任何槽位/字数校验，正常出成品。"""
    base, p = _base(tmp_path, new_text="1|Hello world, a much longer English sentence\n2|日本語の歌詞もOK\n",
                    params={"language": "en"})
    cfg = _load(p)
    res = run(cfg, stage="lyric-edit", force=True)["lyric-edit"]
    work = base / "work"

    assert res["mode"] == "vocals"
    assert res["external_f0_injected"] is False
    for name in ("lyric_edit_raw.wav", "vocals_new.wav", "final.wav",
                 "ab_compare.wav", "lyric_edit_manifest.json"):
        assert (work / name).exists(), name

    data, sr = _read(work / "final.wav")
    assert sr == SR and data.shape[1] == 2
    # 旁路伴奏来自 input.instrumental 指向的外部文件，不往 work/ 拷贝
    assert len(data) == len(_read(base / "instrumental.wav")[0])
    assert np.max(np.abs(data)) < 1.0

    manifest = read_json(work / "lyric_edit_manifest.json")
    assert manifest["language"] == "en"
    assert manifest["external_f0_injected"] is False
    assert manifest["raw_sample_rate"] == SR

    # 旁路绝不写 P2~P6 / TUI 的产物
    for name in ("slots.json", "slots_new.json", "changed_lines.json",
                 "aligned_dry.wav", "aligned_dry.p5.wav", "align_boundaries.json",
                 "tui_offsets.json", "tts_dry.wav", "vocals_dry.wav"):
        assert not (work / name).exists(), f"旁路不应写 {name}"

    state = read_json(work / "state.json")
    assert state["stages"]["lyric-edit"]["status"] == "done"


def test_side_pipeline_full_mix_mode(tmp_path):
    base, p = _base(tmp_path, with_instrumental=False,
                    params={"mode": "full_mix"})
    cfg = _load(p)
    res = run(cfg, stage="lyric-edit", force=True)["lyric-edit"]
    work = base / "work"

    assert res["mode"] == "full_mix"
    manifest = read_json(work / "lyric_edit_manifest.json")
    assert "无法保证" in manifest["note"]
    assert manifest["external_f0_injected"] is False
    data, sr = _read(work / "final.wav")
    assert sr == SR and data.shape[1] == 2 and np.max(np.abs(data)) < 1.0
    log = (work / "log.jsonl").read_text(encoding="utf-8")
    assert "full_mix_no_instrumental_guard" in log


def test_side_pipeline_segments_replace_only_changed_regions(tmp_path):
    """给 segments 时，未改区间逐样本复用原唱。"""
    base, p = _base(tmp_path, params={"whole_song": False})
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["backends"]["lyric_edit"]["params"] = {"segments": [[1.20, 2.25]]}
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    # 提供原唱人声，验证未改区间逐样本一致
    vocals = base / "vocals.wav"
    _song(vocals, 3.45)
    data["input"]["vocals"] = str(vocals)
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    cfg = _load(p)
    res = run(cfg, stage="lyric-edit", force=True)["lyric-edit"]
    work = base / "work"
    assert res["segments_used"] is True and res["regions"] == 1

    original, _ = _read(vocals)
    original_mono = original.mean(axis=1)
    new_vocals, _ = _read(work / "vocals_new.wav")
    new_mono = new_vocals.mean(axis=1)
    assert len(new_mono) == len(original_mono)
    # 区间外保持原唱（淡化窗内会渐变，取远离边界的片段）
    assert np.array_equal(new_mono[:int(1.0 * SR)], original_mono[:int(1.0 * SR)])
    assert np.array_equal(new_mono[int(2.6 * SR):], original_mono[int(2.6 * SR):])
    # 区间内确实被替换
    assert not np.array_equal(new_mono[int(1.5 * SR):int(1.9 * SR)],
                              original_mono[int(1.5 * SR):int(1.9 * SR)])
    seg = read_json(work / "lyric_edit_segments.json")
    assert seg["segments"][0]["start"] == 1.20


def test_whole_song_ignores_segments(tmp_path):
    base, p = _base(tmp_path, params={"whole_song": True})
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["backends"]["lyric_edit"]["params"] = {"segments": [[1.20, 2.25]]}
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    res = run(_load(p), stage="lyric-edit", force=True)["lyric-edit"]
    assert res["segments_used"] is False and res["regions"] == 0


# ---------------------------------------------------------------- 失败不伪装成功

def test_missing_instrumental_reports_actionable_hint(tmp_path):
    base, p = _base(tmp_path, with_instrumental=False)
    cfg = _load(p)
    with pytest.raises(LyricSwapError) as exc:
        run(cfg, stage="lyric-edit", force=True)
    text = str(exc.value) + " " + (exc.value.hint or "")
    assert "instrumental" in text
    assert "p1" in text or "input.instrumental" in text


def test_upstream_returns_success_without_output_is_rejected(tmp_path):
    _, p = _base(tmp_path, module="tests.fake_backends:lyric_edit_no_output")
    with pytest.raises(AdapterError) as exc:
        run(_load(p), stage="lyric-edit", force=True)
    assert "没有生成预期产物" in str(exc.value)


def test_clipped_output_is_rejected(tmp_path):
    _, p = _base(tmp_path, module="tests.fake_backends:lyric_edit_clipped")
    with pytest.raises(LyricSwapError) as exc:
        run(_load(p), stage="lyric-edit", force=True)
    assert "削波" in str(exc.value)


def test_length_mismatch_over_limit_is_rejected(tmp_path):
    _, p = _base(tmp_path, module="tests.fake_backends:lyric_edit_short")
    with pytest.raises(LyricSwapError) as exc:
        run(_load(p), stage="lyric-edit", force=True)
    assert "偏差" in str(exc.value) and "max_length_diff_s" in str(exc.value)


def test_bad_segments_file_is_rejected(tmp_path):
    base, p = _base(tmp_path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["backends"]["lyric_edit"]["module"] = "tests.fake_backends:lyric_edit_bad_segments"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(LyricSwapError) as exc:
        run(_load(p), stage="lyric-edit", force=True)
    assert "区间非法" in str(exc.value) or "segments" in str(exc.value)


def test_missing_side_backend_reports_what_to_fill(tmp_path):
    base, p = _base(tmp_path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    del data["backends"]["lyric_edit"]
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        _load(p)
    assert "backends.lyric_edit.backend" in str(exc.value)


# ---------------------------------------------------------------- 编排与复用

def test_all_does_not_include_side_stage(tmp_path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(pipeline, "run_one",
                        lambda cfg, name, skip=False, force=False: (seen.append(name), {"ok": True})[1])
    from types import SimpleNamespace

    cfg = SimpleNamespace(work_dir=tmp_path / "work", get=lambda k, d=None: SR)
    pipeline.run(cfg, all_stages=True)
    assert seen == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
    seen.clear()
    pipeline.run(cfg, all_stages=True, insert_tui=True)
    assert seen == ["p1", "p2", "p3", "p4", "p5", "tui", "p6", "p7"]
    seen.clear()
    pipeline.run(cfg, stage="lyric-edit")
    assert seen == ["lyric-edit"]


def test_skip_reuses_side_artifacts(tmp_path):
    base, p = _base(tmp_path)
    cfg = _load(p)
    run(cfg, stage="lyric-edit", force=True)
    res = run(cfg, stage="lyric-edit", skip=True)
    assert res["lyric-edit"]["skipped"] is True
    assert (base / "work" / "lyric_edit_manifest.json").exists()


def test_validate_accepts_side_only_config(tmp_path):
    """纯旁路配置跑 validate 不该被要求补齐主链路五类 backend。"""
    from lyric_swap.cli import _is_side_only_config, main

    _, p = _base(tmp_path)
    assert _is_side_only_config(str(p)) is True
    assert main(["--config", str(p), "validate"]) == 0

    # 主链路配置（五类齐全）仍是主链路语义，不切旁路
    base2 = tmp_path / "m"
    base2.mkdir()
    _song(base2 / "song.wav")
    for n in ("lyrics.txt", "new.txt", "ref.wav"):
        (base2 / n).write_bytes(b"x")
    data = {
        "input": {"song": str(base2 / "song.wav"), "lyrics": str(base2 / "lyrics.txt"),
                  "new_lyrics": str(base2 / "new.txt"), "reference_voice": str(base2 / "ref.wav")},
        "work_dir": str(base2 / "work"), "backends": MAIN_BACKENDS,
    }
    p2 = base2 / "c.yaml"
    p2.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    assert _is_side_only_config(str(p2)) is False


def test_cli_registers_lyric_edit_subcommand():
    from lyric_swap.cli import build_parser

    p = build_parser()
    args = p.parse_args(["--config", "c.yaml", "lyric-edit", "--skip"])
    assert args.stage == "lyric-edit" and args.skip is True
    args = p.parse_args(["--config", "c.yaml", "lyric-edit", "--force"])
    assert args.stage == "lyric-edit" and args.force is True


def test_fallback_hint_points_to_side_command():
    from lyric_swap.pipeline import enrich_error
    from lyric_swap.utils.log import LyricSwapError

    exc = enrich_error("p3", LyricSwapError("第 2 句字数不匹配：原槽位 3 个，新词音节 12 个"))
    assert "lyric-edit" in (exc.hint or "")
