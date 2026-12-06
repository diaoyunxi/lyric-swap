"""TUI 自检：全部无 TTY、无模型权重、无 curses 弹窗。

交互层通过 ctx.extra["tui_driver"] 注入脚本化驱动，纯逻辑层直接调用。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

from lyric_swap import pipeline, p5_tui
from lyric_swap.config import ConfigError, load_config
from lyric_swap.runtime import Context
from lyric_swap.tui_model import (OFFSETS_FILE, TuiSession, TuiState, parse_offsets,
                                  render_aligned, render_line, rows_from_slots)
from lyric_swap.utils.log import LyricSwapError, StageCancelled, get_logger
from lyric_swap.utils.schema import write_json

SR = 44100
HOP = 0.01


def _slots() -> list[dict]:
    """3 句 × 3 字，每字 0.35s，句间 0.1s 静音；第 2 句改写。"""
    out = []
    for lid in (1, 2, 3):
        for i in range(3):
            idx = (lid - 1) * 3 + i
            s = (lid - 1) * 1.15 + i * 0.35
            frames = max(1, int(round(0.35 / HOP)))
            out.append({
                "idx": idx, "line": lid, "char": "啊", "pinyin": "a1",
                "start": round(s, 4), "end": round(s + 0.35, 4),
                "f0_hz": [220.0] * frames, "vuv": [1] * frames,
                "energy": 0.5, "editable": True, "f0_suspect": False,
            })
    return out


def _baseline() -> np.ndarray:
    """第 2 句：底噪 0.05，中间字里放一个局部脉冲，便于无歧义地检测读音位移。"""
    x = np.zeros(int(3.45 * SR), dtype=np.float64)
    for s in (1.15, 1.50, 1.85):
        a, b = int(round(s * SR)), int(round((s + 0.35) * SR))
        x[a:b] = 0.05
    a = int(round(1.62 * SR))
    x[a:a + int(0.01 * SR)] = 0.9
    return x.astype(np.float32)


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    x = _baseline()
    sf.write(work / "aligned_dry.p5.wav", x, SR)
    sf.write(work / "aligned_dry.wav", x, SR)
    slots = _slots()
    write_json(work / "slots_new.json", slots)
    write_json(work / "changed_lines.json", [2])
    write_json(work / "align_boundaries.json", [
        {"idx": s["idx"], "line": s["line"], "char": s["char"],
         "expected_start": s["start"], "expected_end": s["end"],
         "cut_shift_ms": 1.0, "stretch_ratio": 1.0,
         "realized_start": s["start"], "realized_end": s["end"], "error_ms": 1.0}
        for s in slots if s["line"] == 2
    ])
    write_json(work / "aligned_manifest.json", {"lines": {}})
    return work


def _rows():
    return rows_from_slots(_slots(), [2])


# ---------------------------------------------------------------- 状态机

def test_tui_state_move_clamp_and_reset():
    rows = _rows()
    st = TuiState(rows, step_ms=5.0, coarse_factor=5, max_offset_ms=20.0)
    assert set(st.offsets) == {3, 4, 5}

    ok, msg = st.move_current(+1)
    assert ok and st.offsets[3] == 5.0 and "+5.0" in msg
    st.move_current(+1, coarse=True)          # +25ms，被钳到 +20
    assert st.offsets[3] == 20.0
    ok, msg = st.move_current(+1)
    assert not ok and "上限" in msg            # 到顶后明确告知，不静默
    assert st.offsets[3] == 20.0

    st.select(2)
    for _ in range(10):
        st.move_current(-1, coarse=True)
    assert st.offsets[5] == -20.0
    assert st.reset_current() and st.offsets[5] == 0.0
    assert st.offsets[3] == 20.0              # 只复位当前字
    st.reset_all()
    assert all(v == 0.0 for v in st.offsets.values())


def test_tui_state_validate_rejects_wrong_keys_and_out_of_range():
    rows = _rows()
    st = TuiState(rows, max_offset_ms=20.0)
    st.offsets[3] = 999.0
    assert any("超出" in p for p in st.validate())
    st.offsets[3] = 0.0
    del st.offsets[4]
    assert any("键集合" in p for p in st.validate())


def test_tui_offsets_roundtrip_and_parse_errors():
    rows = _rows()
    st = TuiState(rows, step_ms=5.0, coarse_factor=5, max_offset_ms=20.0)
    st.offsets[4] = -10.0
    data = st.to_dict()
    assert data["version"] == 1 and data["offsets"]["4"] == -10.0
    parsed = parse_offsets(json.loads(json.dumps(data)), rows, 20.0)
    assert parsed[4] == -10.0 and parsed[3] == 0.0

    with pytest.raises(LyricSwapError) as exc:
        parse_offsets({"version": 1, "offsets": {"999": 5.0}}, rows, 20.0)
    assert "不一致" in str(exc.value)
    with pytest.raises(LyricSwapError) as exc:
        parse_offsets({"version": 99, "offsets": {}}, rows, 20.0)
    assert "版本" in str(exc.value)
    with pytest.raises(LyricSwapError) as exc:
        parse_offsets({"version": 1, "offsets": {"3": 50.0}}, rows, 20.0)
    assert "超出" in str(exc.value)


# ---------------------------------------------------------------- 音频渲染

def test_render_line_actually_moves_audio():
    """偏移必须作用到波形上，不能只改元数据。"""
    baseline = _baseline()
    line = [s for s in _slots() if s["line"] == 2]
    sr = SR
    off = 20  # ms
    n = int(round((line[-1]["end"] - line[0]["start"]) * sr))

    zero = render_line(baseline, line, {}, sr, fade_ms=5.0, max_offset_ms=20.0)
    moved = render_line(baseline, line, {4: float(off)}, sr,
                        fade_ms=5.0, max_offset_ms=20.0)
    assert len(zero) == len(moved) == n
    assert not np.array_equal(zero, moved)

    # 第 2 个字（idx=4）里的脉冲应整体右移约 20ms，且幅度不被重叠归一化吃掉
    lo = int(round((line[1]["start"] - line[0]["start"]) * sr))
    hi = int(round((line[1]["end"] - line[0]["start"]) * sr))
    window = slice(lo - int(0.03 * sr), hi + int(0.03 * sr))
    a = lo - int(0.03 * sr)
    peak0 = a + int(np.argmax(zero[window]))
    peak1 = a + int(np.argmax(moved[window]))
    delta_ms = (peak1 - peak0) / sr * 1000.0
    assert abs(delta_ms - off) < 3.0, f"读音移动 {delta_ms:.1f}ms，期望 ~{off}ms"
    assert moved[peak1] > 0.8, "响亮片段不能被相邻字重叠归一化衰减"
    assert np.max(np.abs(moved)) <= 1.0


def test_render_aligned_preserves_unchanged_regions_exactly():
    baseline = _baseline()
    # 给未改区间加一点非零内容，验证逐样本保留
    baseline = baseline.copy()
    baseline[:int(1.0 * SR)] += 0.02
    baseline[int(2.4 * SR):] += 0.03
    slots = _slots()
    out = render_aligned(baseline, slots, [2], {4: 15.0}, SR)
    assert len(out) == len(baseline)
    assert np.array_equal(out[:int(1.0 * SR)], baseline[:int(1.0 * SR)])
    assert np.array_equal(out[int(2.4 * SR):], baseline[int(2.4 * SR):])
    assert not np.array_equal(out[int(1.5 * SR):int(1.8 * SR)],
                              baseline[int(1.5 * SR):int(1.8 * SR)])


# ---------------------------------------------------------------- 保存 / 会话

def test_session_save_writes_offsets_and_updates_boundaries(tmp_path):
    work = _work(tmp_path)
    slots = _slots()
    rows = rows_from_slots(slots, [2])
    st = TuiState(rows, max_offset_ms=20.0)
    st.offsets[4] = 10.0
    sess = TuiSession(work, SR, slots, [2], st, max_offset_ms=20.0)

    before = sf.read(work / "aligned_dry.wav", dtype="float64")[0]
    res = sess.save()
    after = sf.read(work / "aligned_dry.wav", dtype="float64")[0]

    assert res["chars"] == 3 and res["shifted"] == 1
    assert (work / OFFSETS_FILE).exists()
    data = json.loads((work / OFFSETS_FILE).read_text(encoding="utf-8"))
    assert data["offsets"]["4"] == 10.0
    assert len(after) == len(before)
    assert not np.array_equal(before, after)          # 真的改了音频
    assert np.array_equal(after[:int(1.0 * SR)], before[:int(1.0 * SR)])

    boundaries = json.loads((work / "align_boundaries.json").read_text(encoding="utf-8"))
    b4 = next(b for b in boundaries if b["idx"] == 4)
    assert b4["tui_shift_ms"] == 10.0
    assert b4["realized_start"] == b4["expected_start"]  # 槽位区间不动
    assert b4["error_ms"] == pytest.approx(1.0, abs=0.01)  # 边界误差不受取样偏移影响
    manifest = json.loads((work / "aligned_manifest.json").read_text(encoding="utf-8"))
    assert manifest["tui_offsets_file"].endswith(OFFSETS_FILE)


def test_session_save_is_idempotent_from_p5_baseline(tmp_path):
    """两次保存同样的偏移，结果必须逐样本一致（不会把偏移叠加两次）。"""
    work = _work(tmp_path)
    slots = _slots()
    rows = rows_from_slots(slots, [2])

    st1 = TuiState(rows, max_offset_ms=20.0)
    st1.offsets[3] = 15.0
    TuiSession(work, SR, slots, [2], st1, max_offset_ms=20.0).save()
    first = sf.read(work / "aligned_dry.wav", dtype="float64")[0].copy()

    st2 = TuiState.from_dict(json.loads((work / OFFSETS_FILE).read_text()), rows,
                             max_offset_ms=20.0)
    TuiSession(work, SR, slots, [2], st2, max_offset_ms=20.0).save()
    second = sf.read(work / "aligned_dry.wav", dtype="float64")[0]
    assert np.array_equal(first, second)


def test_preview_writes_wav_even_without_player(tmp_path):
    work = _work(tmp_path)
    slots = _slots()
    st = TuiState(rows_from_slots(slots, [2]), max_offset_ms=20.0)
    sess = TuiSession(work, SR, slots, [2], st, player_template="", max_offset_ms=20.0)
    ok, msg = sess.preview_char()
    assert ok is False and "tui.audio_player" in msg
    assert (work / "tui" / "preview_char_3.wav").exists()
    info = sf.info(work / "tui" / "preview_char_3.wav")
    assert info.samplerate == SR
    ok, msg = sess.preview_line()
    assert (work / "tui" / "preview_line_2.wav").exists()


def test_preview_player_command_receives_file(tmp_path):
    """播放器命令由运行时 config 提供；脚本记录 argv 验证 {file} 真的被替换。"""
    work = _work(tmp_path)
    script = tmp_path / "fake_player.py"
    script.write_text(
        "import sys, pathlib\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "p.with_suffix('.played.txt').write_text(' '.join(sys.argv[2:]), encoding='utf-8')\n",
        encoding="utf-8")
    slots = _slots()
    st = TuiState(rows_from_slots(slots, [2]), max_offset_ms=20.0)
    sess = TuiSession(work, SR, slots, [2], st,
                      player_template=f"python {script} {{file}} {{sr}} {{duration}}",
                      max_offset_ms=20.0)
    ok, msg = sess.preview_char()
    assert ok, msg
    played = work / "tui" / "preview_char_3.played.txt"
    assert played.exists()                      # 命令确实执行了
    assert played.read_text(encoding="utf-8").startswith(str(SR))  # {sr} 被替换
    assert (work / "tui" / "preview_char_3.wav").exists()          # WAV 未被覆盖


# ---------------------------------------------------------------- 阶段编排

def _ctx(work: Path, *, driver=None, skip=False) -> Context:
    cfg = SimpleNamespace(get=lambda k, d=None: 44100 if k == "sr" else d,
                          work_dir=work, source=work / "config.yaml")
    # ctx.param 走 cfg.get("params." + key)
    def _get(key, default=None):
        if key == "sr":
            return 44100
        if key.startswith("params.tui."):
            leaf = key.rsplit(".", 1)[-1]
            return {"step_ms": 5.0, "coarse_factor": 5, "max_offset_ms": 20.0,
                    "preview_context_ms": 80.0, "preview_fade_ms": 5.0,
                    "audio_player": "", "player_timeout_s": 30.0,
                    "auto_in_all": False}.get(leaf, default)
        return default
    cfg.get = _get
    return Context(cfg=cfg, work=work, logger=get_logger("test.tui"),
                   skip=skip, force=False, extra={"tui_driver": driver} if driver else {})


def test_tui_stage_saves_via_scripted_driver(tmp_path):
    work = _work(tmp_path)

    def driver(session: TuiSession) -> str:
        session.state.move_current(+1)
        session.state.select(1)
        session.state.move_current(-1, coarse=True)
        session.preview_char()
        return "saved"

    res = p5_tui.run(_ctx(work, driver=driver))
    assert res["saved"] is True and res["shifted"] == 2
    data = json.loads((work / OFFSETS_FILE).read_text(encoding="utf-8"))
    assert data["offsets"]["3"] == 5.0
    assert data["offsets"]["4"] == -20.0
    assert (work / "tui" / "preview_char_4.wav").exists()


def test_tui_stage_discard_writes_nothing_and_exits_nonzero(tmp_path):
    work = _work(tmp_path)
    before = (work / "aligned_dry.wav").read_bytes()

    def driver(session: TuiSession) -> str:
        session.state.move_current(+1)
        return "discard"

    with pytest.raises(StageCancelled) as exc:
        p5_tui.run(_ctx(work, driver=driver))
    assert exc.value.code != 0
    assert not (work / OFFSETS_FILE).exists()
    assert (work / "aligned_dry.wav").read_bytes() == before


def test_tui_stage_skip_reuses_saved_offsets(tmp_path):
    work = _work(tmp_path)
    write_json(work / OFFSETS_FILE, TuiState(_rows(), max_offset_ms=20.0).to_dict())
    res = p5_tui.run(_ctx(work, skip=True))
    assert res["skipped"] is True
    assert "offsets" in res


def test_tui_stage_requires_tty_when_no_driver(tmp_path):
    work = _work(tmp_path)
    with pytest.raises(LyricSwapError) as exc:
        p5_tui.run(_ctx(work))
    assert "TTY" in str(exc.value) or "curses" in str(exc.value)
    assert not (work / OFFSETS_FILE).exists()


def test_reuse_validates_tui_offsets_with_config(tmp_path):
    """防回归：_check_json 必须收到 cfg，否则 tui_offsets.json 复用会误报 NameError。"""
    from lyric_swap.utils.reuse import validate_stage_artifacts

    work = _work(tmp_path)
    st = TuiState(_rows(), max_offset_ms=20.0)
    st.offsets[4] = 10.0
    write_json(work / OFFSETS_FILE, st.to_dict())

    class _Cfg:
        def get(self, key, default=None):
            return {"sr": 44100, "params.tui.max_offset_ms": 20.0}.get(key, default)

    assert validate_stage_artifacts("tui", work, _Cfg()) == []

    # 偏移越界必须被拦住，而不是静默复用
    bad = st.to_dict()
    bad["offsets"]["4"] = 999.0
    write_json(work / OFFSETS_FILE, bad)
    problems = validate_stage_artifacts("tui", work, _Cfg())
    assert problems and "tui_offsets.json" in problems[0]


def test_all_inserts_tui_between_p5_and_p6(tmp_path, monkeypatch):
    """all --tui 的阶段顺序：p5 → tui → p6；默认 all 不含 tui。"""
    seen: list[str] = []
    monkeypatch.setattr(pipeline, "run_one",
                        lambda cfg, name, skip=False, force=False: (seen.append(name), {"ok": True})[1])
    cfg = SimpleNamespace(work_dir=tmp_path / "work", get=lambda k, d=None: 44100)
    pipeline.run(cfg, all_stages=True, insert_tui=True)
    assert seen == ["p1", "p2", "p3", "p4", "p5", "tui", "p6", "p7"]
    seen.clear()
    pipeline.run(cfg, all_stages=True, insert_tui=False)
    assert seen == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]


def test_cli_registers_tui_subcommand_and_tui_flag():
    from lyric_swap.cli import build_parser

    p = build_parser()
    args = p.parse_args(["--config", "c.yaml", "tui", "--skip"])
    assert args.stage == "tui" and args.skip is True
    args = p.parse_args(["--config", "c.yaml", "--tui", "all"])
    assert args.tui is True and args.stage == "all"


# ---------------------------------------------------------------- 配置校验

def _cfg_data(tmp_path: Path) -> dict:
    for n in ("song.wav", "lyrics.txt", "new.txt", "ref.wav"):
        (tmp_path / n).write_bytes(b"x")
    return {
        "input": {"song": str(tmp_path / "song.wav"), "lyrics": str(tmp_path / "lyrics.txt"),
                  "new_lyrics": str(tmp_path / "new.txt"), "reference_voice": str(tmp_path / "ref.wav")},
        "work_dir": str(tmp_path / "work"),
        "backends": {
            "separate": {"backend": "command", "command": "sep --src {src}"},
            "align": {"backend": "builtin"}, "f0": {"backend": "builtin"},
            "tts": {"backend": "command", "command": "tts --out {out_wav}"},
            "svc": {"backend": "command", "command": "svc --src {src} --dst {dst} --f0 {f0}",
                    "supports_external_f0": True},
        },
    }


def _load(tmp_path: Path, data: dict):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_config(p)


def test_config_rejects_bad_tui_player_and_ranges(tmp_path):
    data = _cfg_data(tmp_path)
    data["params"] = {"tui": {"audio_player": "ffplay {unknown}"}}
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "未知占位" in str(exc.value)

    data["params"]["tui"] = {"audio_player": "ffplay -nodisp"}
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "{file}" in str(exc.value)

    data["params"]["tui"] = {"max_offset_ms": 99.0}
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "max_offset_ms" in str(exc.value)

    data["params"]["tui"] = {"step_ms": 30.0, "max_offset_ms": 10.0}
    with pytest.raises(ConfigError) as exc:
        _load(tmp_path, data)
    assert "step_ms" in str(exc.value)


def test_config_accepts_valid_tui_player(tmp_path):
    data = _cfg_data(tmp_path)
    data["params"] = {"tui": {"audio_player": "ffplay -nodisp -autoexit {file}",
                              "max_offset_ms": 15.0, "step_ms": 5.0}}
    cfg = _load(tmp_path, data)
    assert cfg.get("params.tui.audio_player").startswith("ffplay")
