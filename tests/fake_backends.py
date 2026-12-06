"""端到端测试用的假后端：只验证流水线接线，不代表任何真实模型能力。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

_LAST_F0 = None


def _read(path):
    data, sr = sf.read(str(path), always_2d=True, dtype="float64")
    return data.mean(axis=1), sr


def separate(inputs, params):
    x, sr = _read(inputs["src"])
    Path(inputs["instrumental"]).parent.mkdir(parents=True, exist_ok=True)
    sf.write(inputs["instrumental"], 0.45 * x, sr, subtype="PCM_24")
    sf.write(inputs["vocals"], 0.8 * x, sr, subtype="PCM_24")
    return {}


def dereverb(inputs, params):
    shutil.copyfile(inputs["src"], inputs["dst"])
    return {}


def tts(inputs, params):
    text = inputs["text"]
    sr = 44100
    target = float(inputs.get("duration_hint_s") or 0.9)
    pad = 0.01
    char_dur = max(0.12, target / max(len(text), 1) - pad)
    chars = []
    pieces = []
    pos = 0.0
    for i, ch in enumerate(text):
        dur = char_dur
        t = np.arange(int(dur * sr)) / sr
        env = np.ones_like(t)
        n = int(0.01 * sr)
        env[:n] = np.linspace(0, 1, n)
        env[-n:] = np.linspace(1, 0, n)
        freq = 210.0 + 12.0 * i
        pieces.append((0.25 * env * np.sin(2 * np.pi * freq * t)).astype(np.float32))
        chars.append({"char": ch, "start": round(pos, 4), "end": round(pos + dur, 4)})
        pos += dur
        pieces.append(np.zeros(int(pad * sr), dtype=np.float32))
        pos += pad
    out = np.concatenate(pieces)
    sf.write(inputs["out_wav"], out, sr, subtype="PCM_24")
    return {"chars": chars, "out_wav": inputs["out_wav"]}


def set_f0_curve(values, hop_s=0.01):
    global _LAST_F0
    _LAST_F0 = np.asarray(values, dtype=np.float64)


def svc(inputs, params):
    if _LAST_F0 is None:
        raise RuntimeError("SVC 未收到外部 f0 曲线")
    if params.get("auto_f0") is not False or params.get("key_shift") != 0:
        raise RuntimeError("SVC 必须关闭自动 f0 预测且 key=0")
    shutil.copyfile(inputs["src"], inputs["dst"])
    return {"dst": inputs["dst"]}


# ---------------------------------------------------------------- 歌词编辑旁路假后端
# 只验证接线与产物契约，不代表任何真实模型能力。

def _fake_edit_wave(n, sr, amp=0.3, freq=440.0):
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def lyric_edit(inputs, params):
    """读 {src} 的时长，输出同长的假人声到 {dst}；可选写 segments_json。"""
    x, sr = _read(inputs["src"])
    out = _fake_edit_wave(len(x), sr)
    Path(inputs["dst"]).parent.mkdir(parents=True, exist_ok=True)
    sf.write(inputs["dst"], out, sr, subtype="PCM_24")
    segs = params.get("segments")
    if segs and inputs.get("segments_json"):
        Path(inputs["segments_json"]).write_text(
            json.dumps({"segments": [{"start": float(s), "end": float(e)} for s, e in segs]},
                       ensure_ascii=False), encoding="utf-8")
    return {"dst": inputs["dst"]}


def lyric_edit_no_output(inputs, params):
    """模拟上游退出码 0 但没写产物，用于验证不伪装成功。"""
    return {"note": "nothing written"}


def lyric_edit_clipped(inputs, params):
    x, sr = _read(inputs["src"])
    sf.write(inputs["dst"], np.full(len(x), 1.5, dtype=np.float32), sr, subtype="PCM_24")
    return {"dst": inputs["dst"]}


def lyric_edit_short(inputs, params):
    x, sr = _read(inputs["src"])
    sf.write(inputs["dst"], _fake_edit_wave(max(1, len(x) // 2), sr), sr, subtype="PCM_24")
    return {"dst": inputs["dst"]}


def lyric_edit_bad_segments(inputs, params):
    """写出格式非法的 segments，用于验证阶段不会静默忽略。"""
    x, sr = _read(inputs["src"])
    sf.write(inputs["dst"], _fake_edit_wave(len(x), sr), sr, subtype="PCM_24")
    if inputs.get("segments_json"):
        Path(inputs["segments_json"]).write_text(
            json.dumps({"segments": [{"start": 2.0, "end": 1.0}]}, ensure_ascii=False),
            encoding="utf-8")
    return {"dst": inputs["dst"]}
