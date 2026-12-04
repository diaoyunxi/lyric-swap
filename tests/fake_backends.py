"""端到端测试用的假后端：只验证流水线接线，不代表任何真实模型能力。"""
from __future__ import annotations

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
