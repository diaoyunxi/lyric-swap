from __future__ import annotations

import numpy as np

SR = 44100
HOP = 0.01


def make_slots(n=6, dur=0.3, line=1, f0=220.0, start0=0.0):
    slots = []
    for i in range(n):
        frames = max(1, int(round(dur / HOP)))
        s = start0 + i * dur
        slots.append({
            "idx": i,
            "line": line,
            "char": "啊",
            "pinyin": "a1",
            "start": round(s, 4),
            "end": round(s + dur, 4),
            "f0_hz": [round(f0, 2)] * frames,
            "vuv": [1] * frames,
            "energy": 0.5,
            "editable": True,
            "f0_suspect": False,
        })
    return slots


def tone(freq=220.0, dur=0.3, sr=SR, amp=0.3):
    t = np.arange(int(round(dur * sr))) / sr
    env = np.ones_like(t)
    n = max(1, int(0.01 * sr))
    env[:n] = np.linspace(0, 1, n)
    env[-n:] = np.linspace(1, 0, n)
    return (amp * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(dur=0.05, sr=SR):
    return np.zeros(int(round(dur * sr)), dtype=np.float32)
