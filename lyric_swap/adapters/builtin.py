"""纯代码内置适配器：仅 f0 与字级对齐。

这两个实现不依赖任何权重，作为没有外部模型时的兜底/自检路径，
精度明显低于专用模型，config 注释里已标注。分离、TTS、SVC 没有内置实现。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..utils.align import energy_align_chars
from ..utils.audio import load_audio, rms_envelope, to_mono
from ..utils.log import get_logger
from .base import BaseAdapter

logger = get_logger("adapter.builtin")


class BuiltinAlignAdapter(BaseAdapter):
    kind = "align"

    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        audio = load_audio(inputs["audio"], sr=int(inputs.get("sr", 44100)), mono=True)
        chars = list(inputs.get("chars") or [])
        ts = energy_align_chars(audio, chars, int(inputs.get("sr", 44100)))
        logger.warning("使用内置能量对齐（无模型），字边界精度有限，建议接入强制对齐模型")
        return {"chars": ts}


class BuiltinF0Adapter(BaseAdapter):
    kind = "f0"

    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        sr = int(inputs.get("sr", 44100))
        hop_s = float(inputs.get("hop_s", 0.01))
        x = to_mono(load_audio(inputs["audio"], sr=sr, mono=True))
        f0, conf = self._autocorr_f0(x, sr, hop_s)
        logger.warning("使用内置自相关 f0 估计（无模型），噪声与和声场景容易出错")
        return {"f0_hz": f0, "confidence": conf, "hop_s": hop_s}

    @staticmethod
    def _autocorr_f0(x: np.ndarray, sr: int, hop_s: float,
                     fmin: float = 55.0, fmax: float = 1100.0) -> tuple[np.ndarray, np.ndarray]:
        hop = max(1, int(round(hop_s * sr)))
        win = max(hop * 3, int(round(0.04 * sr)))
        n = max(1, int(np.ceil(len(x) / hop)))
        f0 = np.zeros(n, dtype=np.float64)
        conf = np.zeros(n, dtype=np.float64)
        lag_min = max(2, int(sr / fmax))
        lag_max = min(win - 2, int(sr / fmin))
        if lag_max <= lag_min:
            return f0, conf
        for i in range(n):
            seg = x[i * hop:i * hop + win]
            if len(seg) < win:
                seg = np.pad(seg, (0, win - len(seg)))
            seg = seg - np.mean(seg)
            e = float(np.dot(seg, seg))
            if e < 1e-10:
                continue
            ac = np.correlate(seg, seg, mode="full")[win - 1:]
            ac = ac / (ac[0] + 1e-12)
            region = ac[lag_min:lag_max]
            if region.size == 0:
                continue
            k = int(np.argmax(region))
            c = float(region[k])
            if c > 0.3:
                lag = lag_min + k
                f0[i] = sr / lag
                conf[i] = c
        return f0, conf
