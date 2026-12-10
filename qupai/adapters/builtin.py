"""纯代码内置适配器：separate / f0 / align。

这三个实现不依赖任何权重，作为没有外部模型时的兜底/自检路径。
精度明显低于专用模型，config 注释与 quality_report 都会标注这一点。
TTS、SVC 没有内置实现：那两格必须接真实模型，框架不会伪造推理结果。

通用修复（不针对任何具体歌曲）：
- separate：中置抵消 + 自适应 beta + 两轨泄漏自检，结果写 separation_quality.json；
- f0：候选阶段识别「半周期误选」并回落基频，专治整段一致倍频
  （邻域参考自己也错时，后处理里的八度修正检测不到）；
- align：静音感知 VAD，字只分配到人声活跃段，前奏/间奏/尾奏不占字时间。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ..utils.align import (align_chars_in_regions, detect_vocal_regions,
                           energy_align_chars)
from ..utils.audio import load_audio, to_mono
from ..utils.log import AdapterError, get_logger
from .base import BaseAdapter

logger = get_logger("adapter.builtin")


def _safe(y: np.ndarray) -> np.ndarray:
    m = float(np.max(np.abs(y))) + 1e-12
    if m > 0.98:
        y = y * (0.98 / m)
    return np.clip(y, -0.98, 0.98).astype(np.float32)


class BuiltinSeparateAdapter(BaseAdapter):
    """无权重粗分离：中置声道抵消（mid/side）。

    主唱通常摆在声场中央，side=(L-R)/2 里中置成分被抵消；用 mid 减去一部分
    side 估计人声，再从左右声道各减掉它得到伴奏。**两轨必然互相泄漏**，
    中置低频伴奏也会被削弱——这是无模型方案的物理代价，绝不标注为模型输出。
    """

    kind = "separate"

    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        src = Path(inputs["src"])
        x, sr = sf.read(str(src), dtype="float64", always_2d=True)
        if x.shape[1] < 2:
            raise AdapterError(
                "内置 separate 需要立体声输入",
                hint="单声道素材请接真实分离模型（backends.separate.backend: command/python），"
                     "中置抵消对单声道无意义",
            )
        if sr != 44100:
            from math import gcd

            g = gcd(int(sr), 44100)
            x = resample_poly(x, 44100 // g, sr // g, axis=0)
            sr = 44100
        L, R = x[:, 0], x[:, 1]
        mid, side = 0.5 * (L + R), 0.5 * (L - R)
        # 自适应 beta：mid 与 side 越相关，说明中置成分越弱，少减一点 side
        step = 97
        m, s = mid[::step], side[::step]
        corr = float(np.corrcoef(m, s)[0, 1]) if m.size > 2 else 0.0
        beta = float(np.clip(0.5 * (1.0 - abs(corr)), 0.15, 0.75))
        voc = mid - beta * side
        inst = 0.5 * ((L - voc) + (R - voc))
        inst, voc = _safe(inst), _safe(voc)

        ip, vp = Path(inputs["instrumental"]), Path(inputs["vocals"])
        ip.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ip), inst, sr, subtype="PCM_24")
        sf.write(str(vp), voc, sr, subtype="PCM_24")

        # 泄漏自检：两轨相关性高 = 分离质量差，如实落盘，不静默当成功
        leak = float(np.corrcoef(inst[::step], voc[::step])[0, 1]) if voc.size > 2 else 0.0
        note = {
            "method": "stereo mid/side center cancellation (no model weights)",
            "beta": round(beta, 4),
            "duration_s": round(len(voc) / sr, 3),
            "inst_voc_correlation": round(leak, 4),
            "leak_suspected": bool(abs(leak) > 0.30),
            "warning": "两轨互相泄漏且中置低频被削弱，非模型分离结果；"
                       "f0 提取会受伴奏残留干扰，成品请接 MDX / BS-Roformer 类分离模型",
        }
        quality_p = self.work_dir / "separation_quality.json"
        quality_p.parent.mkdir(parents=True, exist_ok=True)
        quality_p.write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
        if note["leak_suspected"]:
            logger.warning("内置粗分离两轨相关系数 %.3f，泄漏明显；建议接真实分离模型", leak)
        logger.warning("使用内置中置抵消分离（无模型），两轨必然互相泄漏，不建议用于成品")
        return {"instrumental": str(ip), "vocals": str(vp)}


class BuiltinAlignAdapter(BaseAdapter):
    kind = "align"

    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        sr = int(inputs.get("sr", 44100))
        audio = load_audio(inputs["audio"], sr=sr, mono=True)
        chars = list(inputs.get("chars") or [])
        hop_s = 0.01
        regions = detect_vocal_regions(
            audio, sr, hop_s,
            percentile=float(self.cfg.get("params.p2.vad_percentile", 35.0)),
            min_region_s=float(self.cfg.get("params.p2.vad_min_region_s", 0.4)),
            max_gap_s=float(self.cfg.get("params.p2.vad_max_gap_s", 0.35)),
        )
        # 与 P2 coarse 使用同一组字长配置：这个 adapter 也是 P4 在 TTS 没返回
        # 字级时间戳时的回退路径。旧实现没透传，导致 params.p2.char_duration_mode
        # 对 P2 生效、对 P4 回退却不生效（「声明了只在一半路径接线」的假可调键）。
        mode = str(self.cfg.get("params.p2.char_duration_mode", "energy") or "energy")
        ts = align_chars_in_regions(
            audio, chars, sr, regions, hop_s,
            mode=mode,
            energy_alpha=float(self.cfg.get("params.p2.char_duration_energy_alpha", 0.35)),
            min_ratio=float(self.cfg.get("params.p2.char_duration_min_ratio", 0.45)),
            max_ratio=float(self.cfg.get("params.p2.char_duration_max_ratio", 2.2)),
        ) if regions else energy_align_chars(audio, chars, sr, hop_s)
        logger.warning("使用内置静音感知对齐（无模型，字长模式=%s），字边界精度有限，"
                       "建议接入强制对齐模型", mode)
        return {"chars": ts}


class BuiltinF0Adapter(BaseAdapter):
    kind = "f0"

    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        sr = int(inputs.get("sr", 44100))
        hop_s = float(inputs.get("hop_s", 0.01))
        x = to_mono(load_audio(inputs["audio"], sr=sr, mono=True))
        suppress = bool(self.cfg.get("params.f0.octave_suppress", True))
        f0, conf = self._autocorr_f0(x, sr, hop_s, octave_suppress=suppress)
        logger.warning("使用内置自相关 f0 估计（无模型），噪声与和声场景容易出错")
        return {"f0_hz": f0, "confidence": conf, "hop_s": hop_s}

    @staticmethod
    def _pick_fundamental_lag(ac: np.ndarray, best_lag: int, lag_max: int,
                              octave_suppress: bool = True) -> tuple[int, float]:
        """从自相关曲线里选基频 lag（可独立单测，不依赖音频素材）。

        整段一致倍频时 argmax 常落在真周期的一半：此时 2*lag 处自相关明显
        更高，说明当前 lag 只是半周期，改选 2*lag（回落基频）。用严格
        >1.02 阈值，避免纯周期信号在 2T 处 ac 近似相等被误降到低八度；
        最多回溯两次，防止极端情况无限折半。
        """
        lag = int(best_lag)
        c = float(ac[lag])
        if octave_suppress:
            for _ in range(2):
                cand = lag * 2
                if cand >= lag_max or cand >= ac.size:
                    break
                v = float(ac[cand])
                if v > c * 1.02:
                    lag, c = cand, v
                else:
                    break
        return lag, c

    @staticmethod
    def _autocorr_f0(x: np.ndarray, sr: int, hop_s: float,
                     fmin: float = 55.0, fmax: float = 1100.0,
                     octave_suppress: bool = True,
                     confidence_floor: float = 0.30) -> tuple[np.ndarray, np.ndarray]:
        """逐帧自相关 f0 + 置信度。"""
        hop = max(1, int(round(hop_s * sr)))
        win = max(hop * 3, int(round(0.04 * sr)))
        n = max(1, int(np.ceil(len(x) / hop)))
        f0 = np.zeros(n, dtype=np.float64)
        conf = np.zeros(n, dtype=np.float64)
        lag_min = max(2, int(sr / fmax))
        lag_max = min(win - 2, int(sr / fmin))
        if lag_max <= lag_min + 2:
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
            if region.size < 3:
                continue
            k = int(np.argmax(region))
            best_lag = lag_min + k
            c = float(region[k])
            if c <= confidence_floor:
                continue
            lag, c = BuiltinF0Adapter._pick_fundamental_lag(
                ac, best_lag, lag_max, octave_suppress)
            f0[i] = sr / lag
            conf[i] = c
        return f0, conf
