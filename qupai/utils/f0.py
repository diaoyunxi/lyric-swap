"""f0 后处理：倍频修正、中值滤波、空洞插值、VUV、颤音合并、滑音保留、八度打标。"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

HOP_S = 0.01


def frames_for(duration_s: float, hop_s: float = HOP_S) -> int:
    return max(1, int(round(float(duration_s) / float(hop_s))))


def hz_to_semitone(f0: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(np.maximum(np.asarray(f0, dtype=np.float64), 1e-6) / 440.0)


def semitone_to_hz(st: np.ndarray) -> np.ndarray:
    return 440.0 * np.power(2.0, np.asarray(st, dtype=np.float64) / 12.0)


def _nanmedian_filter(x: np.ndarray, win: int) -> np.ndarray:
    """对含 NaN 的序列做滑动中值滤波，忽略 NaN。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    half = max(1, win // 2)
    out = np.full(n, np.nan)
    for i in range(n):
        seg = x[max(0, i - half):min(n, i + half + 1)]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = float(np.median(seg))
    return out


def _fill_short_gaps(values: np.ndarray, valid: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """线性插值短空洞，返回 (新值, 新有效掩码)。"""
    v = np.asarray(values, dtype=np.float64).copy()
    ok = np.asarray(valid, dtype=bool).copy()
    n = len(v)
    i = 0
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        gap = j - i
        left = i - 1 if i - 1 >= 0 and ok[i - 1] else None
        right = j if j < n and ok[j] else None
        if gap <= max_gap and left is not None and right is not None:
            lv, rv = v[left], v[right]
            for k in range(i, j):
                alpha = (k - left) / float(right - left)
                v[k] = lv * (1 - alpha) + rv * alpha
                ok[k] = True
        i = j
    return v, ok


def _guard_reference(logf: np.ndarray, valid: np.ndarray, half: int = 25,
                     guard: int = 4) -> np.ndarray:
    """用左右邻域（跳过中间 guard 帧）的中值作为参考，避免持续倍频段污染参考值。"""
    n = len(logf)
    ref = np.full(n, np.nan)
    global_med = float(np.nanmedian(logf)) if np.any(np.isfinite(logf)) else np.nan
    for i in range(n):
        idx = np.r_[max(0, i - half):max(0, i - guard), min(n, i + guard + 1):min(n, i + half + 1)]
        vals = logf[idx]
        vals = vals[np.isfinite(vals)]
        ref[i] = float(np.median(vals)) if vals.size >= 3 else global_med
    return ref


def _octave_fix(f0: np.ndarray, valid: np.ndarray, ratio: float = 1.6,
                win: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """把偏离邻域参考超过一个八度的帧拉回最近八度，并标记可疑。"""
    f0 = np.asarray(f0, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    logf = np.where(valid & (f0 > 0), np.log2(np.maximum(f0, 1e-6)), np.nan)
    half = max(12, win * 3)
    med = _guard_reference(logf, valid, half=half, guard=max(3, win // 2))
    out = f0.copy()
    suspect = np.zeros(len(f0), dtype=bool)
    for i in range(len(f0)):
        if not valid[i] or not np.isfinite(med[i]):
            continue
        diff = logf[i] - med[i]
        if abs(diff) >= math.log2(ratio):
            shift = round(diff)
            if abs(shift) >= 1:
                # diff>0 表示当前帧高于邻域参考，应向下折回，反之向上
                out[i] = f0[i] * (2.0 ** (-shift))
                suspect[i] = True
    # 修正后再做一次中值滤波，压掉残余毛刺
    log_out = np.where(out > 0, np.log2(np.maximum(out, 1e-6)), np.nan)
    sm = _nanmedian_filter(log_out, 5)
    fixed = np.where(np.isfinite(sm), 2.0 ** sm, out)
    return fixed, suspect


def _merge_vibrato(f0: np.ndarray, vuv: np.ndarray, hop_s: float,
                   rate_range: tuple[float, float] = (4.0, 8.0),
                   max_depth_st: float = 1.0,
                   min_dur_s: float = 0.35,
                   max_glide_st: float = 3.0) -> tuple[np.ndarray, list[dict]]:
    """检测并合并颤音为单一持续音；明显滑音（趋势跨度大）保留。"""
    out = f0.copy()
    notes: list[dict] = []
    n = len(f0)
    i = 0
    while i < n:
        if vuv[i] <= 0 or f0[i] <= 0:
            i += 1
            continue
        j = i
        while j < n and vuv[j] > 0 and f0[j] > 0:
            j += 1
        seg = f0[i:j]
        dur = len(seg) * hop_s
        if len(seg) >= 8 and dur >= min_dur_s:
            st = 12.0 * np.log2(np.maximum(seg, 1e-6) / 440.0)
            t = np.arange(len(st), dtype=np.float64)
            slope, intercept = np.polyfit(t, st, 1)
            trend = slope * t + intercept
            resid = st - trend
            span = float(np.max(trend) - np.min(trend))
            depth = float(np.max(resid) - np.min(resid)) if len(resid) else 0.0
            signs = np.sign(resid - np.median(resid))
            crossings = int(np.sum(signs[1:] * signs[:-1] < 0))
            rate = crossings / 2.0 / dur
            if (rate_range[0] <= rate <= rate_range[1]
                    and depth <= max_depth_st and span <= max_glide_st):
                out[i:j] = float(np.median(seg))
                notes.append({
                    "start_frame": i, "end_frame": j,
                    "start": round(i * hop_s, 4), "end": round(j * hop_s, 4),
                    "action": "vibrato_merged", "rate_hz": round(rate, 2),
                    "depth_st": round(depth, 3),
                })
        i = j
    return out, notes


def postprocess_f0(f0: Iterable[float], confidence: Iterable[float] | None = None,
                   hop_s: float = HOP_S, energy: Iterable[float] | None = None,
                   confidence_threshold: float = 0.03,
                   median_ms: float = 30.0,
                   max_hole_s: float = 0.05,
                   octave_ratio: float = 1.6,
                   energy_floor: float = 0.0,
                   vibrato_rate: tuple[float, float] = (4.0, 8.0),
                   vibrato_depth_st: float = 1.0) -> dict:
    """清洗逐帧 f0。返回 f0_hz / vuv / suspect / notes，帧长固定 hop_s。"""
    f0 = np.asarray(list(f0), dtype=np.float64)
    if f0.ndim != 1:
        raise ValueError("f0 必须是 1 维序列")
    n = len(f0)
    if n == 0:
        return {"f0_hz": np.zeros(0), "vuv": np.zeros(0, dtype=int),
                "suspect": np.zeros(0, dtype=bool), "notes": []}
    conf = np.ones(n) if confidence is None else np.asarray(list(confidence), dtype=np.float64)
    if len(conf) != n:
        raise ValueError(f"confidence 长度 {len(conf)} 与 f0 长度 {n} 不一致")

    f0 = np.where(np.isfinite(f0) & (f0 > 0), f0, 0.0)
    conf = np.where(np.isfinite(conf), conf, 0.0)
    valid = (conf >= confidence_threshold) & (f0 > 0)
    if energy is not None:
        en = np.asarray(list(energy), dtype=np.float64)
        if len(en) != n:
            raise ValueError(f"energy 长度 {len(en)} 与 f0 长度 {n} 不一致")
        valid &= en > energy_floor

    fixed, suspect = _octave_fix(f0, valid, ratio=octave_ratio)
    med_win = max(3, int(round(median_ms / 1000.0 / hop_s)) | 1)
    logf = np.where(valid, np.log2(np.maximum(fixed, 1e-6)), np.nan)
    sm = _nanmedian_filter(logf, med_win)
    fixed = np.where(np.isfinite(sm), 2.0 ** sm, fixed)

    max_gap = max(1, int(round(max_hole_s / hop_s)))
    fixed, valid = _fill_short_gaps(fixed, valid, max_gap)
    vuv = valid.astype(int)
    fixed = np.where(vuv > 0, fixed, 0.0)

    merged, notes = _merge_vibrato(fixed, vuv, hop_s, rate_range=vibrato_rate,
                                   max_depth_st=vibrato_depth_st)
    merged = np.where(vuv > 0, merged, 0.0)
    return {
        "f0_hz": np.round(merged, 4),
        "vuv": vuv,
        "suspect": suspect.astype(bool),
        "notes": notes,
    }


def slot_frame_count(start: float, end: float, hop_s: float = HOP_S) -> int:
    return max(1, int(round((float(end) - float(start)) / float(hop_s))))


def fit_series(values: Iterable[float], length: int) -> np.ndarray:
    """把任意长度序列线性重采样到 length，0 保持为 0（不跨静音插值）。"""
    v = np.asarray(list(values), dtype=np.float64)
    if length <= 0:
        return np.zeros(0)
    if len(v) == 0:
        return np.zeros(length)
    if len(v) == length:
        return v.copy()
    src_x = np.linspace(0.0, 1.0, len(v))
    dst_x = np.linspace(0.0, 1.0, length)
    return np.interp(dst_x, src_x, v)


def build_curve_from_slots(slots: list[dict], total_frames: int, hop_s: float = HOP_S,
                           editable_only: bool = True) -> np.ndarray:
    """按绝对时间把各槽位的 f0 拼成整曲曲线，静音处为 0。"""
    curve = np.zeros(int(total_frames), dtype=np.float64)
    for s in slots:
        if editable_only and not s.get("editable", True):
            continue
        sf = int(round(float(s["start"]) / hop_s))
        ef = int(round(float(s["end"]) / hop_s))
        if ef <= sf:
            continue
        sf = max(0, min(sf, len(curve)))
        ef = max(sf, min(ef, len(curve)))
        vals = fit_series(s.get("f0_hz", []), ef - sf)
        vuv = fit_series(s.get("vuv", []), ef - sf)
        vals = np.where(vuv > 0.5, vals, 0.0)
        curve[sf:ef] = vals
    return curve


def preview_signal(slots: list[dict], sr: int, hop_s: float = HOP_S,
                   gain: float = 0.25) -> np.ndarray:
    """把每个槽位的 f0 合成为正弦，用于核对字边界是否卡准。"""
    total_frames = 0
    for s in slots:
        total_frames = max(total_frames, int(round(float(s["end"]) / hop_s)) + 1)
    curve = build_curve_from_slots(slots, total_frames, hop_s, editable_only=False)
    n_samples = int(round(total_frames * hop_s * sr))
    out = np.zeros(n_samples, dtype=np.float64)
    phase = 0.0
    hop_samples = hop_s * sr
    for i, f in enumerate(curve):
        start = int(round(i * hop_samples))
        end = int(round((i + 1) * hop_samples))
        if end <= start:
            continue
        if f <= 0:
            continue
        t = np.arange(end - start) / sr
        out[start:end] = np.sin(2 * np.pi * f * t + phase)
        phase = (phase + 2 * np.pi * f * (end - start) / sr) % (2 * np.pi)
    return (gain * out).astype(np.float32)


def median_f0(slots: list[dict]) -> float:
    vals = []
    for s in slots:
        for f, v in zip(s.get("f0_hz", []), s.get("vuv", [])):
            if v and f > 0:
                vals.append(float(f))
    return float(np.median(vals)) if vals else 0.0
