"""字级对齐、DTW 锁时与边界误差度量。"""
from __future__ import annotations

import math

import numpy as np

from .audio import find_low_energy_point, rms_envelope, to_mono
from .log import LyricSwapError, get_logger

logger = get_logger("align")


def energy_align_chars(audio: np.ndarray, chars: list[str], sr: int,
                       hop_s: float = 0.01) -> list[dict]:
    """无模型兜底：按能量分布把字符均分到有声区间，边界吸附到低能量点。

    仅作为对齐 adapter 缺失/失败时的粗略回退，精度远低于强制对齐模型。
    """
    x = to_mono(audio)
    if not chars:
        return []
    env = rms_envelope(x, sr, hop_s)
    if env.size == 0:
        return [{"char": c, "start": 0.0, "end": 0.0} for c in chars]
    thr = max(float(np.percentile(env, 20)) * 0.5, 1e-6)
    voiced = np.where(env > thr)[0]
    if voiced.size == 0:
        total = len(x) / sr
        step = total / len(chars)
        return [{"char": c, "start": round(i * step, 4), "end": round((i + 1) * step, 4)}
                for i, c in enumerate(chars)]
    v0 = int(voiced[0]) * hop_s
    v1 = (int(voiced[-1]) + 1) * hop_s
    step = max((v1 - v0) / len(chars), 0.06)
    out = []
    for i, c in enumerate(chars):
        if i < len(chars) - 1:
            s = v0 + i * step
            e = v0 + (i + 1) * step
        else:
            s = v0 + i * step
            e = max(v1, s + 0.06)
        s_samp = find_low_energy_point(x, int(round(s * sr)), sr, search_ms=15)
        e_samp = find_low_energy_point(x, int(round(e * sr)), sr, search_ms=15)
        start = s_samp / sr
        end = max(e_samp / sr, start + 0.05)
        out.append({"char": c, "start": round(start, 4), "end": round(end, 4)})
    return out


def enforce_monotonic(items: list[dict], gap: float = 0.01) -> list[dict]:
    """强制时间戳单调递增：倒退则设为上一个 end + gap。原地修改并返回。"""
    prev_end = -1.0
    for it in items:
        start = float(it["start"])
        end = float(it["end"])
        if start < prev_end:
            start = prev_end + gap
        if end <= start:
            end = start + gap
        it["start"] = round(start, 4)
        it["end"] = round(end, 4)
        prev_end = end
    return items


def detect_char_boundaries(audio: np.ndarray, slots: list[dict], sr: int,
                           search_ms: float = 40.0) -> list[float]:
    """在给定槽位边界附近找真实能量切点，返回每个槽位的实际起点。"""
    x = to_mono(audio)
    out = []
    for s in slots:
        center = int(round(float(s["start"]) * sr))
        idx = find_low_energy_point(x, center, sr, search_ms=search_ms)
        out.append(idx / sr)
    return out


def boundary_error_ms(audio: np.ndarray, slots: list[dict], sr: int,
                      search_ms: float = 40.0) -> list[float]:
    """检测到的字边界与 slots 声明边界的误差（毫秒，绝对值）。"""
    detected = detect_char_boundaries(audio, slots, sr, search_ms)
    return [abs(d - float(s["start"])) * 1000.0 for d, s in zip(detected, slots)]


def _dtw(cost: np.ndarray, band: int) -> list[tuple[int, int]]:
    """带 Sakoe-Chiba 约束的 DTW，返回路径。"""
    n, m = cost.shape
    inf = 1e18
    acc = np.full((n, m), inf)
    back = np.full((n, m), -1, dtype=np.int8)
    acc[0, 0] = cost[0, 0]
    for i in range(1, n):
        lo = max(0, i - band)
        hi = min(m, i + band + 1)
        for j in range(lo, hi):
            best = acc[i - 1, j]
            arg = 0
            if j > 0 and acc[i - 1, j - 1] < best:
                best, arg = acc[i - 1, j - 1], 1
            if j > 0 and acc[i, j - 1] < best:
                best, arg = acc[i, j - 1], 2
            if best < inf:
                acc[i, j] = best + cost[i, j]
                back[i, j] = arg
    # 回溯
    path = []
    i, j = n - 1, m - 1
    if acc[i, j] >= inf:
        return [(k, k) for k in range(min(n, m))]
    while i > 0 or j > 0:
        path.append((i, j))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            b = back[i, j]
            if b == 0:
                i -= 1
            elif b == 1:
                i -= 1
                j -= 1
            else:
                j -= 1
    path.append((0, 0))
    return path[::-1]


def dtw_lock_line(line_audio: np.ndarray, sr: int, slot_durations: list[float],
                  hop_s: float = 0.01, band_ratio: float = 0.15,
                  slot_spans: list[tuple[float, float]] | None = None) -> np.ndarray:
    """把一句话的音频用 DTW 锁回槽位时长网格。

    目标包络为按槽位时长构造的矩形能量模板，源包络为实际音频能量；
    路径约束在 ±band_ratio 范围内，避免整体被拉偏。
    """
    x = np.asarray(line_audio, dtype=np.float64)
    if len(x) < 2 or not slot_durations:
        return x.astype(np.float32)
    src = rms_envelope(x, sr, hop_s)
    if src.size < 2:
        return x.astype(np.float32)
    total = float(np.sum(slot_durations))
    if total <= 0:
        return x.astype(np.float32)
    # 目标包络：每个槽位内部为 1；有绝对区间时按时间放置，避免空隙被压缩
    tgt = np.zeros(src.size, dtype=np.float64)
    if slot_spans:
        line_dur = max(e for _, e in slot_spans)
        for s, e in slot_spans:
            a = int(round(s / max(line_dur, 1e-6) * src.size))
            b = int(round(e / max(line_dur, 1e-6) * src.size))
            tgt[max(0, a):min(src.size, max(b, a + 1))] = 1.0
    else:
        pos = 0.0
        for dur in slot_durations:
            n = max(1, int(round(dur / total * src.size)))
            start = int(round(pos))
            end = min(src.size, start + n)
            tgt[start:end] = 1.0
            pos += n
    if tgt.sum() == 0:
        return x.astype(np.float32)
    src_n = src / (np.max(src) + 1e-9)
    tgt_n = tgt / (np.max(tgt) + 1e-9)
    cost = np.abs(src_n[:, None] - tgt_n[None, :])
    band = max(4, int(round(src.size * band_ratio)))
    path = _dtw(cost, band)
    # 源帧 -> 目标帧 的映射（取路径上每个源帧对应目标帧的中位数）
    mapping = {}
    for i, j in path:
        mapping.setdefault(i, []).append(j)
    src_idx = np.arange(src.size)
    tgt_idx = np.array([np.median(mapping.get(i, [i])) for i in src_idx])
    tgt_idx = np.maximum.accumulate(tgt_idx)
    tgt_idx = tgt_idx / max(tgt_idx[-1], 1) * (len(x) - 1)
    sample_pos = np.arange(len(x), dtype=np.float64)
    src_frame_pos = sample_pos / (hop_s * sr)
    warped = np.interp(src_frame_pos, src_idx, tgt_idx)
    warped = np.clip(warped, 0, len(x) - 1)
    return np.interp(warped, sample_pos, x).astype(np.float32)
