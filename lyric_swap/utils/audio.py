"""音频基础能力：读写、重采样、切片、伸缩、响度。全部为纯代码实现。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .log import LyricSwapError, get_logger

SR = 44100
logger = get_logger("audio")


# ---------------------------------------------------------------- 读写

def load_audio(path: str | Path, sr: int = SR, mono: bool = True) -> np.ndarray:
    import soundfile as sf

    path = Path(path)
    if not path.exists():
        raise LyricSwapError(f"音频文件不存在：{path}", hint="检查 config 中的路径，或先运行上游阶段生成该文件")
    data, file_sr = sf.read(str(path), always_2d=True, dtype="float64")
    if data.size == 0:
        raise LyricSwapError(f"音频为空：{path}")
    if mono:
        data = data.mean(axis=1)
    if file_sr != sr:
        data = resample(data, file_sr, sr)
    return np.asarray(data, dtype=np.float32)


def save_audio(path: str | Path, data: np.ndarray, sr: int = SR) -> None:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[1] not in (1, 2):
        raise LyricSwapError(f"只支持单声道或立体声写出，当前 shape={arr.shape}")
    sf.write(str(path), arr, sr, subtype="PCM_24")


def resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return np.asarray(x, dtype=np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(src_sr), int(dst_sr))
    up, down = int(dst_sr // g), int(src_sr // g)
    y = resample_poly(np.asarray(x, dtype=np.float64), up, down, axis=0)
    return np.asarray(y, dtype=np.float32)


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim == 2 else x


def to_stereo(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        if x.shape[1] == 1:
            return np.repeat(x, 2, axis=1)
        return x[:, :2]
    return np.stack([x, x], axis=1)


def seconds_to_samples(seconds: float, sr: int = SR) -> int:
    return int(round(float(seconds) * sr))


def samples_to_seconds(samples: int, sr: int = SR) -> float:
    return float(samples) / float(sr)


# ---------------------------------------------------------------- 电平

def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if np.size(x) else 0.0


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-12))


def check_no_clipping(x: np.ndarray, name: str = "audio", ceiling: float = 0.9999) -> None:
    p = peak(x)
    if p > ceiling:
        raise LyricSwapError(
            f"{name} 出现削波：峰值 {p:.4f} > {ceiling}",
            hint="上游分离/合成模型输出过载。请降低模型输出增益后重跑该阶段，不要用裁剪掩盖",
        )


def pad_or_trim(x: np.ndarray, length: int) -> np.ndarray:
    x = np.asarray(x)
    if len(x) == length:
        return x
    if len(x) > length:
        return x[:length]
    pad = [(0, length - len(x))] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad, mode="constant")


def fade(x: np.ndarray, sr: int = SR, fade_in_s: float = 0.005, fade_out_s: float = 0.005) -> np.ndarray:
    y = np.array(x, dtype=np.float64, copy=True)
    n_in = min(len(y), max(0, int(round(fade_in_s * sr))))
    n_out = min(len(y), max(0, int(round(fade_out_s * sr))))
    if n_in > 0:
        y[:n_in] *= np.linspace(0.0, 1.0, n_in, endpoint=False)
    if n_out > 0:
        y[len(y) - n_out:] *= np.linspace(1.0, 0.0, n_out, endpoint=False)
    return y


def crossfade_concat(parts: list[np.ndarray], sr: int = SR, fade_ms: float = 8.0) -> np.ndarray:
    """按顺序拼接，相邻片段交叠 fade_ms 做等功率交叉淡化。"""
    if not parts:
        return np.zeros(0, dtype=np.float32)
    n = max(1, int(round(fade_ms * sr / 1000.0)))
    out = np.asarray(parts[0], dtype=np.float64)
    for nxt in parts[1:]:
        nxt = np.asarray(nxt, dtype=np.float64)
        k = min(n, len(out), len(nxt))
        if k <= 1:
            out = np.concatenate([out, nxt])
            continue
        a = np.linspace(0.0, 1.0, k)
        head = out[:-k]
        out = np.concatenate([head, out[-k:] * (1 - a) + nxt[:k] * a, nxt[k:]])
    return out.astype(np.float32)


# ---------------------------------------------------------------- 包络 / 切点

def rms_envelope(x: np.ndarray, sr: int = SR, hop_s: float = 0.01) -> np.ndarray:
    x = to_mono(x)
    hop = max(1, int(round(hop_s * sr)))
    n = max(1, int(math.ceil(len(x) / hop)))
    env = np.zeros(n, dtype=np.float64)
    for i in range(n):
        seg = x[i * hop:(i + 1) * hop]
        env[i] = np.sqrt(np.mean(seg * seg)) if len(seg) else 0.0
    return env


def find_low_energy_point(x: np.ndarray, center: int, sr: int = SR,
                          search_ms: float = 20.0, prefer: str = "min",
                          max_shift_ms: float | None = None) -> int:
    """在 center 附近找能量最低的样本点，用于切口/切片边界。

    max_shift_ms：落点相对 center 的最大偏移（毫秒）。P5 字级切口必须限制在
    ±5ms 内，否则低能量点会把字边界拖离原时间戳，DTW 也锁不回来。
    """
    x = to_mono(x)
    center = int(min(max(center, 0), len(x)))
    radius = max(1, int(round(search_ms * sr / 1000.0)))
    lo = max(0, center - radius)
    hi = min(len(x), center + radius + 1)
    if hi - lo <= 2:
        return center
    seg = np.abs(x[lo:hi])
    win = max(1, int(round(0.002 * sr)))
    if win > 1 and len(seg) > win:
        kernel = np.ones(win) / win
        smooth = np.convolve(seg, kernel, mode="same")
    else:
        smooth = seg
    idx = lo + int(np.argmin(smooth))
    if prefer == "earliest":
        thr = smooth.min() * 1.5 + 1e-12
        candidates = np.where(smooth <= thr)[0]
        idx = lo + int(candidates[0]) if len(candidates) else idx
    if max_shift_ms is not None:
        cap = max(0, int(round(max_shift_ms * sr / 1000.0)))
        idx = int(np.clip(idx, center - cap, center + cap))
    return int(min(max(idx, 0), len(x)))


def silent_regions(x: np.ndarray, sr: int = SR, hop_s: float = 0.01,
                   threshold_db: float = -45.0, min_s: float = 0.15) -> list[tuple[float, float]]:
    env = rms_envelope(x, sr, hop_s)
    if env.size == 0:
        return []
    thr = 10 ** (threshold_db / 20.0)
    quiet = env < max(thr, 1e-9)
    regions: list[tuple[float, float]] = []
    start = None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * hop_s >= min_s:
                regions.append((start * hop_s, i * hop_s))
            start = None
    if start is not None and (len(quiet) - start) * hop_s >= min_s:
        regions.append((start * hop_s, len(quiet) * hop_s))
    return regions


# ---------------------------------------------------------------- 时间伸缩

def _stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1]
    pad = n_fft
    xp = np.pad(np.asarray(x, dtype=np.float64), (pad, pad + n_fft), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop]
    return np.fft.rfft(frames * win, axis=1).T


def _istft(spec: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1]
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * win
    total = hop * (frames.shape[0] - 1) + n_fft
    out = np.zeros(total, dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    for i, fr in enumerate(frames):
        s = i * hop
        out[s:s + n_fft] += fr
        norm[s:s + n_fft] += win * win
    out = out / np.maximum(norm, 1e-8)
    out = out[n_fft:n_fft + length]
    return out


def time_stretch_phase_vocoder(x: np.ndarray, rate: float, sr: int = SR,
                               n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """rate = 输出长度 / 输入长度，保持音高。"""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < n_fft // 2 or abs(rate - 1.0) < 1e-6:
        return x.astype(np.float32)
    target_len = max(1, int(round(len(x) * rate)))
    spec = _stft(x, n_fft, hop)
    mag, phase = np.abs(spec), np.angle(spec)
    n_frames = spec.shape[1]
    if n_frames < 2:
        return x.astype(np.float32)
    omega = 2 * np.pi * hop * np.arange(spec.shape[0]) / n_fft
    times = np.arange(0, n_frames - 1, rate)
    out_spec = np.zeros((spec.shape[0], len(times)), dtype=complex)
    phase_acc = phase[:, 0].copy()
    for j, t in enumerate(times):
        i0 = int(math.floor(t))
        frac = t - i0
        i1 = min(i0 + 1, n_frames - 1)
        m = mag[:, i0] * (1 - frac) + mag[:, i1] * frac
        dphi = phase[:, i1] - phase[:, i0] - omega
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        phase_acc = phase_acc + omega + dphi
        out_spec[:, j] = m * np.exp(1j * phase_acc)
    y = _istft(out_spec, n_fft, hop, target_len)
    return pad_or_trim(y, target_len).astype(np.float32)


def time_stretch_wsola(x: np.ndarray, rate: float, sr: int = SR,
                       frame_ms: float = 40.0, tol_ms: float = 10.0) -> np.ndarray:
    """WSOLA 时域伸缩，保持音高。rate = 输出长度 / 输入长度。"""
    x = np.asarray(x, dtype=np.float64)
    if abs(rate - 1.0) < 1e-6 or len(x) < 64:
        return x.astype(np.float32)
    frame = max(64, int(round(frame_ms * sr / 1000.0)))
    hs = frame // 2
    ha = max(1, int(round(hs / rate)))
    tol = max(1, int(round(tol_ms * sr / 1000.0)))
    win = np.hanning(frame)
    target_len = max(1, int(round(len(x) * rate)))
    out = np.zeros(target_len + 2 * frame, dtype=np.float64)
    norm = np.zeros_like(out)
    prev_tail = None
    k = 0
    while k * hs < target_len:
        out_pos = k * hs
        ideal = k * ha
        if prev_tail is None or len(x) <= frame:
            pos = min(max(ideal, 0), max(0, len(x) - frame))
        else:
            lo = max(0, ideal - tol)
            hi = min(max(0, len(x) - frame), ideal + tol)
            pos, best = ideal, -np.inf
            for cand in range(lo, hi + 1, 2):
                seg = x[cand:cand + len(prev_tail)]
                score = float(np.dot(seg, prev_tail))
                if score > best:
                    best, pos = score, cand
        seg = x[pos:pos + frame]
        if len(seg) < frame:
            seg = np.pad(seg, (0, frame - len(seg)))
        out[out_pos:out_pos + frame] += seg * win
        norm[out_pos:out_pos + frame] += win
        prev_tail = seg[hs:]
        k += 1
    out = out / np.maximum(norm, 1e-8)
    return pad_or_trim(out, target_len).astype(np.float32)


def time_stretch(x: np.ndarray, rate: float, sr: int = SR, method: str = "phase_vocoder") -> np.ndarray:
    rate = float(rate)
    if not (0.2 <= rate <= 5.0):
        raise LyricSwapError(f"伸缩比 {rate:.3f} 超出合理范围 [0.2, 5.0]")
    if method == "wsola":
        return time_stretch_wsola(x, rate, sr)
    return time_stretch_phase_vocoder(x, rate, sr)


# ---------------------------------------------------------------- 响度（ITU-R BS.1770 / EBU R128）

def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    x = np.asarray(x, dtype=np.float64)
    # 高架滤波器（近似 pyloudnorm 使用的标准系数设计）
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b_shelf = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a_shelf = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    y = lfilter(b_shelf, a_shelf, x, axis=0)
    # 高通
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    b_hp = [1.0, -2.0, 1.0]
    a_hp = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return lfilter(b_hp, a_hp, y, axis=0)


def integrated_loudness(x: np.ndarray, sr: int = SR) -> float:
    """返回 LUFS。x 为 [n] 或 [n, ch]。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = _k_weight(x, sr)
    block = max(1, int(round(0.4 * sr)))
    step = max(1, int(round(0.1 * sr)))
    if len(y) < block:
        y = np.pad(y, ((0, block - len(y)), (0, 0)))
    powers = []
    for start in range(0, len(y) - block + 1, step):
        seg = y[start:start + block]
        powers.append(float(np.mean(seg * seg)))
    if not powers:
        return -70.0
    lufs = -0.691 + 10 * np.log10(np.maximum(np.asarray(powers), 1e-12))
    abs_gate = lufs > -70.0
    if not np.any(abs_gate):
        return -70.0
    rel = -0.691 + 10 * np.log10(np.mean(np.asarray(powers)[abs_gate])) - 10.0
    keep = abs_gate & (lufs > rel)
    if not np.any(keep):
        keep = abs_gate
    return float(-0.691 + 10 * np.log10(np.mean(np.asarray(powers)[keep])))


def true_peak(x: np.ndarray, sr: int = SR) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    from scipy.signal import resample_poly

    up = resample_poly(x, 4, 1, axis=0)
    return float(np.max(np.abs(up)))


def loudness_range(x: np.ndarray, sr: int = SR) -> float:
    """EBU R128 LRA：3 s 短时响度，10%~95% 分位差。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = _k_weight(x, sr)
    win = max(1, int(round(3.0 * sr)))
    step = max(1, int(round(1.0 * sr)))
    if len(y) < win:
        y = np.pad(y, ((0, win - len(y)), (0, 0)))
    vals = []
    for start in range(0, len(y) - win + 1, step):
        seg = y[start:start + win]
        p = float(np.mean(seg * seg))
        vals.append(-0.691 + 10 * math.log10(max(p, 1e-12)))
    vals = np.asarray(vals)
    vals = vals[vals > -70.0]
    if vals.size < 2:
        return 0.0
    return float(np.percentile(vals, 95) - np.percentile(vals, 10))


def normalize_lufs(x: np.ndarray, sr: int = SR, target_lufs: float = -16.0,
                   target_tp_db: float = -1.5, target_lra: float | None = None) -> tuple[np.ndarray, dict]:
    """响度归一化 + 真峰值限制 + （可选）LRA 收敛。返回 (音频, 统计)。"""
    x = np.asarray(x, dtype=np.float64)
    info: dict[str, float] = {}
    info["lufs_in"] = integrated_loudness(x, sr)
    gain_db = target_lufs - info["lufs_in"]
    y = x * (10 ** (gain_db / 20.0))
    tp_limit = 10 ** (target_tp_db / 20.0)
    tp = true_peak(y, sr)
    if tp > tp_limit and tp > 0:
        y *= tp_limit / tp
    if target_lra is not None:
        y = _limit_lra(y, sr, target_lra)
        tp = true_peak(y, sr)
        if tp > tp_limit and tp > 0:
            y *= tp_limit / tp
    info["lufs_out"] = integrated_loudness(y, sr)
    info["true_peak_db"] = db(true_peak(y, sr))
    info["lra_out"] = loudness_range(y, sr)
    return y.astype(np.float32), info


def _limit_lra(x: np.ndarray, sr: int, target_lra: float) -> np.ndarray:
    """用慢速增益包络压缩动态范围，向目标 LRA 靠拢（近似实现，统计结果会回报）。"""
    x = np.asarray(x, dtype=np.float64)
    mono = to_mono(x)
    env = rms_envelope(mono, sr, hop_s=0.05)
    if env.size < 4:
        return x
    ldb = 20 * np.log10(np.maximum(env, 1e-8))
    sm = _smooth(ldb, max(1, int(round(1.0 / 0.05))))
    current = float(np.percentile(sm, 95) - np.percentile(sm, 10))
    if current <= target_lra or current <= 1e-6:
        return x
    ratio = float(np.clip(target_lra / current, 0.3, 1.0))
    center = float(np.median(sm))
    reduced = center + (sm - center) * ratio
    gain_db = reduced - sm
    gain = 10 ** (gain_db / 20.0)
    hop = int(round(0.05 * sr))
    gain_samples = np.repeat(gain, hop)
    gain_samples = pad_or_trim(gain_samples, len(x))
    return x * gain_samples


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return np.asarray(x, dtype=np.float64)
    kernel = np.ones(win) / win
    return np.convolve(np.asarray(x, dtype=np.float64), kernel, mode="same")


# ---------------------------------------------------------------- 拼接

def place_region(base: np.ndarray, region: np.ndarray, start: int, fade_in: int = 0, fade_out: int = 0) -> np.ndarray:
    """把 region 覆盖到 base 的 start 处，可带淡入淡出；不改变 base 其它样本。"""
    out = np.array(base, dtype=np.float64, copy=True)
    n = min(len(region), len(out) - start)
    if n <= 0:
        return out
    seg = np.array(region[:n], dtype=np.float64, copy=True)
    fi = min(fade_in, n // 2)
    fo = min(fade_out, n // 2)
    if fi > 0:
        seg[:fi] *= np.linspace(0.0, 1.0, fi, endpoint=False)
    if fo > 0:
        seg[-fo:] *= np.linspace(1.0, 0.0, fo, endpoint=False)
    out[start:start + n] = seg
    return out
