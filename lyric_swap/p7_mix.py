"""P7：局部替换、空间感补偿、伴奏归一化与最终混音、A/B 试听。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .adapters.command import CommandAdapter
from .adapters.registry import build_adapter
from .runtime import Context
from .utils.audio import (db, integrated_loudness, load_audio, normalize_lufs,
                          pad_or_trim, peak, save_audio, to_stereo, true_peak)
from .utils.log import LyricSwapError, stage_timer
from .utils.schema import group_by_line, read_json

STAGE = "p7"


def merge_spans(spans: list[tuple[float, float]], gap_s: float = 0.001) -> list[tuple[float, float]]:
    if not spans:
        return []
    spans = sorted(spans)
    out = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= out[-1][1] + gap_s:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def replace_regions(original: np.ndarray, new: np.ndarray,
                    regions: list[tuple[int, int]], sr: int,
                    fade_ms: float = 20.0) -> np.ndarray:
    """按样本区间替换；区间外逐样本保持 original 不变。"""
    if len(original) != len(new):
        raise LyricSwapError("替换时两条人声长度不一致", hint="检查 P6 是否按原曲长度输出")
    out = np.array(original, copy=True)
    fade = max(0, int(round(fade_ms / 1000.0 * sr)))
    for s, e in merge_spans(regions):
        s = max(0, int(s))
        e = min(len(out), int(e))
        if e <= s:
            continue
        f = min(fade, (e - s) // 2)
        seg = np.array(new[s:e], copy=True)
        if f > 0:
            w = np.linspace(0.0, 1.0, f)
            seg[:f] = original[s:s + f] * (1 - w) + new[s:s + f] * w
            seg[-f:] = new[e - f:e] * (1 - w) + original[e - f:e] * w
        out[s:e] = seg
    return out


def apply_builtin_reverb(x: np.ndarray, sr: int, wet: float = 0.12) -> np.ndarray:
    """轻量多抽头混响，仅用于补新唱段的空间感。"""
    if wet <= 0:
        return x
    y = np.array(x, dtype=np.float64, copy=True)
    taps = ((0.031, 0.55), (0.047, 0.42), (0.071, 0.32), (0.103, 0.22))
    for delay_s, gain in taps:
        d = int(round(delay_s * sr))
        if d < len(y):
            y[d:] += x[:-d] * gain * wet
    from scipy.signal import lfilter

    y = lfilter([0.25], [1.0, -0.75], y)
    return y.astype(np.float32)


def mix_final(vocals: np.ndarray, instrumental: np.ndarray, sr: int = 44100,
              vocal_gain: float = 1.2, target_lufs: float = -16.0,
              target_tp: float = -1.5, target_lra: float = 11.0) -> tuple[np.ndarray, dict]:
    """伴奏归一化后与人声混音，输出立体声，长度与伴奏一致。"""
    n = len(instrumental)
    voc = pad_or_trim(np.asarray(vocals, dtype=np.float64), n) * float(vocal_gain)
    instr, info_instr = normalize_lufs(instrumental, sr, target_lufs, target_tp, target_lra)
    mix = to_stereo(instr) + np.stack([voc, voc], axis=1)
    tp_limit = 10 ** (target_tp / 20.0)
    tp = true_peak(mix, sr)
    if tp > tp_limit and tp > 0:
        mix *= tp_limit / tp
    p = peak(mix)
    if p > 0.999:
        mix *= 0.999 / p
    info = {
        "lufs_instrumental": round(info_instr.get("lufs_out", 0.0), 2),
        "lra_instrumental": round(info_instr.get("lra_out", 0.0), 2),
        "true_peak_db": round(db(true_peak(mix, sr)), 2),
        "peak": round(peak(mix), 4),
        "duration_s": round(n / sr, 3),
    }
    return mix.astype(np.float32), info


def build_ab(original: np.ndarray, new: np.ndarray, regions: list[tuple[int, int]],
             sr: int, segment_s: float = 2.0) -> np.ndarray:
    out = np.array(original, copy=True)
    seg = max(1, int(round(segment_s * sr)))
    for s, e in merge_spans(regions):
        pos = int(s)
        use_new = True
        while pos < e:
            end = min(pos + seg, e)
            src = new if use_new else original
            out[pos:end] = src[pos:end]
            pos = end
            use_new = not use_new
    return out


def run(ctx: Context) -> dict:
    work = ctx.work
    sr = int(ctx.cfg.get("sr", 44100))
    final_p = work / "final.wav"
    ab_p = work / "ab_compare.wav"
    if ctx.skip and final_p.exists() and ab_p.exists():
        ctx.logger.info("P7 产物已存在，跳过（--skip）")
        return {"skipped": True}

    with stage_timer(ctx.logger, "p7_mix") as info:
        slots_new = read_json(work / "slots_new.json")
        changed = [int(x) for x in read_json(work / "changed_lines.json")]
        grouped = group_by_line(slots_new)
        vocals = load_audio(work / "vocals.wav", sr=sr, mono=True)
        vocals_new = load_audio(work / "vocals_new.wav", sr=sr, mono=True)
        instrumental = load_audio(work / "instrumental.wav", sr=sr, mono=True)

        shift = float(ctx.param("p7.boundary_shift_ms", 0.0))
        shift = float(np.clip(shift, -50.0, 50.0))
        spans = []
        for lid in changed:
            s = float(grouped[lid][0]["start"]) * sr + shift / 1000.0 * sr
            e = float(grouped[lid][-1]["end"]) * sr + shift / 1000.0 * sr
            spans.append((s, e))
        regions = [(int(round(s)), int(round(e))) for s, e in merge_spans(spans)]

        # 只给新唱段补空间感，未改句子的样本必须保持逐样本一致
        wet = float(ctx.param("p7.reverb_wet", 0.12))
        if ctx.cfg.get("backends.reverb.backend"):
            rv = build_adapter(ctx.cfg, "reverb", work)
            tmp_in = work / "tmp_vocals_new.wav"
            tmp_out = work / "tmp_vocals_new_rv.wav"
            save_audio(tmp_in, vocals_new, sr)
            inputs = {"src": str(tmp_in), "dst": str(tmp_out), "out_dir": str(work)}
            params = {"expected_outputs": ["dst"]} if isinstance(rv, CommandAdapter) else {}
            rv.run(inputs, params)
            if tmp_out.exists():
                vocals_new = pad_or_trim(load_audio(tmp_out, sr=sr, mono=True), len(vocals))
        elif wet > 0:
            vocals_new = apply_builtin_reverb(vocals_new, sr, wet)

        replaced = replace_regions(vocals, pad_or_trim(vocals_new, len(vocals)), regions, sr,
                                   fade_ms=float(ctx.param("p7.fade_ms", 20.0)))

        mix, mix_info = mix_final(
            replaced, instrumental, sr,
            vocal_gain=float(ctx.param("p7.vocal_gain", 1.2)),
            target_lufs=float(ctx.param("p7.lufs", -16.0)),
            target_tp=float(ctx.param("p7.true_peak", -1.5)),
            target_lra=float(ctx.param("p7.lra", 11.0)),
        )
        save_audio(final_p, mix, sr)

        ab = build_ab(vocals, replaced, regions, sr, float(ctx.param("p7.ab_segment_s", 2.0)))
        save_audio(ab_p, to_stereo(ab), sr)
        info.update(mix_info)
    return {"final": str(final_p), "ab_compare": str(ab_p), **info}
