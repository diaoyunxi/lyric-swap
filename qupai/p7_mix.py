"""P7：局部替换、空间感补偿、伴奏归一化与最终混音、A/B 试听。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .adapters.registry import build_adapter
from .runtime import Context
from .utils.audio import (db, integrated_loudness, load_audio, normalize_lufs,
                          pad_or_trim, peak, save_audio, to_stereo, true_peak)
from .utils.log import QupaiError, stage_timer
from .utils.schema import line_intervals, read_json

STAGE = "p7"

# 内置混响默认抽头：[延迟毫秒, 增益]。与 config.KEYSPEC["params.p7.reverb_taps"] 默认值一致，
# 可通过 params.p7.reverb_taps 覆盖（测试里有二者一致性断言）。
DEFAULT_REVERB_TAPS: list[list[float]] = [[31.0, 0.55], [47.0, 0.42], [71.0, 0.32], [103.0, 0.22]]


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
        raise QupaiError("替换时两条人声长度不一致", hint="检查 P6 是否按原曲长度输出")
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


def apply_builtin_reverb(x: np.ndarray, sr: int, wet: float = 0.12,
                         taps: list | tuple | None = None) -> np.ndarray:
    """轻量多抽头混响，仅用于补新唱段的空间感。

    taps：[[延迟毫秒, 增益], ...]；None 表示用 DEFAULT_REVERB_TAPS。
    初版抽头延迟/增益写死在函数里，现在由 params.p7.reverb_taps 提供。
    """
    if wet <= 0:
        return x
    y = np.array(x, dtype=np.float64, copy=True)
    taps = DEFAULT_REVERB_TAPS if taps is None else taps
    for delay_ms, gain in taps:
        d = int(round(float(delay_ms) / 1000.0 * sr))
        if 0 < d < len(y):
            y[d:] += x[:-d] * float(gain) * wet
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
             sr: int, segment_s: float = 2.0, fade_ms: float = 20.0) -> np.ndarray:
    """改词区间内原唱 <-> 新唱交替；切换处做 smoothstep 淡化，避免硬切咔哒声。"""
    out = np.array(original, copy=True)
    seg = max(1, int(round(segment_s * sr)))
    fade = max(1, int(round(fade_ms / 1000.0 * sr)))
    for s, e in merge_spans(regions):
        start = int(s)
        pos = start
        use_new = True
        while pos < e:
            end = min(pos + seg, e)
            src = new if use_new else original
            block = np.array(src[pos:end], dtype=np.float64, copy=True)
            # 与上一段「已写入的尾部」交叉淡化；out[pos:] 尚未写入，不能拿它当淡化起点
            f = min(fade, end - pos, pos - start)
            if f > 0:
                x = np.linspace(0.0, 1.0, f, dtype=np.float64)
                w = x * x * (3.0 - 2.0 * x)
                tail = out[pos - f:pos]
                block[:f] = tail * (1 - w) + block[:f] * w
            out[pos:end] = block
            pos = end
            use_new = not use_new
    return out


def clamp_shift_to_line(nominal_s: float, nominal_e: float, shift_s: float) -> tuple[float, float]:
    """句边界允许 ±50ms 微调，但必须钳制回名义句区间。

    否则平移后的替换区间会溢出到相邻未改句子，破坏「未改句子逐样本复用原唱」。
    """
    lo, hi = float(nominal_s), float(nominal_e)
    s = float(np.clip(lo + shift_s, lo, hi))
    e = float(np.clip(hi + shift_s, lo, hi))
    if e <= s:
        return lo, hi
    return s, e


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
        vocals = load_audio(work / "vocals.wav", sr=sr, mono=True)
        vocals_new = load_audio(work / "vocals_new.wav", sr=sr, mono=True)
        instrumental = load_audio(work / "instrumental.wav", sr=sr, mono=True)

        shift_ms = float(np.clip(float(ctx.param("p7.boundary_shift_ms", 0.0)), -50.0, 50.0))
        shift_s = shift_ms / 1000.0
        intervals = line_intervals(slots_new, changed)
        spans: list[tuple[float, float]] = []
        for lid in changed:
            if lid not in intervals:
                raise QupaiError(f"句 {lid} 在 slots_new.json 中不存在", hint="重跑 P3 生成 changed_lines.json")
            nominal_s, nominal_e = intervals[lid]
            s, e = clamp_shift_to_line(nominal_s, nominal_e, shift_s)
            spans.append((s * sr, e * sr))
        if shift_ms:
            ctx.logger.info("句边界微调 %+.1fms（已钳制回名义句区间，不侵占未改句子）", shift_ms)
        regions = [(int(round(s)), int(round(e))) for s, e in merge_spans(spans)]

        # 只给新唱段补空间感，未改句子的样本必须保持逐样本一致
        wet = float(ctx.param("p7.reverb_wet", 0.12))
        if ctx.cfg.get("backends.reverb.backend"):
            rv = build_adapter(ctx.cfg, "reverb", work)
            tmp_in = work / "tmp_vocals_new.wav"
            tmp_out = work / "tmp_vocals_new_rv.wav"
            save_audio(tmp_in, vocals_new, sr)
            inputs = {"src": str(tmp_in), "dst": str(tmp_out), "out_dir": str(work)}
            params = {"expected_outputs": ["dst"]}
            rv.run(inputs, params)
            # 旧实现「文件不存在就静默跳过」：配了 reverb 后端却没生效，产物照样标完成。
            # 契约检查已在 adapter.run 里拦过一次（command/python 都生效），
            # 这里再兜底一次，给 P7 语境明确的下一步提示。
            if not tmp_out.exists():
                raise QupaiError(
                    f"外部混响未生成 {tmp_out.name}",
                    hint="检查 backends.reverb 的 {dst} 占位与写文件逻辑；"
                         "或删除 backends.reverb 配置改用内置轻量混响（params.p7.reverb_wet）",
                )
            vocals_new = pad_or_trim(load_audio(tmp_out, sr=sr, mono=True), len(vocals))
        elif wet > 0:
            taps = ctx.param("p7.reverb_taps", DEFAULT_REVERB_TAPS)
            vocals_new = apply_builtin_reverb(vocals_new, sr, wet, taps=taps)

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

        ab = build_ab(vocals, replaced, regions, sr,
                      float(ctx.param("p7.ab_segment_s", 2.0)),
                      fade_ms=float(ctx.param("p7.fade_ms", 20.0)))
        save_audio(ab_p, to_stereo(ab), sr)
        info.update(mix_info)
        info["boundary_shift_ms"] = shift_ms
        info["regions"] = len(regions)
    return {"final": str(final_p), "ab_compare": str(ab_p), **info}
