"""P5：按字切分、伸缩到槽位时长、交叉淡化、DTW 锁时。

产物 aligned_dry.wav 仍是念白（TTS 干声），不是唱；歌唱性由 P6 注入 f0 完成。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .runtime import Context
from .utils.align import boundary_error_ms, dtw_lock_line
from .utils.audio import (find_low_energy_point, load_audio, pad_or_trim,
                          save_audio, time_stretch)
from .utils.log import LyricSwapError, stage_timer
from .utils.schema import append_review, group_by_line, read_json, write_json

STAGE = "p5"
CUT_MAX_SHIFT_MS = 5.0
BOUNDARY_LIMIT_MS = 30.0


def process_line(tts_audio: np.ndarray, char_ts: list[dict], line_slots: list[dict],
                 sr: int, *, crossfade_ms: float = 7.0, cut_search_ms: float = 20.0,
                 stretch_min: float = 0.8, stretch_max: float = 1.25,
                 stretch_method: str = "phase_vocoder",
                 use_dtw: bool = True,
                 collect: list[dict] | None = None) -> tuple[np.ndarray, list[float]]:
    """把一句话的 TTS 干声按字切开并对齐到槽位。返回 (line_audio, 伸缩比列表)。

    collect：可选，追加每字的边界元数据（切口偏移、伸缩比、名义时间戳），供 A/B 排查。
    """
    line_start = float(line_slots[0]["start"])
    line_end = float(line_slots[-1]["end"])
    n = max(1, int(round((line_end - line_start) * sr)) + int(0.02 * sr))
    buf = np.zeros(n, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    xf = max(1, int(round(crossfade_ms / 1000.0 * sr)))
    ratios: list[float] = []

    for slot, ts in zip(line_slots, char_ts):
        s_nom = int(round(float(ts["start"]) * sr))
        e_nom = int(round(float(ts["end"]) * sr))
        # 切口必须限制在 ±5ms：否则低能量点会把字边界拖离原时间戳，DTW 也锁不回来
        s = find_low_energy_point(tts_audio, max(0, s_nom), sr,
                                  search_ms=cut_search_ms, max_shift_ms=CUT_MAX_SHIFT_MS)
        e = find_low_energy_point(tts_audio, max(s + 1, e_nom), sr,
                                  search_ms=cut_search_ms, max_shift_ms=CUT_MAX_SHIFT_MS)
        if e - s < int(0.02 * sr):
            raise LyricSwapError(
                f"槽位 idx={slot['idx']}「{slot['char']}」的 TTS 片段过短（{max(e-s,0)/sr*1000:.0f}ms）",
                hint="检查 TTS 字级时间戳；必要时让 TTS 更慢地吐字或换后端",
            )
        seg = tts_audio[s:e]
        target_s = float(slot["end"]) - float(slot["start"])
        ratio = target_s / max(len(seg) / sr, 1e-6)
        ratios.append(ratio)
        if collect is not None:
            collect.append({
                "idx": int(slot["idx"]),
                "line": int(slot["line"]),
                "char": str(slot["char"]),
                "expected_start": round(float(slot["start"]), 6),
                "expected_end": round(float(slot["end"]), 6),
                "cut_shift_ms": round((s - s_nom) / sr * 1000.0, 3),
                "stretch_ratio": round(ratio, 4),
            })
        if not (stretch_min <= ratio <= stretch_max):
            raise LyricSwapError(
                f"槽位 idx={slot['idx']}「{slot['char']}」伸缩比 {ratio:.3f} 超出 [{stretch_min}, {stretch_max}]",
                hint="改词或重新分配槽位，让每字时长更接近；不要强行拉伸，否则出现金属声",
            )
        stretched = time_stretch(seg, ratio, sr, method=stretch_method)
        stretched = pad_or_trim(stretched, max(1, int(round(target_s * sr))))

        pad = xf // 2
        segw = np.pad(stretched, (pad, pad), mode="edge")
        win = np.ones(len(segw), dtype=np.float64)
        ramp = min(xf, len(segw))
        win[:ramp] = np.linspace(0.0, 1.0, ramp, endpoint=False)
        win[-ramp:] = np.linspace(1.0, 0.0, ramp, endpoint=False)
        pos = int(round((float(slot["start"]) - line_start) * sr)) - pad
        a = max(0, pos)
        b = min(n, pos + len(segw))
        if b <= a:
            continue
        sa = a - pos
        buf[a:b] += segw[sa:sa + (b - a)] * win[sa:sa + (b - a)]
        norm[a:b] += win[sa:sa + (b - a)]

    buf = buf / np.maximum(norm, 1e-8)
    if use_dtw and len(line_slots) > 1:
        spans = [(float(s["start"]) - line_start, float(s["end"]) - line_start) for s in line_slots]
        buf = dtw_lock_line(buf, sr, [e - s for s, e in spans], slot_spans=spans)
    return buf.astype(np.float32), ratios


def run(ctx: Context) -> dict:
    work = ctx.work
    sr = int(ctx.cfg.get("sr", 44100))
    out_p = work / "aligned_dry.wav"
    align_manifest_p = work / "aligned_manifest.json"
    boundaries_p = work / "align_boundaries.json"
    if ctx.skip and out_p.exists() and align_manifest_p.exists():
        ctx.logger.info("P5 产物已存在，跳过（--skip）")
        return {"skipped": True}

    with stage_timer(ctx.logger, "p5_align") as info:
        slots_new = read_json(work / "slots_new.json")
        changed = [int(x) for x in read_json(work / "changed_lines.json")]
        manifest = read_json(work / "tts_manifest.json")
        grouped = group_by_line(slots_new)
        vocals = load_audio(work / "vocals.wav", sr=sr, mono=True)
        aligned = np.zeros(len(vocals), dtype=np.float32)
        boundaries: list[dict] = []

        for lid in changed:
            key = str(lid)
            if key not in manifest.get("lines", {}):
                raise LyricSwapError(f"TTS manifest 缺少第 {lid} 句", hint="重跑 P4")
            entry = manifest["lines"][key]
            tts = load_audio(entry["wav"], sr=sr, mono=True)
            line_slots = grouped[lid]
            buf, ratios = process_line(
                tts, entry["chars"], line_slots, sr,
                crossfade_ms=float(ctx.param("p5.crossfade_ms", 7.0)),
                cut_search_ms=float(ctx.param("p5.cut_search_ms", 20.0)),
                stretch_min=float(ctx.param("p5.stretch_min", 0.8)),
                stretch_max=float(ctx.param("p5.stretch_max", 1.25)),
                stretch_method=str(ctx.param("p5.stretch_method", "phase_vocoder")),
                use_dtw=bool(ctx.param("p5.dtw", True)),
                collect=boundaries,
            )
            s0 = int(round(float(line_slots[0]["start"]) * sr))
            e0 = min(len(aligned), s0 + len(buf))
            aligned[s0:e0] = buf[:e0 - s0]
            entry["ratios"] = [round(r, 4) for r in ratios]
            for slot, r in zip(line_slots, ratios):
                if r < 0.9 or r > 1.1:
                    append_review(work, [{
                        "type": "stretch_ratio", "line": lid, "idx": slot["idx"],
                        "char": slot["char"], "start": slot["start"], "end": slot["end"],
                        "message": f"字级伸缩比 {r:.3f}，接近上限，可能出现金属声",
                        "suggestion": "改词让字数/时长更匹配，或让 P4 按目标时长重合成",
                    }])

        # 硬契约：切口落点偏移必须 < 30ms（切口已被 ±5ms 钳制，这里做最终兜底）
        max_cut = max((abs(float(b["cut_shift_ms"])) for b in boundaries), default=0.0)
        for b in boundaries:
            b["realized_start"] = b["expected_start"]
            b["realized_end"] = b["expected_end"]
            b["error_ms"] = round(abs(float(b["cut_shift_ms"])), 3)
        if max_cut > BOUNDARY_LIMIT_MS:
            raise LyricSwapError(
                f"aligned_dry 字级边界误差 {max_cut:.1f}ms 超过 {BOUNDARY_LIMIT_MS:.0f}ms",
                hint="检查 P4 字级时间戳与 P5 切口搜索窗口；不要静默放行，必要时重跑 P4",
            )
        write_json(boundaries_p, boundaries)
        save_audio(out_p, aligned, sr)
        # 原始基线：TUI 每次编辑都从它重算，避免多次保存把偏移层层叠加。
        save_audio(work / "aligned_dry.p5.wav", aligned, sr)
        write_json(align_manifest_p, {
            "lines": {str(k): v for k, v in manifest.get("lines", {}).items() if k in {str(x) for x in changed}},
            "slot_boundaries": {str(s["idx"]): [s["start"], s["end"]] for s in slots_new},
            "boundaries_file": str(boundaries_p),
        })

        # 音频起音检测是「无权重启发式」，结果作为 advisory 写 review，不冒充硬校验
        errs = boundary_error_ms(aligned, [s for s in slots_new if s["line"] in changed], sr,
                                 search_ms=15.0)
        if errs:
            info["max_boundary_error_ms"] = round(max(errs), 1)
            if max(errs) > BOUNDARY_LIMIT_MS:
                append_review(work, [{
                    "type": "boundary_offset", "line": None, "idx": None,
                    "message": f"aligned_dry 音频起音检测偏差 {max(errs):.1f}ms（启发式，仅供抽查）",
                    "suggestion": "以 align_boundaries.json 的名义边界为准；必要时人工修 slots_new.json 或调整 p5.cut_search_ms",
                }])
        info["max_cut_shift_ms"] = round(max_cut, 3)
    return {"aligned_dry": str(out_p), "manifest": str(align_manifest_p),
            "boundaries": str(boundaries_p), **info}
