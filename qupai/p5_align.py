"""P5：按字切分、伸缩到槽位时长、交叉淡化、DTW 锁时。

产物 aligned_dry.wav 仍是念白（TTS 干声），不是唱；歌唱性由 P6 注入 f0 完成。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .runtime import Context
from .utils.align import (dtw_lock_line, measure_onset_offsets,
                          validate_tts_char_timestamps)
from .utils.audio import (find_low_energy_point, load_audio, pad_or_trim,
                          save_audio, time_stretch)
from .utils.log import QupaiError, stage_timer
from .utils.schema import (append_review, group_by_line, read_json,
                           require_changed_lines, write_json)

STAGE = "p5"
CUT_MAX_SHIFT_MS = 5.0
BOUNDARY_LIMIT_MS = 30.0
# 实测起音的搜索半径必须 > 30ms 阈值，否则误差被半径钳制、断言恒真
ONSET_SEARCH_MS = 45.0
# 可测槽位少于这个数就不做 P90 硬断言，改为明确告警（不静默当成通过）
ONSET_MIN_MEASURABLE = 3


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
            raise QupaiError(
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
            raise QupaiError(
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
        require_changed_lines(grouped, changed, "P5")
        vocals = load_audio(work / "vocals.wav", sr=sr, mono=True)
        aligned = np.zeros(len(vocals), dtype=np.float32)
        boundaries: list[dict] = []

        for lid in changed:
            key = str(lid)
            if key not in manifest.get("lines", {}):
                raise QupaiError(f"TTS manifest 缺少第 {lid} 句", hint="重跑 P4")
            entry = manifest["lines"][key]
            tts = load_audio(entry["wav"], sr=sr, mono=True)
            line_slots = grouped[lid]
            # 确定性交叉校验：P4 交回的实测字级时间戳必须能一一对应槽位
            validate_tts_char_timestamps(entry.get("chars", []), len(line_slots), lid,
                                         source="P4 tts_manifest.json")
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

        # ---- 边界硬契约：两条独立指标，不再拿名义值自证 ----
        # cut_shift_ms   : P5 切口偏离 P4 字级时间戳的量，代码已 ±5ms 钳制（确定性）
        # onset_error_ms : 对成品 aligned_dry.wav 实测起音与槽位名义边界之差
        max_cut = max((abs(float(b["cut_shift_ms"])) for b in boundaries), default=0.0)
        if max_cut > CUT_MAX_SHIFT_MS + 1e-3:
            raise QupaiError(
                f"P5 切口偏移 {max_cut:.1f}ms 超过 ±{CUT_MAX_SHIFT_MS:.0f}ms 硬限制",
                hint="检查 P4 字级时间戳与 p5.cut_search_ms；不要静默放行，必要时重跑 P4",
            )

        # 成品波形实测：只对「起音跃变可测」的槽位判定，不可测的如实标注，
        # 不把名义值抄成 realized_*，也不静默当作通过。
        changed_slots = [s for s in slots_new if s["line"] in changed]
        measured = measure_onset_offsets(aligned, changed_slots, sr,
                                         search_ms=ONSET_SEARCH_MS)
        by_idx = {int(b["idx"]): b for b in boundaries}
        measurable_errs: list[float] = []
        for m in measured:
            b = by_idx.get(int(m["idx"]))
            if b is None:
                continue
            dur = float(b["expected_end"]) - float(b["expected_start"])
            b["onset_measurable"] = bool(m["onset_measurable"])
            # error_ms 保留为切口偏移（TUI / 下游既有契约），不冒充实测边界误差
            b["error_ms"] = round(abs(float(b["cut_shift_ms"])), 3)
            if m["onset_measurable"]:
                b["realized_start"] = m["realized_start"]
                b["realized_end"] = round(m["realized_start"] + dur, 6)
                b["onset_error_ms"] = m["onset_error_ms"]
                measurable_errs.append(float(m["onset_error_ms"]))
            else:
                b["realized_start"] = None
                b["realized_end"] = None
                b["onset_error_ms"] = None

        ratio = len(measurable_errs) / max(1, len(measured))
        info["onset_measurable_ratio"] = round(ratio, 3)
        if len(measurable_errs) >= ONSET_MIN_MEASURABLE:
            # 噪声单点会把最大值顶到搜索半径：用 P90 做硬断言，最大值只写 review 抽查
            p90 = float(np.percentile(measurable_errs, 90))
            info["onset_p90_ms"] = round(p90, 3)
            info["max_onset_error_ms"] = round(max(measurable_errs), 3)
            if p90 > BOUNDARY_LIMIT_MS:
                raise QupaiError(
                    f"aligned_dry 字级边界实测误差 P90={p90:.1f}ms 超过 {BOUNDARY_LIMIT_MS:.0f}ms",
                    hint="检查 P4 字级时间戳与 P5 切口；逐字明细见 work/align_boundaries.json；"
                         "必要时重跑 P4，或用 input.char_timestamps 注入精确时间轴",
                )
            worst = max(measurable_errs)
            if worst > BOUNDARY_LIMIT_MS:
                append_review(work, [{
                    "type": "boundary_offset", "line": None, "idx": None,
                    "message": f"单字最大起音偏差 {worst:.1f}ms（P90={p90:.1f}ms 已通过硬断言）",
                    "suggestion": "逐字明细见 align_boundaries.json 的 onset_error_ms；必要时人工修 slots_new.json",
                }])
        else:
            # 不伪装成功：明确写 review + 日志，说明实测边界断言未生效
            info["onset_p90_ms"] = None
            info["onset_measured"] = False
            append_review(work, [{
                "type": "boundary_unmeasurable", "line": None, "idx": None,
                "message": (f"仅 {len(measurable_errs)}/{len(measured)} 字可从波形测出起音跃变，"
                            f"未执行 {BOUNDARY_LIMIT_MS:.0f}ms 实测边界断言"),
                "suggestion": "此时边界契约仅由「切口偏移 ≤5ms + P4 字级时间戳交叉校验」保证；"
                              "用真实 TTS（有明显辅音/元音交替）重跑 P4，或人工试听 slots_preview.wav",
            }])
            ctx.logger.warning(
                "P5 起音实测不可测（%d/%d 字）：30ms 边界断言未生效，已写入 review.json 而非静默通过",
                len(measurable_errs), len(measured))
        info["max_cut_shift_ms"] = round(max_cut, 3)
        info["boundary_contract"] = {
            "cut_shift_max_ms": CUT_MAX_SHIFT_MS,
            "onset_p90_limit_ms": BOUNDARY_LIMIT_MS,
            "onset_search_ms": ONSET_SEARCH_MS,
            "min_measurable_chars": ONSET_MIN_MEASURABLE,
            "aggregation": "p90",
            "onset_measured": bool(info.get("onset_measured", True)),
            "note": "realized_* 仅对可测槽位来自成品波形；error_ms 是切口偏移，"
                    "不是实测边界误差。不可测时明确告警，不伪装通过。",
        }
        write_json(boundaries_p, boundaries)
        save_audio(out_p, aligned, sr)
        # 原始基线：TUI 每次编辑都从它重算，避免多次保存把偏移层层叠加。
        save_audio(work / "aligned_dry.p5.wav", aligned, sr)
        write_json(align_manifest_p, {
            "lines": {str(k): v for k, v in manifest.get("lines", {}).items() if k in {str(x) for x in changed}},
            "slot_boundaries": {str(s["idx"]): [s["start"], s["end"]] for s in slots_new},
            "boundaries_file": str(boundaries_p),
            "boundary_contract": info["boundary_contract"],
        })
    return {"aligned_dry": str(out_p), "manifest": str(align_manifest_p),
            "boundaries": str(boundaries_p), **info}
