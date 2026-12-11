"""P2：字级时间戳 + f0 后处理，生成 slots.json / review.json / slots_preview.wav。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .adapters.base import BaseAdapter
from .adapters.command import CommandAdapter
from .adapters.registry import build_adapter
from .runtime import Context
from .utils import f0 as f0lib
from .utils.align import energy_align_chars, enforce_monotonic
from .utils.audio import (find_low_energy_point, load_audio, pad_or_trim,
                          peak, rms_envelope, save_audio)
from .utils.log import QupaiError, get_logger, stage_timer
from .utils.schema import append_review, write_json
from .utils.text import parse_lyrics

logger = get_logger("p2")
STAGE = "p2"


# ---------------------------------------------------------------- 切片

def plan_chunks(n_samples: int, sr: int, chunk_s: float, overlap_s: float,
                audio: np.ndarray, search_s: float = 0.5) -> list[tuple[float, float]]:
    total = n_samples / float(sr)
    if total <= chunk_s + 1e-6:
        return [(0.0, total)]
    chunks: list[tuple[float, float]] = []
    start = 0.0
    while start < total - 0.05:
        end = min(start + chunk_s, total)
        if end < total:
            idx = find_low_energy_point(audio, int(round(end * sr)), sr, search_ms=search_s * 1000)
            end = min(max(idx / sr, start + 1.0), total)
        chunks.append((start, end))
        if end >= total:
            break
        nxt = end - overlap_s
        if nxt <= start + 1.0:
            nxt = max(start + 1.0, end - 1.0)
        start = nxt
    if chunks and chunks[-1][1] < total - 1e-6:
        chunks.append((chunks[-1][1] - overlap_s, total))
    return chunks


# ---------------------------------------------------------------- adapter 调用

def _align_chunk(adapter: BaseAdapter, audio_path: Path, chars: list[str], sr: int,
                 work: Path, tag: str) -> list[dict]:
    json_path = work / "chunks" / f"align_{tag}.json"
    chars_path = work / "chunks" / f"align_{tag}_chars.txt"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    chars_path.write_text("\n".join(chars), encoding="utf-8")
    inputs = {
        "audio": str(audio_path), "chars": chars, "chars_file": str(chars_path),
        "text": "".join(chars), "language": "zh", "sr": sr,
        "alignment_json": str(json_path), "out_dir": str(work),
    }
    # 例外：python 对齐后端允许「只返回 {"chars": [...]}」而不写 JSON 文件，
    # 因此这里只对 command 后端强制落盘；python 路径由下面 json_path.exists()
    # 的分支和末尾的 QupaiError 兜底，不会静默放行。
    params = {"expected_outputs": ["alignment_json"]} if isinstance(adapter, CommandAdapter) else {}
    result = adapter.run(inputs, params)
    if "chars" in result and isinstance(result["chars"], list):
        return result["chars"]
    if json_path.exists():
        import json

        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("chars") or data.get("words")
        if isinstance(data, list):
            return data
    raise QupaiError(
        f"对齐 adapter 未返回字级时间戳（{tag}）",
        hint="command 后端需把 JSON 写到 {alignment_json}；python 后端需返回 {\"chars\": [{char,start,end}]}",
    )


def _f0_chunk(adapter: BaseAdapter, audio_path: Path, sr: int, hop_s: float,
              work: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    npz_path = work / "chunks" / f"f0_{tag}.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    inputs = {"audio": str(audio_path), "sr": sr, "hop_s": hop_s, "f0_npz": str(npz_path),
              "out_dir": str(work)}
    # 同 _align_chunk：python 后端可直接返回 {"f0_hz": ..., "confidence": ...}，
    # 不强制写 npz；command 后端必须写出，由 expected_outputs 检查。
    params = {"expected_outputs": ["f0_npz"]} if isinstance(adapter, CommandAdapter) else {}
    result = adapter.run(inputs, params)
    if "f0_hz" in result:
        f0 = np.asarray(result["f0_hz"], dtype=np.float64)
        conf = np.asarray(result.get("confidence", np.ones_like(f0)), dtype=np.float64)
        return f0, conf
    if npz_path.exists():
        data = np.load(npz_path)
        f0 = np.asarray(data["f0_hz"], dtype=np.float64)
        conf = np.asarray(data["confidence"], dtype=np.float64) if "confidence" in data else np.ones_like(f0)
        return f0, conf
    raise QupaiError(
        f"f0 adapter 未返回曲线（{tag}）",
        hint="command 后端需写出 npz（f0_hz, confidence）；python 后端返回 {\"f0_hz\": array, \"confidence\": array}",
    )


# ---------------------------------------------------------------- 主流程

def run(ctx: Context) -> dict:
    work = ctx.work
    slots_p = work / "slots.json"
    review_p = work / "review.json"
    preview_p = work / "slots_preview.wav"
    if ctx.skip and slots_p.exists() and review_p.exists():
        ctx.logger.info("P2 产物已存在，跳过（--skip）")
        return {"skipped": True}
    if slots_p.exists() and not ctx.force and not ctx.skip:
        ctx.logger.warning("slots.json 已存在，将覆盖；如需保留请先备份或用 --force")

    sr = int(ctx.cfg.get("sr", 44100))
    hop_s = float(ctx.param("f0.hop_s", 0.01))
    if abs(hop_s - 0.01) > 1e-9:
        raise QupaiError(f"params.f0.hop_s 必须为 0.01，当前 {hop_s}",
                             hint="数据契约固定 10ms/帧（100fps）")

    with stage_timer(ctx.logger, "p2_slots") as info:
        dry = load_audio(work / "vocals_dry.wav", sr=sr, mono=True)
        lyrics_text = Path(ctx.cfg.get("input.lyrics")).read_text(encoding="utf-8")
        lines = parse_lyrics(lyrics_text)
        flat: list[dict] = []
        for line in lines:
            for tok in line["tokens"]:
                flat.append({"line": line["line"], "char": tok["char"], "pinyin": tok["pinyin"]})
        if not flat:
            raise QupaiError("原歌词没有可用汉字")

        # 1) 粗对齐：静音感知的人声活跃段内分配，前奏/间奏/尾奏不占字时间。
        #    旧实现把 263 字均分到整条音频（含前奏），改词区间因此整体错位。
        #    可用 input.vocal_regions（绝对秒 JSON）在运行时覆盖自动 VAD，
        #    便于接入强制对齐结果或人工标注——不针对任何具体歌曲写死时间。
        from .utils import align as align_lib

        vad = {
            "percentile": float(ctx.param("p2.vad_percentile", 35.0)),
            "min_region_s": float(ctx.param("p2.vad_min_region_s", 0.4)),
            "max_gap_s": float(ctx.param("p2.vad_max_gap_s", 0.35)),
        }
        overridden = align_lib.load_vocal_regions_override(ctx.cfg, len(dry) / sr)
        regions = overridden if overridden is not None else align_lib.detect_vocal_regions(
            dry, sr, hop_s, **vad)

        # 精确字长的正解：运行时注入逐字时间戳（强制对齐结果 / 人工标注）。
        # 它优先于一切自动猜测；不填才走 VAD + 信号驱动的非均匀分配。
        exact = align_lib.load_char_timestamps_override(ctx.cfg, len(flat), len(dry) / sr)
        mode = str(ctx.param("p2.char_duration_mode", "energy") or "energy")
        alpha = float(ctx.param("p2.char_duration_energy_alpha", 0.35))
        min_r = float(ctx.param("p2.char_duration_min_ratio", 0.45))
        max_r = float(ctx.param("p2.char_duration_max_ratio", 2.2))

        if exact is not None:
            coarse = [{"char": c["char"], "start": t["start"], "end": t["end"]}
                      for c, t in zip(flat, exact)]
            source = "input.char_timestamps (exact)"
        else:
            coarse = align_lib.align_chars_in_regions(
                dry, [c["char"] for c in flat], sr, regions, hop_s,
                mode=mode, energy_alpha=alpha, min_ratio=min_r, max_ratio=max_r)
            source = f"auto:{mode}"
        # 倒退修正必须保持时长、不越出歌曲，并断言自动时间轴仍落在活跃段内。
        # 精确注入的标注是权威数据，不被 VAD 结果反向约束。
        coarse_corrections: list[dict] = []
        coarse = enforce_monotonic(
            coarse, gap=0.01, upper_bound=len(dry) / sr,
            regions=regions if exact is None else None,
            corrections=coarse_corrections,
        )
        ctx.logger.info("VAD：%d 段活跃区 / 共 %.2fs（全曲 %.2fs）",
                        len(regions), sum(b - a for a, b in regions), len(dry) / sr)
        # 字长统计不在此时落盘：后面还有精对齐与第二次单调修正，
        # 从最终 slots.json 生成才会与 --skip / doctor 看到的时间轴一致。

        # 2) 精对齐：先决定「是否真的调用对齐 adapter / 是否分片」，再按需构建。
        #    plan_chunks 对 f0 分片始终需要（f0 不因 exact / builtin 而跳过），
        #    旧实现无条件打印「对齐切片 N 段」并构建 adapter，在 exact 注入或
        #    builtin 时是误导日志 + 一次无用的后端构造。
        backend_kind = str(ctx.cfg.get("backends.align.backend", "") or "")
        use_align_adapter = exact is None and backend_kind != "builtin"
        # builtin 与 coarse 用的是同一套静音感知算法。对切片再跑一次 VAD，
        # 「该片字数」与「该片内活跃段时长」预算不一致，会把字挤成几毫秒
        # （真歌上出现过 0.01s 槽位、P5 伸缩比 0.164）。builtin 直接用全曲
        # 时间轴；只有真实对齐模型才有必要分片推理。
        chunked = bool(ctx.param("p2.chunked_align", True)) and use_align_adapter
        chunk_s = float(ctx.param("p2.chunk_s", 30.0))
        overlap_s = float(ctx.param("p2.overlap_s", 2.0))
        chunks = plan_chunks(len(dry), sr, chunk_s, overlap_s, dry)
        align = build_adapter(ctx.cfg, "align", work) if use_align_adapter else None
        if chunked:
            ctx.logger.info("对齐分片 %d 段（chunk=%.1fs overlap=%.1fs）；f0 复用同一套切片",
                            len(chunks), chunk_s, overlap_s)
        else:
            if exact is not None:
                reason = "已注入精确逐字时间戳，跳过对齐 adapter"
            elif backend_kind == "builtin":
                reason = "builtin 对齐直接使用全曲静音感知时间轴"
            else:
                reason = "chunked_align=false，整曲单次对齐"
            ctx.logger.info("对齐不分片：%s；f0 仍按 %d 段分片推理", reason, len(chunks))
        align_audit = {
            "called": use_align_adapter,
            "chunked": chunked,
            "backend": backend_kind or "(未配置)",
            "reason": ("分片对齐" if chunked else
                       "精确标注优先" if exact is not None else
                       "builtin 全曲时间轴" if backend_kind == "builtin" else
                       "整曲单次对齐"),
        }

        best: dict[int, tuple[float, dict]] = {}
        active_s = sum(b - a for a, b in regions)
        coverage = active_s / max(len(dry) / sr, 1e-6)
        if coverage < 0.30 or coverage > 0.95:
            ctx.logger.warning(
                "VAD 活跃段覆盖率 %.1f%% 可疑：可能是分离泄漏或阈值不当；"
                "建议用 input.vocal_regions 注入标注，或接强制对齐模型", coverage * 100)
        if exact is not None:
            ctx.logger.info("已注入精确逐字时间戳：跳过对齐 adapter，直接采用标注时间轴")
            for i, c in enumerate(coarse):
                best[i] = (1.0, c)
        elif backend_kind == "builtin":
            ctx.logger.info("builtin 对齐：直接使用全曲静音感知时间轴（不做重复分片）")
            for i, c in enumerate(coarse):
                best[i] = (1.0, c)
        elif not chunked:
            if align is None:  # 防御：此分支只在 use_align_adapter=True 时可达
                raise QupaiError("对齐适配器未构建", hint="检查 backends.align 配置与 P2 分片决策")
            ts = _align_chunk(align, work / "vocals_dry.wav", [c["char"] for c in flat], sr, work, "full")
            if len(ts) != len(flat):
                raise QupaiError(
                    f"对齐返回 {len(ts)} 个字，原歌词有 {len(flat)} 个",
                    hint="检查对齐 adapter 是否按输入 chars 顺序返回",
                )
            for i, t in enumerate(ts):
                best[i] = (1.0, t)
        else:
            if align is None:  # 防御：此分支只在 use_align_adapter=True 时可达
                raise QupaiError("对齐适配器未构建", hint="检查 backends.align 配置与 P2 分片决策")
            for ci, (cs, ce) in enumerate(chunks):
                sel = [i for i, c in enumerate(coarse)
                       if coarse[i]["end"] > cs + 0.02 and coarse[i]["start"] < ce - 0.02]
                if not sel:
                    continue
                chunk_wav = work / "chunks" / f"align_{ci:03d}.wav"
                chunk_wav.parent.mkdir(parents=True, exist_ok=True)
                s0, s1 = int(round(cs * sr)), int(round(ce * sr))
                save_audio(chunk_wav, dry[s0:s1], sr)
                try:
                    ts = _align_chunk(align, chunk_wav, [flat[i]["char"] for i in sel], sr, work, f"{ci:03d}")
                except QupaiError as exc:
                    msg = str(exc).lower()
                    recoverable = any(k in msg for k in (
                        "未返回字级时间戳", "缺词", "missing", "not found", "未找到",
                        "mismatch", "字数", "word", "alignment",
                    ))
                    if recoverable:
                        logger.warning("切片 %d 对齐失败，回退到能量对齐：%s", ci, exc)
                        continue
                    raise
                if len(ts) != len(sel):
                    logger.warning("切片 %d 返回 %d 字，期望 %d 字，回退到能量对齐", ci, len(ts), len(sel))
                    continue
                for k, i in enumerate(sel):
                    edge = min(coarse[i]["start"] - cs, ce - coarse[i]["end"])
                    t = {"char": flat[i]["char"], "start": float(ts[k]["start"]) + cs,
                         "end": float(ts[k]["end"]) + cs}
                    if i not in best or edge > best[i][0]:
                        best[i] = (edge, t)

        merged: list[dict] = []
        for i, c in enumerate(flat):
            t = best.get(i, (0.0, coarse[i]))[1]
            merged.append({"line": int(c["line"]), "char": c["char"],
                           "start": float(t["start"]), "end": float(t["end"])})
        merged_corrections: list[dict] = []
        # merged 可能来自外部对齐模型，不施加 VAD regions 断言，但仍需不越出歌曲总长
        enforce_monotonic(merged, gap=0.01, upper_bound=len(dry) / sr,
                          corrections=merged_corrections)

        # 3) f0：分片推理并按帧偏移拼回整曲
        fadapter = build_adapter(ctx.cfg, "f0", work)
        total_frames = max(1, int(round(len(dry) / sr / hop_s)))
        f0_all = np.zeros(total_frames, dtype=np.float64)
        conf_all = np.zeros(total_frames, dtype=np.float64)
        # 重叠切片不再「后片覆盖前片」：逐帧平均 f0、取最大置信度，避免重叠区跳变
        f0_acc = np.zeros(total_frames, dtype=np.float64)
        conf_acc = np.zeros(total_frames, dtype=np.float64)
        frame_cnt = np.zeros(total_frames, dtype=np.float64)
        for ci, (cs, ce) in enumerate(chunks):
            chunk_wav = work / "chunks" / f"f0_{ci:03d}.wav"
            chunk_wav.parent.mkdir(parents=True, exist_ok=True)
            s0, s1 = int(round(cs * sr)), int(round(ce * sr))
            save_audio(chunk_wav, dry[s0:s1], sr)
            f0c, confc = _f0_chunk(fadapter, chunk_wav, sr, hop_s, work, f"{ci:03d}")
            expect = max(1, int(round((s1 - s0) / sr / hop_s)))
            f0c = pad_or_trim(f0c, expect) if len(f0c) != expect else f0c
            confc = pad_or_trim(confc, expect) if len(confc) != expect else confc
            off = int(round(cs / hop_s))
            end = min(total_frames, off + expect)
            take = max(0, end - off)
            if take:
                f0_acc[off:end] += f0c[:take]
                conf_acc[off:end] = np.maximum(conf_acc[off:end], confc[:take])
                frame_cnt[off:end] += 1.0
            if ci == 0 and np.count_nonzero(confc) == 0:
                raise QupaiError(
                    "f0 adapter 返回的置信度全为 0",
                    hint="检查 f0 后端是否使用 vocals_dry.wav、是否真的产出逐帧置信度",
                )
        covered = frame_cnt > 0
        f0_all[covered] = f0_acc[covered] / frame_cnt[covered]
        conf_all[covered] = conf_acc[covered]

        env = rms_envelope(dry, sr, hop_s)

        # 4) 逐槽位后处理
        slots: list[dict] = []
        review: list[dict] = []
        thr = float(ctx.param("f0.confidence_threshold", 0.03))
        energy_floor = float(ctx.param("f0.energy_floor", 0.002))
        for i, c in enumerate(merged):
            sf = int(round(c["start"] / hop_s))
            ef = max(sf + 1, int(round(c["end"] / hop_s)))
            sf = max(0, min(sf, total_frames - 1))
            ef = max(sf + 1, min(ef, total_frames))
            raw_f0 = f0_all[sf:ef]
            conf = conf_all[sf:ef]
            en = env[sf:ef]
            res = f0lib.postprocess_f0(
                raw_f0, conf, hop_s=hop_s, energy=en, confidence_threshold=thr,
                median_ms=float(ctx.param("f0.median_ms", 30.0)),
                max_hole_s=float(ctx.param("f0.max_hole_s", 0.05)),
                octave_ratio=float(ctx.param("f0.octave_jump_ratio", 1.6)),
                energy_floor=energy_floor,
                vibrato_rate=(float(ctx.param("f0.vibrato_min_hz", 4.0)),
                              float(ctx.param("f0.vibrato_max_hz", 8.0))),
                vibrato_depth_st=float(ctx.param("f0.vibrato_max_depth_st", 1.0)),
            )
            e_mean = float(np.mean(en)) if en.size else 0.0
            slot = {
                "idx": i,
                "line": int(c["line"]),
                "char": c["char"],
                "pinyin": flat[i]["pinyin"],
                "start": round(float(c["start"]), 4),
                "end": round(float(c["end"]), 4),
                "f0_hz": [round(float(v), 2) for v in res["f0_hz"]],
                "vuv": [int(v) for v in res["vuv"]],
                "energy": round(e_mean, 5),
                "editable": True,
                "f0_suspect": bool(np.any(res["suspect"])),
            }
            slots.append(slot)
            if slot["f0_suspect"]:
                review.append({
                    "type": "f0_suspect", "idx": i, "line": slot["line"], "char": slot["char"],
                    "start": slot["start"], "end": slot["end"],
                    "message": "f0 存在疑似八度错误（和声/伴奏泄漏或倍频跳变）",
                    "suggestion": "重提 vocals_dry，或人工修 slots.json 中该槽位的 f0_hz",
                })
            for note in res["notes"]:
                review.append({
                    "type": note["action"], "idx": i, "line": slot["line"], "char": slot["char"],
                    "start": round(slot["start"] + note["start"], 4),
                    "end": round(slot["start"] + note["end"], 4),
                    "message": f"检测到颤音（{note.get('rate_hz')} Hz，深度 {note.get('depth_st')} 半音），已合并为持续音",
                    "suggestion": "试听 slots_preview.wav；若原唱确实是颤音，可调大 params.f0.vibrato_max_depth_st",
                })
            if e_mean < energy_floor * 4:
                review.append({
                    "type": "boundary_silence", "idx": i, "line": slot["line"], "char": slot["char"],
                    "start": slot["start"], "end": slot["end"],
                    "message": "该槽位整体能量很低，字边界可能落在静音/呼吸上",
                    "suggestion": "检查对齐结果，必要时人工微调 start/end",
                })

        write_json(slots_p, slots)
        write_json(review_p, review)

        # 4a) 一致性校验：同时给出精确字级时间戳与活跃段时，二者是否矛盾。
        #     精确标注是权威时间轴，VAD / input.vocal_regions 只作审计与覆盖率
        #     参考。旧实现两者矛盾时 P2 用 exact、审计文件却记着另一套，日志
        #     自相矛盾；这里如实落盘 + 写 review，不静默也不误伤（VAD 本就是猜测）。
        region_consistency: dict = {"checked": False}
        if exact is not None:
            tol = 0.02
            outside = [
                {"idx": i, "start": float(t["start"]), "end": float(t["end"])}
                for i, t in enumerate(exact)
                if not any(float(t["start"]) >= a - tol and float(t["end"]) <= b + tol
                           for a, b in regions)
            ]
            region_consistency = {
                "checked": True,
                "regions_source": "input.vocal_regions (override)" if overridden else "auto_vad",
                "authority": "input.char_timestamps",
                "chars_outside_regions": len(outside),
                "examples": outside[:5],
                "used_for_timeline": False,
                "note": "精确逐字时间戳优先于活跃段；活跃段仅用于审计/覆盖率，不参与时间轴。"
                        "若两者矛盾，请修正 input.vocal_regions 或删除该键走自动 VAD。",
            }
            if outside:
                ctx.logger.warning(
                    "精确字级时间戳与活跃段不一致：%d/%d 字不落在任何活跃段内；"
                    "以 input.char_timestamps 为准，活跃段仅作审计",
                    len(outside), len(exact))
                append_review(work, [{
                    "type": "exact_regions_conflict", "line": None, "idx": None,
                    "message": f"{len(outside)} 个精确字级槽位不落在 input.vocal_regions / 自动 VAD 的活跃段内",
                    "suggestion": "时间轴以 input.char_timestamps 为准；修正活跃段标注，或删除 "
                                  "input.vocal_regions 让程序自动做 VAD。明细见 vocal_regions.json 的 "
                                  "char_timestamps_consistency",
                }])

        # 4b) 字长统计从**最终 slots.json** 生成，并断言与 merged 时间轴一致。
        #     旧实现在精对齐/第二次单调修正之前算，注入精确时间戳或切片对齐
        #     回退时统计会与产物不符（doctor / --skip 读到的是错的来源标记）。
        if len(slots) != len(merged):
            raise QupaiError(
                f"最终槽位数 {len(slots)} 与对齐结果 {len(merged)} 不一致",
                hint="这是内部一致性错误；重跑 P2，或检查对齐 adapter 是否返回了全部字",
            )
        for s, c in zip(slots, merged):
            if (abs(float(s["start"]) - round(float(c["start"]), 4)) > 1e-6
                    or abs(float(s["end"]) - round(float(c["end"]), 4)) > 1e-6):
                raise QupaiError(
                    f"字长统计与最终 slots 时间轴不一致（idx={s['idx']}）",
                    hint="重跑 P2；不要手工改 slots.json 的时间字段后直接复用",
                )
        durs = np.asarray([float(s["end"]) - float(s["start"]) for s in slots])
        stats = {
            "source": source,
            "mode": mode if exact is None else "exact_override",
            "count": int(durs.size),
            "min_s": round(float(np.min(durs)), 4) if durs.size else 0.0,
            "median_s": round(float(np.median(durs)), 4) if durs.size else 0.0,
            "max_s": round(float(np.max(durs)), 4) if durs.size else 0.0,
            "std_s": round(float(np.std(durs)), 4) if durs.size else 0.0,
            "cv": round(float(np.std(durs) / max(float(np.mean(durs)), 1e-9)), 4) if durs.size else 0.0,
            "monotonic_corrections": {
                "coarse": len(coarse_corrections),
                "merged": len(merged_corrections),
            },
            "note": "字长不应全相等：拖长音/快字/气口会改变每字时长。"
                    "exact_override 来自运行时标注；energy/uniform 都是无权重猜测，"
                    "成品应接字级强制对齐模型。统计取自最终 slots.json。",
        }
        write_json(work / "char_durations.json", stats)
        write_json(work / "vocal_regions.json", {
            "source": "input.vocal_regions (override)" if overridden else "auto_vad",
            "params": vad,
            "song_s": round(len(dry) / sr, 3),
            "total_active_s": round(sum(b - a for a, b in regions), 3),
            "regions": [{"start": round(a, 4), "end": round(b, 4)} for a, b in regions],
            "char_durations": stats,
            "timeline_source": source,
            "used_for_timeline": exact is None,
            "align_adapter": align_audit,
            "char_timestamps_consistency": region_consistency,
            "note": "字只分配到这些活跃段内；段间长静音不占字时间。单位绝对秒。"
                    "精确注入 char_timestamps 时 VAD 结果仅作审计，不参与时间轴"
                    "（used_for_timeline=false，align_adapter.called=false）。",
        })
        ctx.logger.info("字长：%s min/median/max = %.3f/%.3f/%.3fs（cv=%.3f，单调修正 coarse=%d merged=%d）",
                        stats["mode"], stats["min_s"], stats["median_s"],
                        stats["max_s"], stats["cv"],
                        len(coarse_corrections), len(merged_corrections))
        if exact is None and stats["cv"] < 0.01:
            ctx.logger.warning(
                "所有字时长几乎完全相同（cv=%.4f），这是无权重猜测而非真实演唱节奏；"
                "建议用 input.char_timestamps 注入强制对齐结果或人工标注", stats["cv"])
        info["char_duration_cv"] = stats["cv"]
        info["timeline_source"] = source
        info["align_adapter"] = align_audit
        info["regions_used_for_timeline"] = exact is None
        if region_consistency["checked"]:
            info["chars_outside_regions"] = region_consistency["chars_outside_regions"]

        # 5) 槽位预览：正弦叠加到伴奏，听边界是否卡准
        gain = float(ctx.param("p2.preview_gain", 0.25))
        tone = f0lib.preview_signal(slots, sr, hop_s=hop_s, gain=gain)
        instr = load_audio(work / "instrumental.wav", sr=sr, mono=True)
        n = min(len(instr), max(len(tone), len(instr)))
        mix = instr.copy()
        tone = pad_or_trim(tone, n)
        mix[:len(tone)] += tone[:len(mix)]
        p = peak(mix)
        if p > 0.95:
            mix *= 0.95 / p
        save_audio(preview_p, pad_or_trim(mix, n), sr)

        info.update({"slots": len(slots), "review": len(review), "chunks": len(chunks)})
    return {"slots": str(slots_p), "review": str(review_p), "preview": str(preview_p), **info}
