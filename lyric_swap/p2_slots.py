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
from .utils.log import LyricSwapError, get_logger, stage_timer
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
    raise LyricSwapError(
        f"对齐 adapter 未返回字级时间戳（{tag}）",
        hint="command 后端需把 JSON 写到 {alignment_json}；python 后端需返回 {\"chars\": [{char,start,end}]}",
    )


def _f0_chunk(adapter: BaseAdapter, audio_path: Path, sr: int, hop_s: float,
              work: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    npz_path = work / "chunks" / f"f0_{tag}.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    inputs = {"audio": str(audio_path), "sr": sr, "hop_s": hop_s, "f0_npz": str(npz_path),
              "out_dir": str(work)}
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
    raise LyricSwapError(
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
        raise LyricSwapError(f"params.f0.hop_s 必须为 0.01，当前 {hop_s}",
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
            raise LyricSwapError("原歌词没有可用汉字")

        # 1) 粗对齐：只用于分片时决定每个切片包含哪些字
        coarse = energy_align_chars(dry, [c["char"] for c in flat], sr)
        coarse = enforce_monotonic(coarse)

        # 2) 精对齐：分片调用对齐 adapter，偏移量加回全局时间
        align = build_adapter(ctx.cfg, "align", work)
        chunked = bool(ctx.param("p2.chunked_align", True))
        chunk_s = float(ctx.param("p2.chunk_s", 30.0))
        overlap_s = float(ctx.param("p2.overlap_s", 2.0))
        chunks = plan_chunks(len(dry), sr, chunk_s, overlap_s, dry)
        ctx.logger.info("对齐切片 %d 段（chunk=%.1fs overlap=%.1fs）", len(chunks), chunk_s, overlap_s)

        best: dict[int, tuple[float, dict]] = {}
        if not chunked:
            ts = _align_chunk(align, work / "vocals_dry.wav", [c["char"] for c in flat], sr, work, "full")
            if len(ts) != len(flat):
                raise LyricSwapError(
                    f"对齐返回 {len(ts)} 个字，原歌词有 {len(flat)} 个",
                    hint="检查对齐 adapter 是否按输入 chars 顺序返回",
                )
            for i, t in enumerate(ts):
                best[i] = (1.0, t)
        else:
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
                except LyricSwapError as exc:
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
        enforce_monotonic(merged, gap=0.01)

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
                raise LyricSwapError(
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
