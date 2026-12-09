"""P4：逐句合成新词干声。

本阶段绝不传任何音高/旋律参数。TTS 只负责吐字，音高统一由 P6 的
外部 f0 曲线注入；在这里设置 pitch 会让 TTS 的语气曲线覆盖原旋律。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .adapters.builtin import BuiltinF0Adapter
from .adapters.command import CommandAdapter
from .adapters.registry import build_adapter
from .p2_slots import _align_chunk
from .runtime import Context
from .utils.audio import fade, load_audio, pad_or_trim, peak, resample, save_audio
from .utils.log import QupaiError, stage_timer
from .utils.schema import group_by_line, read_json, write_json

STAGE = "p4"


def _read_chars(result: dict, char_json: Path) -> list[dict] | None:
    if isinstance(result.get("chars"), list):
        return result["chars"]
    if char_json.exists():
        try:
            data = json.loads(char_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if isinstance(data, dict):
            data = data.get("chars") or data.get("words")
        if isinstance(data, list):
            return data
    return None


def voice_looks_like_speech(path: str | Path, sr: int, *,
                            min_s: float = 1.0, confidence: float = 0.35,
                            f0_hz: float = 220.0,
                            max_stable_s: float = 0.6) -> tuple[bool, str]:
    """启发式判断参考音频更像说话而非歌唱。只提示，不阻断。

    四个阈值原先硬编码（1.0s / 0.35 / 220Hz / 0.6s），现在由 params.p4.speech_* 提供。
    """
    hop_s = 0.01
    try:
        x = load_audio(path, sr=sr, mono=True)
    except Exception:
        return False, ""
    if len(x) < sr * min_s:
        return False, ""
    f0, conf = BuiltinF0Adapter._autocorr_f0(x, sr, hop_s)
    voiced = f0[conf > confidence]
    if voiced.size < 20:
        return False, ""
    med = float(np.median(voiced))
    # 最长稳定持续音（±2 半音）
    best = 0
    run = 0
    for f, c in zip(f0, conf):
        if c > confidence and f > 0 and abs(12 * np.log2(f / med)) <= 2:
            run += 1
            best = max(best, run)
        else:
            run = 0
    stable_s = best * hop_s
    if med < f0_hz and stable_s < max_stable_s:
        return True, f"参考音频中位 f0≈{med:.0f}Hz、最长稳定音≈{stable_s:.2f}s，更像说话样本"
    return False, ""


def run(ctx: Context) -> dict:
    work = ctx.work
    sr = int(ctx.cfg.get("sr", 44100))
    manifest_p = work / "tts_manifest.json"
    dry_p = work / "tts_dry.wav"
    if ctx.skip and manifest_p.exists() and dry_p.exists():
        ctx.logger.info("P4 产物已存在，跳过（--skip）")
        return {"skipped": True}

    with stage_timer(ctx.logger, "p4_tts") as info:
        slots_new = read_json(work / "slots_new.json")
        changed = [int(x) for x in read_json(work / "changed_lines.json")]
        grouped = group_by_line(slots_new)
        ref = ctx.cfg.get("input.reference_voice")
        speech_like, why = voice_looks_like_speech(
            ref, sr,
            min_s=float(ctx.param("p4.speech_min_s", 1.0)),
            confidence=float(ctx.param("p4.speech_confidence", 0.35)),
            f0_hz=float(ctx.param("p4.speech_f0_hz", 220.0)),
            max_stable_s=float(ctx.param("p4.speech_max_stable_s", 0.6)),
        )
        if speech_like:
            ctx.logger.warning("%s；说话音色不等于歌唱音色，成品可能偏念白", why)

        tts = build_adapter(ctx.cfg, "tts", work)
        align = None
        tts_dir = work / "tts"
        tts_dir.mkdir(parents=True, exist_ok=True)
        vocals = load_audio(work / "vocals.wav", sr=sr, mono=True)
        tts_dry = np.zeros(len(vocals), dtype=np.float32)
        manifest: dict = {"lines": {}, "reference_voice": str(ref)}
        tol = float(ctx.param("p4.duration_tolerance", 0.2))
        max_attempts = max(1, int(ctx.param("p4.max_attempts", 2)))

        for lid in changed:
            line_slots = grouped[lid]
            text = "".join(s["char"] for s in line_slots)
            # 逐字目标时长来自 slots_new.json：字长不再全相等，TTS 应据此控时。
            # 这里传的是「时长」，不是音高/旋律；音高仍只在 P6 由外部 f0 注入。
            char_durations = [round(float(s["end"]) - float(s["start"]), 4)
                              for s in line_slots]
            target_s = sum(char_durations)
            durations_json = tts_dir / f"line_{lid}_durations.json"
            write_json(durations_json, {
                "char_durations_s": char_durations,
                "total_s": round(target_s, 4),
                "note": "逐字目标时长（绝对秒）。可选输入：TTS 按此控时可让 P5 伸缩比接近 1；"
                        "不是音高参数，旋律仍由 P6 外部 f0 注入。",
            })
            out_wav = tts_dir / f"line_{lid}.wav"
            char_json = tts_dir / f"line_{lid}_chars.json"
            result: dict = {}
            audio = None
            for attempt in range(1, max_attempts + 1):
                inputs = {
                    "text": text, "out_wav": str(out_wav), "ref": ref,
                    "model_dir": ctx.cfg.get("input.model_dir") or "",
                    "line_id": lid, "out_dir": str(tts_dir),
                    "duration_hint_s": round(target_s, 3), "attempt": attempt,
                    "char_json": str(char_json),
                    "char_durations_s": json.dumps(char_durations),
                    "char_durations_json": str(durations_json),
                }
                params = {"expected_outputs": ["out_wav"]} if isinstance(tts, CommandAdapter) else {}
                ctx.logger.info("TTS 第 %d 句（第 %d 次）：%s", lid, attempt, text)
                result = tts.run(inputs, params)
                if not out_wav.exists():
                    raise QupaiError(f"TTS 未生成 {out_wav}", hint="检查 adapter 的 out_wav 参数")
                audio = load_audio(out_wav, sr=sr, mono=True)
                dur = len(audio) / sr
                dev = abs(dur - target_s) / max(target_s, 1e-6)
                if dev <= tol:
                    break
                ctx.logger.warning("第 %d 句时长偏差 %.1f%%（TTS %.3fs / 槽位 %.3fs）", lid, dev * 100, dur, target_s)
                if attempt == max_attempts:
                    raise QupaiError(
                        f"第 {lid} 句合成时长偏差 {dev*100:.1f}% 超过 {tol*100:.0f}%，已重试 {max_attempts} 次",
                        hint="换更稳的 TTS，或把 params.p4.duration_tolerance 放宽后重跑；不要靠拉伸掩盖语义错误",
                    )

            chars = _read_chars(result, char_json)
            # 契约：字级时间戳必须覆盖本句 WAV 的实际时长。演示/自建 TTS 常把
            # 干声按 duration_hint_s 伸缩，却仍交回原始步长的 chars，P5 会据此
            # 算出离谱伸缩比。不一致就丢弃并回退到对齐 adapter 重新对一次。
            if chars is not None and audio is not None:
                span = (max(float(c["end"]) for c in chars)
                        - min(float(c["start"]) for c in chars))
                dur = len(audio) / sr
                if span <= 0 or abs(span - dur) / max(dur, 1e-6) > 0.15:
                    ctx.logger.warning(
                        "第 %d 句字级时间戳跨度 %.3fs 与干声时长 %.3fs 不一致，回退重新对齐",
                        lid, span, dur)
                    chars = None
            if chars is None:
                if align is None:
                    align = build_adapter(ctx.cfg, "align", work)
                chars = _align_chunk(align, out_wav, [s["char"] for s in line_slots], sr, work, f"tts_{lid}")
            if len(chars) != len(line_slots):
                raise QupaiError(
                    f"第 {lid} 句 TTS 字级时间戳数量 {len(chars)} 与槽位 {len(line_slots)} 不一致",
                    hint="让 TTS adapter 返回 chars，或确保对齐 adapter 能处理该句",
                )

            line_start = float(line_slots[0]["start"])
            s0 = int(round(line_start * sr))
            seg = pad_or_trim(audio, len(tts_dry) - s0)
            tts_dry[s0:s0 + len(seg)] += fade(seg, sr, 0.005, 0.005)[:len(seg)]

            manifest["lines"][str(lid)] = {
                "text": text,
                "wav": str(out_wav),
                "line_start": round(line_start, 4),
                "chars": [{"char": c["char"], "start": round(float(c["start"]), 4),
                           "end": round(float(c["end"]), 4)} for c in chars],
            }
            write_json(char_json, {"chars": chars})

        # 干声内容体检：框架只校验「有没有交回 WAV / 字数对不对」，校验不了
        # 声音里有没有歌词。这里把可观测硬缺陷（全静音、段缺失、各段雷同）
        # 如实落盘，避免「按字数造 N 段嗡嗡声」被当成有效 TTS 一路绿灯。
        if bool(ctx.param("p4.check_dry_content", True)):
            from .utils.quality import check_tts_dry_content

            per_line = []
            for lid in changed:
                rec = manifest["lines"][str(lid)]
                per_line.append((lid, rec["chars"],
                                 load_audio(rec["wav"], sr=sr, mono=True)))
            check = check_tts_dry_content(per_line, sr)
            write_json(work / "tts_content_check.json", check)
            for flag in check["flags"]:
                ctx.logger.warning("P4 干声体检：%s", flag)
            info.update({"dry_content_ok": check["ok"]})
            if not check["ok"] and bool(ctx.param("p4.require_distinct_syllables", False)):
                raise QupaiError(
                    f"P4 干声体检不合格：{'；'.join(check['flags'])}",
                    hint="接真正按新歌词逐字发音的 TTS；adapter 契约管不了声学内容，"
                         "必须由接入的 TTS 保证。详见 work/tts_content_check.json",
                )

        save_audio(dry_p, tts_dry, sr)
        write_json(manifest_p, manifest)
        info.update({"lines": len(changed), "peak": round(peak(tts_dry), 4)})
    return {"tts_dry": str(dry_p), "manifest": str(manifest_p), **info}
