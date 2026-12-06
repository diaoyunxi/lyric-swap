"""P3：新词适配。只替换 char/pinyin，时间与 f0 必须原样保留。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .runtime import Context
from .utils.f0 import median_f0
from .utils.log import LyricSwapError, stage_timer
from .utils.schema import append_review, assert_slot_count, group_by_line, read_json, write_json
from .utils.text import parse_lyrics

STAGE = "p3"

# 常见入声字子集，仅用于高音长音的 warning，不参与对齐决策
RUSHENG = set("一七八十百白别薄答达得德滴敌笛叠蝶发法佛福服急集级极即疾吉节结洁接决绝觉角脚国各阁割鸽合盒黑忽")

CLOSED_FINALS = ("n", "ng", "m")


def _closed_vowel(char: str, pinyin: str) -> bool:
    py = (pinyin or "").lower().rstrip("012345")
    return py.endswith(CLOSED_FINALS) or char in RUSHENG


def apply_new_lyrics(slots: list[dict], new_text: str,
                     pinyin_overrides: dict[str, str] | None = None,
                     high_semitones: float = 5.0,
                     long_note_s: float = 0.4) -> dict:
    """返回 {slots_new, changed_lines, warnings, unchanged_lines}。"""
    grouped = group_by_line(slots)
    new_lines = parse_lyrics(new_text, pinyin_overrides)
    listed = {int(l["line"]) for l in new_lines}
    unknown = listed - set(grouped)
    if unknown:
        raise LyricSwapError(
            f"新歌词引用了不存在的句 id：{sorted(unknown)}",
            hint=f"原曲只有这些句 id：{sorted(grouped)}；检查 `<句id>|<新词>` 的 id",
        )

    changed: list[int] = []
    warnings: list[dict] = []

    for nl in new_lines:
        lid = int(nl["line"])
        line_slots = grouped[lid]
        assert_slot_count(lid, len(line_slots), len(nl["tokens"]), nl["text"])
        orig_chars = [s["char"] for s in line_slots]
        new_chars = [t["char"] for t in nl["tokens"]]
        if orig_chars == new_chars:
            continue
        changed.append(lid)

    if len(changed) == len(grouped) and len(grouped) > 1:
        raise LyricSwapError(
            "检测到整首歌词全部被改写",
            hint="逐句硬对齐在整首全改时不可靠；运行 `lyric-swap --config <cfg> lyric-edit` 走歌词编辑旁路一次完成（原唱片段 + 新词 + 参考音色）",
        )

    new_slots = [dict(s) for s in slots]
    by_line: dict[int, list[dict]] = {}
    for s in new_slots:
        by_line.setdefault(int(s["line"]), []).append(s)

    for nl in new_lines:
        lid = int(nl["line"])
        if lid not in changed:
            continue
        target = by_line[lid]
        line_median = median_f0(target)
        for slot, tok in zip(target, nl["tokens"]):
            slot["char"] = tok["char"]
            slot["pinyin"] = tok["pinyin"] or slot.get("pinyin", "")
            dur = float(slot["end"]) - float(slot["start"])
            slot_median = median_f0([slot])
            if (line_median > 0 and slot_median > 0
                    and 12.0 * np.log2(slot_median / line_median) >= high_semitones
                    and dur >= long_note_s
                    and _closed_vowel(slot["char"], slot["pinyin"])):
                warnings.append({
                    "type": "high_note_closed_vowel", "line": lid, "idx": slot["idx"],
                    "char": slot["char"], "pinyin": slot["pinyin"],
                    "start": slot["start"], "end": slot["end"],
                    "message": f"高音长音且为闭口音/入声（{slot['pinyin'] or '未知拼音'}），咬字可能发紧",
                    "suggestion": "试听该字；必要时换同义开口音，或接受音色变化",
                })
                slot["f0_suspect"] = bool(slot.get("f0_suspect", False))

    return {"slots_new": new_slots, "changed_lines": changed, "warnings": warnings}


def run(ctx: Context) -> dict:
    work = ctx.work
    slots_p = work / "slots.json"
    out_p = work / "slots_new.json"
    changed_p = work / "changed_lines.json"
    if ctx.skip and out_p.exists() and changed_p.exists():
        ctx.logger.info("P3 产物已存在，跳过（--skip）")
        return {"skipped": True}

    with stage_timer(ctx.logger, "p3_lyrics") as info:
        slots = read_json(slots_p)
        new_text = Path(ctx.cfg.get("input.new_lyrics")).read_text(encoding="utf-8")
        res = apply_new_lyrics(
            slots, new_text,
            pinyin_overrides=ctx.param("p3.pinyin_overrides", None),
            high_semitones=float(ctx.param("p3.high_note_semitones", 5.0)),
            long_note_s=float(ctx.param("p3.long_note_s", 0.4)),
        )
        write_json(out_p, res["slots_new"])
        write_json(changed_p, res["changed_lines"])
        if res["warnings"]:
            append_review(work, res["warnings"])
            for w in res["warnings"]:
                ctx.logger.warning("第 %s 句「%s」：%s", w["line"], w["char"], w["message"])
        info.update({"changed_lines": len(res["changed_lines"]), "warnings": len(res["warnings"])})
    return {"slots_new": str(out_p), "changed_lines": str(changed_p), **info}
