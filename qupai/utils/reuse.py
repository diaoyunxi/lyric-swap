"""断点续跑：--skip 复用产物前校验「内容」而不只是「文件存在」。

原来各阶段只看 Path.exists()，损坏的 WAV / 半截 JSON / 采样率不对的产物会被静默复用。
这里按阶段检查已存在产物的可读性、采样率、长度、削波与数据契约；有问题就重跑该阶段。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .schema import validate_new_slots, validate_review, validate_slots

ARTIFACTS: dict[str, tuple[str, ...]] = {
    "p1": ("instrumental.wav", "vocals.wav", "vocals_dry.wav"),
    "p2": ("slots.json", "review.json", "slots_preview.wav",
           "char_durations.json", "vocal_regions.json"),
    "p3": ("slots_new.json", "changed_lines.json"),
    "p4": ("tts_dry.wav", "tts_manifest.json"),
    "p5": ("aligned_dry.wav", "aligned_dry.p5.wav", "aligned_manifest.json", "align_boundaries.json"),
    "tui": ("tui_offsets.json", "aligned_dry.wav"),
    "lyric-edit": ("lyric_edit_raw.wav", "vocals_new.wav", "final.wav",
                   "ab_compare.wav", "lyric_edit_manifest.json"),
    "p6": ("vocals_new.wav", "svc_effect_check.json", "f0_usage_check.json"),
    "p7": ("final.wav", "ab_compare.wav"),
}

# 复用前必须存在的文件。缺了就拒绝 --skip 并触发重跑该阶段：
# 阶段自身的 skip 判断通常只看一两个主产物，新增的审计文件缺了不会被重新生成。
REQUIRED: dict[str, tuple[str, ...]] = {
    "p1": ("instrumental.wav", "vocals.wav", "vocals_dry.wav"),
    "p2": ("slots.json", "review.json", "slots_preview.wav",
           "char_durations.json", "vocal_regions.json"),
    "p3": ("slots_new.json", "changed_lines.json"),
    "p4": ("tts_dry.wav", "tts_manifest.json"),
    "p5": ("aligned_dry.wav", "aligned_dry.p5.wav", "aligned_manifest.json", "align_boundaries.json"),
    "tui": ("tui_offsets.json", "aligned_dry.wav"),
    "lyric-edit": ("final.wav", "lyric_edit_manifest.json"),
    # 审计 json 只做「存在就校验」，不进 REQUIRED：旧 work 没有它们时
    # 仍允许 --skip 复用，升级不该强制用户全量重跑。
    "p6": ("vocals_new.wav",),
    "p7": ("final.wav", "ab_compare.wav"),
}


def validate_stage_artifacts(stage: str, work: str | Path, cfg: Any) -> list[str]:
    """返回问题列表；空列表表示可安全复用。缺必需产物也在此拦下（触发重跑）。"""
    work = Path(work)
    sr = int(cfg.get("sr", 44100))
    problems: list[str] = []
    for name in REQUIRED.get(stage, ()):
        if not (work / name).exists():
            problems.append(
                f"{stage}: 缺产物 {name}；--skip 不能复用不完整产物，应重跑该阶段"
                f"（`qupai --config <cfg> {stage} --force`）")
    for name in ARTIFACTS.get(stage, ()):
        p = work / name
        if not p.exists():
            continue
        try:
            if name.endswith(".wav"):
                _check_wav(p, sr, name, problems)
            elif name.endswith(".json"):
                _check_json(work, name, p, problems, cfg)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{stage}:{name} 无法读取（{exc}）；应删除该产物后重跑该阶段")
    if stage == "p7":
        _check_final(work, sr, problems)
    return problems


def _check_wav(p: Path, sr: int, name: str, problems: list[str]) -> None:
    import soundfile as sf

    data, file_sr = sf.read(str(p), always_2d=True, dtype="float32")
    if file_sr != sr:
        problems.append(f"{name} 采样率 {file_sr} != {sr}；应以 44.1 kHz 重新生成")
    if data.size == 0 or len(data) == 0:
        problems.append(f"{name} 为空音频；应重跑该阶段")
    if not np.all(np.isfinite(data)):
        problems.append(f"{name} 含 NaN/Inf；应删除后重跑该阶段")
    if name in ("final.wav", "ab_compare.wav"):
        if data.shape[1] != 2:
            problems.append(f"{name} 必须是 44.1 kHz 立体声，实际 {data.shape[1]} 声道")
        if float(np.max(np.abs(data))) >= 0.9999:
            problems.append(f"{name} 存在削波；应降低人声增益后重跑 P7")


def _check_json(work: Path, name: str, p: Path, problems: list[str],
                cfg: Any | None = None) -> None:
    data = json.loads(p.read_text(encoding="utf-8"))
    if name in ("slots.json", "slots_new.json"):
        try:
            validate_slots(data, source=name, strict_frames=False)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{name} 数据契约校验失败：{exc}")
    if name == "slots_new.json" and (work / "slots.json").exists():
        try:
            original = json.loads((work / "slots.json").read_text(encoding="utf-8"))
            validate_new_slots(original, data)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"slots_new.json 与 slots.json 契约不一致：{exc}")
    if name == "review.json":
        try:
            validate_review(data, source=name)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"review.json 结构校验失败：{exc}")
    if name == "changed_lines.json" and not isinstance(data, list):
        problems.append("changed_lines.json 必须是句 id 数组")
    if name == "char_durations.json":
        # 时间轴来源必须与当前 config 一致：改了字长模式 / 新填了精确时间戳，
        # 旧 slots.json 不能静默复用（它是另一套时间轴生成的）。
        if not isinstance(data, dict):
            problems.append("char_durations.json 顶层必须是对象")
        else:
            has_exact = bool(cfg is not None and cfg.get("input.char_timestamps"))
            want = ("exact_override" if has_exact else
                    str((cfg.get("params.p2.char_duration_mode", "energy")
                         if cfg is not None else "energy") or "energy"))
            got = str(data.get("mode", "") or "")
            if got != want:
                problems.append(
                    f"char_durations.json 时间轴来源 {got!r} 与当前配置 {want!r} 不一致；"
                    "应重跑 P2（`qupai --config <cfg> p2 --force`）")
            if (work / "slots.json").exists():
                try:
                    slots = json.loads((work / "slots.json").read_text(encoding="utf-8"))
                    if isinstance(slots, list) and int(data.get("count", -1)) != len(slots):
                        problems.append(
                            f"char_durations.json 记录 {data.get('count')} 字，"
                            f"slots.json 有 {len(slots)} 字；应重跑 P2")
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"char_durations.json 无法与 slots.json 交叉校验：{exc}")
    if name == "vocal_regions.json":
        if not isinstance(data, dict):
            problems.append("vocal_regions.json 顶层必须是对象")
        else:
            has_override = bool(cfg is not None and cfg.get("input.vocal_regions"))
            got_override = "override" in str(data.get("source", "") or "")
            if has_override != got_override:
                problems.append(
                    "vocal_regions.json 的活跃段来源（override / auto_vad）与当前配置不一致；"
                    "应重跑 P2")
    if name == "align_boundaries.json":
        items = data if isinstance(data, list) else []
        if items and not all(isinstance(b, dict) and "onset_error_ms" in b
                             and "realized_start" in b for b in items):
            problems.append(
                "align_boundaries.json 是旧格式（缺实测 onset_error_ms / realized_start）；"
                "应重跑 P5 生成可审计边界")
    if name == "svc_effect_check.json":
        # P6 声学体检已判定「后端只是复制输入」时，不能因为 --skip 就一路复用
        # 这份「念白冒充歌唱」的产物。doctor 会报，但复用路径此前完全无感。
        if isinstance(data, dict) and data.get("passthrough"):
            problems.append(
                "svc_effect_check.json 显示 SVC 后端只是复制输入（改词段仍是念白）；"
                "--skip 不能复用这份伪成品，应重跑 P6 并换真正支持外部 f0 的歌声转换模型"
                "（`qupai --config <cfg> p6 --force`）")
    if name == "f0_usage_check.json":
        if not isinstance(data, dict) or "pitch_verified_by_framework" not in data:
            problems.append(
                "f0_usage_check.json 是旧格式/结构不完整；应重跑 P6 生成 f0 使用审计")
    if name == "tui_offsets.json":
        try:
            from ..tui_model import parse_offsets, rows_from_slots

            slots = json.loads((work / "slots_new.json").read_text(encoding="utf-8")) \
                if (work / "slots_new.json").exists() else []
            changed = json.loads((work / "changed_lines.json").read_text(encoding="utf-8")) \
                if (work / "changed_lines.json").exists() else []
            if slots and changed:
                max_off = float(cfg.get("params.tui.max_offset_ms", 20.0)) if cfg is not None else 20.0
                parse_offsets(data, rows_from_slots(slots, changed), max_off)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"tui_offsets.json 校验失败：{exc}；应删除后重新运行 tui")


def _check_final(work: Path, sr: int, problems: list[str]) -> None:
    import soundfile as sf

    final = work / "final.wav"
    inst = work / "instrumental.wav"
    if not final.exists() or not inst.exists():
        return
    a, s1 = sf.read(str(final), always_2d=True, dtype="float32")
    b, s2 = sf.read(str(inst), always_2d=True, dtype="float32")
    if s1 != sr or s2 != sr:
        problems.append("final.wav / instrumental.wav 采样率不是 44100；应重跑 P7")
    if len(a) != len(b):
        problems.append(f"final.wav 长度 {len(a)} 与输入 {len(b)} 不一致；应重跑 P7")
