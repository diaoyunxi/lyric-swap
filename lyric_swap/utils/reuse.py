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
    "p2": ("slots.json", "review.json", "slots_preview.wav"),
    "p3": ("slots_new.json", "changed_lines.json"),
    "p4": ("tts_dry.wav", "tts_manifest.json"),
    "p5": ("aligned_dry.wav", "aligned_dry.p5.wav", "aligned_manifest.json", "align_boundaries.json"),
    "tui": ("tui_offsets.json", "aligned_dry.wav"),
    "lyric-edit": ("lyric_edit_raw.wav", "vocals_new.wav", "final.wav",
                   "ab_compare.wav", "lyric_edit_manifest.json"),
    "p6": ("vocals_new.wav",),
    "p7": ("final.wav", "ab_compare.wav"),
}


def validate_stage_artifacts(stage: str, work: str | Path, cfg: Any) -> list[str]:
    """返回问题列表；空列表表示可安全复用。缺文件由阶段自身处理，这里只校验已存在的产物。"""
    work = Path(work)
    sr = int(cfg.get("sr", 44100))
    problems: list[str] = []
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
