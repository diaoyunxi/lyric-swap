"""slots.json / slots_new.json / review.json 的数据契约与校验。"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .log import QupaiError, get_logger

logger = get_logger("schema")
HOP_S = 0.01

REQUIRED_FIELDS = {
    "idx": int,
    "line": int,
    "char": str,
    "pinyin": str,
    "start": float,
    "end": float,
    "f0_hz": list,
    "vuv": list,
    "energy": float,
    "editable": bool,
    "f0_suspect": bool,
}

# P3 只允许替换 char/pinyin，其余字段必须逐条原样保留
PRESERVED_FIELDS = ("idx", "line", "start", "end", "f0_hz", "vuv", "energy", "editable", "f0_suspect")


class SlotFormatError(QupaiError):
    pass


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_slots(slots: Any, source: str = "slots.json", strict_frames: bool = True) -> list[dict]:
    """逐条校验槽位表，失败时一次性列出所有问题并抛错。"""
    problems: list[str] = []
    if not isinstance(slots, list):
        raise SlotFormatError(f"{source} 顶层必须是数组，实际是 {type(slots).__name__}")
    if not slots:
        raise SlotFormatError(f"{source} 为空数组，至少需要一条槽位")
    prev_end = -1.0
    prev_idx = -1
    for pos, s in enumerate(slots):
        if not isinstance(s, dict):
            problems.append(f"第 {pos} 条不是对象")
            continue
        for key, typ in REQUIRED_FIELDS.items():
            if key not in s:
                problems.append(f"第 {pos} 条缺字段 {key}")
                continue
            v = s[key]
            if typ is float:
                if not _is_num(v):
                    problems.append(f"第 {pos} 条字段 {key} 必须是有限数值，实际 {v!r}")
            elif typ is int:
                if not isinstance(v, int) or isinstance(v, bool):
                    problems.append(f"第 {pos} 条字段 {key} 必须是整数，实际 {v!r}")
            elif typ is bool:
                if not isinstance(v, bool):
                    problems.append(f"第 {pos} 条字段 {key} 必须是布尔值，实际 {v!r}")
            else:
                if not isinstance(v, typ):
                    problems.append(f"第 {pos} 条字段 {key} 必须是 {typ.__name__}，实际 {type(v).__name__}")
        if problems:
            continue
        if not s["char"]:
            problems.append(f"第 {pos} 条 char 不能为空")
        if float(s["end"]) <= float(s["start"]):
            problems.append(f"idx={s['idx']} start={s['start']} 必须小于 end={s['end']}")
        if float(s["start"]) < prev_end - 1e-6:
            problems.append(f"idx={s['idx']} start={s['start']} 早于上一条 end={prev_end}，时间轴必须单调递增")
        if int(s["idx"]) <= prev_idx:
            problems.append(f"idx 必须严格递增：{prev_idx} -> {s['idx']}")
        f0 = s["f0_hz"]
        vuv = s["vuv"]
        if len(f0) != len(vuv):
            problems.append(f"idx={s['idx']} f0_hz 长度 {len(f0)} 与 vuv 长度 {len(vuv)} 不一致")
        for j, f in enumerate(f0):
            if not _is_num(f) or float(f) < 0:
                problems.append(f"idx={s['idx']} f0_hz[{j}] 必须是 >=0 的有限数值，实际 {f!r}")
                break
        for j, u in enumerate(vuv):
            if int(u) not in (0, 1):
                problems.append(f"idx={s['idx']} vuv[{j}] 只能是 0/1，实际 {u!r}")
                break
        if strict_frames:
            expect = max(1, int(round((float(s["end"]) - float(s["start"])) / HOP_S)))
            if abs(len(f0) - expect) > 1:
                problems.append(
                    f"idx={s['idx']} f0 帧数 {len(f0)} 与时长 {(float(s['end'])-float(s['start'])):.3f}s "
                    f"按 10ms/帧应为 {expect} 帧（允许 ±1）"
                )
        prev_end = max(prev_end, float(s["end"]))
        prev_idx = int(s["idx"])
    if problems:
        detail = "\n  - " + "\n  - ".join(problems[:40])
        if len(problems) > 40:
            detail += f"\n  ... 共 {len(problems)} 个问题"
        raise SlotFormatError(
            f"{source} 校验失败：{detail}",
            hint="修正槽位表后重跑对应阶段；不要手工删字段，缺失字段会导致下游无法注入 f0",
        )
    return slots


def validate_new_slots(original: list[dict], new: list[dict], source: str = "slots_new.json") -> list[dict]:
    """P3 只允许改 char/pinyin；时间、f0、vuv、能量与所有标记必须原样保留。"""
    validate_slots(new, source=source)
    validate_slots(original, source="slots.json")
    if len(original) != len(new):
        raise SlotFormatError(
            f"{source} 条数 {len(new)} 与原槽位 {len(original)} 不一致",
            hint="P3 只应替换 char/pinyin，不得增删槽位",
        )
    for a, b in zip(original, new):
        for k in PRESERVED_FIELDS:
            av, bv = a.get(k), b.get(k)
            if k in ("start", "end", "energy"):
                if not isinstance(bv, (int, float)) or abs(float(av) - float(bv)) > 1e-6:
                    raise SlotFormatError(
                        f"{source} idx={a['idx']} 的 {k} 被改动：{av} -> {bv}",
                        hint="新词适配阶段必须保留原曲时间与能量",
                    )
            elif k in ("f0_hz", "vuv"):
                if list(av) != list(bv):
                    raise SlotFormatError(
                        f"{source} idx={a['idx']} 的 {k} 被改动，旋律/VUV 必须完全复用原曲",
                        hint="检查 P3 是否误改了 f0 字段",
                    )
            elif av != bv:
                raise SlotFormatError(
                    f"{source} idx={a['idx']} 的 {k} 被改动：{av!r} -> {bv!r}",
                    hint="idx/line/editable/f0_suspect 属于原曲元数据，不允许在 P3 改写",
                )
        if not isinstance(b.get("char"), str) or not isinstance(b.get("pinyin"), str):
            raise SlotFormatError(f"{source} idx={a['idx']} 只允许把 char/pinyin 替换为字符串")
    return new


def assert_slot_count(line_id: int | str, n_slots: int, n_syllables: int, text: str = "") -> None:
    if n_slots != n_syllables:
        raise SlotFormatError(
            f"第 {line_id} 句字数不匹配：原槽位 {n_slots} 个，新词音节 {n_syllables} 个"
            + (f"（新词：{text}）" if text else ""),
            hint="改词必须保持每句字数相等；如需整句重写/跨语言/整首全改，请运行 `qupai --config <cfg> lyric-edit` 走歌词编辑旁路，不要硬对齐",
        )


def validate_review(data: Any, source: str = "review.json") -> list[dict]:
    """review.json 结构校验：数组 + 每条 object + 必须有 type / message。"""
    if not isinstance(data, list):
        raise SlotFormatError(f"{source} 顶层必须是数组，实际 {type(data).__name__}")
    problems: list[str] = []
    for i, r in enumerate(data):
        if not isinstance(r, dict):
            problems.append(f"{source}[{i}] 必须是对象")
            continue
        for key in ("type", "message"):
            if key not in r:
                problems.append(f"{source}[{i}] 缺字段 {key}（应写 string）")
            elif not isinstance(r[key], str):
                problems.append(f"{source}[{i}].{key} 必须是字符串")
        if "idx" in r and r["idx"] is not None and not isinstance(r["idx"], int):
            problems.append(f"{source}[{i}].idx 必须是整数或 null")
    if problems:
        raise SlotFormatError(f"{source} 校验失败：" + "; ".join(problems[:10]),
                              hint="删除 review.json 后重跑 P2，或按上面的字段补齐")
    return data


class ReviewBook:
    """跨阶段累积人工抽查项，按 (idx, type) 去重，避免重复追加导致膨胀。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.items: list[dict] = []
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self.items = validate_review(loaded, source=self.path.name)
            except (json.JSONDecodeError, SlotFormatError):
                self.items = []

    def _key(self, item: dict) -> tuple[Any, Any]:
        return (item.get("idx"), item.get("type"))

    def add(self, item: dict) -> bool:
        if not isinstance(item, dict):
            return False
        if self._key(item) in {self._key(x) for x in self.items}:
            return False
        self.items.append(item)
        return True

    def extend(self, items: list[dict]) -> int:
        return sum(1 for x in items if self.add(x))

    def save(self) -> None:
        write_json(self.path, self.items)


def read_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise QupaiError(f"找不到 {p}", hint="先运行上游阶段生成该文件，或检查 config 的 work_dir")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QupaiError(f"{p} 不是合法 JSON：{exc}", hint="删除该文件后重跑对应阶段") from exc


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def append_review(work_dir: str | Path, entries: list[dict]) -> None:
    """追加 review 项并去重；保持原有调用签名。"""
    book = ReviewBook(Path(work_dir) / "review.json")
    book.extend(entries)
    book.save()


def slots_to_arrays(slots: list[dict]) -> dict[str, np.ndarray]:
    starts = np.array([float(s["start"]) for s in slots], dtype=np.float64)
    ends = np.array([float(s["end"]) for s in slots], dtype=np.float64)
    energy = np.array([float(s["energy"]) for s in slots], dtype=np.float64)
    return {"start": starts, "end": ends, "energy": energy}


def group_by_line(slots: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for s in slots:
        out.setdefault(int(s["line"]), []).append(s)
    for line in out:
        out[line].sort(key=lambda x: (float(x["start"]), int(x["idx"])))
    return dict(sorted(out.items()))


def require_changed_lines(grouped: dict[int, list[dict]], changed: list[int],
                          stage: str) -> None:
    """校验 changed_lines.json 的句 id 在槽位表里存在且非空。

    P4/P5/P6 旧实现直接写 grouped[lid]，句 id 越界时抛的是裸 KeyError，
    用户只看到 traceback，不知道是 changed_lines.json 坏了还是该重跑 P3。
    """
    bad = sorted({int(lid) for lid in changed
                  if int(lid) not in grouped or not grouped[int(lid)]})
    if bad:
        raise QupaiError(
            f"{stage}：changed_lines.json 引用了不存在或为空的句 id {bad}",
            hint=f"重跑 `qupai --config <cfg> p3` 生成 changed_lines.json；"
                 f"当前 slots_new.json 的句 id：{sorted(grouped)}",
        )


def line_intervals(slots: list[dict], lines: Any = None) -> dict[int, tuple[float, float]]:
    """按句 id 给出名义绝对秒区间，用于 P7 局部替换的边界钳制。"""
    wanted = set(int(x) for x in lines) if lines is not None else None
    groups = group_by_line(slots)
    return {
        line: (min(float(s["start"]) for s in group), max(float(s["end"]) for s in group))
        for line, group in groups.items()
        if wanted is None or line in wanted
    }


def detect_changed_lines(original: list[dict], new: list[dict]) -> list[int]:
    """char / pinyin 任一不同的槽位所属句子即为改过句子。"""
    validate_new_slots(original, new)
    changed: set[int] = set()
    for a, b in zip(original, new):
        if a["char"] != b["char"] or a["pinyin"] != b["pinyin"]:
            changed.add(int(a["line"]))
    return sorted(changed)
