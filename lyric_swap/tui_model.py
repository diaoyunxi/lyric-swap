"""P5 之后、P6 之前的「字级位置微调」纯逻辑层。

本模块**不含任何 curses / 终端代码**，因此可以无 TTY 自检：
  - TuiState：每字读音取样偏移（毫秒）的状态机（移动/复位/钳制/序列化/校验）
  - render_line / render_aligned：把偏移真正作用到音频上（不是只改元数据）
  - TuiSession：落盘、片段试听、保存

设计要点（与核心不变量对齐）：
  - 偏移是「读音取样窗口微调」：槽位区间 [start, end] 不动，改的是从基线里
    取哪一段音频，听感上把该字前后挪；绝不改 slots.json / slots_new.json 的
    时间与 f0，原曲旋律仍由 P6 从 slots_new.json 注入。
  - 每次渲染都从 P5 的**原始基线** aligned_dry.p5.wav 重算，避免多次编辑叠加。
  - 因为槽位边界不移动，字级边界误差天然保持 P5 原值；偏移上限仍受 30ms
    契约约束（切口 ±5ms + 偏移 ≤ 25ms）。
  - 相邻槽位只在淡化窗内交叠，用 buf/norm 等幅交叉淡化，不静默丢音频。
"""
from __future__ import annotations

import math
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .utils.audio import (check_no_clipping, fade, load_audio, pad_or_trim,
                          save_audio)
from .utils.log import LyricSwapError, log_event
from .utils.schema import group_by_line, read_json, write_json

OFFSETS_FILE = "tui_offsets.json"
BASELINE_FILE = "aligned_dry.p5.wav"
ALIGNED_FILE = "aligned_dry.wav"
BOUNDARIES_FILE = "align_boundaries.json"
MANIFEST_FILE = "aligned_manifest.json"
OFFSETS_VERSION = 1

# 与 p5_align.BOUNDARY_LIMIT_MS 保持一致；留出切口 ±5ms 的余量
BOUNDARY_LIMIT_MS = 30.0

PLACEHOLDER_KEYS = ("file", "sr", "start", "end", "duration")


@dataclass(frozen=True)
class CharRow:
    """TUI 里一行对应一个已改写的字。"""
    idx: int
    line: int
    char: str
    pinyin: str
    start: float
    end: float
    cut_shift_ms: float = 0.0
    stretch_ratio: float = 1.0


def rows_from_slots(slots: list[dict], changed_lines: list[int],
                    boundaries: list[dict] | None = None) -> list[CharRow]:
    """只取被改写句子的字；boundary 元数据仅用于展示，不参与对齐决策。"""
    by_idx = {int(b["idx"]): b for b in (boundaries or []) if isinstance(b, dict) and "idx" in b}
    wanted = {int(x) for x in changed_lines}
    grouped = group_by_line(slots)
    rows: list[CharRow] = []
    for lid in sorted(wanted):
        for s in grouped.get(lid, []):
            meta = by_idx.get(int(s["idx"]), {})
            rows.append(CharRow(
                idx=int(s["idx"]), line=int(s["line"]), char=str(s["char"]),
                pinyin=str(s.get("pinyin", "")), start=float(s["start"]), end=float(s["end"]),
                cut_shift_ms=float(meta.get("cut_shift_ms", 0.0)),
                stretch_ratio=float(meta.get("stretch_ratio", 1.0)),
            ))
    return rows


# ---------------------------------------------------------------- 状态机

class TuiState:
    """每字读音取样偏移（ms）。纯数据，不碰磁盘、不碰终端。"""

    def __init__(self, rows: list[CharRow], *, step_ms: float = 5.0,
                 coarse_factor: int = 5, max_offset_ms: float = 20.0,
                 offsets: dict[int, float] | None = None):
        if not rows:
            raise LyricSwapError(
                "没有可微调的字", hint="先跑 P1~P5，并确认 changed_lines.json 非空")
        self.rows = list(rows)
        self.step_ms = float(step_ms)
        self.coarse_factor = int(coarse_factor)
        self.max_offset_ms = float(max_offset_ms)
        self.offsets: dict[int, float] = {r.idx: 0.0 for r in self.rows}
        if offsets:
            self.offsets.update({int(k): float(v) for k, v in offsets.items()})
        self.cursor = 0
        problems = self.validate()
        if problems:
            raise LyricSwapError("字级偏移校验失败：" + "; ".join(problems),
                                 hint="检查 tui_offsets.json 或放宽 params.tui.max_offset_ms")

    @property
    def current(self) -> CharRow:
        return self.rows[self.cursor]

    def select(self, cursor: int) -> None:
        self.cursor = max(0, min(len(self.rows) - 1, int(cursor)))

    def move_current(self, sign: int, *, coarse: bool = False) -> tuple[bool, str]:
        """左右键：把当前字的读音前后移动。返回 (是否改变, 状态文案)。"""
        delta = self.step_ms * (self.coarse_factor if coarse else 1) * (1 if sign > 0 else -1)
        idx = self.current.idx
        old = self.offsets[idx]
        new = round(max(-self.max_offset_ms, min(self.max_offset_ms, old + delta)), 3)
        if abs(new - old) < 1e-9:
            side = "右" if sign > 0 else "左"
            return False, f"idx={idx}「{self.current.char}」已到{side}上限 ±{self.max_offset_ms:g}ms"
        self.offsets[idx] = new
        return True, (f"idx={idx}「{self.current.char}」读音 {old:+.1f} → {new:+.1f}ms "
                      f"(听感起点 {self.current.start + new / 1000.0:.3f}s)")

    def reset_current(self) -> str:
        idx = self.current.idx
        self.offsets[idx] = 0.0
        return f"idx={idx}「{self.current.char}」已复位为 0ms"

    def reset_all(self) -> str:
        self.offsets = {r.idx: 0.0 for r in self.rows}
        return f"全部 {len(self.rows)} 个字已复位为 0ms"

    def realized(self, row: CharRow) -> tuple[float, float]:
        """听感上的读音位置（槽位区间本身不动）。"""
        off = self.offsets.get(row.idx, 0.0) / 1000.0
        return row.start + off, row.end + off

    def validate(self) -> list[str]:
        problems: list[str] = []
        expected = {r.idx for r in self.rows}
        if set(self.offsets) != expected:
            problems.append(
                f"偏移键集合与改写字不一致：多出 {sorted(set(self.offsets) - expected)}、"
                f"缺少 {sorted(expected - set(self.offsets))}；不得增删字")
        for idx, value in self.offsets.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                problems.append(f"idx={idx} 偏移必须是有限数值，实际 {value!r}")
            elif abs(float(value)) > self.max_offset_ms + 1e-9:
                problems.append(
                    f"idx={idx} 偏移 {value}ms 超出 ±{self.max_offset_ms:g}ms；"
                    f"超过会破坏 30ms 字边界契约")
        for row in self.rows:
            if row.idx not in self.offsets:
                continue  # 键集合问题上面已经报过，避免二次抛 KeyError
            s, e = self.realized(row)
            if e <= s:
                problems.append(f"idx={row.idx} 听感区间 start={s} >= end={e}")
            if abs(self.offsets[row.idx]) + abs(row.cut_shift_ms) > BOUNDARY_LIMIT_MS:
                problems.append(
                    f"idx={row.idx} 取样偏移 {self.offsets[row.idx]:g}ms + 切口 "
                    f"{row.cut_shift_ms:g}ms 超过 {BOUNDARY_LIMIT_MS:g}ms 契约")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": OFFSETS_VERSION,
            "step_ms": self.step_ms,
            "coarse_factor": self.coarse_factor,
            "max_offset_ms": self.max_offset_ms,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "offsets": {str(k): round(float(v), 3) for k, v in self.offsets.items()},
        }

    @classmethod
    def from_dict(cls, data: Any, rows: list[CharRow], *, max_offset_ms: float) -> "TuiState":
        return cls(rows, offsets=parse_offsets(data, rows, max_offset_ms),
                   max_offset_ms=max_offset_ms)


def parse_offsets(data: Any, rows: list[CharRow], max_offset_ms: float) -> dict[int, float]:
    """tui_offsets.json → 规范化的 {idx: ms}；缺键/多键/超界都明确报错。"""
    if not isinstance(data, dict):
        raise LyricSwapError("tui_offsets.json 顶层必须是对象", hint="删除该文件后重新运行 tui")
    if int(data.get("version", OFFSETS_VERSION)) != OFFSETS_VERSION:
        raise LyricSwapError(
            f"tui_offsets.json 版本 {data.get('version')} 不支持（期望 {OFFSETS_VERSION}）",
            hint="删除该文件后重新运行 tui，或按当前版本重建")
    raw = data.get("offsets")
    if not isinstance(raw, dict):
        raise LyricSwapError("tui_offsets.json 缺 offsets 映射", hint="应为 {\"idx\": 毫秒} 对象")
    out: dict[int, float] = {}
    for k, v in raw.items():
        try:
            idx = int(k)
        except (TypeError, ValueError) as exc:
            raise LyricSwapError(f"tui_offsets.json 的键 {k!r} 不是整数 idx", hint="键用字符串形式的 idx") from exc
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise LyricSwapError(f"idx={idx} 的偏移必须是有限数值，实际 {v!r}", hint="单位毫秒")
        if abs(float(v)) > max_offset_ms + 1e-9:
            raise LyricSwapError(
                f"idx={idx} 偏移 {v}ms 超出 ±{max_offset_ms:g}ms",
                hint="改小偏移，或把 params.tui.max_offset_ms 调大（仍受 30ms 契约限制）")
        out[idx] = float(v)
    expected = {r.idx for r in rows}
    if set(out) != expected:
        raise LyricSwapError(
            f"tui_offsets.json 的 idx 与当前改写字不一致：多出 {sorted(set(out)-expected)}、"
            f"缺少 {sorted(expected-set(out))}",
            hint="上游 P3/P5 产物变了，删除 tui_offsets.json 后重新运行 tui")
    return out


# ---------------------------------------------------------------- 音频渲染

def render_line(baseline: np.ndarray, slots_line: list[dict], offsets: dict[int, float],
                sr: int, *, fade_ms: float = 5.0,
                max_offset_ms: float = 20.0) -> np.ndarray:
    """按每字偏移重新取样，把该字的读音在时间轴上前/后挪动。

    关键取舍：槽位区间 [start, end] **保持不动**，改的是从基线里取哪一段音频——
    第 i 个字取 baseline[start-off, end-off] 放回自己的槽位。这样：
      - 听感上读音确实前后移动（→ 变晚、← 变早）；
      - 相邻字永远不会互相压进对方区间，不需要大幅重叠混合，也不会把响亮的字尾
        归一化衰减掉（这是「整段平移 + 相加归一化」方案的坑）；
      - 字边界、f0 对齐、句长全部不变，30ms 边界契约天然成立。
    相邻槽位只在 5ms 淡化窗内交叠，用 buf/norm 做等幅交叉淡化（与 P5 同构）。
    """
    base = np.asarray(baseline, dtype=np.float64)
    lo = float(slots_line[0]["start"])
    hi = float(slots_line[-1]["end"])
    base_n = max(1, int(round((hi - lo) * sr)))
    xf = max(1, int(round(fade_ms / 1000.0 * sr)))
    margin = int(round(max_offset_ms / 1000.0 * sr)) + xf + 2
    # 基线两端补零，保证负偏移（读更早的样本）也不会越界
    padded = np.pad(base, (margin, margin), mode="constant")
    n = base_n + 2 * margin
    buf = np.zeros(n, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)

    for slot in slots_line:
        off_ms = float(offsets.get(int(slot["idx"]), 0.0))
        off_s = int(round(off_ms / 1000.0 * sr))
        s_abs = int(round(float(slot["start"]) * sr)) - off_s
        e_abs = int(round(float(slot["end"]) * sr)) - off_s
        s_abs = max(0, min(s_abs, len(base)))
        e_abs = max(s_abs + 1, min(e_abs, len(base)))
        seg = padded[s_abs + margin:e_abs + margin]
        segw = np.pad(seg, (xf, xf), mode="edge")
        win = np.ones(len(segw), dtype=np.float64)
        ramp = min(xf, len(segw))
        win[:ramp] = np.linspace(0.0, 1.0, ramp, endpoint=False)
        win[-ramp:] = np.linspace(1.0, 0.0, ramp, endpoint=False)
        # 落点始终是该字的名义槽位（取样窗口偏移，不搬移区间）
        pos = margin + int(round((float(slot["start"]) - lo) * sr)) - xf
        a, b = max(0, pos), min(n, pos + len(segw))
        if b <= a:
            continue
        sa = a - pos
        buf[a:b] += segw[sa:sa + (b - a)] * win[sa:sa + (b - a)]
        norm[a:b] += win[sa:sa + (b - a)]

    blended = buf / np.maximum(norm, 1e-8)
    return np.asarray(blended[margin:margin + base_n], dtype=np.float32)


def render_aligned(baseline: np.ndarray, slots: list[dict], changed_lines: list[int],
                   offsets: dict[int, float], sr: int, *, fade_ms: float = 5.0,
                   max_offset_ms: float = 20.0) -> np.ndarray:
    """只重绘改过句子的区间，未改区间逐样本保留 baseline。"""
    out = np.asarray(baseline, dtype=np.float32).copy()
    grouped = group_by_line(slots)
    for lid in changed_lines:
        line = grouped.get(int(lid))
        if not line:
            continue
        lo, hi = float(line[0]["start"]), float(line[-1]["end"])
        s0 = max(0, int(round(lo * sr)))
        e0 = min(len(out), int(round(hi * sr)))
        if e0 <= s0:
            continue
        rendered = render_line(baseline, line, offsets, sr,
                               fade_ms=fade_ms, max_offset_ms=max_offset_ms)
        out[s0:e0] = pad_or_trim(rendered, e0 - s0)
    return out


# ---------------------------------------------------------------- 会话（I/O）

class TuiSession:
    """把纯状态机接到 work/ 产物：渲染预览、试听、保存。curses 层只调用这里。"""

    def __init__(self, work: Path, sr: int, slots: list[dict], changed_lines: list[int],
                 state: TuiState, *, player_template: str = "", player_timeout_s: float = 30.0,
                 preview_context_ms: float = 80.0, preview_fade_ms: float = 5.0,
                 max_offset_ms: float = 20.0, base_dir: Path | None = None):
        self.work = Path(work)
        self.sr = int(sr)
        self.slots = slots
        self.changed_lines = [int(x) for x in changed_lines]
        self.state = state
        self.player_template = str(player_template or "")
        self.player_timeout_s = float(player_timeout_s)
        self.preview_context_ms = float(preview_context_ms)
        self.preview_fade_ms = float(preview_fade_ms)
        self.max_offset_ms = float(max_offset_ms)
        self.preview_dir = self.work / "tui"
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self._base: np.ndarray | None = None

    # ------------------------------------------------------------ 基线
    def baseline(self) -> np.ndarray:
        """优先用 P5 原始基线；旧产物没有时退回 aligned_dry.wav 并给出提示。"""
        if self._base is None:
            p = self.work / BASELINE_FILE
            if not p.exists():
                p = self.work / ALIGNED_FILE
                log_event("tui", "warn", event="baseline_fallback",
                          reason=f"缺 {BASELINE_FILE}，退回 {ALIGNED_FILE}；重跑 P5 可生成原始基线")
            self._base = load_audio(p, sr=self.sr, mono=True)
        return self._base

    def grouped(self) -> dict[int, list[dict]]:
        return group_by_line(self.slots)

    def render_current_line(self) -> tuple[np.ndarray, list[dict], float]:
        line = self.grouped().get(int(self.state.current.line), [])
        if not line:
            raise LyricSwapError(f"找不到第 {self.state.current.line} 句的槽位", hint="重跑 P2/P3")
        audio = render_line(self.baseline(), line, self.state.offsets, self.sr,
                            fade_ms=self.preview_fade_ms,
                            max_offset_ms=self.max_offset_ms)
        return audio, line, float(line[0]["start"])

    # ------------------------------------------------------------ 试听
    def _write_preview(self, audio: np.ndarray, name: str) -> Path:
        p = self.preview_dir / name
        save_audio(p, fade(audio, self.sr, self.preview_fade_ms / 1000.0,
                           self.preview_fade_ms / 1000.0), self.sr)
        return p

    def _play(self, path: Path, start_s: float, end_s: float) -> tuple[bool, str]:
        """试听播放器由运行时 config 提供，不硬编码任何播放器路径/参数名。"""
        if not self.player_template:
            return False, (f"片段已写出 {path.name}，但未配置 tui.audio_player，无法自动播放；"
                           "可在 config 填含 {file} 的命令模板，或直接播放 work/tui/ 下的 WAV")
        tokens = shlex.split(self.player_template)
        ctx = {"file": str(path), "sr": str(self.sr),
               "start": f"{start_s:.6f}", "end": f"{end_s:.6f}",
               "duration": f"{max(0.0, end_s - start_s):.6f}"}
        import re

        ph = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
        used = {m.group(1) for tok in tokens for m in ph.finditer(tok)}
        missing = sorted(used - set(ctx))
        if missing:
            return False, (f"tui.audio_player 使用了未知占位 {missing}；"
                           f"可用：{sorted(ctx)}。片段仍已写出 {path.name}")
        argv = [ph.sub(lambda m: ctx[m.group(1)], tok) for tok in tokens]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=self.player_timeout_s)
        except FileNotFoundError as exc:
            return False, f"播放器不存在：{argv[0]}（{exc}）；检查 config 的 tui.audio_player"
        except subprocess.TimeoutExpired as exc:
            return False, (f"播放器超时（>{self.player_timeout_s:g}s）；"
                           "可调 params.tui.player_timeout_s。上游输出："
                           + (exc.stderr or "")[-200:])
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            log_event("tui", "error", event="preview_player_failed",
                      returncode=proc.returncode, stderr=tail)
            return False, f"播放器退出码 {proc.returncode}；上游输出：{tail or '(空)'}"
        return True, f"已试听 {path.name}（{start_s:.3f}~{end_s:.3f}s）"

    def preview_char(self) -> tuple[bool, str]:
        """试听当前字的片段（含少量上下文），使用「待保存」的偏移渲染。"""
        row = self.state.current
        audio, line, lo = self.render_current_line()
        off = self.state.offsets[row.idx] / 1000.0
        ctx = self.preview_context_ms / 1000.0
        # 槽位区间不动，试听窗口固定在名义区间；听感上的前后移动体现在窗口内容里
        s = max(0.0, row.start - lo - ctx)
        e = min(len(audio) / self.sr, row.end - lo + ctx)
        a, b = int(round(s * self.sr)), int(round(e * self.sr))
        if b <= a:
            return False, f"idx={row.idx} 片段为空，无法试听"
        seg = audio[a:b]
        p = self._write_preview(seg, f"preview_char_{row.idx}.wav")
        ok, msg = self._play(p, row.start - ctx, row.end + ctx)
        log_event("tui", "info" if ok else "warn", event="preview_char",
                  idx=row.idx, offset_ms=self.state.offsets[row.idx], ok=ok, file=p.name)
        return ok, msg

    def preview_line(self) -> tuple[bool, str]:
        audio, line, lo = self.render_current_line()
        p = self._write_preview(audio, f"preview_line_{self.state.current.line}.wav")
        ok, msg = self._play(p, lo, lo + len(audio) / self.sr)
        log_event("tui", "info" if ok else "warn", event="preview_line",
                  line=self.state.current.line, ok=ok, file=p.name)
        return ok, msg

    # ------------------------------------------------------------ 保存
    def save(self) -> dict:
        problems = self.state.validate()
        if problems:
            raise LyricSwapError("保存失败：" + "; ".join(problems),
                                 hint="用 r / R 复位超界偏移后重试，不要强行写盘")
        base = self.baseline()
        rendered = render_aligned(base, self.slots, self.changed_lines,
                                  self.state.offsets, self.sr,
                                  fade_ms=self.preview_fade_ms,
                                  max_offset_ms=self.max_offset_ms)
        if len(rendered) != len(base):
            raise LyricSwapError(
                f"重绘后长度 {len(rendered)} 与原基线 {len(base)} 不一致",
                hint="这是内部错误；重跑 P5 生成新的 aligned_dry.p5.wav")
        check_no_clipping(rendered, "aligned_dry(TUI)")

        # 先写音频，再写元数据；任何一步失败都不留下「半套」产物
        save_audio(self.work / ALIGNED_FILE, rendered, self.sr)
        write_json(self.work / OFFSETS_FILE, self.state.to_dict())

        boundaries_p = self.work / BOUNDARIES_FILE
        if boundaries_p.exists():
            boundaries = read_json(boundaries_p)
            if isinstance(boundaries, list):
                for b in boundaries:
                    idx = int(b["idx"])
                    off = self.state.offsets.get(idx)
                    if off is None:
                        continue
                    # 槽位区间不动，改的是取样窗口：realized_* 与 error_ms 保持 P5 原值
                    b["tui_shift_ms"] = round(off, 3)
                write_json(boundaries_p, boundaries)

        manifest_p = self.work / MANIFEST_FILE
        if manifest_p.exists():
            manifest = read_json(manifest_p)
            if isinstance(manifest, dict):
                manifest["tui_offsets_file"] = str(self.work / OFFSETS_FILE)
                manifest["tui_baseline_file"] = str(self.work / BASELINE_FILE)
                write_json(manifest_p, manifest)

        changed = sum(1 for v in self.state.offsets.values() if abs(v) > 1e-9)
        log_event("tui", "done", event="saved", chars=len(self.state.rows),
                  shifted=changed, max_abs_ms=max((abs(v) for v in self.state.offsets.values()), default=0.0))
        return {"chars": len(self.state.rows), "shifted": changed,
                "offsets_file": str(self.work / OFFSETS_FILE),
                "aligned_dry": str(self.work / ALIGNED_FILE)}
