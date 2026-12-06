"""交互式字级位置微调：位于 P5（切好字）之后、P6（SVC 注入 f0）之前。

`lyric-swap --config my.yaml tui` 单独运行；`all --tui` 会在 P5 后插入本阶段。
无人值守（无 TTY / CI）时不会静默跳过：要么用 --skip 复用 tui_offsets.json，
要么明确报错并给出下一步提示。

curses 只是「显示 + 按键」层；所有状态、渲染、试听、落盘都在 tui_model.py，
因此无 TTY 也能自检（通过 ctx.extra["tui_driver"] 注入脚本化驱动）。
"""
from __future__ import annotations

import sys
from typing import Any, Callable

from .runtime import Context
from .tui_model import (ALIGNED_FILE, BOUNDARIES_FILE, OFFSETS_FILE,
                        TuiSession, TuiState, parse_offsets, rows_from_slots)
from .utils.log import LyricSwapError, StageCancelled, log_event, stage_timer
from .utils.schema import read_json

STAGE = "tui"

HELP = (
    "↑↓选字  ←→移动(±step)  [ ]粗调  Space试听当前字  L试听整句",
    "r复位当前  R全部复位  s保存并继续  q放弃  ?帮助",
)


def _require_tty() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise LyricSwapError(
            "交互式 TUI 需要终端（stdin/stdout 都是 TTY），当前环境不是",
            hint="在真实终端里运行 `lyric-swap --config <cfg> tui`；无人值守重跑用 `--skip` "
                 "复用 work/tui_offsets.json，或不带 --tui 直接 `all`",
            code=2,
        )
    try:
        import curses  # noqa: F401
    except ImportError as exc:
        raise LyricSwapError(
            "当前 Python 没有 curses 模块（Windows 常见）",
            hint="用 Linux/macOS 终端运行；或用 --skip 复用已保存的 tui_offsets.json",
            code=2,
        ) from exc


def _build_session(ctx: Context) -> TuiSession:
    work = ctx.work
    sr = int(ctx.cfg.get("sr", 44100))
    for name in ("slots_new.json", "changed_lines.json", ALIGNED_FILE):
        if not (work / name).exists():
            raise LyricSwapError(
                f"缺上游产物 work/{name}",
                hint="先运行 `lyric-swap --config <cfg> p5`（或 `all` 跑到 P5）；TUI 需要切好字的干声",
            )
    slots = read_json(work / "slots_new.json")
    changed = [int(x) for x in read_json(work / "changed_lines.json")]
    boundaries: list[dict] = []
    if (work / BOUNDARIES_FILE).exists():
        b = read_json(work / BOUNDARIES_FILE)
        if isinstance(b, list):
            boundaries = b
    rows = rows_from_slots(slots, changed, boundaries)

    step_ms = float(ctx.param("tui.step_ms", 5.0))
    coarse_factor = int(ctx.param("tui.coarse_factor", 5))
    max_offset_ms = float(ctx.param("tui.max_offset_ms", 20.0))
    offsets: dict[int, float] | None = None
    offsets_p = work / OFFSETS_FILE
    if offsets_p.exists():
        offsets = parse_offsets(read_json(offsets_p), rows, max_offset_ms)
        ctx.logger.info("载入已有字级偏移：%s", offsets_p)
    state = TuiState(rows, step_ms=step_ms, coarse_factor=coarse_factor,
                     max_offset_ms=max_offset_ms, offsets=offsets)
    return TuiSession(
        work, sr, slots, changed, state,
        player_template=str(ctx.param("tui.audio_player", "") or ""),
        player_timeout_s=float(ctx.param("tui.player_timeout_s", 30.0)),
        preview_context_ms=float(ctx.param("tui.preview_context_ms", 80.0)),
        preview_fade_ms=float(ctx.param("tui.preview_fade_ms", 5.0)),
        max_offset_ms=max_offset_ms,
    )


def _draw(stdscr: Any, session: TuiSession, status: str, show_help: bool) -> None:
    import curses

    h, w = stdscr.getmaxyx()
    if h < 16 or w < 60:
        raise LyricSwapError(
            f"终端太小（{w}x{h}），TUI 至少需要 60 列 x 16 行",
            hint="放大终端窗口后重试；或 --skip 复用已保存的偏移",
        )
    stdscr.erase()
    bold = curses.A_BOLD
    rev = curses.A_REVERSE

    def line(y: int, text: str, attr: int = 0) -> None:
        if 0 <= y < h:
            stdscr.addnstr(y, 0, text, max(1, w - 1), attr)

    state = session.state
    line(0, "lyric-swap · 字级位置微调（P5 之后 / SVC 之前）", bold)
    line(1, "─" * (w - 1))
    line(2, f" 共 {len(state.rows)} 字 · 步长 ±{state.step_ms:g}ms · 上限 ±{state.max_offset_ms:g}ms "
            f"· 44.1kHz · 绝对秒", bold)
    line(3, f" {'#':>2} {'idx':>4} {'句':>3} {'字':<3} {'拼音':<9} {'名义start':>10} {'end':>9} "
            f"{'偏移':>8} {'听感start':>10}")
    visible = max(1, h - 11)
    top = max(0, min(state.cursor - visible // 2, len(state.rows) - visible))
    for k in range(visible):
        i = top + k
        if i >= len(state.rows) or 4 + k >= h - 7:
            break
        r = state.rows[i]
        off = state.offsets[r.idx]
        rs, _ = state.realized(r)
        mark = ">" if i == state.cursor else " "
        text = (f"{mark}{i+1:>2} {r.idx:>4} {r.line:>3} {r.char:<3} {r.pinyin or '-':<9} "
                f"{r.start:>10.3f} {r.end:>9.3f} {off:>+7.1f}ms {rs:>10.3f}")
        line(4 + k, text, rev if i == state.cursor else 0)

    sep = h - 7
    line(sep, "─" * (w - 1))
    cur = state.current
    off = state.offsets[cur.idx]
    rs, re_ = state.realized(cur)
    bar_w = max(10, w - 26)
    filled = min(bar_w - 1, max(0, int((rs - cur.start + 0.1) / 0.3 * bar_w / 2)))
    timeline = "[" + "·" * filled + "◆" + "·" * max(0, bar_w - filled - 2) + "]"
    line(sep + 1, f" 当前 idx={cur.idx}「{cur.char}」 cut={cur.cut_shift_ms:+.1f}ms "
                  f"ratio={cur.stretch_ratio:.2f}  听感 {rs:.3f}~{re_:.3f}s")
    line(sep + 2, " " + timeline[:w - 2])
    line(sep + 3, f" 状态：{status}")
    line(sep + 4, HELP[0])
    line(sep + 5, HELP[1] if not show_help else
         "偏移=读音取样窗口微调，槽位/f0 不动；s 保存后 P6/P7 直接复用 aligned_dry.wav")
    stdscr.refresh()


def _curses_loop(stdscr: Any, session: TuiSession) -> str:
    import curses

    try:
        curses.curs_set(0)
    except curses.error:
        pass
    stdscr.keypad(True)
    try:
        curses.use_default_colors()
    except curses.error:
        pass

    sleft = getattr(curses, "KEY_SLEFT", -100)
    sright = getattr(curses, "KEY_SRIGHT", -101)
    status = "就绪。左右键移动当前字，空格试听，s 保存。"
    show_help = False
    pending_quit = False
    outcome = "discard"
    while True:
        _draw(stdscr, session, status, show_help)
        ch = stdscr.getch()
        st = session.state

        if ch in (curses.KEY_UP, ord("k"), ord("K")):
            st.select(st.cursor - 1)
            status = f"选中 idx={st.current.idx}「{st.current.char}」"
            pending_quit = False
        elif ch in (curses.KEY_DOWN, ord("j"), ord("J")):
            st.select(st.cursor + 1)
            status = f"选中 idx={st.current.idx}「{st.current.char}」"
            pending_quit = False
        elif ch in (curses.KEY_LEFT, ord("h")):
            ok, msg = st.move_current(-1)
            status = msg
            pending_quit = False
        elif ch in (curses.KEY_RIGHT, ord("l")):
            ok, msg = st.move_current(+1)
            status = msg
            pending_quit = False
        elif ch in (sleft, ord("[")):
            _, status = st.move_current(-1, coarse=True)
            pending_quit = False
        elif ch in (sright, ord("]")):
            _, status = st.move_current(+1, coarse=True)
            pending_quit = False
        elif ch in (ord(" "), ord("p"), ord("P")):
            ok, msg = session.preview_char()
            status = msg
            pending_quit = False
        elif ch in (ord("L"),):
            ok, msg = session.preview_line()
            status = msg
            pending_quit = False
        elif ch in (ord("r"),):
            status = st.reset_current()
            pending_quit = False
        elif ch in (ord("R"),):
            status = st.reset_all()
            pending_quit = False
        elif ch in (ord("?"),):
            show_help = not show_help
            status = "帮助：偏移只改取样窗口，不改槽位时间/f0；保存后 P6 仍注入原曲旋律。"
            pending_quit = False
        elif ch in (ord("s"), ord("S")):
            status = "保存中…"
            outcome = "saved"
            break
        elif ch in (ord("q"), ord("Q")):
            if pending_quit:
                status = "已放弃未保存的改动。"
                outcome = "discard"
                break
            pending_quit = True
            status = "未保存改动将丢弃：再按 q 确认，其它任意键取消。"
            continue
        elif pending_quit and ch in (ord("y"), ord("Y")):
            outcome = "discard"
            break
        else:
            pending_quit = False

    # 让「保存中/已放弃」这行在退出前短暂停留
    try:
        _draw(stdscr, session, status, show_help)
        curses.napms(500)
    except (LyricSwapError, curses.error):
        pass
    return outcome


def run(ctx: Context) -> dict:
    work = ctx.work
    offsets_p = work / OFFSETS_FILE
    aligned_p = work / ALIGNED_FILE

    if ctx.skip and offsets_p.exists() and aligned_p.exists():
        data = read_json(offsets_p)
        slots = read_json(work / "slots_new.json")
        changed = [int(x) for x in read_json(work / "changed_lines.json")]
        rows = rows_from_slots(slots, changed)
        parse_offsets(data, rows, float(ctx.param("tui.max_offset_ms", 20.0)))
        ctx.logger.info("TUI 产物已存在且校验通过，--skip 复用（不进入交互）")
        return {"skipped": True, "offsets_file": str(offsets_p),
                "offsets": data.get("offsets", {})}

    with stage_timer(ctx.logger, "tui") as info:
        session = _build_session(ctx)
        driver: Callable[[TuiSession], str] | None = ctx.extra.get("tui_driver")
        if driver is not None:
            outcome = driver(session)
        else:
            _require_tty()
            import curses

            outcome = curses.wrapper(_curses_loop, session)

        if outcome == "discard":
            raise StageCancelled(
                "已放弃 TUI 编辑，未写入任何字级偏移",
                hint="需要保存请按 s；无人值守场景可 --skip 复用已有 tui_offsets.json",
            )
        res = session.save()
        info.update({"chars": res["chars"], "shifted": res["shifted"], "saved": True})
        log_event("tui", "done", event="stage_done", outcome=outcome,
                  shifted=info["shifted"])
    return {"offsets_file": str(offsets_p), "aligned_dry": str(aligned_p), **info}
