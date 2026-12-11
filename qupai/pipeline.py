"""阶段编排、断点续跑与 state.json 清单。"""
from __future__ import annotations

import importlib
import time
from pathlib import Path

from .config import Config
from .runtime import Context
from .utils.fingerprint import config_fingerprint, stage_fingerprint
from .utils.log import QupaiError, get_logger, log_event, set_event_log_dir
from .utils.reuse import validate_stage_artifacts
from .utils.schema import read_json, write_json

STAGES = [("p1", "p1_separate"), ("p2", "p2_slots"), ("p3", "p3_lyrics"),
          ("p4", "p4_tts"), ("p5", "p5_align"), ("p6", "p6_svc"), ("p7", "p7_mix")]

# 交互式阶段不进默认 all：无人值守/CI 会被 TTY 卡住，必须显式 --tui 或 config 开启。
# 位置固定在 P5（切好字）之后、P6（SVC 注入 f0）之前。
# lyric-edit 是独立旁路，也不进 all：它与 P1~P7 的数据结构互斥，只能单独运行。
INTERACTIVE_STAGES = ("tui",)
EXTRA_STAGES = {"tui": "p5_tui", "lyric-edit": "lyric_edit"}
SIDE_STAGES = ("lyric-edit",)
STAGE_MODULES = {**dict(STAGES), **EXTRA_STAGES}

NEXT_STEP = {
    "p1": "分离失败：检查 backends.separate 的命令/模块、模型目录与显存；确认输出等长双轨",
    "p2": "槽位表失败：先看 review.json；f0 八度乱跳可重提 vocals_dry 或人工修 slots.json",
    "p3": "新词失败：保持每句字数相等；整句重写/跨语言/整首全改请运行 `qupai --config <cfg> lyric-edit`",
    "p4": "TTS 失败：确认参考音频与逐句合成接口；时长偏差大时换更稳的 TTS",
    "p5": "切字失败：查看伸缩比与 TTS 字级时间戳；必要时改词或让 P4 按目标时长重合成",
    "tui": "字级微调失败：确认已跑完 P5；需要终端 TTY（或用 --skip 复用 tui_offsets.json）；放弃编辑不会写产物",
    "lyric-edit": "歌词编辑旁路失败：检查 backends.lyric_edit 的命令/模块与 {dst} 输出；mode=vocals 需先跑 p1 或填 input.instrumental；上游 stderr 已原样透传",
    "p6": "SVC 失败：确认已关闭自动 f0 预测、key=0，且 adapter 真正实现了外部 f0 注入",
    "p7": "混音失败：检查两条人声长度、伴奏响度与句边界参数",
}

# 现象 -> 可执行的替代建议（写进代码，不只写在文档里）
FALLBACK_RULES: list[tuple[tuple[str, ...], str]] = [
    (("八度", "octave", "f0_suspect", "倍频"), "f0 八度乱跳：重提 vocals_dry.wav 或人工修 slots.json 后重跑 p2。"),
    (("念白", "和声对不上", "auto_f0", "自动 f0", "key_shift"),
     "检查 P6 自动 f0 预测是否未关闭：SVC 胶水必须读 auto_f0=False / key_shift=0，否则 TTS 语气 f0 会覆盖原旋律。"),
    (("咬字糊", "mix_ratio", "feature_retrieval_mix", "混合比例"),
     "咬字糊：降低 params.p6.mix_ratio（建议 0~0.3 起步）或换 SVC backend。"),
    (("金属声", "伸缩比", "stretch"), "金属声：缩小 P5 伸缩比，或让 P4 按 duration_hint_s 重合成。"),
    (("字数不等", "跨语言", "整首全改", "音节", "不支持的字符"),
     "不要硬对齐：运行 `qupai --config <cfg> lyric-edit` 走歌词编辑旁路，"
     "把「原唱片段 + 新词 + 参考音色」一次交给模型完成，免手动对齐；"
     "需在 config 填 backends.lyric_edit。"),
    (("削波", "等长", "长度不一致"), "检查 P7 vocal_gain / true_peak，并确认所有中间产物都是 44.1 kHz 等长。"),
]


def enrich_error(stage: str, exc: QupaiError) -> QupaiError:
    """按异常文本追加现象对应的回退建议，并保留原有 hint。"""
    text = str(exc)
    hints = [h for keys, h in FALLBACK_RULES if any(k in text for k in keys)]
    hints.append(NEXT_STEP.get(stage, "检查该阶段输入与 config"))
    parts = [exc.hint] if exc.hint else []
    parts.extend(hints)
    exc.hint = " ".join(dict.fromkeys(p for p in parts if p))
    return exc


def run_one(cfg: Config, name: str, skip: bool = False, force: bool = False) -> dict:
    logger = get_logger(name)
    ctx = Context(cfg=cfg, work=cfg.work_dir, logger=logger, skip=skip, force=force)
    if name not in STAGE_MODULES:
        raise QupaiError(f"未知阶段 {name!r}",
                             hint=f"可用阶段：{', '.join(STAGE_MODULES)} / all / validate")
    module = importlib.import_module(f".{STAGE_MODULES[name]}", __package__)
    return module.run(ctx)


def _load_state(work: Path) -> dict:
    p = work / "state.json"
    if p.exists():
        try:
            data = read_json(p)
            if isinstance(data, dict):
                return data
        except QupaiError:
            pass
    return {"stages": {}}


def run(cfg: Config, stage: str | None = None, all_stages: bool = False,
        skip: bool = False, force: bool = False, insert_tui: bool = False) -> dict:
    work = cfg.work_dir
    work.mkdir(parents=True, exist_ok=True)
    set_event_log_dir(work)
    state = _load_state(work)
    # 顶层 + 逐阶段配置指纹：只跑单阶段时 work 里其它产物仍是旧配置的，
    # 单看顶层会误报「一致」，doctor 需要逐阶段比对才能如实回答。
    cfp = config_fingerprint(cfg)
    state["config_fingerprint"] = cfp
    if all_stages:
        names = [n for n, _ in STAGES]
        if insert_tui:
            names.insert(names.index("p5") + 1, "tui")
    else:
        names = [stage] if stage else []
    if not names:
        raise QupaiError("没有指定阶段", hint="使用 qupai --config <cfg> p1 ... 或 all")
    results = {}
    for name in names:
        t0 = time.perf_counter()
        # 输入指纹在「本次运行」前算：读的是当前配置与当前上游产物。
        # 写进 state 后，下次 --skip 就能判断「用户是不是换了歌词/参考音色/参数」。
        fp = stage_fingerprint(name, cfg, work)
        effective_skip = bool(skip and not force)
        reuse_problems: list[str] = []
        if effective_skip:
            reuse_problems = validate_stage_artifacts(name, work, cfg)
            recorded = (state.get("stages", {}).get(name) or {}).get("inputs_fingerprint")
            # 向后兼容：旧 state 没有指纹时只放行一次，并在这次运行时补齐；
            # 不因为升级就强制用户全量重跑已有 work。
            if recorded and recorded != fp:
                reuse_problems.append(
                    f"{name}: 输入/配置指纹与上次运行不一致（新歌词、参考音色、上游产物或阶段参数变了），"
                    "旧产物不能冒充当前配置的结果")
                log_event(name, "warn", event="reuse_fingerprint_mismatch",
                          recorded=str(recorded)[:12], current=fp[:12])
            if reuse_problems:
                get_logger(name).warning("--skip 复用校验未通过，改为重跑该阶段：%s", "; ".join(reuse_problems[:3]))
                log_event(name, "warn", event="reuse_rejected", problems=reuse_problems[:5])
                effective_skip = False
        try:
            res = run_one(cfg, name, skip=effective_skip, force=force)
        except QupaiError as exc:
            exc = enrich_error(name, exc)
            state["stages"][name] = {
                "status": "failed", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error": str(exc), "hint": exc.hint or "",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "inputs_fingerprint": fp,
                "config_fingerprint": cfp,
            }
            write_json(work / "state.json", state)
            log_event(name, "error", event="stage_failed", error=str(exc), hint=exc.hint or "")
            if exc.hint:
                print(f"提示：{exc.hint}")
            print(f"下一步：{NEXT_STEP.get(name, '检查该阶段输入与 config')}")
            raise
        state["stages"][name] = {
            "status": "done", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_s": round(time.perf_counter() - t0, 3), "result": res,
            "reuse_validated": bool(skip and not reuse_problems),
            "inputs_fingerprint": fp,
            "config_fingerprint": cfp,
        }
        write_json(work / "state.json", state)
        log_event(name, "done", event="stage_done", skipped=bool(res.get("skipped")),
                  elapsed_s=state["stages"][name]["elapsed_s"])
        results[name] = res
    return results
