"""结构化日志、阶段计时与统一异常。

终端日志保持原有格式；同时在 work/log.jsonl 追加结构化事件（含耗时与失败原因），
便于 A/B 排查与断点续跑复盘。
"""
from __future__ import annotations

import contextlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterator


class LyricSwapError(RuntimeError):
    """所有可预期的业务错误。CLI 捕获后打印 hint 并以非 0 退出。"""

    def __init__(self, message: str, hint: str | None = None, code: int = 2):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.code = code


class StageCancelled(LyricSwapError):
    """交互式阶段被用户主动放弃；不算内部错误，但必须非 0 退出且不写产物。"""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message, hint=hint, code=4)


class AdapterError(LyricSwapError):
    """外部模型适配层错误，保留上游 stdout/stderr。"""

    def __init__(self, message: str, hint: str | None = None,
                 stdout: str = "", stderr: str = "", returncode: int | None = None):
        super().__init__(message, hint=hint, code=3)
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


_CONFIGURED = False
_EVENT_DIR: Path | None = None


def setup_logging(level: str = "INFO") -> None:
    global _CONFIGURED
    if _CONFIGURED:
        logging.getLogger("lyric_swap").setLevel(level.upper())
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    ))
    root = logging.getLogger("lyric_swap")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    root.propagate = False
    _CONFIGURED = True


def set_event_log_dir(work_dir: str | Path) -> None:
    """CLI 启动时设置；之后所有阶段事件写入 <work_dir>/log.jsonl。"""
    global _EVENT_DIR
    _EVENT_DIR = Path(work_dir)
    _EVENT_DIR.mkdir(parents=True, exist_ok=True)


def log_event(stage: str, level: str = "info", **fields: Any) -> None:
    if _EVENT_DIR is None:
        return
    record: dict[str, Any] = {"ts": time.time(), "stage": stage, "level": level}
    record.update(fields)
    try:
        with (_EVENT_DIR / "log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"lyric_swap.{name}")


def log_kv(logger: logging.Logger, event: str, **fields: Any) -> None:
    payload = " ".join(f"{k}={v}" for k, v in fields.items())
    logger.info("%s %s", event, payload)
    log_event(logger.name, "info", event=event, **fields)


@contextlib.contextmanager
def stage_timer(logger: logging.Logger, stage: str) -> Iterator[dict]:
    """记录阶段耗时，yield 一个可写字段的 dict；同时写结构化 start/done/fail 事件。"""
    info: dict[str, Any] = {"stage": stage}
    t0 = time.perf_counter()
    log_event(stage, "start")
    try:
        yield info
    except Exception as exc:  # noqa: BLE001
        info["elapsed_s"] = round(time.perf_counter() - t0, 3)
        info["error"] = str(exc)
        log_event(stage, "error", elapsed_s=info["elapsed_s"], error=str(exc))
        raise
    else:
        info["elapsed_s"] = round(time.perf_counter() - t0, 3)
        fields = {k: v for k, v in info.items()
                  if isinstance(v, (int, float, str, bool)) and k not in ("stage", "elapsed_s", "error")}
        log_event(stage, "done", elapsed_s=info["elapsed_s"], **fields)
        logger.info("stage=%s elapsed=%.3fs", stage, info["elapsed_s"])
