"""结构化日志、阶段计时与统一异常。"""
from __future__ import annotations

import contextlib
import logging
import sys
import time
from typing import Any, Iterator


class LyricSwapError(RuntimeError):
    """所有可预期的业务错误。CLI 捕获后打印 hint 并以非 0 退出。"""

    def __init__(self, message: str, hint: str | None = None, code: int = 2):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.code = code


class AdapterError(LyricSwapError):
    """外部模型适配层错误，保留上游 stdout/stderr。"""

    def __init__(self, message: str, hint: str | None = None,
                 stdout: str = "", stderr: str = "", returncode: int | None = None):
        super().__init__(message, hint=hint, code=3)
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


_CONFIGURED = False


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


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"lyric_swap.{name}")


def log_kv(logger: logging.Logger, event: str, **fields: Any) -> None:
    payload = " ".join(f"{k}={v}" for k, v in fields.items())
    logger.info("%s %s", event, payload)


@contextlib.contextmanager
def stage_timer(logger: logging.Logger, stage: str) -> Iterator[dict]:
    """记录阶段耗时，yield 一个可写字段的 dict。"""
    info: dict[str, Any] = {"stage": stage}
    t0 = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed_s"] = round(time.perf_counter() - t0, 3)
        logger.info("stage=%s elapsed=%.3fs", stage, info["elapsed_s"])
