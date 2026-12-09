"""按 config 的 backend 键构建适配器。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.log import AdapterError
from .base import BaseAdapter
from .builtin import (BuiltinAlignAdapter, BuiltinF0Adapter,
                      BuiltinSeparateAdapter)
from .command import CommandAdapter
from .python_mod import PythonAdapter

# 内置兜底：纯 DSP、无权重。TTS / SVC 没有内置实现（框架不伪造推理）。
BUILTIN = {
    "separate": BuiltinSeparateAdapter,
    "align": BuiltinAlignAdapter,
    "f0": BuiltinF0Adapter,
}


def build_adapter(cfg: Any, kind: str, work_dir: str | Path) -> BaseAdapter:
    backend = cfg.get(f"backends.{kind}.backend")
    if not backend:
        raise AdapterError(
            f"未配置 backends.{kind}.backend",
            hint=f"在 config 里填 backends.{kind}.backend: command 或 python"
                 + ("（也可用 builtin 做无权重兜底）" if kind in BUILTIN else ""),
        )
    if backend == "command":
        return CommandAdapter(cfg, kind, work_dir)
    if backend == "python":
        return PythonAdapter(cfg, kind, work_dir)
    if backend == "builtin":
        cls = BUILTIN.get(kind)
        if cls is None:
            raise AdapterError(
                f"{kind} 不支持 builtin 后端",
                hint="TTS / SVC / 歌词编辑必须接入真实模型：backend 设为 command 或 python；"
                     "框架不会用复制输入来伪装推理成功",
            )
        return cls(cfg, kind, work_dir)
    raise AdapterError(
        f"未知 backend={backend!r}（backends.{kind}）",
        hint="只能是 command / python" + (" / builtin" if kind in BUILTIN else ""),
    )
