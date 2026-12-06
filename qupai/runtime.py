"""阶段共享的运行时上下文。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config


@dataclass
class Context:
    cfg: Config
    work: Path
    logger: Any
    skip: bool = False
    force: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def p(self, *parts: str) -> Path:
        return self.work.joinpath(*parts)

    def param(self, key: str, default: Any = None) -> Any:
        return self.cfg.get(f"params.{key}", default)
