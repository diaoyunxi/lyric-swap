"""适配器基类与能力契约。

五类外部能力（separate / align / f0 / tts / svc）统一遵循：

    run(inputs: dict, params: dict) -> dict

inputs 里同时包含源文件与目标文件路径；params 里包含阶段参数与
expected_outputs（**必须落盘**的输出路径键）。command / python 后端
都会在 run() 末尾调用 _check_outputs 校验这些文件真实存在；只有
「允许内联返回数组」的 align/f0 python 后端不传这个键。
适配器返回 dict，至少包含所有 expected_outputs 对应路径。

SVC 额外契约（外部 f0 注入）：

    supports_external_f0() -> bool
    set_f0_curve(values: Sequence[float], hop_s: float = 0.01) -> str | None

set_f0_curve 把原曲 f0 曲线交给适配器（Python 实现可直接存到模型对象，
命令行实现会落盘并把路径填进 {f0} 占位）。不支持该能力的适配器必须
明确返回 False，P6 会拒绝继续而不是假装成功。
"""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Sequence

from ..utils.log import AdapterError


class BaseAdapter(abc.ABC):
    kind: str = "base"

    def __init__(self, cfg: Any, kind: str, work_dir: str | Path):
        self.cfg = cfg
        self.kind = kind
        self.work_dir = Path(work_dir)
        self.backend_cfg: dict[str, Any] = dict(cfg.get(f"backends.{kind}", {}) or {})

    @abc.abstractmethod
    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        ...

    def supports_external_f0(self) -> bool:
        return False

    def set_f0_curve(self, values: Sequence[float], hop_s: float = 0.01) -> str | None:
        raise AdapterError(
            f"{self.kind} 适配器不支持外部 f0 曲线注入",
            hint="换用支持显式 f0 条件的 SVC，并在 config 里声明 "
                 "backends.svc.supports_external_f0: true；否则运行 `qupai --config <cfg> lyric-edit` "
                 "走歌词编辑旁路（原唱片段 + 新词 + 参考音色）一次完成",
        )

    def describe(self) -> str:
        return f"{self.kind}:{self.backend_cfg.get('backend', '?')}"

    def _check_outputs(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in params.get("expected_outputs", []) or []:
            p = inputs.get(key)
            if not p:
                continue
            path = Path(str(p))
            if not path.exists():
                raise AdapterError(
                    f"{self.kind} 适配器退出码为 0，但没有生成预期产物 {key}={path}",
                    hint="检查上游命令的输出路径参数是否与 config 中的占位符一致；"
                         "不要让模型把结果写到临时目录后不拷贝",
                )
            out[key] = str(path)
        return out
