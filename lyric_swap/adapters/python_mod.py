"""Python 模块适配器：module:callable 动态加载 + inspect 签名校验。"""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..utils.log import AdapterError, get_logger
from .base import BaseAdapter

logger = get_logger("adapter.python")


def load_callable(spec: str, kind: str):
    if not spec or ":" not in spec:
        raise AdapterError(
            f"backends.{kind}.module 必须写成 module:callable，实际：{spec!r}",
            hint="例如 \"your_pkg.svc:infer\"；模块必须在本项目运行的 Python 环境里可导入",
        )
    mod_name, _, attr = spec.partition(":")
    try:
        module = importlib.import_module(mod_name)
    except Exception as exc:
        raise AdapterError(
            f"无法导入 {kind} 模块 {mod_name!r}：{exc}",
            hint="确认该模块已安装、虚拟环境正确；或改用 backend=command 通过子进程调用",
        ) from exc
    fn = getattr(module, attr, None)
    if fn is None:
        raise AdapterError(
            f"模块 {mod_name!r} 中不存在可调用对象 {attr!r}",
            hint="检查 module:callable 的 callable 名称",
        )
    if not callable(fn):
        raise AdapterError(f"{spec} 不是可调用对象", hint="module:callable 的后半段必须是函数或可调用类")
    return module, fn


class PythonAdapter(BaseAdapter):
    def __init__(self, cfg: Any, kind: str, work_dir: str | Path):
        super().__init__(cfg, kind, work_dir)
        self.spec = self.backend_cfg.get("module")
        if not self.spec:
            raise AdapterError(
                f"backends.{kind}.module 未配置",
                hint=f"填成 module:callable，例如 \"your_pkg.{kind}:infer\"",
            )
        self.module, self.fn = load_callable(str(self.spec), kind)
        self._f0_curve = None

    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = dict(params or {})
        sig = inspect.signature(self.fn)
        plist = list(sig.parameters.values())
        positional = [p for p in plist if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in plist)
        call_params = {**{k: v for k, v in params.items() if k != "expected_outputs"}, **inputs}

        if len(positional) == 2 and not has_var_kw and all(p.default is p.empty for p in positional):
            result = self.fn(dict(inputs), dict(params))
        else:
            kwargs = {}
            missing = []
            for p in plist:
                if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                    continue
                if p.name in call_params:
                    kwargs[p.name] = call_params[p.name]
                elif p.default is p.empty:
                    missing.append(p.name)
            if missing:
                raise AdapterError(
                    f"{self.spec} 无法按关键字调用：缺少参数 {missing}；可用键：{sorted(call_params)}",
                    hint="把函数改成 `def infer(inputs: dict, params: dict)`，或让参数名与阶段传入的键一致",
                )
            if has_var_kw:
                extra = {k: v for k, v in call_params.items() if k not in kwargs}
                kwargs.update(extra)
            result = self.fn(**kwargs)

        if result is None:
            result = {}
        if not isinstance(result, dict):
            raise AdapterError(
                f"{self.spec} 返回值必须是 dict，实际 {type(result).__name__}",
                hint="返回至少包含 expected_outputs 对应的文件路径；f0 能力可直接返回 f0_hz/confidence 数组",
            )
        if "f0_hz" in result and not isinstance(result["f0_hz"], np.ndarray):
            result["f0_hz"] = np.asarray(result["f0_hz"], dtype=np.float64)
        if "confidence" in result and not isinstance(result["confidence"], np.ndarray):
            result["confidence"] = np.asarray(result["confidence"], dtype=np.float64)
        result.update(self._check_outputs(inputs, params))
        return result

    # ------------------------------------------------------------ 外部 f0
    def _f0_callable(self):
        fn = getattr(self.module, "set_f0_curve", None)
        if fn is None:
            fn = self.backend_cfg.get("f0_callable")
            if callable(fn):
                return fn
            if isinstance(fn, str) and ":" in fn:
                _, fn = load_callable(fn, self.kind)
                return fn
        return fn

    def supports_external_f0(self) -> bool:
        return bool(self.backend_cfg.get("supports_external_f0", False)) and callable(self._f0_callable())

    def set_f0_curve(self, values: Sequence[float], hop_s: float = 0.01) -> str | None:
        fn = self._f0_callable()
        if not callable(fn):
            raise AdapterError(
                f"{self.spec} 所在模块没有 set_f0_curve，且未配置 backends.svc.f0_callable",
                hint="在模块里实现 `set_f0_curve(values, hop_s=0.01)` 并让推理读取该曲线；"
                     "或改用 backend=command，通过 {f0} 占位把曲线文件传给命令行",
            )
        arr = np.asarray(list(values), dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise AdapterError("f0 曲线必须是一维非空数组")
        sig = inspect.signature(fn)
        if "hop_s" in sig.parameters:
            fn(arr, hop_s=float(hop_s))
        elif len(sig.parameters) >= 2:
            fn(arr, float(hop_s))
        else:
            fn(arr)
        self._f0_curve = arr
        return None
