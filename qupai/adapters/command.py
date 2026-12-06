"""命令行适配器：命令模板 + shlex 安全替换 + 子进程执行。"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..utils.log import AdapterError, get_logger
from .base import BaseAdapter

logger = get_logger("adapter.command")
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


class CommandAdapter(BaseAdapter):
    def __init__(self, cfg: Any, kind: str, work_dir: str | Path):
        super().__init__(cfg, kind, work_dir)
        template = self.backend_cfg.get("command")
        if not template or not isinstance(template, str):
            raise AdapterError(
                f"backends.{kind}.command 未配置或不是字符串",
                hint=f"填成类似 \"python -m your_pkg.cli --src {{src}} --dst {{dst}}\" 的命令模板",
            )
        self.template = template
        self.tokens = shlex.split(template)
        self.timeout = float(self.backend_cfg.get("params", {}).get("timeout_s", 1800))
        self.f0_format = str(self.backend_cfg.get("f0_format", "json"))
        self._f0_path: Path | None = None

    # ------------------------------------------------------------ 执行
    def run(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = dict(params or {})
        ctx: dict[str, str] = {}
        for k, v in params.items():
            if isinstance(v, (str, int, float, bool)) and not isinstance(v, (dict, list)):
                ctx[str(k)] = str(v)
        for k, v in inputs.items():
            if v is not None:
                ctx[str(k)] = str(v)

        used = {m.group(1) for tok in self.tokens for m in PLACEHOLDER.finditer(tok)}
        missing = sorted(used - set(ctx))
        if missing:
            raise AdapterError(
                f"backends.{self.kind}.command 使用了未提供的占位符：{', '.join(missing)}",
                hint="可用占位符来自该阶段的输入路径与参数；检查命令模板是否写错键名",
            )
        argv = [PLACEHOLDER.sub(lambda m: ctx[m.group(1)], tok) for tok in self.tokens]
        if not argv:
            raise AdapterError(f"backends.{self.kind}.command 解析后为空")

        logger.debug("%s 执行：%s", self.kind, " ".join(shlex.quote(a) for a in argv[:12]))
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout)
        except FileNotFoundError as exc:
            raise AdapterError(
                f"{self.kind} 命令不存在：{argv[0]}",
                hint="检查 config 里的 backend 命令是否指向已安装的可执行文件/虚拟环境",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AdapterError(
                f"{self.kind} 命令超时（>{self.timeout:.0f}s）",
                hint="缩短输入片段，或在 backends.<kind>.params.timeout_s 调大超时",
                stdout=exc.stdout or "", stderr=exc.stderr or "",
            ) from exc
        if proc.stdout.strip():
            logger.info("%s stdout: %s", self.kind, proc.stdout.strip()[-2000:])
        if proc.returncode != 0:
            print(f"---- {self.kind} 上游 stdout ----\n{proc.stdout}\n---- {self.kind} 上游 stderr ----\n{proc.stderr}",
                  flush=True)
            raise AdapterError(
                f"{self.kind} 适配器执行失败（退出码 {proc.returncode}）",
                hint="检查 config 里的 backend 命令/模块，以及模型权重路径、显存与依赖是否就绪",
                stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode,
            )
        outputs = self._check_outputs(inputs, params)
        outputs.update({"stdout": proc.stdout, "stderr": proc.stderr})
        return outputs

    # ------------------------------------------------------------ 外部 f0
    def supports_external_f0(self) -> bool:
        declared = bool(self.backend_cfg.get("supports_external_f0", False))
        has_placeholder = any("{f0}" in tok for tok in self.tokens)
        return declared and has_placeholder

    def set_f0_curve(self, values: Sequence[float], hop_s: float = 0.01) -> str:
        arr = np.asarray(list(values), dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise AdapterError("f0 曲线必须是一维非空数组")
        f0dir = self.work_dir / "f0"
        f0dir.mkdir(parents=True, exist_ok=True)
        if self.f0_format == "npy":
            path = f0dir / "f0_curve.npy"
            np.save(path, arr.astype(np.float32))
        else:
            path = f0dir / "f0_curve.json"
            path.write_text(json.dumps({"hop_s": float(hop_s), "f0_hz": arr.tolist()},
                                       ensure_ascii=False), encoding="utf-8")
        self._f0_path = path
        return str(path)

    def f0_curve_path(self) -> str:
        if self._f0_path is None:
            raise AdapterError("尚未调用 set_f0_curve，无法提供 {f0} 路径")
        return str(self._f0_path)
