"""P1：人声/伴奏分离 + 人声去混响（供 f0 提取）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .adapters.command import CommandAdapter
from .adapters.registry import build_adapter
from .runtime import Context
from .utils.audio import check_no_clipping, load_audio, pad_or_trim, peak, save_audio
from .utils.log import LyricSwapError, stage_timer

STAGE = "p1"
OUTPUTS = ("instrumental.wav", "vocals.wav", "vocals_dry.wav")


def run(ctx: Context) -> dict:
    work: Path = ctx.work
    instr_p = work / "instrumental.wav"
    voc_p = work / "vocals.wav"
    dry_p = work / "vocals_dry.wav"
    if ctx.skip and all(p.exists() for p in (instr_p, voc_p, dry_p)):
        ctx.logger.info("P1 产物已存在，跳过（--skip）")
        return {"skipped": True}

    with stage_timer(ctx.logger, "p1_separate") as info:
        adapter = build_adapter(ctx.cfg, "separate", work)
        inputs = {
            "src": ctx.cfg.get("input.song"),
            "out_dir": str(work),
            "instrumental": str(instr_p),
            "vocals": str(voc_p),
            "model_dir": ctx.cfg.get("input.model_dir") or "",
        }
        params = {"expected_outputs": ["instrumental", "vocals"]} if isinstance(adapter, CommandAdapter) else {}
        ctx.logger.info("调用分离后端 %s", adapter.describe())
        adapter.run(inputs, params)

        if not instr_p.exists() or not voc_p.exists():
            raise LyricSwapError(
                "分离后缺少 instrumental.wav 或 vocals.wav",
                hint="检查分离 adapter 是否按 inputs 里的目标路径写文件",
            )
        sr = int(ctx.cfg.get("sr", 44100))
        ins = load_audio(instr_p, sr=sr, mono=True)
        voc = load_audio(voc_p, sr=sr, mono=True)
        check_no_clipping(ins, "instrumental")
        check_no_clipping(voc, "vocals")
        if abs(len(ins) - len(voc)) > int(0.05 * sr):
            raise LyricSwapError(
                f"两轨长度不一致：instrumental {len(ins)/sr:.3f}s，vocals {len(voc)/sr:.3f}s",
                hint="分离模型必须输出等长双轨；检查是否被分段处理后未拼回",
            )
        n = min(len(ins), len(voc))
        save_audio(instr_p, pad_or_trim(ins, n), sr)
        save_audio(voc_p, pad_or_trim(voc, n), sr)
        info.update({"duration_s": round(n / sr, 3), "peak_instrumental": round(peak(ins), 4)})

        # 去混响 / 去和声：没有配置时不允许静默拿湿声当干声
        dereverb_cfg = ctx.cfg.get("backends.dereverb.backend")
        if dereverb_cfg:
            dr = build_adapter(ctx.cfg, "dereverb", work)
            din = {"src": str(voc_p), "dst": str(dry_p), "model_dir": ctx.cfg.get("input.model_dir") or "",
                   "out_dir": str(work)}
            dparams = {"expected_outputs": ["dst"]} if isinstance(dr, CommandAdapter) else {}
            ctx.logger.info("调用去混响后端 %s", dr.describe())
            dr.run(din, dparams)
            if not dry_p.exists():
                raise LyricSwapError("去混响未生成 vocals_dry.wav", hint="检查 dereverb adapter 的 dst 参数")
        elif ctx.param("p1.allow_vocals_as_dry", False):
            import shutil

            shutil.copyfile(voc_p, dry_p)
            ctx.logger.warning("未配置 dereverb，按 allow_vocals_as_dry=true 直接复用 vocals.wav；"
                               "潮湿人声会明显拉低 f0 质量")
        else:
            raise LyricSwapError(
                "未配置 backends.dereverb，且未显式允许 vocals 当干声",
                hint="要么接入去混响/去和声模型，要么在 config 设置 params.p1.allow_vocals_as_dry: true 并接受 f0 质量下降",
            )

        dry = load_audio(dry_p, sr=sr, mono=True)
        check_no_clipping(dry, "vocals_dry")
        if abs(len(dry) - n) > int(0.05 * sr):
            raise LyricSwapError("vocals_dry 与 vocals 长度不一致", hint="去混响必须保持时长不变")
        save_audio(dry_p, pad_or_trim(dry, n), sr)
    return {"instrumental": str(instr_p), "vocals": str(voc_p), "vocals_dry": str(dry_p), **info}
