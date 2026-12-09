"""P6：SVC 注入原曲 f0，把念白变成歌唱。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .adapters.command import CommandAdapter
from .adapters.registry import build_adapter
from .runtime import Context
from .utils import f0 as f0lib
from .utils.audio import (find_low_energy_point, load_audio, pad_or_trim,
                          rms, save_audio)
from .utils.log import QupaiError, stage_timer
from .utils.schema import group_by_line, read_json

STAGE = "p6"


def _merge_spans(spans: list[tuple[float, float]], gap_s: float = 0.05) -> list[tuple[float, float]]:
    if not spans:
        return []
    spans = sorted(spans)
    out = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= out[-1][1] + gap_s:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(float(s), float(e)) for s, e in out]


def _split_span(audio: np.ndarray, sr: int, start: float, end: float,
                max_s: float) -> list[tuple[float, float]]:
    chunks = []
    s = start
    while s < end - 1e-3:
        e = min(s + max_s, end)
        if e < end - 1e-3:
            idx = find_low_energy_point(audio, int(round(e * sr)), sr, search_ms=400)
            e = min(max(idx / sr, s + 0.5), end)
        chunks.append((s, e))
        s = e
    return chunks


def crossfade_samples(crossfade_ms: float, sr: int, out_len: int,
                      s0: int, buf_len: int) -> int:
    """分片拼接的交叉淡化样本数；受分片长度、起点与缓冲区边界共同钳制。

    初版这里写死 0.012*sr，config 里的 params.p6.crossfade_ms 只是摆设。
    """
    if crossfade_ms <= 0 or sr <= 0:
        return 0
    raw = int(round(crossfade_ms / 1000.0 * sr))
    return max(0, min(raw, out_len // 2, s0, buf_len - (s0 + out_len)))


def run(ctx: Context) -> dict:
    work = ctx.work
    sr = int(ctx.cfg.get("sr", 44100))
    hop_s = float(ctx.param("f0.hop_s", 0.01))
    out_p = work / "vocals_new.wav"
    if ctx.skip and out_p.exists():
        ctx.logger.info("P6 产物已存在，跳过（--skip）")
        return {"skipped": True}

    with stage_timer(ctx.logger, "p6_svc") as info:
        adapter = build_adapter(ctx.cfg, "svc", work)
        if not adapter.supports_external_f0():
            raise QupaiError(
                "当前 SVC 后端未声明/未实现外部 f0 注入，拒绝伪装成功",
                hint="换用支持显式 f0 条件的 SVC（推理入口能接收逐帧 f0），并在 config 里设置 "
                     "backends.svc.supports_external_f0: true；或运行 `qupai --config <cfg> lyric-edit` "
                     "走歌词编辑旁路（原唱片段 + 新词 + 参考音色）一次完成，免手动对齐",
                code=4,
            )

        slots_new = read_json(work / "slots_new.json")
        changed = [int(x) for x in read_json(work / "changed_lines.json")]
        grouped = group_by_line(slots_new)
        aligned = load_audio(work / "aligned_dry.wav", sr=sr, mono=True)
        vocals = load_audio(work / "vocals.wav", sr=sr, mono=True)
        total_frames = max(1, int(round(len(aligned) / sr / hop_s)))
        curve = f0lib.build_curve_from_slots(slots_new, total_frames, hop_s, editable_only=False)

        spans = [(float(grouped[lid][0]["start"]), float(grouped[lid][-1]["end"])) for lid in changed]
        spans = _merge_spans(spans)
        max_s = float(ctx.param("p6.chunk_s", 20.0))
        mix_ratio = float(np.clip(float(ctx.param("p6.mix_ratio", 0.0)), 0.0, 1.0))
        vocals_new = np.zeros(len(vocals), dtype=np.float32)
        processed = 0

        for rs, re in spans:
            for cs, ce in _split_span(aligned, sr, rs, re, max_s):
                s0, s1 = int(round(cs * sr)), int(round(ce * sr))
                seg = aligned[s0:s1]
                if len(seg) == 0 or rms(seg) < 1e-5:
                    continue
                f0_vals = curve[int(round(cs / hop_s)):int(round(ce / hop_s))]
                if f0_vals.size == 0:
                    continue
                adapter.set_f0_curve(f0_vals, hop_s)
                dst = work / "svc" / f"chunk_{processed:03d}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                inputs = {
                    "src": str(work / "svc" / f"src_{processed:03d}.wav"),
                    "dst": str(dst),
                    "ref": ctx.cfg.get("input.reference_voice"),
                    "model_dir": ctx.cfg.get("input.model_dir") or "",
                    "f0": adapter.f0_curve_path() if isinstance(adapter, CommandAdapter) else "",
                    "chunk_index": processed,
                    "mix_ratio": mix_ratio,
                }
                save_audio(inputs["src"], seg, sr)
                # 关键：关闭自动 f0 预测与自动变调，变调 key=0；否则 TTS 语气会覆盖原旋律
                params = {
                    "auto_f0": False, "key_shift": 0, "feature_retrieval_mix": mix_ratio,
                }
                if isinstance(adapter, CommandAdapter):
                    params["expected_outputs"] = ["dst"]
                ctx.logger.info("SVC 分片 %d：%.2fs ~ %.2fs（mix=%.2f）", processed, cs, ce, mix_ratio)
                result = adapter.run(inputs, params)
                src_out = dst if dst.exists() else result.get("dst")
                if not src_out or not Path(str(src_out)).exists():
                    raise QupaiError(f"SVC 未生成分片 {dst}", hint="检查 adapter 的 dst 参数与写文件逻辑")
                out = load_audio(str(src_out), sr=sr, mono=True)
                if abs(len(out) - len(seg)) > int(0.2 * sr):
                    raise QupaiError(
                        f"SVC 输出长度异常：{len(out)/sr:.2f}s vs 输入 {len(seg)/sr:.2f}s",
                        hint="检查 SVC 是否改变了时长；必要时在 adapter 内部按输入长度裁剪",
                    )
                out = pad_or_trim(out, len(seg))
                xf_ms = float(ctx.param("p6.crossfade_ms", 12.0))
                xf = crossfade_samples(xf_ms, sr, len(out), s0, len(vocals_new))
                if xf:
                    w = np.linspace(0, 1, xf)
                    vocals_new[s0:s0 + xf] = vocals_new[s0:s0 + xf] * (1 - w) + out[:xf] * w
                    vocals_new[s0 + xf:s0 + len(out) - xf] = out[xf:-xf]
                    vocals_new[s0 + len(out) - xf:s0 + len(out)] = out[-xf:] * w + vocals_new[s0 + len(out) - xf:s0 + len(out)] * (1 - w)
                else:
                    vocals_new[s0:s0 + len(out)] = out
                processed += 1

        if processed == 0:
            raise QupaiError("没有可推理的改词片段", hint="检查 changed_lines.json 与 aligned_dry.wav 是否为空")

        # 声学变化体检：supports_external_f0 只证明「f0 曲线送到了」，
        # 不证明后端真的做了音色/歌唱转换。若输出与输入逐样本相同，如实写盘告警，
        # 不把「复制」伪装成 SVC 成功；可配为硬失败。
        if bool(ctx.param("p6.check_acoustic_change", True)):
            from .utils.quality import check_svc_acoustic_change
            from .utils.schema import write_json

            eff = check_svc_acoustic_change(aligned, vocals_new, spans, sr)
            write_json(work / "svc_effect_check.json", eff)
            info.update({"acoustic_change": eff["changed"]})
            if eff["passthrough"]:
                ctx.logger.warning("P6 声学体检：%s", eff["message"])
                if bool(ctx.param("p6.require_acoustic_change", False)):
                    raise QupaiError(
                        "SVC 后端只是复制输入，拒绝伪装成已换音色/已歌唱",
                        hint="接支持显式外部 f0 的歌声转换模型；或用 "
                             "`qupai --config <cfg> lyric-edit` 走歌词编辑旁路。"
                             "只想跑通链路可保留默认告警（不改 params.p6.require_acoustic_change）",
                        code=4,
                    )

        save_audio(out_p, vocals_new, sr)
        info.update({"chunks": processed, "mix_ratio": mix_ratio,
                     "crossfade_ms": float(ctx.param("p6.crossfade_ms", 12.0))})
    return {"vocals_new": str(out_p), **info}
