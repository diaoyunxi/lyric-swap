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
from .utils.schema import (append_review, group_by_line, read_json,
                           require_changed_lines)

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
        require_changed_lines(grouped, changed, "P6")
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
        skipped_silent = 0
        f0_expected_frames = 0
        f0_from_curve_frames = 0
        f0_padded_frames = 0

        for rs, re in spans:
            for cs, ce in _split_span(aligned, sr, rs, re, max_s):
                s0, s1 = int(round(cs * sr)), int(round(ce * sr))
                seg = aligned[s0:s1]
                # 外部 f0 曲线必须与分片音频逐帧对齐。旧实现直接 slice，
                # 曲末越界时被 numpy 静默截断（SVC 收到比音频短的曲线），
                # 切片为空时甚至 continue 丢掉整个改词分片而 processed 仍可能 >0。
                expect = max(1, int(round((ce - cs) / hop_s)))
                a = int(round(cs / hop_s))
                if a >= total_frames:
                    raise QupaiError(
                        f"SVC 分片 [{cs:.3f}, {ce:.3f}]s 的 f0 起点超出整曲帧数 "
                        f"{total_frames}（hop={hop_s}s）",
                        hint="检查 slots_new.json 的 end 是否超出音频长度；必要时重跑 P2/P3",
                    )
                raw = curve[a:a + expect]
                missing = expect - len(raw)
                f0_expected_frames += expect
                f0_from_curve_frames += len(raw)
                f0_padded_frames += max(0, missing)
                f0_vals = pad_or_trim(raw, expect) if missing else raw
                if missing:
                    ctx.logger.warning(
                        "SVC 分片 %.2f~%.2fs 的 f0 曲线缺 %d 帧，按 0 补齐（不静默截断）",
                        cs, ce, missing)
                if len(seg) == 0 or rms(seg) < 1e-5:
                    # 空/近静音分片没有可转换的音频：明确计数 + 写 review，
                    # 不再像旧实现那样一个 continue 就无声无息丢掉改词片段。
                    skipped_silent += 1
                    ctx.logger.warning("SVC 分片 %.2f~%.2fs 为空/近静音，跳过（已计入审计）", cs, ce)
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
                # dst 必须落盘：command / python 一视同仁（后面还有一次 exists 兜底）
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

        # f0 曲线契约与「跳过分片」都写进 state.json / review.json：
        # supports_external_f0 只证明曲线送到了，不证明长度对得上、分片没被丢。
        info["f0_curve_contract"] = {
            "hop_s": hop_s,
            "total_frames": total_frames,
            "expected_frames": f0_expected_frames,
            "from_curve_frames": f0_from_curve_frames,
            "padded_frames": f0_padded_frames,
            "skipped_silent_chunks": skipped_silent,
            "note": "曲线按分片逐帧对齐；缺帧补 0 并告警，不再静默截断或 continue 丢弃整个分片",
        }
        if f0_padded_frames:
            append_review(work, [{
                "type": "f0_curve_padded", "line": None, "idx": None,
                "message": f"P6 外部 f0 曲线有 {f0_padded_frames}/{f0_expected_frames} 帧缺失，已补 0",
                "suggestion": "检查 slots_new.json 的字尾时间是否超出音频总长；必要时重跑 P2/P3。"
                              "明细见 state.json 的 f0_curve_contract",
            }])
        if skipped_silent:
            append_review(work, [{
                "type": "svc_silent_chunk", "line": None, "idx": None,
                "message": f"P6 跳过 {skipped_silent} 个空/近静音分片（未送入 SVC）",
                "suggestion": "检查 aligned_dry.wav 改词区间是否真的有声音；必要时重跑 P4/P5",
            }])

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
