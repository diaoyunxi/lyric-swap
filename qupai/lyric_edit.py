"""歌词编辑旁路（B 方案）：跨语言 / 整首全改 / 字数不等，一次交给模型完成。

这条链路**刻意不经过** P2 槽位表、P3 字数校验、P4 逐句 TTS、P5 切字伸缩、
P6 外部 f0 注入，也不写 slots.json / slots_new.json / changed_lines.json /
aligned_dry.wav / align_boundaries.json / tui_offsets.json。P1–P7 原样保留，
`all` 依旧是那七个阶段。

为什么必须另开一条：P1–P7 的「保旋律」靠的是从原曲逐帧提取 f0 再注入 SVC，
整套数据结构建立在一字一槽、字数严格相等之上。跨语言是 N→M 的音节重分配，
硬塞进去会推翻至少三条核心不变量。歌词编辑模型自己读「原唱片段 + 新词 +
参考音色」并输出整条人声，时间与旋律由模型负责，本工具只做：

    配置/契约校验 → 调 adapter → 产物校验 → （可选）局部替换 → 混音 → A/B

诚实的边界：这条旁路**不注入原曲 f0 曲线**，因此不提供 P1–P7 那种逐帧保旋律
保证；`mode=full_mix` 时连伴奏也由模型生成，本工具无法保证「不改伴奏内容」。
两者都会写进 manifest 并在日志里告警，不伪装成 P1–P7 的等价替代。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .adapters.registry import build_adapter
from .p7_mix import (apply_builtin_reverb, build_ab, merge_spans, mix_final,
                     replace_regions)
from .runtime import Context
from .utils.audio import (check_no_clipping, load_audio, pad_or_trim, save_audio,
                          to_stereo)
from .utils.log import QupaiError, log_event, stage_timer
from .utils.schema import append_review, write_json

STAGE = "lyric-edit"

RAW_FILE = "lyric_edit_raw.wav"
VOCALS_NEW_FILE = "vocals_new.wav"
FINAL_FILE = "final.wav"
AB_FILE = "ab_compare.wav"
MANIFEST_FILE = "lyric_edit_manifest.json"

MODES = ("vocals", "full_mix")

# 传给 adapter 的具名占位（由运行时 config 决定用哪些，代码不臆造第三方 CLI 参数）
INPUT_KEYS = ("src", "dst", "song", "instrumental", "ref", "new_lyrics",
              "original_lyrics", "text", "text_file", "model_dir", "sr", "language",
              "whole_song", "segments_json", "out_dir", "duration_hint_s")


def _optional_audio(cfg: Any, key: str, work: Path, default_name: str) -> Path | None:
    """优先用 config 显式给的路径；否则复用 P1 已落盘的同名产物。"""
    p = cfg.path(key)
    if p is not None:
        return p
    q = work / default_name
    return q if q.exists() else None


def _require_file(p: Path | None, what: str, hint: str) -> Path:
    if p is None or not p.exists():
        raise QupaiError(f"缺{what}：{p if p is not None else '(未配置)'}", hint=hint)
    if not p.is_file():
        raise QupaiError(f"{what} 不是文件：{p}", hint=hint)
    return p


def validate_segments(data: Any, total_s: float, source: str) -> list[tuple[float, float]]:
    """上游可选返回的句级区间（绝对秒）。格式不对就明确报错，不静默忽略。

    约定：{"segments": [{"start": 1.2, "end": 2.3, "text": "..."}, ...]}
    """
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise QupaiError(
            f"{source} 格式错误：顶层应为对象且含 segments 数组",
            hint='应写成 {"segments": [{"start": 1.2, "end": 2.3}]}，单位是绝对秒；'
                 "不需要区间时直接不要生成该文件",
        )
    out: list[tuple[float, float]] = []
    for i, seg in enumerate(data["segments"]):
        if not isinstance(seg, dict) or "start" not in seg or "end" not in seg:
            raise QupaiError(
                f"{source} 第 {i} 段必须含 start / end 两个键",
                hint='每段形如 {"start": 1.2, "end": 2.3}，绝对秒',
            )
        try:
            s, e = float(seg["start"]), float(seg["end"])
        except (TypeError, ValueError) as exc:
            raise QupaiError(
                f"{source} 第 {i} 段 start/end 必须是数值：{exc}",
                hint="时间一律用绝对秒 float，不用帧号、LRC 或小节拍号",
            ) from exc
        if not (math.isfinite(s) and math.isfinite(e)) or s < 0 or e <= s:
            raise QupaiError(
                f"{source} 第 {i} 段区间非法：start={s}, end={e}（需 0 <= start < end）",
                hint="修正时间戳；不要靠排序或截断掩盖上游错误",
            )
        if s > total_s + 1e-6:
            raise QupaiError(
                f"{source} 第 {i} 段起点 {s:.3f}s 超出音频总长 {total_s:.3f}s",
                hint="上游时间戳应是绝对秒且不超过输入音频长度",
            )
        out.append((s, min(e, total_s)))
    for i in range(1, len(out)):
        if out[i][0] < out[i - 1][1] - 1e-6:
            raise QupaiError(
                f"{source} 第 {i} 段与第 {i-1} 段重叠（{out[i-1]} / {out[i]}）",
                hint="区间必须单调不重叠；重叠请在上游先合并",
            )
    return out


def _read_raw(path: Path) -> tuple[np.ndarray, int]:
    """读模型原始输出，保留原始采样率用于排查；同时做基础校验。"""
    import soundfile as sf

    data, file_sr = sf.read(str(path), always_2d=True, dtype="float64")
    if data.size == 0 or len(data) == 0:
        raise QupaiError(f"歌词编辑模型输出为空音频：{path}",
                             hint="检查 backends.lyric_edit 的命令/模块是否真的写了 WAV")
    if not np.all(np.isfinite(data)):
        raise QupaiError(f"歌词编辑模型输出含 NaN/Inf：{path}",
                             hint="上游推理数值溢出；换权重或降低输入电平后重试")
    check_no_clipping(data, f"backends.lyric_edit 输出 {path.name}")
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return np.asarray(mono, dtype=np.float32), int(file_sr)


def run(ctx: Context) -> dict:
    work = ctx.work
    sr = int(ctx.cfg.get("sr", 44100))
    final_p = work / FINAL_FILE
    ab_p = work / AB_FILE
    vocals_new_p = work / VOCALS_NEW_FILE
    raw_p = work / RAW_FILE
    manifest_p = work / MANIFEST_FILE

    mode = str(ctx.param("lyric_edit.mode", "vocals"))
    language = str(ctx.param("lyric_edit.language", "") or "")
    whole_song = bool(ctx.param("lyric_edit.whole_song", False))
    segments_name = str(ctx.param("lyric_edit.segments_json", "lyric_edit_segments.json") or "")
    max_diff_s = float(ctx.param("lyric_edit.max_length_diff_s", 0.5))

    if mode not in MODES:
        raise QupaiError(
            f"params.lyric_edit.mode={mode!r} 不支持，只能是 {MODES}",
            hint="vocals=模型只出人声、由本工具混音；full_mix=模型直接出完整成品",
        )

    if ctx.skip and final_p.exists() and ab_p.exists() and manifest_p.exists():
        ctx.logger.info("歌词编辑旁路产物已存在，跳过（--skip）")
        return {"skipped": True, "manifest": str(manifest_p)}

    with stage_timer(ctx.logger, "lyric_edit") as info:
        # ---- 1. 输入与契约 ------------------------------------------------
        song = _require_file(ctx.cfg.path("input.song"), "原曲 input.song",
                             "以 config.input.song / --song 提供实际音频路径")
        new_lyrics = _require_file(ctx.cfg.path("input.new_lyrics"), "新歌词 input.new_lyrics",
                                   "以 config.input.new_lyrics / --new-lyrics 提供 UTF-8 文本")
        ref = _require_file(ctx.cfg.path("input.reference_voice"), "参考音色 input.reference_voice",
                            "以 config.input.reference_voice 提供干声片段")
        lyrics = _require_file(ctx.cfg.path("input.lyrics"), "原歌词 input.lyrics",
                               "以 config.input.lyrics 提供原歌词文本")

        text = new_lyrics.read_text(encoding="utf-8")
        if not text.strip():
            raise QupaiError("新歌词文件为空", hint="写入要改成的新词；跨语言可直接写目标语言文字")
        original_text = lyrics.read_text(encoding="utf-8")

        # 参考长度：优先伴奏，其次原曲
        instrumental_p = _optional_audio(ctx.cfg, "input.instrumental", work, "instrumental.wav")
        original_vocals_p = _optional_audio(ctx.cfg, "input.vocals", work, "vocals.wav")
        song_audio = load_audio(song, sr=sr, mono=True)
        total_s = len(song_audio) / sr

        instrumental = None
        if mode == "vocals":
            instrumental_p = _require_file(
                instrumental_p, "伴奏（input.instrumental 或 work/instrumental.wav）",
                "先运行 `qupai --config <cfg> p1` 生成 instrumental.wav，"
                "或在 config 里填 input.instrumental 指向你自己的伴奏文件",
            )
            instrumental = load_audio(instrumental_p, sr=sr, mono=True)
            total_s = len(instrumental) / sr

        # src：模型要读的「原唱片段」。有人声轨就给人声，没有就退原曲。
        src_p = original_vocals_p or song
        segments_p = work / Path(segments_name).name  # 只取文件名，禁止写穿 work 目录
        if Path(segments_name).name != segments_name:
            raise QupaiError(
                f"params.lyric_edit.segments_json 只能是文件名，不能含路径：{segments_name!r}",
                hint="产物统一落在 work_dir；以纯文件名提供，例如 lyric_edit_segments.json",
            )
        if segments_p.exists():
            segments_p.unlink()  # 避免复用到上一次的旧区间

        # ---- 2. 调 adapter ------------------------------------------------
        adapter = build_adapter(ctx.cfg, "lyric_edit", work)
        inputs: dict[str, Any] = {
            "src": str(src_p),
            "dst": str(raw_p),
            "song": str(song),
            "instrumental": str(instrumental_p) if instrumental_p else "",
            "ref": str(ref),
            "new_lyrics": str(new_lyrics),
            "original_lyrics": str(lyrics),
            "text": text,
            "text_file": str(new_lyrics),
            "model_dir": str(ctx.cfg.path("input.model_dir") or ""),
            "sr": str(sr),
            "language": language,
            "whole_song": "true" if whole_song else "false",
            "segments_json": str(segments_p),
            "out_dir": str(work),
            "duration_hint_s": f"{total_s:.6f}",
        }
        params: dict[str, Any] = {
            "expected_outputs": ["dst"],
            "mode": mode,
            "language": language,
            "whole_song": whole_song,
            "sr": sr,
            "duration_hint_s": round(total_s, 6),
            "original_text": original_text,
            "text": text,
        }
        # backend 自定义 params 也透传（超时/权重路径等由 config 给）
        for k, v in (ctx.cfg.backend("lyric_edit").get("params") or {}).items():
            params.setdefault(k, v)
        result = adapter.run(inputs, params)
        if not raw_p.exists():
            raise QupaiError(
                f"歌词编辑后端返回成功但没有写出 {raw_p}",
                hint="检查 config.backends.lyric_edit 的输出路径占位是否写成 {dst}",
            )

        # ---- 3. 产物校验 --------------------------------------------------
        raw_mono, raw_sr = _read_raw(raw_p)
        raw_s = len(raw_mono) / raw_sr
        diff_s = abs(raw_s - total_s)
        if diff_s > max_diff_s + 1e-9:
            raise QupaiError(
                f"歌词编辑输出时长 {raw_s:.3f}s 与参考 {total_s:.3f}s 偏差 {diff_s:.3f}s "
                f"超过 params.lyric_edit.max_length_diff_s={max_diff_s:g}s",
                hint="让模型按输入音频时长输出，或调大 max_length_diff_s；"
                     "不要靠静默截断伪装对齐成功",
            )
        new_audio = load_audio(raw_p, sr=sr, mono=True)   # 重采样到全链路 44.1k
        new_audio = pad_or_trim(new_audio, max(1, int(round(total_s * sr))))
        if diff_s > 0.01:
            msg = (f"歌词编辑输出时长偏差 {diff_s*1000:.0f}ms，已按绝对秒 pad/trim 到 "
                   f"{total_s:.3f}s（原始 {raw_sr}Hz / {raw_s:.3f}s）")
            ctx.logger.warning(msg)
            log_event("lyric-edit", "warn", event="length_adjusted", diff_s=round(diff_s, 4),
                      raw_sr=raw_sr)
            append_review(work, [{
                "type": "lyric_edit_length", "idx": None,
                "message": msg,
                "suggestion": "让歌词编辑模型按输入时长输出；不要让框架反复裁剪",
            }])

        # ---- 4. 可选句级区间 ----------------------------------------------
        regions: list[tuple[int, int]] = []
        segments_used = False
        if segments_p.exists():
            try:
                seg_data = json.loads(segments_p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise QupaiError(
                    f"{segments_p.name} 不是合法 JSON：{exc}",
                    hint='应写成 {"segments": [{"start": 1.2, "end": 2.3}]}，或删除该文件',
                ) from exc
            spans = validate_segments(seg_data, total_s, segments_p.name)
            regions = [(int(round(s * sr)), int(round(e * sr)))
                       for s, e in merge_spans(spans)]
            segments_used = bool(regions)
        if whole_song:
            regions = []
            segments_used = False

        # ---- 5. 混音 / A/B -------------------------------------------------
        original_for_ab = (load_audio(original_vocals_p, sr=sr, mono=True)
                           if original_vocals_p else song_audio)
        original_for_ab = pad_or_trim(original_for_ab, len(new_audio))

        if mode == "full_mix":
            final = to_stereo(new_audio)
            check_no_clipping(final, "final.wav(full_mix)")
            replaced = new_audio
            note = ("mode=full_mix：伴奏由歌词编辑模型生成，本工具未做伴奏归一化，"
                    "无法保证「不修改伴奏内容」。如需该保证请改用 mode=vocals 并提供伴奏。")
            ctx.logger.warning(note)
            log_event("lyric-edit", "warn", event="full_mix_no_instrumental_guard")
        else:
            # 混响只补在「替换源」new_audio 上，绝不作用在 replace 之后的整条人声上：
            # apply_builtin_reverb 里的 lfilter 会改变整条波形，若加在 replaced 上会
            # 污染未改区间，破坏「未改句逐样本一致」。与 P7 顺序一致（先处理 vocals_new
            # 再局部替换）。
            new_for_replace = new_audio
            wet = float(ctx.param("p7.reverb_wet", 0.12))
            if ctx.cfg.get("backends.reverb.backend"):
                rv = build_adapter(ctx.cfg, "reverb", work)
                t_in, t_out = work / "tmp_lyric_edit_vocals.wav", work / "tmp_lyric_edit_vocals_rv.wav"
                save_audio(t_in, new_audio, sr)
                rparams = {"expected_outputs": ["dst"]}
                rv.run({"src": str(t_in), "dst": str(t_out), "out_dir": str(work)}, rparams)
                if not t_out.exists():
                    raise QupaiError(
                        f"外部混响未生成 {t_out.name}（歌词编辑旁路）",
                        hint="检查 backends.reverb 的 {dst} 占位与写文件逻辑；"
                             "或删除该配置改用内置轻量混响（params.p7.reverb_wet）",
                    )
                new_for_replace = pad_or_trim(load_audio(t_out, sr=sr, mono=True), len(new_audio))
            elif wet > 0:
                from .p7_mix import DEFAULT_REVERB_TAPS

                new_for_replace = apply_builtin_reverb(
                    new_audio, sr, wet, taps=ctx.param("p7.reverb_taps", DEFAULT_REVERB_TAPS))
                new_for_replace = pad_or_trim(new_for_replace, len(new_audio))

            # 有 segments 就只替换改过区间，未改区间逐样本复用原唱
            if regions:
                replaced = replace_regions(original_for_ab, new_for_replace, regions, sr,
                                           fade_ms=float(ctx.param("p7.fade_ms", 20.0)))
            else:
                replaced = new_for_replace
            final, mix_info = mix_final(
                replaced, instrumental, sr,
                vocal_gain=float(ctx.param("p7.vocal_gain", 1.2)),
                target_lufs=float(ctx.param("p7.lufs", -16.0)),
                target_tp=float(ctx.param("p7.true_peak", -1.5)),
                target_lra=float(ctx.param("p7.lra", 11.0)),
            )
            info.update(mix_info)
            note = "mode=vocals：伴奏仅做响度归一化与最终混音，未改伴奏内容。"

        save_audio(final_p, final, sr)
        save_audio(vocals_new_p, replaced, sr)

        ab_regions = regions if regions else [(0, len(new_audio))]
        ab = build_ab(original_for_ab, pad_or_trim(replaced, len(new_audio)), ab_regions, sr,
                      float(ctx.param("p7.ab_segment_s", 2.0)),
                      fade_ms=float(ctx.param("p7.fade_ms", 20.0)))
        save_audio(ab_p, to_stereo(pad_or_trim(ab, len(new_audio))), sr)

        manifest = {
            "stage": STAGE,
            "mode": mode,
            "language": language or None,
            "whole_song": whole_song,
            "segments_used": segments_used,
            "regions": len(regions),
            "external_f0_injected": False,
            "note": note,
            "raw_output": str(raw_p),
            "raw_sample_rate": raw_sr,
            "raw_duration_s": round(raw_s, 4),
            "reference_duration_s": round(total_s, 4),
            "length_diff_s": round(diff_s, 4),
            "max_length_diff_s": max_diff_s,
            "final": str(final_p),
            "vocals_new": str(vocals_new_p),
            "ab_compare": str(ab_p),
            "segments_file": str(segments_p) if segments_used else None,
            "adapter": adapter.describe(),
            "adapter_result_keys": sorted(result.keys()),
        }
        write_json(manifest_p, manifest)

        info.update({
            "mode": mode, "language": language or None, "whole_song": whole_song,
            "segments_used": segments_used, "regions": len(regions),
            "raw_sample_rate": raw_sr, "length_diff_s": round(diff_s, 4),
            "external_f0_injected": False,
        })
    return {"final": str(final_p), "ab_compare": str(ab_p),
            "manifest": str(manifest_p), **info}
