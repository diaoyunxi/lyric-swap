"""启动期硬约束：依赖、权重、核心不变量、TTS 音高禁令、SVC 外部 f0 契约。

原来的 validate_config 只查「键/类型/路径」。这里补的是会直接破坏核心不变量、
或者要等到 P2/P6 才炸的配置；在 `qupai validate` 和每次运行前一次性报清。

注意区分两类约束：
- 真·核心不变量（hop_s=0.01）写死，不能调；
- 切片长度/重叠、混响抽头、说话判定阈值等是「可调默认值」，只做范围与关系校验。
  初版把它们当可调项是对的，上一轮一度把 chunk_s/overlap_s 误做成硬约束，这里改回。
"""
from __future__ import annotations

import importlib.util
import re
import shlex
from pathlib import Path
from typing import Any

FORBIDDEN_TTS_KEYS = ("pitch", "f0", "f0_hz", "key", "key_shift", "melody", "note", "midi", "tune")

REQUIRED_PLACEHOLDER: dict[str, tuple[str, ...]] = {
    "separate": ("{src}",),
    "dereverb": ("{src}",),
    "reverb": ("{src}",),
    "align": ("{audio}",),
    "f0": ("{audio}",),
    "tts": ("{out_wav}",),
    "svc": ("{src}", "{dst}"),
    "lyric_edit": ("{src}", "{dst}"),
}

WEIGHT_HINTS = ("weight", "checkpoint", "ckpt", "model", "encoder", "decoder")
WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".onnx", ".bin", ".safetensors", ".model", ".npz")


def _looks_like_path(value: str) -> bool:
    return Path(value).suffix.lower() in WEIGHT_SUFFIXES or "/" in value or "\\" in value


def _check_dependencies(problems: list[str]) -> None:
    for mod, why in (
        ("numpy", "数组与 DSP"),
        ("scipy", "重采样与滤波"),
        ("yaml", "配置解析"),
        ("soundfile", "WAV/FLAC 读写"),
    ):
        if importlib.util.find_spec(mod) is None:
            problems.append(
                f"缺依赖：{mod}（用于{why}）未安装；应以 pip install -r requirements.txt 提供，"
                "不要等到某个阶段 import 失败才发现"
            )


def _check_weights(data: dict, flat: dict, base_dir: Path, problems: list[str]) -> None:
    raw = (data.get("input") or {}).get("weights") or []
    if isinstance(raw, str):
        raw = [x for x in raw.replace(",", ":").split(":") if x]
    if not isinstance(raw, list):
        problems.append("键类型错误：input.weights 必须是字符串路径数组；应以 list[str] 提供")
        return
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            problems.append("键类型错误：input.weights 元素必须是非空路径字符串；应以 list[str] 提供")
            continue
        p = Path(item)
        if not p.is_absolute():
            p = base_dir / p
        if not p.exists():
            problems.append(
                f"缺权重：input.weights 中 {item} 不存在（解析为 {p}）；"
                "应以 config.input.weights / --set input.weights=[...] 提供实际权重文件路径"
            )
    # backend params 里常见的权重路径键也一并校验，避免「命令跑起来才说找不到 ckpt」
    for key, value in flat.items():
        if not key.startswith("backends.") or ".params." not in key or not isinstance(value, str):
            continue
        leaf = key.rsplit(".", 1)[-1].lower()
        if any(h in leaf for h in WEIGHT_HINTS) and _looks_like_path(value):
            p = Path(value)
            if not p.is_absolute():
                p = base_dir / p
            if not p.exists():
                problems.append(
                    f"缺权重：{key} = {value} 不存在（解析为 {p}）；"
                    "应以实际权重文件路径提供，或留空让命令内部管理"
                )


def _num(resolved: dict, key: str, default: float) -> float:
    v = resolved.get(key, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _check_invariants(resolved: dict, flat: dict, problems: list[str]) -> None:
    # 唯一真正的硬约束：10ms 帧契约（slots 的 f0 帧数按它计算）
    hop = _num(resolved, "params.f0.hop_s", 0.01)
    if abs(hop - 0.01) > 1e-9:
        problems.append(
            f"核心不变量违反：params.f0.hop_s 必须 0.01，当前 {hop}；"
            "f0 帧间隔固定 10ms/帧（100fps），slots 帧数契约依赖它。应以 config/params.f0.hop_s 改回"
        )

    # 切片长度/重叠只是可调默认值：只校验范围与「切片能持续前进」的关系
    chunk = _num(resolved, "params.p2.chunk_s", 30.0)
    overlap = _num(resolved, "params.p2.overlap_s", 2.0)
    if not (5.0 <= chunk <= 300.0):
        problems.append(
            f"取值范围错误：params.p2.chunk_s={chunk} 不在 [5, 300] 秒；"
            "30 只是默认值、不是硬约束，但过短会让切片过碎，过长会拖累单段推理"
        )
    if not (0.0 <= overlap < chunk / 2.0):
        problems.append(
            f"取值范围错误：params.p2.overlap_s={overlap} 必须满足 0 <= overlap < chunk_s/2（当前 chunk_s={chunk}）；"
            "重叠过大时切片推进过慢甚至不再前进"
        )

    smin = _num(resolved, "params.p5.stretch_min", 0.8)
    smax = _num(resolved, "params.p5.stretch_max", 1.25)
    if smin < 0.8 - 1e-9 or smax > 1.25 + 1e-9 or smin >= smax:
        problems.append(
            f"取值范围错误：params.p5.stretch_min/max 必须落在 0.8–1.25 且 min < max，当前 [{smin}, {smax}]；"
            "超出会拉出金属声，应改词或重新分配槽位，不要放宽阈值"
        )
    ranges = (
        ("params.p5.crossfade_ms", 5.0, 10.0, "切字交叉淡化 5–10ms"),
        ("params.p6.crossfade_ms", 0.0, 50.0, "SVC 分片拼接淡化 0–50ms"),
        ("params.p7.fade_ms", 10.0, 30.0, "句边界淡化 10–30ms"),
        ("params.p7.boundary_shift_ms", -50.0, 50.0, "边界微调 ±50ms"),
        ("params.p6.mix_ratio", 0.0, 1.0, "SVC 特征混合比例 0–1"),
        ("params.p7.reverb_wet", 0.0, 1.0, "混响湿度 0–1"),
        ("params.p2.preview_gain", 0.0, 1.0, "预览增益 0–1"),
        ("params.p4.speech_min_s", 0.5, 30.0, "参考音频最短分析时长 0.5–30s"),
        ("params.p4.speech_confidence", 0.0, 1.0, "说话判定置信度 0–1"),
        ("params.p4.speech_f0_hz", 50.0, 1000.0, "说话判定中位 f0 上限 50–1000Hz"),
        ("params.p4.speech_max_stable_s", 0.1, 5.0, "说话判定最长稳定音 0.1–5s"),
        ("params.tui.step_ms", 1.0, 20.0, "TUI 单步偏移 1–20ms"),
        ("params.tui.coarse_factor", 2.0, 10.0, "TUI 粗调倍率 2–10"),
        ("params.tui.max_offset_ms", 1.0, 20.0, "TUI 取样偏移上限 1–20ms（切口 ±5ms 后仍须 <30ms 契约）"),
        ("params.tui.preview_context_ms", 0.0, 500.0, "TUI 试听上下文 0–500ms"),
        ("params.tui.preview_fade_ms", 1.0, 20.0, "TUI 试听淡化 1–20ms"),
        ("params.tui.player_timeout_s", 1.0, 300.0, "TUI 播放器超时 1–300s"),
        ("params.lyric_edit.max_length_diff_s", 0.0, 30.0, "歌词编辑输出时长偏差上限 0–30s"),
        ("params.p2.vad_percentile", 1.0, 99.0, "VAD 能量百分位 1–99"),
        ("params.p2.vad_min_region_s", 0.05, 10.0, "VAD 最短活跃段 0.05–10s"),
        ("params.p2.vad_max_gap_s", 0.0, 5.0, "VAD 最大合并空洞 0–5s"),
        ("params.p2.char_duration_energy_alpha", 0.0, 1.0, "字长分配时间占比 0–1"),
        ("params.p2.char_duration_min_ratio", 0.1, 1.0, "单字时长下限倍率 0.1–1"),
        ("params.p2.char_duration_max_ratio", 1.0, 5.0, "单字时长上限倍率 1–5"),
    )
    mode = str(resolved.get("params.p2.char_duration_mode", "energy") or "")
    if mode not in ("energy", "uniform"):
        problems.append(
            f"取值范围错误：params.p2.char_duration_mode={mode!r} 只能是 energy / uniform；"
            "应以 config/params.p2.char_duration_mode 提供"
        )
    mn = _num(resolved, "params.p2.char_duration_min_ratio", 0.45)
    mx = _num(resolved, "params.p2.char_duration_max_ratio", 2.2)
    if mn >= mx:
        problems.append(
            f"取值范围错误：字长下限倍率 {mn} 必须小于上限倍率 {mx}；"
            "应以 config/params.p2.char_duration_min_ratio / max_ratio 提供"
        )
    for key, lo, hi, why in ranges:
        v = _num(resolved, key, (lo + hi) / 2.0)
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            problems.append(f"取值范围错误：{key}={v} 不在 [{lo}, {hi}]（{why}）；应以 config/{key} 提供合法值")


def _check_reverb_taps(resolved: dict, problems: list[str]) -> None:
    """params.p7.reverb_taps 必须是 list[[延迟毫秒, 增益]]，且取值在合法区间。"""
    taps = resolved.get("params.p7.reverb_taps")
    if taps is None:
        return
    if not isinstance(taps, list):
        problems.append("键类型错误：params.p7.reverb_taps 必须是 list[[延迟毫秒, 增益]]；应以 list 提供")
        return
    for i, tap in enumerate(taps):
        if not isinstance(tap, (list, tuple)) or len(tap) != 2:
            problems.append(
                f"取值范围错误：params.p7.reverb_taps[{i}] 必须是 [延迟毫秒, 增益] 两元素数组；"
                "应以 config/params.p7.reverb_taps 提供"
            )
            continue
        try:
            delay_ms, gain = float(tap[0]), float(tap[1])
        except (TypeError, ValueError):
            problems.append(f"取值范围错误：params.p7.reverb_taps[{i}] 含非数值元素；应为 [数值, 数值]")
            continue
        if not (0.0 < delay_ms <= 1000.0) or not (0.0 <= gain <= 1.0):
            problems.append(
                f"取值范围错误：params.p7.reverb_taps[{i}] = [{delay_ms}, {gain}] 不在 "
                "0<延迟<=1000ms、0<=增益<=1；应以 config/params.p7.reverb_taps 提供合法抽头"
            )


def _check_tui(resolved: dict, problems: list[str]) -> None:
    """TUI 试听播放器模板：填了就必须是安全的 shlex 命令且含 {file}。"""
    step = _num(resolved, "params.tui.step_ms", 5.0)
    max_off = _num(resolved, "params.tui.max_offset_ms", 20.0)
    coarse = _num(resolved, "params.tui.coarse_factor", 5.0)
    if step > max_off:
        problems.append(
            f"取值范围错误：params.tui.step_ms={step} 大于 max_offset_ms={max_off}；"
            "单步就会顶到上限，应把 step 调小或把 max_offset_ms 调大"
        )
    if step * coarse > max_off * 10:
        problems.append(
            f"取值范围错误：粗调步长 {step*coarse:g}ms 过大（step={step}, coarse={coarse}）；"
            "粗调一次不应超过 10 倍偏移上限"
        )
    template = str(resolved.get("params.tui.audio_player", "") or "")
    if not template:
        return  # 留空合法：只写 work/tui/*.wav，不自动播放
    try:
        tokens = shlex.split(template)
    except ValueError as exc:
        problems.append(f"tui.audio_player 不是合法命令模板：{exc}；应以 shlex 可解析的字符串提供")
        return
    if not tokens:
        problems.append("tui.audio_player 解析后为空；应以含 {file} 的命令模板提供，或留空")
        return
    allowed = {"file", "sr", "start", "end", "duration"}
    ph = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
    used = {m.group(1) for tok in tokens for m in ph.finditer(tok)}
    unknown = sorted(used - allowed)
    if unknown:
        problems.append(
            f"tui.audio_player 含未知占位 {unknown}；可用占位：{sorted(allowed)}。"
            "应以 config/params.tui.audio_player 改正"
        )
    if "file" not in used:
        problems.append(
            "tui.audio_player 必须包含 {file} 占位，否则播放器拿不到试听片段路径；"
            "例如 ffplay -nodisp -autoexit {file}"
        )


def _check_lyric_edit(resolved: dict, problems: list[str]) -> None:
    """歌词编辑旁路：只校验契约形状，不臆造第三方模型的参数名。

    注意：这里**不**要求原曲 f0 / 字数相等 / 槽位表，那是 P1–P7 的契约；
    这条旁路的存在意义正是绕开它们。也不要求启动时伴奏已存在（可以先跑 p1）。
    """
    mode = str(resolved.get("params.lyric_edit.mode", "vocals") or "")
    if mode not in ("vocals", "full_mix"):
        problems.append(
            f"取值范围错误：params.lyric_edit.mode={mode!r} 只能是 vocals / full_mix；"
            "应以 config/params.lyric_edit.mode 提供（vocals=模型只出人声，full_mix=模型出成品）"
        )
    seg = str(resolved.get("params.lyric_edit.segments_json",
                           "lyric_edit_segments.json") or "")
    if not seg or Path(seg).name != seg:
        problems.append(
            f"取值范围错误：params.lyric_edit.segments_json={seg!r} 必须是纯文件名；"
            "产物统一落在 work_dir，不能含目录，例如 lyric_edit_segments.json"
        )
    # 命令模板填了就必须能被 shlex 解析（与 command adapter 行为一致）
    if str(resolved.get("backends.lyric_edit.backend", "") or "") == "command":
        cmd = str(resolved.get("backends.lyric_edit.command", "") or "")
        if cmd:
            try:
                if not shlex.split(cmd):
                    problems.append("backends.lyric_edit.command 解析后为空；应以含 {src} {dst} 的命令模板提供")
            except ValueError as exc:
                problems.append(
                    f"backends.lyric_edit.command 不是合法命令模板：{exc}；"
                    "应以 shlex 可解析的字符串提供"
                )


def _check_tts(resolved: dict, flat: dict, problems: list[str]) -> None:
    cmd = str(resolved.get("backends.tts.command", "") or "").lower()
    for token in FORBIDDEN_TTS_KEYS:
        if "{" + token + "}" in cmd:
            problems.append(
                f"核心不变量违反：backends.tts.command 含音高/旋律占位 {{{token}}}；"
                "TTS 只产新词干声，原曲 f0 必须在 P6/SVC 注入，请删除该占位"
            )
    for key, value in flat.items():
        if not key.startswith("backends.tts.params."):
            continue
        leaf = key.rsplit(".", 1)[-1].lower()
        if any(t in leaf for t in FORBIDDEN_TTS_KEYS):
            problems.append(
                f"核心不变量违反：{key} 是音高/旋律参数；TTS 阶段不得设置 pitch/f0/key/melody，请删除该键"
            )
        if leaf in ("reverb", "bgm") and str(value).lower() in ("1", "true", "yes", "on"):
            problems.append(f"核心不变量违反：{key} 必须为 false；P4 只输出纯干声，不能带混响/BGM")


def _check_svc(resolved: dict, flat: dict, problems: list[str]) -> None:
    backend = str(resolved.get("backends.svc.backend", "") or "")
    declared = bool(resolved.get("backends.svc.supports_external_f0", False))
    cmd = str(resolved.get("backends.svc.command", "") or "")
    if backend == "command" and declared and "{f0}" not in cmd:
        problems.append(
            "外部 f0 契约不完整：backends.svc.supports_external_f0=true 但 command 未含 {f0}；"
            "应把外部 f0 曲线文件传给推理入口，否则 P6 会拒绝伪装成功"
        )
    for key, value in flat.items():
        leaf = key.rsplit(".", 1)[-1].lower()
        if key.startswith("backends.svc.params.") or key.startswith("params.p6."):
            if leaf == "auto_f0" and str(value).lower() in ("1", "true", "yes", "on"):
                problems.append(
                    f"核心不变量违反：{key} 必须为 false；自动 f0 预测会让 TTS 语气覆盖原旋律"
                )
            if leaf == "key_shift" and str(value) not in ("0", "0.0", ""):
                problems.append(
                    f"核心不变量违反：{key} 必须为 0；整体变调不能替代 P6 外部 f0 注入"
                )


def _check_command_placeholders(resolved: dict, problems: list[str]) -> None:
    for kind, needed in REQUIRED_PLACEHOLDER.items():
        if str(resolved.get(f"backends.{kind}.backend", "") or "") != "command":
            continue
        cmd = str(resolved.get(f"backends.{kind}.command", "") or "")
        if not cmd:
            continue  # 空命令已由 validate_config 报「必填」
        for ph in needed:
            if ph not in cmd:
                problems.append(
                    f"命令模板缺占位：backends.{kind}.command 未包含 {ph}；"
                    f"应以 {_hint(kind)} 补齐具名占位，否则上游拿不到输入/输出路径"
                )


def _hint(kind: str) -> str:
    return f"config.backends.{kind}.command / --set backends.{kind}.command=<含占位的命令>"


def validate_hard_constraints(data: dict, resolved: dict, flat: dict, base_dir: Path) -> list[str]:
    """返回问题列表；由 config.validate_config 汇总后一次性抛 ConfigError。"""
    problems: list[str] = []
    _check_dependencies(problems)
    _check_weights(data, flat, base_dir, problems)
    _check_invariants(resolved, flat, problems)
    _check_reverb_taps(resolved, problems)
    _check_tui(resolved, problems)
    _check_lyric_edit(resolved, problems)
    _check_tts(resolved, flat, problems)
    _check_svc(resolved, flat, problems)
    _check_command_placeholders(resolved, problems)
    return problems
