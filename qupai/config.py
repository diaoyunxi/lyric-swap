"""配置加载、环境变量/CLI 覆盖与启动校验。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import yaml

from .utils.log import QupaiError, get_logger

logger = get_logger("config")

# key: (type, required, default, 说明)
KEYSPEC: dict[str, tuple[str, bool, Any, str]] = {
    "input.song": ("path", True, None, "原曲音频路径（str，必填，运行时会统一转 44.1k 单声道处理）"),
    "input.lyrics": ("path", True, None, "原歌词文本路径（str，必填；格式 `<句id>|<词>` 或每行一句）"),
    "input.new_lyrics": ("path", True, None, "新歌词文本路径（str，必填；格式 `<句id>|<新词>`）"),
    "input.reference_voice": ("path", True, None, "参考音色音频路径（str，必填；5~30s 干声最佳）"),
    "input.model_dir": ("path", False, None, "模型权重根目录（str，可选；填了就必须是已存在目录）"),
    "input.weights": ("list", False, [], "需校验存在的权重文件列表（list[str]，可选；填了路径就必须存在）"),
    "input.instrumental": ("path", False, None, "伴奏音频路径（str，可选；歌词编辑旁路 mode=vocals 用；不填则复用 work/instrumental.wav）"),
    "input.vocals": ("path", False, None, "原唱人声路径（str，可选；歌词编辑旁路做 A/B / 局部替换用；不填则复用 work/vocals.wav）"),
    "work_dir": ("str", False, "work", "运行产物目录（str，默认 work；相对路径按配置文件所在目录解析）"),
    "sr": ("int", False, 44100, "采样率（int，必须 44100）"),
    "log_level": ("str", False, "INFO", "日志级别（str：DEBUG/INFO/WARNING/ERROR）"),

    "params.f0.hop_s": ("float", False, 0.01, "f0 帧移秒（float，固定 0.01，对应 100fps）"),
    "params.f0.confidence_threshold": ("float", False, 0.03, "f0 置信度阈值（float，低于此值置 0）"),
    "params.f0.median_ms": ("float", False, 30.0, "中值滤波窗长毫秒（float）"),
    "params.f0.max_hole_s": ("float", False, 0.05, "允许线性插值的最长空洞秒（float）"),
    "params.f0.octave_jump_ratio": ("float", False, 1.6, "判定倍频跳变的频率比（float）"),
    "params.f0.vibrato_min_hz": ("float", False, 4.0, "颤音最低频率 Hz（float）"),
    "params.f0.vibrato_max_hz": ("float", False, 8.0, "颤音最高频率 Hz（float）"),
    "params.f0.vibrato_max_depth_st": ("float", False, 1.0, "颤音最大深度半音（float，超过则视为滑音保留）"),
    "params.f0.energy_floor": ("float", False, 0.002, "能量下限，低于此帧不算有声（float）"),

    "params.p1.allow_vocals_as_dry": ("bool", False, False, "未配置 dereverb 时是否允许直接用 vocals 当干声（bool，默认 false）"),

    "params.p2.chunk_s": ("float", False, 30.0, "长曲切片长度秒（float，默认 30，可调；须落在 5~300s）"),
    "params.p2.overlap_s": ("float", False, 2.0, "切片重叠秒（float，默认 2，可调；须满足 0 <= overlap < chunk_s/2）"),
    "params.p2.chunked_align": ("bool", False, True, "是否启用分片对齐（bool）"),
    "params.p2.preview_gain": ("float", False, 0.25, "槽位预览正弦增益（float，0~1）"),

    "params.p3.high_note_semitones": ("float", False, 5.0, "高音判定：高于本句中位数多少半音（float）"),
    "params.p3.long_note_s": ("float", False, 0.4, "长音判定秒数（float）"),
    "params.p3.pinyin_overrides": ("dict", False, {}, '多音字拼音覆盖（dict，如 {"行": "xing2"}）'),

    "params.p4.duration_tolerance": ("float", False, 0.2, "单句时长偏差容忍度（float，0.2 表示 20%）"),
    "params.p4.max_attempts": ("int", False, 2, "单句最多合成次数（int，含首次）"),
    "params.p4.speech_min_s": ("float", False, 1.0, "参考音频说话判定的最短分析时长秒（float，0.5~30）"),
    "params.p4.speech_confidence": ("float", False, 0.35, "参考音频说话判定的自相关置信度阈值（float，0~1）"),
    "params.p4.speech_f0_hz": ("float", False, 220.0, "参考音频说话判定的中位 f0 上限 Hz（float，50~1000）"),
    "params.p4.speech_max_stable_s": ("float", False, 0.6, "参考音频说话判定的最长稳定音上限秒（float，0.1~5）"),

    "params.p5.crossfade_ms": ("float", False, 7.0, "切字交叉淡化毫秒（float，5~10）"),
    "params.p5.cut_search_ms": ("float", False, 20.0, "切口搜索半径毫秒（float）"),
    "params.p5.stretch_min": ("float", False, 0.8, "最小伸缩比（float）"),
    "params.p5.stretch_max": ("float", False, 1.25, "最大伸缩比（float）"),
    "params.p5.dtw": ("bool", False, True, "是否启用 DTW 锁时（bool）"),
    "params.p5.stretch_method": ("str", False, "phase_vocoder", "伸缩算法（str：phase_vocoder|wsola）"),

    "params.p6.mix_ratio": ("float", False, 0.0, "SVC 特征检索混合比例（float，0~1；越大越像参考音色、咬字越糊）"),
    "params.p6.chunk_s": ("float", False, 20.0, "SVC 分片长度秒（float）"),
    "params.p6.crossfade_ms": ("float", False, 12.0, "SVC 分片拼接淡化毫秒（float，0~50；已接线生效）"),

    "params.tui.step_ms": ("float", False, 5.0, "TUI 左右键单步偏移毫秒（float，1~20）"),
    "params.tui.coarse_factor": ("int", False, 5, "TUI 粗调倍率（int，2~10；粗调步长=step*factor）"),
    "params.tui.max_offset_ms": ("float", False, 20.0, "TUI 单字读音偏移上限毫秒（float，1~20；受 30ms 字边界契约约束）"),
    "params.tui.preview_context_ms": ("float", False, 80.0, "TUI 试听当前字时前后各带多少毫秒上下文（float，0~500）"),
    "params.tui.preview_fade_ms": ("float", False, 5.0, "TUI 试听片段与重绘接缝淡化毫秒（float，1~20）"),
    "params.tui.audio_player": ("str", False, "", "TUI 试听播放器命令模板（str，含 {file}；可用 {sr} {start} {end} {duration}；留空则只写 WAV 不自动播放）"),
    "params.tui.player_timeout_s": ("float", False, 30.0, "TUI 试听播放器超时秒（float，1~300）"),
    "params.tui.auto_in_all": ("bool", False, False, "all 是否自动插入交互式 TUI（bool，默认 false；无人值守会报错，建议用 --tui 显式开启）"),

    # 歌词编辑旁路：跨语言 / 整首全改 / 字数不等。不走 P2~P6，不注入原曲 f0。
    "params.lyric_edit.mode": ("str", False, "vocals", "旁路输出模式（str：vocals=模型只出人声由本工具混音并保护伴奏；full_mix=模型直接出成品）"),
    "params.lyric_edit.language": ("str", False, "", "目标语言提示（str，原样透传给上游，不解析；留空由模型判断）"),
    "params.lyric_edit.whole_song": ("bool", False, False, "是否整首全改（bool；true 时忽略上游 segments，整条人声都用模型输出）"),
    "params.lyric_edit.segments_json": ("str", False, "lyric_edit_segments.json", "上游可选写出的句级区间文件名（str，纯文件名；绝对秒）"),
    "params.lyric_edit.max_length_diff_s": ("float", False, 0.5, "模型输出与参考音频的最大允许时长偏差秒（float，超过报错，不静默截断）"),

    "params.p7.vocal_gain": ("float", False, 1.2, "人声增益（float）"),
    "params.p7.lufs": ("float", False, -16.0, "伴奏目标响度 LUFS（float）"),
    "params.p7.true_peak": ("float", False, -1.5, "真峰值上限 dBTP（float）"),
    "params.p7.lra": ("float", False, 11.0, "目标响度范围 LRA（float）"),
    "params.p7.fade_ms": ("float", False, 20.0, "句边界淡化毫秒（float，10~30）"),
    "params.p7.boundary_shift_ms": ("float", False, 0.0, "句边界微调毫秒（float，-50~50）"),
    "params.p7.reverb_wet": ("float", False, 0.12, "内置混响湿度（float，0~1）"),
    "params.p7.reverb_taps": ("list", False, [[31.0, 0.55], [47.0, 0.42], [71.0, 0.32], [103.0, 0.22]],
                              "内置混响抽头（list[[延迟毫秒, 增益]]，可增删；与 p7_mix.DEFAULT_REVERB_TAPS 一致）"),
    "params.p7.ab_segment_s": ("float", False, 2.0, "A/B 文件每段时长秒（float）"),

    # 通用质量保障（不针对任何具体歌曲）：静音感知对齐、倍频抑制、假成功体检
    "input.vocal_regions": ("path", False, None,
                           "人声活跃段区间 JSON（str 路径，可选；绝对秒 [[start,end],...] 或 {\"regions\": [...]}；"
                           "不填则程序自动做静音感知 VAD）"),
    "input.char_timestamps": ("path", False, None,
                              "精确逐字时间戳 JSON（str 路径，可选；绝对秒 [[start,end],...] 或 "
                              "{\"chars\":[{\"start\":..,\"end\":..}]}，条数必须等于原歌词字数；"
                              "接强制对齐模型/人工标注时用它覆盖自动猜测）"),
    "params.p2.char_duration_mode": ("str", False, "energy",
                                     "段内字长分配（str：energy=按时间+能量密度非均匀；uniform=等分做 A/B）"),
    "params.p2.char_duration_energy_alpha": ("float", False, 0.35,
                                             "energy 模式里时间占比（float，0~1；越大越接近等分）"),
    "params.p2.char_duration_min_ratio": ("float", False, 0.45,
                                          "单字时长下限（float，相对段内均值；0.1~1）"),
    "params.p2.char_duration_max_ratio": ("float", False, 2.2,
                                          "单字时长上限（float，相对段内均值；1~5）"),
    "params.p2.vad_percentile": ("float", False, 35.0, "VAD 能量百分位阈值（float，1~99；越低越容易判为有声）"),
    "params.p2.vad_min_region_s": ("float", False, 0.4, "VAD 最短活跃段秒（float，0.05~10；更短的碎段丢弃）"),
    "params.p2.vad_max_gap_s": ("float", False, 0.35, "VAD 最大合并空洞秒（float，0~5；更长的静音保持断开，不分配字）"),
    "params.f0.octave_suppress": ("bool", False, True,
                                  "内置 f0 是否启用强峰候选择最低频率（bool；专治整段一致倍频，默认 true）"),
    "params.p4.check_dry_content": ("bool", False, True, "P4 是否做干声内容体检（bool；写 tts_content_check.json）"),
    "params.p4.require_distinct_syllables": ("bool", False, False,
                                             "干声体检不合格时是否非 0 退出（bool；默认只告警，避免误伤真 TTS 的同音字）"),
    "params.p6.check_acoustic_change": ("bool", False, True, "P6 是否做声学变化体检（bool；写 svc_effect_check.json）"),
    "params.p6.require_acoustic_change": ("bool", False, False,
                                          "检出「复制冒充 SVC」时是否非 0 退出（bool；默认告警并写质量报告）"),
}

BACKEND_KINDS = ("separate", "dereverb", "reverb", "align", "f0", "tts", "svc", "lyric_edit")
# 歌词编辑是独立旁路，不属于 P1~P7 必填五类；不填不影响原有流水线。
REQUIRED_BACKENDS = ("separate", "align", "f0", "tts", "svc")
# separate 也允许 builtin：纯 DSP 中置抵消，配合 separation_quality.json 如实标注泄漏。
BUILTIN_ALLOWED = ("separate", "align", "f0")


def _backend_keys(kind: str) -> dict[str, tuple[str, bool, Any, str]]:
    return {
        f"backends.{kind}.backend": ("str", kind in REQUIRED_BACKENDS, None, f"{kind} 后端类型（str：command|python" + ("|builtin" if kind in BUILTIN_ALLOWED else "") + "）"),
        f"backends.{kind}.command": ("str", False, None, f"{kind} 的命令模板（str，backend=command 时必填，含 {{src}} {{dst}} 等占位）"),
        f"backends.{kind}.module": ("str", False, None, f"{kind} 的 Python 入口（str，module:callable，backend=python 时必填）"),
        f"backends.{kind}.params": ("dict", False, {}, f"{kind} 透传给上游的额外参数（dict）"),
        f"backends.{kind}.supports_external_f0": ("bool", False, False, f"{kind} 是否支持外部 f0 曲线注入（bool，仅 svc 需要为 true）"),
        f"backends.{kind}.f0_format": ("str", False, "json", f"{kind} 外部 f0 文件格式（str：json|npy）"),
        f"backends.{kind}.f0_callable": ("str", False, "", f"{kind} 外部 f0 注入函数（str，module:callable，可选）"),
    }


def _all_spec() -> dict[str, tuple[str, bool, Any, str]]:
    spec = dict(KEYSPEC)
    for kind in BACKEND_KINDS:
        spec.update(_backend_keys(kind))
    return spec


SPEC = _all_spec()


class ConfigError(QupaiError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        body = "\n  - ".join(problems)
        super().__init__(f"配置校验失败：\n  - {body}",
                         hint="补齐上述键后重跑；config.example.yaml 里有每个键的类型与含义",
                         code=2)


class Config:
    def __init__(self, data: dict[str, Any], source: Path, work_dir: Path):
        self.data = data
        self.source = source
        self.work_dir = work_dir

    def get(self, key: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def path(self, key: str) -> Path | None:
        v = self.get(key)
        if v is None or v == "":
            return None
        return Path(str(v))

    def backend(self, kind: str) -> dict[str, Any]:
        return dict(self.get(f"backends.{kind}", {}) or {})

    def __getitem__(self, key: str) -> Any:
        return self.get(key)


# ---------------------------------------------------------------- 类型转换

def _coerce(key: str, value: Any, typ: str, problems: list[str]) -> Any:
    try:
        if typ == "str":
            if not isinstance(value, str):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return str(value)
                problems.append(f"{key} 应为字符串，实际 {type(value).__name__}")
                return None
            return value
        if typ == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in ("1", "true", "yes", "on"):
                return True
            if isinstance(value, str) and value.lower() in ("0", "false", "no", "off"):
                return False
            problems.append(f"{key} 应为布尔值（true/false），实际 {value!r}")
            return None
        if typ == "int":
            if isinstance(value, bool):
                problems.append(f"{key} 应为整数，实际布尔值")
                return None
            if isinstance(value, int):
                return value
            if isinstance(value, float) and value.is_integer():
                return int(value)
            if isinstance(value, str) and value.strip().lstrip("-").isdigit():
                return int(value)
            problems.append(f"{key} 应为整数，实际 {value!r}")
            return None
        if typ == "float":
            if isinstance(value, bool):
                problems.append(f"{key} 应为数值，实际布尔值")
                return None
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    pass
            problems.append(f"{key} 应为数值，实际 {value!r}")
            return None
        if typ == "dict":
            if not isinstance(value, dict):
                problems.append(f"{key} 应为映射（dict），实际 {type(value).__name__}")
                return None
            return value
        if typ == "list":
            if isinstance(value, list):
                return list(value)
            if isinstance(value, str):
                return [x.strip() for x in value.replace(",", ":").split(":") if x.strip()]
            problems.append(f"{key} 应为数组（list[str]），实际 {type(value).__name__}")
            return None
        if typ == "path":
            if not isinstance(value, str):
                problems.append(f"{key} 应为路径字符串，实际 {type(value).__name__}")
                return None
            return value
    except Exception as exc:  # pragma: no cover - 防御
        problems.append(f"{key} 解析失败：{exc}")
        return None
    problems.append(f"{key} 类型 {typ} 未实现")
    return None


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError([f"配置文件不存在：{path}"])
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError([f"YAML 解析失败：{exc}"]) from exc
    if raw is None:
        raise ConfigError(["配置文件为空"])
    if not isinstance(raw, dict):
        raise ConfigError([f"配置文件顶层必须是映射，实际 {type(raw).__name__}"])
    return raw


def _flatten_into(container: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = container
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _apply_env(data: dict, env: dict[str, str]) -> None:
    prefix = "QUPAI__"
    for k, v in env.items():
        if not k.startswith(prefix):
            continue
        dotted = k[len(prefix):].lower().replace("__", ".")
        if dotted not in SPEC:
            continue
        typ = SPEC[dotted][0]
        coerced = _coerce(dotted, v, typ, [])
        if coerced is not None:
            _flatten_into(data, dotted, coerced)


def _apply_overrides(data: dict, overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if value is None:
            continue
        if key in SPEC:
            typ = SPEC[key][0]
            problems: list[str] = []
            coerced = _coerce(key, value, typ, problems)
            if problems:
                raise ConfigError(problems)
            _flatten_into(data, key, coerced)
        else:
            _flatten_into(data, key, value)


def validate_config(data: dict, base_dir: Path, check_paths: bool = True,
                    required_backends: tuple[str, ...] | None = None) -> tuple[dict, list[str]]:
    """required_backends=None 表示主链路五类；旁路入口可只要求 lyric_edit。"""
    problems: list[str] = []
    flat: dict[str, Any] = {}

    def walk(prefix: str, node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        else:
            flat[prefix] = node

    walk("", data)

    resolved: dict[str, Any] = {}
    # 先按 SPEC 校验已知键。backends.*.backend 的 required 在 SPEC 里是静态的，
    # 旁路入口要用传入的 required_backends 覆盖，否则会要求一堆用不到的后端。
    for key, (typ, required, default, desc) in SPEC.items():
        if required_backends is not None and key.startswith("backends.") and key.endswith(".backend"):
            required = key.split(".")[1] in required_backends
        if key in flat:
            if flat[key] is None:
                if not required:
                    # 可选键显式写 null 视为未提供，便于示例配置只填需要的后端
                    continue
                problems.append(f"缺少必填项 {key}（{desc}）")
                continue
            val = _coerce(key, flat[key], typ, problems)
            if val is not None:
                resolved[key] = val
        elif default is not None:
            resolved[key] = default
        elif required:
            problems.append(f"缺少必填项 {key}（{desc}）")

    # backends.<kind>.params.* 是透传给上游的任意键（如自定义 segments），
    # 不在 SPEC 里也合法；要保留到 resolved 才会进 nested / Config.data。
    def _is_passthrough(key: str) -> bool:
        return key.startswith("backends.") and ".params." in key

    for key in flat:
        if key not in SPEC and not _is_passthrough(key):
            logger.warning("未知配置键 %s，将被忽略", key)
        if _is_passthrough(key):
            resolved[key] = flat[key]

    # 路径校验
    if check_paths:
        for key in ("input.song", "input.lyrics", "input.new_lyrics", "input.reference_voice",
                    "input.instrumental", "input.vocals"):
            if key not in resolved:
                continue
            p = Path(resolved[key])
            if not p.is_absolute():
                p = base_dir / p
            resolved[key] = str(p)
            if not p.exists():
                problems.append(f"{key} 指向的文件不存在：{p}（应以字符串路径提供）")
            elif not p.is_file():
                problems.append(f"{key} 必须是文件：{p}")
        if resolved.get("input.model_dir"):
            p = Path(resolved["input.model_dir"])
            if not p.is_absolute():
                p = base_dir / p
            resolved["input.model_dir"] = str(p)
            if not p.exists():
                problems.append(f"input.model_dir 不存在：{p}（应以字符串目录路径提供）")

    if resolved.get("sr") != 44100:
        problems.append(f"sr 必须为 44100（当前 {resolved.get('sr')}）；全曲统一 44.1 kHz 是硬约束")

    # 后端校验
    required = REQUIRED_BACKENDS if required_backends is None else required_backends
    for kind in BACKEND_KINDS:
        backend = resolved.get(f"backends.{kind}.backend")
        if backend is None:
            if kind in required:
                problems.append(f"缺少 backends.{kind}.backend（str：command|python" + ("|builtin" if kind in BUILTIN_ALLOWED else "") + "）")
            continue
        if backend not in ("command", "python", "builtin"):
            problems.append(f"backends.{kind}.backend={backend!r} 不支持，只能是 command / python" + (" / builtin" if kind in BUILTIN_ALLOWED else ""))
            continue
        if backend == "builtin" and kind not in BUILTIN_ALLOWED:
            problems.append(f"backends.{kind}.backend 不支持 builtin；该能力必须接真实模型（command 或 python）")
        if backend == "command":
            cmd = resolved.get(f"backends.{kind}.command")
            if not cmd:
                problems.append(f"backends.{kind}.backend=command 时必须提供 backends.{kind}.command，例如 \"python -m your_pkg.cli --src {{src}} --dst {{dst}}\"")
            elif "{" not in str(cmd):
                problems.append(f"backends.{kind}.command 必须包含至少一个占位符（如 {{src}} / {{dst}}），实际：{cmd}")
        if backend == "python":
            mod = resolved.get(f"backends.{kind}.module")
            if not mod:
                problems.append(f"backends.{kind}.backend=python 时必须提供 backends.{kind}.module，格式 module:callable")
            elif ":" not in str(mod):
                problems.append(f"backends.{kind}.module 必须写成 module:callable，实际：{mod}")
        fmt = resolved.get(f"backends.{kind}.f0_format", "json")
        if fmt not in ("json", "npy"):
            problems.append(f"backends.{kind}.f0_format 只能是 json 或 npy，实际 {fmt!r}")

    # 重新组装成嵌套 dict
    nested: dict[str, Any] = {}
    for key, val in resolved.items():
        _flatten_into(nested, key, val)

    # 启动期硬约束：依赖、权重文件、核心不变量、TTS 音高禁令、SVC 外部 f0 契约
    from .config_constraints import validate_hard_constraints

    problems.extend(validate_hard_constraints(data, resolved, flat, base_dir))
    if problems:
        raise ConfigError(problems)
    return nested, []


def load_config(path: str | Path, overrides: dict[str, Any] | None = None,
                env: dict[str, str] | None = None, check_paths: bool = True,
                required_backends: tuple[str, ...] | None = None) -> Config:
    p = Path(path).expanduser().resolve()
    data = _load_yaml(p)
    _apply_env(data, dict(os.environ) if env is None else env)
    if overrides:
        _apply_overrides(data, overrides)
    nested, _ = validate_config(data, base_dir=p.parent, check_paths=check_paths,
                                required_backends=required_backends)
    work_dir = Path(str(nested.get("work_dir", "work")))
    if not work_dir.is_absolute():
        work_dir = p.parent / work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    return Config(nested, p, work_dir)


def config_summary(cfg: Config) -> str:
    lines = [f"config = {cfg.source}", f"work_dir = {cfg.work_dir}"]
    for kind in BACKEND_KINDS:
        b = cfg.get(f"backends.{kind}.backend")
        if b:
            lines.append(f"backend.{kind} = {b}")
    return "\n".join(lines)
