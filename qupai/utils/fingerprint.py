"""断点续跑的输入指纹：回答「work/ 里这份产物是不是当前配置跑出来的」。

A 组修了「产物自身是否合法」，B 组修了「时间轴来源是否与配置一致」，
但两者都只看本阶段产物：改了 input.new_lyrics / params.p6.mix_ratio 之后
`all --skip` 仍会全盘复用旧产物，用户以为新配置生效了，其实是拿旧结果冒充。

指纹 = 该阶段真正依赖的「配置子集 + 外部输入文件内容 + 上游产物文件内容」的
SHA256。白名单按阶段声明，避免 log_level / work_dir 这类无关键变化触发全链路重跑。
不依赖 mtime（复制/解包会变），只读内容，可复现。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

# 每个阶段：config=依赖的配置键/前缀；external=config 里声明的输入文件；
# upstream=work_dir 里的上游产物。三者都按内容算 hash。
STAGE_DEPS: dict[str, dict[str, tuple[str, ...]]] = {
    "p1": {
        "config": ("sr", "input.model_dir", "input.weights",
                   "backends.separate", "backends.dereverb", "params.p1"),
        "external": ("input.song",),
        "upstream": (),
    },
    "p2": {
        "config": ("sr", "backends.align", "backends.f0",
                   "params.f0", "params.p2"),
        "external": ("input.lyrics", "input.vocal_regions", "input.char_timestamps"),
        "upstream": ("vocals_dry.wav", "vocals.wav"),
    },
    "p3": {
        "config": ("params.p3",),
        "external": ("input.new_lyrics",),
        "upstream": ("slots.json",),
    },
    "p4": {
        "config": ("sr", "input.model_dir", "backends.tts", "params.p4"),
        "external": ("input.reference_voice",),
        "upstream": ("slots_new.json", "changed_lines.json", "vocals.wav"),
    },
    "p5": {
        "config": ("sr", "params.p5"),
        "external": (),
        "upstream": ("tts_dry.wav", "tts_manifest.json",
                     "slots_new.json", "changed_lines.json", "vocals.wav"),
    },
    "tui": {
        "config": ("params.tui",),
        "external": (),
        "upstream": ("aligned_dry.p5.wav", "slots_new.json", "changed_lines.json"),
    },
    "p6": {
        "config": ("sr", "input.model_dir", "backends.svc", "params.p6"),
        "external": ("input.reference_voice",),
        "upstream": ("aligned_dry.wav", "slots_new.json",
                     "changed_lines.json", "vocals.wav"),
    },
    "p7": {
        "config": ("sr", "backends.reverb", "params.p7"),
        "external": (),
        "upstream": ("vocals_new.wav", "vocals.wav", "instrumental.wav",
                     "slots_new.json", "changed_lines.json"),
    },
    "lyric-edit": {
        "config": ("sr", "backends.lyric_edit", "backends.reverb",
                   "params.lyric_edit", "params.p7"),
        "external": ("input.song", "input.lyrics", "input.new_lyrics",
                     "input.reference_voice", "input.instrumental", "input.vocals"),
        "upstream": (),
    },
}


def _norm(obj: Any) -> str:
    """规范化为稳定字符串：dict 排序、Path/数值统一转文本。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str,
                      separators=(",", ":"))


def _file_hash(path: Path) -> str:
    """文件内容 SHA256；不存在/不可读时返回带标记的伪值（仍参与指纹）。"""
    try:
        if not path.is_file():
            return f"missing:{path.name}"
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as exc:
        return f"unreadable:{path.name}:{type(exc).__name__}"


def _config_subset(cfg: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in keys:
        out[key] = cfg.get(key)
    return out


def _external_path(cfg: Any, key: str) -> Path | None:
    raw = cfg.get(key)
    if not raw:
        return None
    p = Path(str(raw))
    if not p.is_absolute():
        # load_config 已把 input.* 解析成绝对路径；这里兜底支持手工构造的 cfg
        source = getattr(cfg, "source", None)
        if source is not None:
            p = Path(source).parent / p
    return p


def stage_fingerprint(stage: str, cfg: Any, work: str | Path) -> str:
    """计算某阶段「本次运行所依赖的输入」指纹。"""
    deps = STAGE_DEPS.get(stage, {"config": (), "external": (), "upstream": ()})
    payload: dict[str, Any] = {"stage": stage, "config": {}, "files": {}}

    payload["config"] = _config_subset(cfg, deps["config"])
    for key in deps["external"]:
        p = _external_path(cfg, key)
        payload["files"][f"external:{key}"] = (
            {"path": str(p), "sha256": _file_hash(p)} if p else None)
    w = Path(work)
    for name in deps["upstream"]:
        payload["files"][f"upstream:{name}"] = _file_hash(w / name)

    return hashlib.sha256(_norm(payload).encode("utf-8")).hexdigest()


def config_fingerprint(cfg: Any) -> str:
    """整份配置里「会影响产物」的子集指纹，用于 doctor 审计 work 归属。"""
    keys = sorted({k for d in STAGE_DEPS.values() for k in d["config"]})
    return hashlib.sha256(_norm(_config_subset(cfg, keys)).encode("utf-8")).hexdigest()
