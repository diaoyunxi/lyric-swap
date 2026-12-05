"""llama.cpp / llama-tts 作为 P4 TTS 后端的薄 wrapper（示范，不属于主链路）。

框架通过 CommandAdapter 调用本脚本，命令模板见 README「用 llama.cpp 当 TTS 后端」。

设计约束（与这个仓库的核心不变量一致）：
  - 一切可变输入都在运行时给：可执行文件名、权重路径、语言、可选参数全部走环境变量；
    本文件不含任何真实路径、模型名或仓库路径，也不把某个 llama.cpp 版本的参数名写死，
    参数名可用 LLAMA_TTS_ARG_* 覆盖，按你本地 `llama-tts --help` 核对后填。
  - 绝不接收 / 绝不传递任何音高、旋律、变调参数。TTS 只产新词干声，
    原曲 f0 在 P6/SVC 注入。这条是硬约束，wrapper 层也拦一道。
  - 只输出纯干声 WAV；框架会把它重采样到 44.1 kHz（模型原生 24 kHz 也没问题）。
  - 不写 char_json：让框架回退到 align adapter 再做一次字级对齐。

TODO（使用者按自己手上的 llama.cpp 构建核对）：
  1. 用 `llama-tts --help` 确认下面的默认参数名；不同版本增删过 TTS 相关选项。
  2. 若要把 duration_hint_s 换算成生成帧数上限，用 LLAMA_TTS_MS_PER_FRAME 填你那个模型
     每帧代表多少毫秒；该值随模型变化，文档明确说明不可通用，故不在此硬编码。
  3. 若你的构建用 llama-server 的 /tts 或 /v1/audio/speech 端点而非 llama-tts 二进制，
     把 _run() 换成 HTTP 请求即可，输入输出契约不变。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# 默认参数名来自 llama.cpp 主线 TTS 文档；可用 LLAMA_TTS_ARG_* 覆盖。
DEFAULT_ARGV = {
    "model": "-m",
    "mmproj": "-mm",
    "lang": "--tts-lang",
    "speaker": "--tts-speaker-file",
    "text": "-p",
    "output": "--output",
    "frames": "-n",
}

DEFAULT_LANG = "zh"

# wrapper 层也拦一次音高参数：即便有人往 EXTRA_ARGS 里塞，也不让它进 TTS。
PITCH_WORDS = ("pitch", "f0", "melody", "midi", "key_shift", "key-shift", "note", "tune")


def _arg_name(env: dict, logical: str) -> str:
    return str(env.get(f"LLAMA_TTS_ARG_{logical.upper()}", DEFAULT_ARGV[logical]))


def build_argv(inputs: dict, env: dict | None = None) -> list[str]:
    """纯函数：把框架给的输入 + 环境变量组装成一条 argv。便于无模型自检。"""
    env = dict(os.environ if env is None else env)
    required_env = ("LLAMA_TTS_MODEL", "LLAMA_TTS_MMPROJ")
    missing = [k for k in required_env if not env.get(k)]
    if missing:
        raise ValueError(
            f"缺环境变量：{', '.join(missing)}；应以 LLAMA_TTS_MODEL / LLAMA_TTS_MMPROJ "
            "提供本地 GGUF 权重路径（Base 模型的 gguf 与 mmproj 两个文件都要）"
        )
    missing_inputs = [k for k in ("text", "out_wav", "ref") if not inputs.get(k)]
    if missing_inputs:
        raise ValueError(f"wrapper 缺输入：{', '.join(missing_inputs)}；检查命令模板的占位符")

    argv: list[str] = [
        str(env.get("LLAMA_TTS_BIN", "llama-tts")),
        _arg_name(env, "model"), str(env["LLAMA_TTS_MODEL"]),
        _arg_name(env, "mmproj"), str(env["LLAMA_TTS_MMPROJ"]),
        _arg_name(env, "lang"), str(env.get("LLAMA_TTS_LANG", DEFAULT_LANG)),
        _arg_name(env, "speaker"), str(inputs["ref"]),
        _arg_name(env, "text"), str(inputs["text"]),
        _arg_name(env, "output"), str(inputs["out_wav"]),
    ]

    # 可选：把「本句槽位总长」换算成生成帧数上限，减少 P4 时长偏差重试。
    # 注意 -n 是上限而非精确控时；每帧毫秒数随模型变化，故必须由使用者提供。
    ms_raw = env.get("LLAMA_TTS_MS_PER_FRAME")
    if ms_raw and inputs.get("duration_hint_s") is not None:
        ms = float(ms_raw)
        if ms <= 0:
            raise ValueError("LLAMA_TTS_MS_PER_FRAME 必须是正数（每帧代表多少毫秒）")
        frames = max(1, int(round(float(inputs["duration_hint_s"]) * 1000.0 / ms)))
        argv += [_arg_name(env, "frames"), str(frames)]

    extra_raw = env.get("LLAMA_TTS_EXTRA_ARGS", "[]")
    try:
        extra = json.loads(extra_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLAMA_TTS_EXTRA_ARGS 不是合法 JSON 数组：{exc}") from exc
    if not isinstance(extra, list):
        raise ValueError("LLAMA_TTS_EXTRA_ARGS 必须是 JSON 数组，如 [\"--temp\", \"0.9\"]")
    for tok in extra:
        low = str(tok).lower()
        if any(w in low for w in PITCH_WORDS):
            raise ValueError(
                f"拒绝音高/旋律参数 {tok!r}；TTS 阶段不得设置 pitch/f0/melody/midi，"
                "原曲旋律只能在 P6/SVC 通过外部 f0 曲线注入"
            )
    argv += [str(t) for t in extra]
    return argv


def _run(argv: list[str]) -> int:
    # TODO：若本地用 llama-server 而非 llama-tts，把这里换成 HTTP 请求，
    # 响应里的音频字节写到 --out-wav 指定的路径即可。
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.stdout.strip():
        print(proc.stdout.strip()[-2000:], flush=True)
    if proc.returncode != 0:
        # 原样透传上游 stderr；CommandAdapter 会再打印一次并附上检查提示。
        print(proc.stderr, file=sys.stderr, flush=True)
        print(f"llama-tts 执行失败（退出码 {proc.returncode}）", file=sys.stderr)
        return proc.returncode or 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="lyric-swap P4 → llama.cpp/llama-tts 适配层")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out-wav", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--duration-hint-s", dest="duration_hint_s", type=float, default=None)
    ap.add_argument("--line-id", dest="line_id", default=None)
    ap.add_argument("--model-dir", dest="model_dir", default=None)
    ap.add_argument("--char-json", dest="char_json", default=None)
    ap.add_argument("--attempt", default=None)
    a = ap.parse_args(argv)

    inputs = {
        "text": a.text, "out_wav": a.out_wav, "ref": a.ref,
        "duration_hint_s": a.duration_hint_s, "line_id": a.line_id,
        "model_dir": a.model_dir, "char_json": a.char_json, "attempt": a.attempt,
    }
    try:
        cmd = build_argv(inputs)
    except ValueError as exc:
        print(f"wrapper 配置错误：{exc}", file=sys.stderr)
        return 2
    rc = _run(cmd)
    if rc != 0:
        return rc

    out = Path(a.out_wav)
    if not out.exists() or out.stat().st_size == 0:
        print(
            f"llama-tts 退出码为 0，但没有写出有效 WAV：{out}；"
            "检查 --output 参数名是否与本地版本一致（可用 LLAMA_TTS_ARG_OUTPUT 覆盖）",
            file=sys.stderr,
        )
        return 1

    # 故意不写 char_json：字级时间戳交给框架的 align adapter 回退处理。
    # 若你的 TTS 能给出字级时间戳，可在此写 {"chars": [...]} 到 a.char_json。
    return 0


if __name__ == "__main__":
    sys.exit(main())
