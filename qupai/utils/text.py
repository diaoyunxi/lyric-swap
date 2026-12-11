"""歌词解析、音节切分与拼音。"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .log import QupaiError

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN = re.compile(r"[A-Za-z]")
_INLINE_PINYIN = re.compile(r"^(.)[\(\[（]([A-Za-z]+[1-5]?)[\)\]）]")


def is_cjk(ch: str) -> bool:
    return bool(_CJK.match(ch))


def strip_punct(text: str) -> str:
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("Z") or ch.isspace():
            continue
        out.append(ch)
    return "".join(out)


def pinyin_of(ch: str, overrides: dict[str, str] | None = None) -> str:
    if overrides and ch in overrides:
        return str(overrides[ch])
    try:
        from pypinyin import lazy_pinyin  # type: ignore

        py = lazy_pinyin(ch, style=0)
        return py[0] if py else ""
    except Exception:
        return ""


def tokenize(text: str, overrides: dict[str, str] | None = None) -> list[dict[str, str]]:
    """把一行歌词切成「一字一槽」的 token。只接受中文；其余语言明确拒绝。"""
    text = text.strip()
    tokens: list[dict[str, str]] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace() or unicodedata.category(ch).startswith(("P", "Z")):
            i += 1
            continue
        # 支持 字(ni3) / 字[ni3] 形式的内联拼音纠正
        m = _INLINE_PINYIN.match(text[i:])
        if m:
            # 内联拼音是用户显式纠正，P3 必须用它覆盖槽位原拼音
            tokens.append({"char": m.group(1), "pinyin": m.group(2),
                           "pinyin_explicit": True})
            i += len(m.group(0))
            continue
        if _CJK.match(ch):
            # pinyin_of 命中全局 overrides 也算「显式」；否则只是自动猜测，
            # P3 不应拿它覆盖 slots.json 里人工修过的 pinyin。
            explicit = bool(overrides and ch in overrides)
            tokens.append({"char": ch, "pinyin": pinyin_of(ch, overrides),
                           "pinyin_explicit": explicit})
            i += 1
            continue
        if _LATIN.match(ch):
            raise QupaiError(
                f"歌词包含拉丁字符 {ch!r}：{text}",
                hint="本工具只做中文一字一槽对齐；跨语言/整段外语请运行 `qupai --config <cfg> lyric-edit` 走歌词编辑旁路",
            )
        if ch.isdigit():
            raise QupaiError(
                f"歌词包含数字 {ch!r}：{text}",
                hint="数字无法确定音节槽位；请写成中文读法，或运行 `qupai --config <cfg> lyric-edit`",
            )
        raise QupaiError(
            f"歌词包含不支持的字符 {ch!r}（U+{ord(ch):04X}）：{text}",
            hint="只支持中文汉字与标点；其他文字请运行 `qupai --config <cfg> lyric-edit`",
        )
    return tokens


def parse_lyrics(text: str, overrides: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """解析 `<句id>|<词>` 或每行一句。返回 [{line, text, tokens}]。"""
    lines: list[dict[str, Any]] = []
    used: set[int] = set()
    auto = 1
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            head, _, body = line.partition("|")
            head = head.strip()
            if not head.isdigit():
                raise QupaiError(
                    f"歌词行格式错误：{raw!r}",
                    hint="句 id 必须是整数，格式为 `<句id>|<词>`",
                )
            lid = int(head)
            body = body.strip()
        else:
            lid = auto
            body = line
        if lid in used:
            raise QupaiError(f"句 id 重复：{lid}", hint="每句 id 必须唯一")
        toks = tokenize(body, overrides)
        if not toks:
            continue
        used.add(lid)
        auto = max(auto, lid) + 1
        lines.append({"line": lid, "text": body, "tokens": toks})
    if not lines:
        raise QupaiError("歌词为空", hint="检查歌词文件路径与内容")
    return lines
