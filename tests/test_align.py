from __future__ import annotations

import numpy as np

from qupai.p5_align import process_line
from qupai.p7_mix import replace_regions
from qupai.utils.align import boundary_error_ms, enforce_monotonic
from tests.helpers import make_slots, silence, tone


def test_monotonic_enforced():
    """倒退时整体平移、时长不变；不能把该字压成 10ms。"""
    items = [{"start": 1.0, "end": 1.2}, {"start": 1.1, "end": 1.3}]
    enforce_monotonic(items)
    assert items[1]["start"] >= items[0]["end"]
    assert abs((items[1]["end"] - items[1]["start"]) - 0.2) < 1e-6


def test_monotonic_keeps_continuous_boundaries_without_extra_gaps():
    """相邻字 start == 上一条 end 是合法连续边界，不该被无条件撑开。"""
    items = [{"start": 0.0, "end": 0.5}, {"start": 0.5, "end": 1.0},
             {"start": 1.0, "end": 1.5}]
    enforce_monotonic(items)
    assert [x["start"] for x in items] == [0.0, 0.5, 1.0]
    assert [x["end"] for x in items] == [0.5, 1.0, 1.5]


def test_monotonic_upper_bound_and_regions():
    """越界时按原时长比例重分配；regions 断言能拦住跑到活跃段外的字。"""
    from qupai.utils.log import QupaiError

    # 连锁倒退 + 歌曲总长不足：重新分配后仍严格单调且末字不越界
    items = [{"start": 0.0, "end": 0.4}, {"start": 0.3, "end": 0.8},
             {"start": 0.7, "end": 1.2}, {"start": 1.1, "end": 1.6}]
    corrections: list[dict] = []
    enforce_monotonic(items, upper_bound=1.3, corrections=corrections)
    assert all(items[i]["end"] <= items[i + 1]["start"] + 1e-6
               for i in range(len(items) - 1))
    assert items[-1]["end"] <= 1.3 + 1e-6
    assert corrections, "修正明细应可审计"

    # 落在活跃段外必须报「应以什么形式提供」，而不是静默接受
    bad = [{"start": 5.0, "end": 5.4}]
    try:
        enforce_monotonic(bad, regions=[(0.0, 3.0)])
    except QupaiError as exc:
        assert "char_timestamps" in (exc.hint or "")
    else:
        raise AssertionError("regions 断言未生效")


def test_aligned_boundaries_within_30ms():
    slots = make_slots(4, dur=0.3, f0=220.0)
    pieces = []
    for _ in slots:
        pieces.append(tone(220.0, 0.28))
        pieces.append(silence(0.02))
    tts = np.concatenate(pieces)
    char_ts = []
    pos = 0.0
    for _ in slots:
        char_ts.append({"char": "啊", "start": pos, "end": pos + 0.29})
        pos += 0.3
    buf, ratios = process_line(tts, char_ts, slots, 44100)
    errs = boundary_error_ms(buf, slots, 44100, search_ms=40)
    assert max(errs) < 30.0, f"boundary errors {errs}"
    assert all(0.8 <= r <= 1.25 for r in ratios)


def test_untouched_regions_bit_identical():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.05, 44100 * 3).astype(np.float32)
    new = base * 0.5
    regions = [(44100, 44100 * 2)]
    out = replace_regions(base, new, regions, 44100, fade_ms=20)
    assert np.array_equal(out[:44100], base[:44100])
    assert np.array_equal(out[44100 * 2:], base[44100 * 2:])
