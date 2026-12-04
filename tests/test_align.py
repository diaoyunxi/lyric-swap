from __future__ import annotations

import numpy as np

from lyric_swap.p5_align import process_line
from lyric_swap.p7_mix import replace_regions
from lyric_swap.utils.align import boundary_error_ms, enforce_monotonic
from tests.helpers import make_slots, silence, tone


def test_monotonic_enforced():
    items = [{"start": 1.0, "end": 1.2}, {"start": 1.1, "end": 1.3}]
    enforce_monotonic(items)
    assert items[1]["start"] >= items[0]["end"]
    assert items[1]["start"] > items[1]["end"] - 0.1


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
