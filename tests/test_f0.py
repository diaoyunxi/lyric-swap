from __future__ import annotations

import numpy as np

from lyric_swap.utils.f0 import (build_curve_from_slots, postprocess_f0,
                                 preview_signal)
from tests.helpers import make_slots


def test_octave_jump_and_hole():
    n = 120
    f0 = np.full(n, 220.0)
    conf = np.ones(n)
    f0[40:46] *= 2.0
    f0[60:63] = 0
    conf[60:63] = 0
    f0[80:90] = 0
    conf[80:90] = 0

    res = postprocess_f0(f0, conf, confidence_threshold=0.03, max_hole_s=0.05)
    out = res["f0_hz"]
    mask = (out[1:] > 0) & (out[:-1] > 0)
    ratios = out[1:][mask] / out[:-1][mask]
    assert np.max(np.abs(np.log2(ratios))) < 0.6
    assert res["vuv"][60:63].sum() == 3
    assert res["vuv"][80:90].sum() == 0
    assert res["suspect"][40:46].any()


def test_vibrato_merged_and_glide_kept():
    n = 100
    t = np.arange(n) * 0.01
    vib = 220.0 * 2 ** ((0.3 * np.sin(2 * np.pi * 6 * t)) / 12.0)
    glide = np.linspace(200.0, 300.0, n)

    r1 = postprocess_f0(vib, np.ones(n), max_hole_s=0.05)
    seg = r1["f0_hz"][r1["vuv"] > 0]
    assert np.std(seg) < 6.0
    assert any("vibrato_merged" == x["action"] for x in r1["notes"])

    r2 = postprocess_f0(glide, np.ones(n), max_hole_s=0.05)
    voiced = r2["f0_hz"][r2["vuv"] > 0]
    assert voiced[-1] > voiced[0] * 1.3


def test_curve_and_preview_shapes():
    slots = make_slots(3)
    curve = build_curve_from_slots(slots, 200)
    assert curve.shape == (200,)
    tone = preview_signal(slots, 44100)
    assert len(tone) > 0
    assert np.max(np.abs(tone)) <= 0.3
