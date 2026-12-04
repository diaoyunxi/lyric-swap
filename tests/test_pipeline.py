from __future__ import annotations

import numpy as np
import soundfile as sf

from lyric_swap.p3_lyrics import apply_new_lyrics
from lyric_swap.p7_mix import mix_final
from lyric_swap.utils.schema import SlotFormatError
from tests.helpers import make_slots, tone


def test_new_lyric_count_mismatch_raises():
    slots = make_slots(4, line=1)
    try:
        apply_new_lyrics(slots, "1|三个字")
    except SlotFormatError as exc:
        assert "第 1 句" in str(exc) and "4" in str(exc)
    else:
        raise AssertionError("字数不等必须报错")


def test_apply_new_lyrics_keeps_melody():
    slots = make_slots(3, line=2)
    res = apply_new_lyrics(slots, "2|你好吗")
    assert res["changed_lines"] == [2]
    for old, new in zip(slots, res["slots_new"]):
        assert new["char"] in "你好吗"
        assert new["f0_hz"] == old["f0_hz"]
        assert new["start"] == old["start"]


def test_final_mix_length_and_sr(tmp_path):
    n = 44100 * 2
    voc = tone(220.0, 2.0, amp=0.2)
    instr = tone(110.0, 2.0, amp=0.25)
    mix, info = mix_final(voc, instr, 44100)
    assert len(mix) == n
    assert np.max(np.abs(mix)) < 1.0
    path = tmp_path / "final.wav"
    sf.write(path, mix, 44100, subtype="PCM_24")
    data, sr = sf.read(path)
    assert sr == 44100
    assert len(data) == n
    assert np.max(np.abs(data)) < 1.0
