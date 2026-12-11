"""字级对齐、DTW 锁时与边界误差度量。"""
from __future__ import annotations

import math

import numpy as np

from .audio import find_low_energy_point, rms_envelope, to_mono
from .log import QupaiError, get_logger

logger = get_logger("align")


def energy_align_chars(audio: np.ndarray, chars: list[str], sr: int,
                       hop_s: float = 0.01) -> list[dict]:
    """无模型兜底：按能量分布把字符均分到有声区间，边界吸附到低能量点。

    仅作为对齐 adapter 缺失/失败时的粗略回退，精度远低于强制对齐模型。
    """
    x = to_mono(audio)
    if not chars:
        return []
    env = rms_envelope(x, sr, hop_s)
    if env.size == 0:
        return [{"char": c, "start": 0.0, "end": 0.0} for c in chars]
    thr = max(float(np.percentile(env, 20)) * 0.5, 1e-6)
    voiced = np.where(env > thr)[0]
    if voiced.size == 0:
        total = len(x) / sr
        step = total / len(chars)
        return [{"char": c, "start": round(i * step, 4), "end": round((i + 1) * step, 4)}
                for i, c in enumerate(chars)]
    v0 = int(voiced[0]) * hop_s
    v1 = (int(voiced[-1]) + 1) * hop_s
    step = max((v1 - v0) / len(chars), 0.06)
    out = []
    for i, c in enumerate(chars):
        if i < len(chars) - 1:
            s = v0 + i * step
            e = v0 + (i + 1) * step
        else:
            s = v0 + i * step
            e = max(v1, s + 0.06)
        s_samp = find_low_energy_point(x, int(round(s * sr)), sr, search_ms=15)
        e_samp = find_low_energy_point(x, int(round(e * sr)), sr, search_ms=15)
        start = s_samp / sr
        end = max(e_samp / sr, start + 0.05)
        out.append({"char": c, "start": round(start, 4), "end": round(end, 4)})
    return out


def detect_vocal_regions(audio: np.ndarray, sr: int, hop_s: float = 0.01,
                         percentile: float = 35.0,
                         min_region_s: float = 0.4,
                         max_gap_s: float = 0.35) -> list[tuple[float, float]]:
    """通用静音感知的人声活跃段检测（纯 DSP，不依赖权重，不针对具体歌曲）。

    双阈值 + 形态学：高阈值找可靠有声帧，低阈值向两侧扩展边界；
    合并短于 max_gap_s 的空洞，丢弃短于 min_region_s 的碎段。
    返回绝对秒 [(start, end), ...]，单调递增。前奏/间奏/尾奏的长静音
    因此不会进入字时间轴——这是「均分到全曲」错位的根因。
    """
    x = to_mono(audio)
    env = rms_envelope(x, sr, hop_s)
    n = int(env.size)
    if n == 0:
        return []
    pk = float(np.max(env))
    if pk <= 1e-9:
        return []
    p = float(np.clip(percentile, 1.0, 99.0))
    lo = max(float(np.percentile(env, p)), pk * 1e-4, 1e-7)
    hi = max(float(np.percentile(env, min(100.0, p + 30.0))), lo * 1.8)
    core = env >= hi
    wide = env >= lo
    active = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not core[i]:
            i += 1
            continue
        j = i
        while j < n and core[j]:
            j += 1
        a, b = i, j
        while a > 0 and wide[a - 1]:
            a -= 1
        while b < n and wide[b]:
            b += 1
        active[a:b] = True
        i = j
    gap_frames = max(0, int(round(max_gap_s / hop_s)))
    if gap_frames:
        i = 0
        while i < n:
            if active[i]:
                i += 1
                continue
            j = i
            while j < n and not active[j]:
                j += 1
            if j - i <= gap_frames and i > 0 and j < n:
                active[i:j] = True
            i = j
    regions: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        if (j - i) * hop_s >= min_region_s:
            regions.append((float(i * hop_s), float(j * hop_s)))
        i = j
    if not regions:
        # 退化：整条静音/极平坦信号时仍给出一段，避免上游把字塞到 0 秒
        nz = np.where(env > lo)[0]
        if nz.size:
            return [(float(nz[0] * hop_s), float((nz[-1] + 1) * hop_s))]
        return [(0.0, float(n * hop_s))]
    return regions


def _region_edges_energy(x: np.ndarray, sr: int, a: float, b: float, k: int,
                         hop_s: float, alpha: float,
                         min_ratio: float, max_ratio: float) -> list[float]:
    """段内非均匀字边界：按「时间 + 能量」混合密度分配，再钳制时长范围。

    真实演唱里拖长音往往能量衰减、快字连唱能量高，所以密度用
    w(t) = alpha + (1-alpha)*env(t)：能量高处字更密（短），衰减的长音处
    字更疏（长）。边界吸附低能量点，最后把每字时长钳制到段均值的
    [min_ratio, max_ratio] 倍并重新归一化，保证总和守恒、严格单调。
    """
    i0, i1 = int(round(a * sr)), int(round(b * sr))
    seg = x[i0:i1]
    if k <= 1 or seg.size < 32:
        return [a, b]
    env = rms_envelope(seg, sr, hop_s)
    if env.size < 4:
        return [a + (b - a) * j / k for j in range(k + 1)]
    # 平滑，避免逐帧毛刺把字长切碎
    win = min(9, max(3, int(round(0.05 / hop_s)) | 1))
    if win > 1:
        ker = np.ones(win) / win
        env = np.convolve(env, ker, mode="same")
    peak = float(np.max(env)) + 1e-12
    w = alpha + (1.0 - alpha) * (env / peak)
    score = np.cumsum(w)
    total = float(score[-1])
    if total <= 0:
        return [a + (b - a) * j / k for j in range(k + 1)]
    edges = [a]
    for j in range(1, k):
        u = total * j / k
        idx = int(np.searchsorted(score, u))
        edges.append(a + min(idx * hop_s, b - a))
    edges.append(b)

    # 钳制极端字长：先 clip 时长，再按比例缩放回总长，保持边界数不变
    d = np.diff(np.asarray(edges, dtype=np.float64))
    mean = float(np.mean(d))
    d = np.clip(d, mean * min_ratio, mean * max_ratio)
    d = d * ((b - a) / float(np.sum(d)))
    edges = [a] + [a + float(np.sum(d[:i + 1])) for i in range(k - 1)] + [b]
    return edges


def align_chars_in_regions(audio: np.ndarray, chars: list[str], sr: int,
                           regions: list[tuple[float, float]],
                           hop_s: float = 0.01,
                           search_ms: float = 15.0,
                           mode: str = "energy",
                           energy_alpha: float = 0.35,
                           min_ratio: float = 0.45,
                           max_ratio: float = 2.2) -> list[dict]:
    """把字分配到人声活跃段内，段间静音不占用字时间。

    按各段时长比例把「整数个」字分配给每段，每个字完整落在单一段内
    （跨段边界的字会 start 在段 A 末尾、end 在段 B 开头，中间长静音被
    跳过，槽位被压成几十毫秒，P5 伸缩比会直接爆表）。

    mode:
      energy  —— 段内按「时间 + 能量」密度非均匀分配（默认）。字长不再全相等，
                 更贴近拖长音 / 快字 / 气口，但仍是**无权重猜测**；
      uniform —— 段内等分（旧行为，保留做 A/B）。
    精确字长应由对齐 adapter 给出，或用 input.char_timestamps 在运行时注入。
    """
    x = to_mono(audio)
    if not chars:
        return []
    valid = [(float(a), float(b)) for a, b in regions if float(b) > float(a)]
    if not valid:
        return energy_align_chars(audio, chars, sr, hop_s)
    durs = [b - a for a, b in valid]
    total = sum(durs)
    if total <= 0:
        return energy_align_chars(audio, chars, sr, hop_s)

    # 最大余数法：按段长比例分配字数，保证总数严格等于 len(chars)
    raw = [len(chars) * d / total for d in durs]
    counts = [int(np.floor(r)) for r in raw]
    remain = len(chars) - sum(counts)
    if remain > 0:
        order = np.argsort([r - c for r, c in zip(raw, counts)])[::-1]
        for i in order[:remain]:
            counts[int(i)] += 1

    out: list[dict] = []
    ci = 0
    for (a, b), k in zip(valid, counts):
        if k <= 0 or ci >= len(chars):
            continue
        if mode == "energy":
            edges = _region_edges_energy(x, sr, a, b, k, hop_s,
                                         float(np.clip(energy_alpha, 0.0, 1.0)),
                                         min_ratio, max_ratio)
        else:
            edges = [a + (b - a) * j / k for j in range(k + 1)]
        lo_s, hi_s = int(round(a * sr)), int(round(b * sr))
        for j in range(k):
            if ci >= len(chars):
                break
            s_samp = find_low_energy_point(x, int(round(edges[j] * sr)), sr,
                                           search_ms=search_ms)
            e_samp = find_low_energy_point(x, int(round(edges[j + 1] * sr)), sr,
                                           search_ms=search_ms)
            # 切口不得越出本活跃段，也不得越过相邻字边界
            s_samp = int(np.clip(s_samp, lo_s, max(lo_s, hi_s - 1)))
            e_samp = int(np.clip(e_samp, lo_s, hi_s))
            start = s_samp / sr
            end = min(max(e_samp / sr, start + 0.05), b)
            if end <= start:
                end = min(start + 0.05, b)
            out.append({"char": chars[ci], "start": round(start, 4),
                        "end": round(end, 4)})
            ci += 1
    return out


def load_char_timestamps_override(cfg, n_chars: int,
                                  song_duration_s: float) -> list[dict] | None:
    """运行时注入精确逐字时间戳（接强制对齐 / 人工标注的正解入口）。

    支持：
      [[start,end], ...]
      {"chars": [{"char": "...", "start": 1.2, "end": 1.6}, ...]}
      {"spans": [[start,end], ...]}
    单位绝对秒，不用 LRC / 帧号 / 小节。数量必须等于原歌词字数；
    不填返回 None（走自动 VAD）。任何格式错误都给「应以什么形式提供」。
    """
    import json
    from pathlib import Path

    from .log import QupaiError

    raw = cfg.get("input.char_timestamps")
    if not raw:
        return None
    p = Path(str(raw))
    if not p.is_absolute():
        p = cfg.source.parent / p
    if not p.is_file():
        raise QupaiError(
            f"input.char_timestamps 指向的文件不存在：{p}",
            hint="应以 JSON 文件提供逐字绝对秒时间戳，例如 "
                 "[[24.10, 24.65], [24.65, 25.20], ...]；或删除该键走自动 VAD",
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QupaiError(f"input.char_timestamps 不是合法 JSON：{exc}",
                         hint="应为 [[start,end], ...] 或 {\"chars\": [{\"start\":..,\"end\":..}, ...]}") from exc
    if isinstance(data, dict):
        items = data.get("chars") or data.get("spans")
    else:
        items = data
    if not isinstance(items, list):
        raise QupaiError("input.char_timestamps 必须是逐字区间数组",
                         hint="应为 [[start,end], ...]，长度等于原歌词字数，单位绝对秒")
    if len(items) != n_chars:
        raise QupaiError(
            f"input.char_timestamps 有 {len(items)} 条，原歌词有 {n_chars} 个字",
            hint="数量必须严格相等（一字一槽）；不要自动截断/补字，"
                 "字数不等请用 `qupai --config <cfg> lyric-edit` 旁路",
        )
    out: list[dict] = []
    for i, it in enumerate(items):
        if isinstance(it, dict):
            a, b, ch = it.get("start"), it.get("end"), it.get("char", "")
        elif isinstance(it, (list, tuple)) and len(it) == 2:
            a, b, ch = it[0], it[1], ""
        else:
            raise QupaiError(f"input.char_timestamps[{i}] 格式错误：{it!r}",
                             hint="应为 [start,end] 或 {\"start\":..,\"end\":..}，单位绝对秒")
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError) as exc:
            raise QupaiError(f"input.char_timestamps[{i}] 含非数值：{it!r}",
                             hint="区间端点必须是绝对秒（数值）") from exc
        if not (0.0 <= a < b <= song_duration_s + 0.5):
            raise QupaiError(
                f"input.char_timestamps[{i}] = [{a}, {b}] 非法（歌曲时长 {song_duration_s:.2f}s）",
                hint="应满足 0 <= start < end <= 歌曲时长；单位绝对秒",
            )
        if out and a < out[-1]["end"] - 1e-9:
            raise QupaiError(f"input.char_timestamps[{i}] 与前一区间倒退/重叠",
                             hint="逐字区间必须按时间单调递增，一字一槽")
        out.append({"char": str(ch), "start": round(a, 4), "end": round(b, 4)})
    return out


def load_vocal_regions_override(cfg, song_duration_s: float) -> list[tuple[float, float]] | None:
    """运行时覆盖自动 VAD：读 input.vocal_regions 指向的 JSON（绝对秒）。

    支持 [[start,end], ...] 或 {"regions": [[start,end], ...]}；
    不填返回 None（走自动 VAD）。任何格式错误都给出「应以什么形式提供」。
    """
    import json
    from pathlib import Path

    from .log import QupaiError

    raw = cfg.get("input.vocal_regions")
    if not raw:
        return None
    p = Path(str(raw))
    if not p.is_absolute():
        p = cfg.source.parent / p
    if not p.is_file():
        raise QupaiError(
            f"input.vocal_regions 指向的文件不存在：{p}",
            hint="应以 JSON 文件提供绝对秒区间，例如 [[24.0, 48.5], [62.0, 90.0]]；"
                 "或删除该键让程序自动做静音感知 VAD",
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QupaiError(f"input.vocal_regions 不是合法 JSON：{exc}",
                         hint="应为 [[start,end], ...] 或 {\"regions\": [[start,end], ...]}，单位绝对秒") from exc
    items = data.get("regions") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise QupaiError("input.vocal_regions 必须是区间数组",
                         hint="应为 [[start,end], ...]，每项两个数值，单位绝对秒")
    out: list[tuple[float, float]] = []
    for i, it in enumerate(items):
        if not isinstance(it, (list, tuple)) or len(it) != 2:
            raise QupaiError(f"input.vocal_regions[{i}] 必须是 [start, end] 两个数值",
                             hint="示例：[[24.0, 48.5], [62.0, 90.0]]")
        try:
            a, b = float(it[0]), float(it[1])
        except (TypeError, ValueError) as exc:
            raise QupaiError(f"input.vocal_regions[{i}] 含非数值：{it!r}",
                             hint="区间端点必须是绝对秒（数值）") from exc
        if not (0.0 <= a < b <= song_duration_s + 0.5):
            raise QupaiError(
                f"input.vocal_regions[{i}] = [{a}, {b}] 非法（歌曲时长 {song_duration_s:.2f}s）",
                hint="应满足 0 <= start < end <= 歌曲时长；单位绝对秒，不用 LRC/帧号/小节",
            )
        if out and a < out[-1][1]:
            raise QupaiError(f"input.vocal_regions[{i}] 与前一区间重叠/倒退",
                             hint="区间必须按时间单调递增且不重叠")
        out.append((a, b))
    if not out:
        raise QupaiError("input.vocal_regions 为空",
                         hint="至少给一个 [start,end] 区间，或删除该键走自动 VAD")
    return out


def enforce_monotonic(items: list[dict], gap: float = 0.01, *,
                      upper_bound: float | None = None,
                      regions: list[tuple[float, float]] | None = None,
                      min_duration_s: float | None = None,
                      corrections: list[dict] | None = None) -> list[dict]:
    """强制时间戳单调递增，同时保持每字时长、不越出歌曲/活跃段。

    旧实现把倒退的 start 推到 prev_end+gap 却保留原 end，会把该字压成
    10ms 并连锁把后面所有字挤到歌曲之外。这里改为：

      1. 倒退时**整体平移该字**（start 与 end 同时后移，时长不变）；
      2. 若结果越过 upper_bound，把全部区间按原时长比例重分配到
         [first_start, upper_bound]，保留 gap 间隔，保证总量守恒；
      3. 给了 regions 时，断言每个字完整落在某个活跃段内，否则抛清晰异常；
      4. 修正明细写进 corrections（out 参数），供 P2 落盘审计。

    regions 只应用于「自动猜测」的时间轴；精确注入的标注是权威数据，
    不应被 VAD 结果反向约束（调用方传 None 即可）。
    """
    if not items:
        return items
    n = len(items)
    min_dur = float(min_duration_s) if min_duration_s is not None else gap
    min_dur = max(min_dur, 1e-4)
    orig = [(float(it["start"]), float(it["end"])) for it in items]
    durs = [max(min_dur, e - s) for s, e in orig]

    first_start = orig[0][0]
    starts: list[float] = []
    ends: list[float] = []
    cursor = first_start
    for i, (s, _e) in enumerate(orig):
        if i == 0:
            st = s
        elif s < cursor - 1e-9:
            # 只有真正倒退/重叠才推到 cursor+gap；相邻字 start == 上一条 end
            # 是合法的连续边界，不能无条件塞 0.01s 间隙把末尾撑出活跃段
            st = cursor + gap
        else:
            st = s
        en = st + durs[i]
        starts.append(st)
        ends.append(en)
        cursor = en

    # 越过上界：整体重分配，保持单调与相对时长比例
    if upper_bound is not None and ends[-1] > upper_bound + 1e-9:
        free = upper_bound - first_start - gap * (n - 1)
        if free <= n * min_dur * 0.5:
            raise QupaiError(
                f"槽位总时长超过可用时间：{n} 字 / 可用 {free:.3f}s / 上界 {upper_bound:.3f}s",
                hint="检查对齐结果与歌曲时长是否匹配；必要时用 input.char_timestamps 注入标注",
            )
        total = sum(durs)
        scaled = [max(min_dur * 0.5, free * d / total) for d in durs]
        k = free / sum(scaled)
        scaled = [d * k for d in scaled]
        cursor = first_start
        for i, d in enumerate(scaled):
            starts[i] = cursor
            ends[i] = cursor + d
            cursor = ends[i] + gap
        if corrections is not None:
            corrections.append({"action": "rescale_to_upper_bound",
                                "from_end": round(orig[-1][1], 4),
                                "upper_bound": round(upper_bound, 4),
                                "chars": n})

    for i, (it, st, en) in enumerate(zip(items, starts, ends)):
        if corrections is not None and (abs(st - orig[i][0]) > 1e-6
                                        or abs(en - orig[i][1]) > 1e-6):
            corrections.append({"idx": i, "from": [round(orig[i][0], 4), round(orig[i][1], 4)],
                                "to": [round(st, 4), round(en, 4)],
                                "action": "shift" if abs((en - st) - (orig[i][1] - orig[i][0])) < 1e-6
                                else "rescale"})
        it["start"] = round(st, 4)
        it["end"] = round(en, 4)

    if regions:
        tol = 0.02
        for i, (st, en) in enumerate(zip(starts, ends)):
            if not any(st >= a - tol and en <= b + tol for a, b in regions):
                raise QupaiError(
                    f"槽位 idx={i} [{st:.3f}, {en:.3f}] 未完整落在任何活跃段内",
                    hint="检查 input.vocal_regions / 自动 VAD 阈值；或改用 "
                         "input.char_timestamps 注入精确标注后重跑 P2",
                )
    return items


def detect_char_boundaries(audio: np.ndarray, slots: list[dict], sr: int,
                           search_ms: float = 40.0) -> list[float]:
    """在给定槽位边界附近找真实能量切点，返回每个槽位的实际起点。"""
    x = to_mono(audio)
    out = []
    for s in slots:
        center = int(round(float(s["start"]) * sr))
        idx = find_low_energy_point(x, center, sr, search_ms=search_ms)
        out.append(idx / sr)
    return out


def boundary_error_ms(audio: np.ndarray, slots: list[dict], sr: int,
                      search_ms: float = 40.0) -> list[float]:
    """检测到的字边界与 slots 声明边界的误差（毫秒，绝对值）。"""
    detected = detect_char_boundaries(audio, slots, sr, search_ms)
    return [abs(d - float(s["start"])) * 1000.0 for d, s in zip(detected, slots)]


def measure_onset_offsets(audio: np.ndarray, slots: list[dict], sr: int,
                          search_ms: float = 45.0) -> list[dict]:
    """对**成品音频**逐字测「起音跃变」，返回可落盘的审计记录。

    不用「窗口内找能量最低点」：句首字左侧是静音、中间字两侧都有声，
    低能量点会直接落到搜索半径边缘，误差被半径主导（旧实现的漏洞）。

    这里只在**左右能量有明显落差**时判定为可测（measurable=True）：
      left  = 名义起点前 5ms 以上，right = 名义起点后 5ms 以上
      el < 0.55 * er 且 er > 0  → 存在起音跃变，取包络首次越过中值的位置
    连续有声/恒定音量/全静音的槽位判为不可测，**不把名义值当实测值**。
    调用方必须对不可测情况明确告警，不得静默当作通过。
    """
    x = to_mono(audio)
    rad = max(1, int(round(search_ms * sr / 1000.0)))
    win = max(16, int(round(0.005 * sr)))  # 5ms 滑动窗
    out: list[dict] = []
    for s in slots:
        nominal = float(s["start"])
        c = int(round(nominal * sr))
        lo, hi = max(0, c - rad), min(len(x), c + rad)
        seg = x[lo:hi]
        rec: dict = {
            "idx": s.get("idx"),
            "expected_start": round(nominal, 6),
            "realized_start": None,
            "onset_error_ms": None,
            "onset_measurable": False,
            "method": "energy_rise",
        }
        if seg.size >= 4 * win:
            mid = max(win, min(c - lo, len(seg) - win))
            left = seg[:max(0, mid - win)]
            right = seg[min(len(seg), mid + win):]
            if left.size and right.size:
                el = float(np.sqrt(np.mean(left ** 2)))
                er = float(np.sqrt(np.mean(right ** 2)))
                if er > 1e-5 and el < 0.55 * er:
                    thr = el + 0.5 * (er - el)
                    env = np.sqrt(np.convolve(seg ** 2, np.ones(win) / win, mode="same"))
                    k = int(np.argmax(env >= thr))
                    if 0 <= k < len(env):
                        t = (lo + k) / sr
                        rec["realized_start"] = round(t, 6)
                        rec["onset_error_ms"] = round(abs(t - nominal) * 1000.0, 3)
                        rec["onset_measurable"] = True
        out.append(rec)
    return out


def validate_tts_char_timestamps(chars: list[dict], n_slots: int, line_id: int,
                                 source: str = "TTS adapter") -> None:
    """交叉校验：字级时间戳必须能一一对应到槽位。

    这是确定性的契约校验（不依赖听感启发式）：数量相等、严格单调、
    每字非空、整句首尾覆盖。P4 在写 manifest 前用它拦住上游脏数据，
    P5 在切字前再校验一次；source 标出这堆时间戳来自 TTS 还是对齐回退。
    """
    if not isinstance(chars, list) or len(chars) != n_slots:
        raise QupaiError(
            f"第 {line_id} 句 {source} 字级时间戳 "
            f"{len(chars) if isinstance(chars, list) else '非数组'} 条，槽位 {n_slots} 个",
            hint=f"检查 {source} 是否按输入文本逐字返回 {{char,start,end}}；必要时重跑 P4",
        )
    prev = -1.0
    for i, c in enumerate(chars):
        try:
            a, b = float(c["start"]), float(c["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise QupaiError(
                f"第 {line_id} 句 {source} 字级时间戳[{i}] 缺 start/end 或非数值",
                hint=f"应由 {source} 提供绝对秒数值（相对该句 TTS 音频）",
            ) from exc
        if not (0.0 <= a < b):
            raise QupaiError(
                f"第 {line_id} 句 {source} 字级时间戳[{i}] = [{a}, {b}] 非法",
                hint="每字必须 start < end 且 >= 0；单位绝对秒",
            )
        if a < prev - 1e-9:
            raise QupaiError(
                f"第 {line_id} 句 {source} 字级时间戳[{i}] 与前一字倒退/重叠",
                hint="字级时间戳必须按时间单调递增，一字一槽",
            )
        prev = b


def _dtw(cost: np.ndarray, band: int) -> list[tuple[int, int]]:
    """带 Sakoe-Chiba 约束的 DTW，返回路径。"""
    n, m = cost.shape
    inf = 1e18
    acc = np.full((n, m), inf)
    back = np.full((n, m), -1, dtype=np.int8)
    acc[0, 0] = cost[0, 0]
    for i in range(1, n):
        lo = max(0, i - band)
        hi = min(m, i + band + 1)
        for j in range(lo, hi):
            best = acc[i - 1, j]
            arg = 0
            if j > 0 and acc[i - 1, j - 1] < best:
                best, arg = acc[i - 1, j - 1], 1
            if j > 0 and acc[i, j - 1] < best:
                best, arg = acc[i, j - 1], 2
            if best < inf:
                acc[i, j] = best + cost[i, j]
                back[i, j] = arg
    # 回溯
    path = []
    i, j = n - 1, m - 1
    if acc[i, j] >= inf:
        return [(k, k) for k in range(min(n, m))]
    while i > 0 or j > 0:
        path.append((i, j))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            b = back[i, j]
            if b == 0:
                i -= 1
            elif b == 1:
                i -= 1
                j -= 1
            else:
                j -= 1
    path.append((0, 0))
    return path[::-1]


def dtw_lock_line(line_audio: np.ndarray, sr: int, slot_durations: list[float],
                  hop_s: float = 0.01, band_ratio: float = 0.15,
                  slot_spans: list[tuple[float, float]] | None = None) -> np.ndarray:
    """把一句话的音频用 DTW 锁回槽位时长网格。

    目标包络为按槽位时长构造的矩形能量模板，源包络为实际音频能量；
    路径约束在 ±band_ratio 范围内，避免整体被拉偏。
    """
    x = np.asarray(line_audio, dtype=np.float64)
    if len(x) < 2 or not slot_durations:
        return x.astype(np.float32)
    src = rms_envelope(x, sr, hop_s)
    if src.size < 2:
        return x.astype(np.float32)
    total = float(np.sum(slot_durations))
    if total <= 0:
        return x.astype(np.float32)
    # 目标包络：每个槽位内部为 1；有绝对区间时按时间放置，避免空隙被压缩
    tgt = np.zeros(src.size, dtype=np.float64)
    if slot_spans:
        line_dur = max(e for _, e in slot_spans)
        for s, e in slot_spans:
            a = int(round(s / max(line_dur, 1e-6) * src.size))
            b = int(round(e / max(line_dur, 1e-6) * src.size))
            tgt[max(0, a):min(src.size, max(b, a + 1))] = 1.0
    else:
        pos = 0.0
        for dur in slot_durations:
            n = max(1, int(round(dur / total * src.size)))
            start = int(round(pos))
            end = min(src.size, start + n)
            tgt[start:end] = 1.0
            pos += n
    if tgt.sum() == 0:
        return x.astype(np.float32)
    src_n = src / (np.max(src) + 1e-9)
    tgt_n = tgt / (np.max(tgt) + 1e-9)
    cost = np.abs(src_n[:, None] - tgt_n[None, :])
    band = max(4, int(round(src.size * band_ratio)))
    path = _dtw(cost, band)
    # 源帧 -> 目标帧 的映射（取路径上每个源帧对应目标帧的中位数）
    mapping = {}
    for i, j in path:
        mapping.setdefault(i, []).append(j)
    src_idx = np.arange(src.size)
    tgt_idx = np.array([np.median(mapping.get(i, [i])) for i in src_idx])
    tgt_idx = np.maximum.accumulate(tgt_idx)
    tgt_idx = tgt_idx / max(tgt_idx[-1], 1) * (len(x) - 1)
    sample_pos = np.arange(len(x), dtype=np.float64)
    src_frame_pos = sample_pos / (hop_s * sr)
    warped = np.interp(src_frame_pos, src_idx, tgt_idx)
    warped = np.clip(warped, 0, len(x) - 1)
    return np.interp(warped, sample_pos, x).astype(np.float32)
