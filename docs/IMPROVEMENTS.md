# 远程初版的问题与本次加固

本文件记录对仓库初版（首次提交）的通读结论，
以及本次把另一套实现的长处**移植**过来时改了什么。保留初版的 `input.*` 配置结构、
`builtin` 无权重兜底、`state.json`、`validate` 子命令与 CLI 形态，没有整体替换。

## 一、初版的坏处（均已验证）

| # | 问题 | 证据 / 后果 |
|---|---|---|
| 1 | 配置校验只管键、类型、路径，不拦核心不变量 | 给 `backends.tts.command` 写 `{pitch}`、给 `params.f0.hop_s` 写 `0.02`、`stretch_max` 写 `1.6` 都能通过 `validate`；要等 P2/P6 才炸 |
| 2 | 不查依赖与权重文件 | `soundfile` 缺失会在 `load_audio` 里直接抛 ImportError；`input.model_dir` 只查目录，权重文件不存在不报 |
| 3 | P5 边界自检形同虚设 | 实跑端到端冒烟，`state.json` 里 `p5.max_boundary_error_ms = 40.0`，恰好等于 `boundary_error_ms` 的搜索半径 40ms；代码只写 `review.json` 不阻断，违反「字级边界误差 < 30ms」 |
| 4 | 字级切口无偏移上限 | `find_low_energy_point` 搜索半径 20ms 且直接返回最低能量点，切口可漂 ±20ms，DTW 锁不回来 |
| 5 | P7 边界平移会溢出 | `boundary_shift_ms` 把整句区间整体 ±50ms 平移，替换区间会吃进相邻未改句子，破坏「未改句逐样本一致」 |
| 6 | A/B 试听是硬切 | `build_ab` 在切换点直接赋整段样本，没有淡化，验收时会听到咔哒声 |
| 7 | `--skip` 只看文件存在 | 损坏 WAV / 半截 JSON / 采样率不对 / 长度不对的产物都会被静默复用，断点续跑不可靠 |
| 8 | `slots_new.json` 校验漏字段 | 只校验 `start/end/energy/f0_hz/vuv`，`idx/line/editable/f0_suspect` 被改写不报错；`review.json` 无结构校验，`append_review` 纯追加会重复膨胀 |
| 9 | P2 重叠切片 f0 后片覆盖前片 | `f0_all[off:end] = f0c[...]` 直接赋值，2s 重叠区的 f0 由最后一个切片决定，可能引入跳变 |
| 10 | CLI 全局 `--skip/--force` 被子解析器覆盖 | 子解析器同名参数默认值 `False` 覆盖主解析器，`qupai --skip --config x p2` 实际不复用 |
| 11 | 失败提示分散 | 只有按阶段写死的 `NEXT_STEP`，没有按「现象」给替代方案（八度乱跳 / 念白感 / 咬字糊 / 金属声） |
| 12 | 4 个配置项「写了不生效」 | `p2.force` / `p2.silence_db` / `p6.silence_db` / `p6.crossfade_ms` 声明在 config 里但代码从不读取；尤其 `p6.crossfade_ms` 写着 12.0，P6 实际用硬编码 `0.012*sr` |

实测记录：初版 `pytest -q` 为 19 passed；端到端冒烟（假后端）P5 报
`max_boundary_error_ms=40.0`，但流水线仍正常结束，说明该自检确实没有拦截能力。

## 二、本次移植过来的好处

1. **启动期硬约束**（`config_constraints.py`，由 `validate_config` 汇总一次报清）
   - 依赖检查：numpy / scipy / yaml / soundfile
   - 权重检查：新增可选 `input.weights`，并扫描 `backends.*.params` 里疑似权重的路径键
   - 核心不变量：`hop_s=0.01`、伸缩比 0.8–1.25、交叉淡化 5–10ms、句边界淡化 10–30ms、边界微调 ±50ms、`mix_ratio` 0–1；`chunk_s/overlap_s` 只做范围与关系校验（默认 30/2 可调，见第五节修正）
   - TTS 禁令：命令模板出现 `{pitch}/{f0}/{key}/{melody}` 或 params 出现音高键、开了 `reverb/bgm` → 直接拒绝启动
   - SVC 契约：声明 `supports_external_f0: true` 时命令模板必须含 `{f0}`；`auto_f0` / `key_shift` 不允许被打开
   - 命令模板按后端种类校验必需占位（`{src}` / `{audio}` / `{out_wav}` / `{dst}`）
2. **数据契约加固**（`utils/schema.py`）：P3 只允许改 `char/pinyin`，九个保留字段逐条比对；新增 `validate_review` 与 `ReviewBook` 去重累积；新增 `line_intervals` / `detect_changed_lines`。
3. **P5 可审计边界**：切口钳制 ±5ms；输出 `align_boundaries.json`（每字名义/实际边界、切口偏移、伸缩比、误差 ms）；切口误差 > 30ms 直接抛错；音频起音检测降级为 advisory review（因为它是无权重启发式，误差被搜索半径主导）。
4. **P7 局部替换安全**：`clamp_shift_to_line` 把 ±50ms 微调钳制回名义句区间；`build_ab` 切换处加 smoothstep 淡化。
5. **断点续跑校验**（`utils/reuse.py`）：`--skip` 前按阶段校验 WAV 采样率/长度/有限值/削波、JSON 可解析与 slots/review 契约；不通过就打日志并自动重跑该阶段。
6. **P2 f0 帧合并**：重叠切片逐帧平均 f0、取最大置信度，不再后片覆盖前片。
7. **结构化日志与失败回退**（`utils/log.py` / `pipeline.py`）：`work/log.jsonl` 记录 start/done/error 与耗时；`FALLBACK_RULES` 按现象追加可执行建议。
8. **CLI 修复**：子解析器 `--skip/--force` 改用 `argparse.SUPPRESS`，全局参数不再被覆盖。

## 三、保留的初版优点（没有推倒重来）

- `input.*` / `params.*` 配置分层、`QUPAI__*` 环境变量、`--set` 覆盖优先级
- `backend=builtin` 的能量对齐 / 自相关 f0 无权重兜底，便于跑通链路与自检
- 歌词解析支持内联拼音 `重(zhong4)要` 与 `pinyin_overrides`，跨语言/数字明确拒绝
- `CommandAdapter` 的 shlex 安全替换、缺占位检测、超时、上游 stdout/stderr 原样透传
- `PythonAdapter` 的关键字参数签名兼容、`supports_external_f0` / `set_f0_curve` 契约
- `state.json` 阶段状态、`validate` 子命令、`reverb` / `dereverb` 可选后端
- 半音域 f0 后处理（guard reference、颤音速率/深度判定、滑音保留）

## 四、验证

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m compileall -q qupai tests
qupai --config config.example.yaml validate   # 应列出所有待填项，非 0 退出
```

## 五、后续修正：假可调键、过度约束与阈值外提

对「哪些值是写死的」做了一次逐键核查（扫描 `KEYSPEC` 与 `ctx.param/cfg.get` 调用），修掉四类问题：

1. **删除 3 个从不生效的死键**：`params.p2.force`（CLI 已有 `--force`，重复且误导）、`params.p2.silence_db` / `params.p6.silence_db`（切点吸附用能量最小点，没有 dB 阈值语义）。未知键仍只告警、不阻断，旧配置兼容。
2. **接线 `params.p6.crossfade_ms`**：抽出 `crossfade_samples()`，P6 分片拼接淡化长度改为按 config 计算，实际值写进 `state.json`。原先配置项写着 12.0，代码里却是 `0.012*sr`。
3. **`chunk_s/overlap_s` 降级为范围校验**：初版只是可调默认值，上一轮误做成「必须等于 30/2」的硬约束；现改为 `5 <= chunk_s <= 300`、`0 <= overlap_s < chunk_s/2`，仍拦住会让切片不再前进的组合。`hop_s=0.01` 保留为唯一写死的核心不变量。
4. **把散落的经验阈值提成 config 键**：
   - `params.p7.reverb_taps`：内置混响抽头（list[[延迟毫秒, 增益]]，默认 31/47/71/103ms 配 0.55/0.42/0.32/0.22）
   - `params.p4.speech_min_s` / `speech_confidence` / `speech_f0_hz` / `speech_max_stable_s`：参考音频「像说话」判定阈值（原为 1.0s / 0.35 / 220Hz / 0.6s 硬编码）

**仍然写死且合理的**：`sr=44100`（等长/逐样本契约）、`hop_s=0.01`（slots 帧数契约）、`440.0`（A4 半音换算基准）、`builtin` 自相关 `fmin=55/fmax=1100`（兜底搜索范围）。这些是度量衡，不是歌曲音高；旋律 f0 始终来自运行时提取的 `slots.json`。`220Hz` 现在只是 `speech_f0_hz` 的默认值，端到端测试里的 `220+20*i` 仍是假数据。

新增测试 `test_no_phantom_config_keys` 会扫描 KEYSPEC 与代码里的配置读取调用，任何「声明了但没接线」的键都会让 CI 失败。

## 六、P5 之后的交互式字级微调（TUI）

需求是「TTS 朗读生成完、字已经切好、准备拼进原曲前，能选每个字的位置、左右键移动、
试听片段、最后保存」。实现为一个**可选交互阶段** `tui`，位置固定在 P5 与 P6 之间。

**为什么不放进默认 `all`**：curses 需要 TTY，无人值守/CI 会被卡住。所以 `all` 默认不插入，
必须显式 `--tui` 或 `params.tui.auto_in_all: true`；未插入时 `all` 结尾会打印一行可执行提示，
不算静默跳过。重跑时用 `--skip` 复用 `work/tui_offsets.json` 即可不进界面。

**分层**：`tui_model.py` 是纯逻辑（状态机 + DSP 渲染 + 落盘），`p5_tui.py` 只负责 curses
显示与按键。这样无 TTY 也能通过 `ctx.extra["tui_driver"]` 注入脚本化驱动做自检，不需要
真的弹终端，也符合「测试不依赖权重/终端」的要求。

**保存不是改元数据**：从 P5 新增的 `aligned_dry.p5.wav` 原始基线重算。**槽位区间
`[start, end]` 保持不动**，改的是从基线里取哪一段音频——第 i 个字取
`baseline[start-off, end-off]` 放回自己的槽位。这样听感上读音前后移动，但相邻字永远
不会互相压进对方区间，也不会像「整段平移 + 相加归一化」那样把响亮字尾在重叠处衰减掉；
相邻槽位只在 5ms 淡化窗内交叠，用与 P5 同构的等幅交叉淡化。写回 `aligned_dry.wav`，
每次编辑都从基线重算，避免多次保存把偏移层层叠加。未改句子区间逐样本不变。

**核心不变量保护**：
- 不碰 `slots.json` / `slots_new.json` 的时间与 `f0_hz`，P6 仍按原曲曲线注入旋律；
- 因为槽位边界本身不移动，字级边界误差天然保持 P5 原值；偏移上限默认 ±20ms，
  加上 P5 切口 ±5ms 仍小于 30ms 契约，`validate` 拒绝更大配置；
- 保存前校验偏移集合与改写字**完全相等**（不增删字）、长度不变、44.1k、无削波；
- `q` 放弃不写任何产物并以非 0 退出，不伪装成功。

**新增配置键（8 个，均已接线）**：`tui.step_ms` / `coarse_factor` / `max_offset_ms` /
`preview_context_ms` / `preview_fade_ms` / `audio_player` / `player_timeout_s` /
`auto_in_all`。播放器命令由运行时提供且必须含 `{file}`，不臆造任何第三方播放器参数。

**新增产物**：`aligned_dry.p5.wav`、`tui_offsets.json`、`work/tui/preview_*.wav`；
`align_boundaries.json` 增加 `tui_shift_ms`（`realized_*` / `error_ms` 保持 P5 原值，
因为槽位边界没动）。`reuse.ARTIFACTS` 登记 `tui`，`--skip` 复用前会校验偏移文件与
`changed_lines.json` 一致；校验函数 `_check_json` 必须收到 `cfg` 才能按配置上限核对偏移，
这里补过一次 `NameError` 防回归测试。

## 七、跨语言 / 整首全改：歌词编辑旁路（B 方案）

TUI 完成并不解锁跨语言——它只在「一字一槽」的同一批槽位里移动读音 ±20ms。
跨语言是 N→M 音节重分配，硬塞进 P1–P7 要推翻至少三条核心不变量（P3 字数相等、
`slots_new.json` 九字段锁死、P5 伸缩比按一字≈0.35s 标定）。按原始设计里
「跨语言改用歌词编辑模型一次完成」的约定，新增**独立旁路** `lyric-edit`，
P1–P7 与 `all` 一行没改。

**数据流**：`原唱片段 + 新词 + 参考音色 → backends.lyric_edit adapter → 整条人声
→ （可选局部替换）→ P7 混音/A/B 函数 → final.wav`。刻意不写 `slots.json` /
`slots_new.json` / `changed_lines.json` / `aligned_dry.wav` / `align_boundaries.json` /
`tui_offsets.json`，也不调用 P2~P6 任何函数。测试断言这些文件都不存在。

**诚实边界（写进代码不只写文档）**：旁路**不注入原曲 f0**，旋律保持完全由模型负责，
`lyric_edit_manifest.json` 记 `external_f0_injected: false`；`mode=full_mix` 连伴奏也
由模型生成，日志告警且 manifest 记「无法保证不改伴奏内容」。这两点都不伪装成
P1–P7 的等价替代。

**接入方式沿用框架既有规约**：第八类 backend `lyric_edit`，`command` 模板必须含
`{src}` `{dst}`，其余占位（新词文本/文件、参考音色、语言、时长、segments 等）按需取用；
`python` 后端签名 `def edit(inputs: dict, params: dict) -> dict`。不臆造任何第三方
CLI 参数，退出码 0 但没写 `{dst}` 会被 `_check_outputs` 拒绝。上游 stderr 原样透传。

**契约校验**：`mode` 枚举、`segments_json` 必须是纯文件名、`max_length_diff_s` 范围、
输出时长偏差超限报错、削波拒绝、含 NaN/Inf 拒绝、segments 格式（绝对秒、单调不重叠、
不超曲长）逐项校验。小偏差才 pad/trim 并写 `review.json` + `log.jsonl`，绝不静默。

**配置分层修复（一个真 bug）**：`validate_config` 原本把五类 backend 写死在 SPEC 的
`required=True`，旁路入口会被要求补齐用不到的 backend。改成按入口传
`required_backends`：`lyric-edit` 子命令只要求 `lyric_edit`；`validate` 对「只配了
lyric_edit、完全没配主五类」的配置自动按旁路语义（轻量嗅探，覆盖不到时保守按主链路）。
`backends.<kind>.params.*` 透传子键不再误报「未知配置键」，并保留进 `Config.data`。

**混响顺序（另一个真 bug）**：初版把 `apply_builtin_reverb`（含 `lfilter`）加在
`replace_regions` 之后的整条人声上，污染了未改区间，破坏「未改句逐样本一致」。
改为只作用于替换源 `new_audio`，与 P7「先处理 vocals_new 再局部替换」一致。
测试用远离淡化窗的片段逐样本比对拦住。

**编排 / 复用 / 回退**：`lyric-edit` 登记为 `SIDE_STAGES`，不进 `all`、不进
`INTERACTIVE_STAGES`；`reuse.ARTIFACTS` 登记旁路产物供 `--skip` 复用；P3 字数不等、
text/schema 的跨语言拒绝、P6 缺外部 f0、base adapter 的替代建议，全部从
「改用歌词编辑模型」统一改成可执行的 `qupai --config <cfg> lyric-edit`。

**自检**（`tests/test_lyric_edit.py`，21 项，无权重/无网络/无 TTY）：跨语言+字数不等
正常出成品、旁路不写 P2~P6 产物、两种 mode、segments 合法/非法/整首覆盖、
缺伴奏可执行报错、没写 `{dst}` 拒绝、削波/时长偏差拒绝、未改区间逐样本一致、
纯旁路 validate、主链路配置不受影响、`all` 不含旁路、回退提示指向旁路命令。
全量 91 passed。

README 新增「跨语言 / 整首全改：歌词编辑旁路」专章，含完整配置示例、占位符表、
两种 mode、segments 格式、产物表与四条「别当成等价替代」的差异说明。

---

## 第八节：通用质量保障（真实歌曲实跑后的框架层修复）

在一首 239 s 的真实立体声歌曲上，用「分离/对齐/f0 全无权重、TTS 为无权重朗读、
SVC 为复制后端」跑通 P1–P7 后，工程契约全过但音乐结果失真：263 字被均分到
1.44–238 s（真实首句约 24 s 才进）、261/263 槽位 `f0_suspect`、注入曲线中位
525/584 Hz、改词段仍是念白、音色未换。逐条定位后确认**没有一条是那首歌的特例**，
于是改框架，不针对歌曲写任何偏移或时间常量。

**根因与修复**

| 现象 | 根因 | 通用修复 |
| --- | --- | --- |
| 时间轴整体错位 | `energy_align_chars` 把字均分到 `[voiced[0], voiced[-1]]`，前奏/间奏全算进去 | 新增 `detect_vocal_regions`（双阈值 + 形态学合并）与 `align_chars_in_regions`（压缩时间轴），`work/vocal_regions.json` 可审计；`input.vocal_regions` 运行时覆盖 |
| 261/263 `f0_suspect` 且修不动 | 整段一致倍频时 `_octave_fix` 的邻域参考自己也错，`diff≈0` 不触发 | 内置自相关改为「强峰候选择最低频率」：`[argmax_lag, 2*argmax_lag]` 内取强度 ≥0.85×max 的局部峰中 lag 最大者，从候选阶段回落基频 |
| 分离两轨互相泄漏 | 外部临时脚本各跑一份，质量不可见 | 新增 `BuiltinSeparateAdapter`（`backend: builtin`），自适应 beta + `separation_quality.json` 如实标注泄漏 |
| 「按字数造嗡嗡声」一路绿灯 | adapter 只校验有没有交回 WAV、字数对不对，管不了声学内容 | P4 干声体检 `tts_content_check.json`：静音 / 段缺失 / 各段频带特征雷同 |
| 复制后端被当成 SVC 成功 | `supports_external_f0` 只证明 f0 送达，不证明做了转换 | P6 声学变化体检 `svc_effect_check.json`，识别逐样本相同 |
| 失真靠人手工列表告知 | 无程序化出口 | `qupai doctor` 子命令 + `all` 结束自动生成 `quality_report.json`，按 config 列出 `verdict` / `blocking` / 每格换模型建议 |

**新增配置键**（全部可选、有默认值、无真实路径）：`input.vocal_regions`、
`params.p2.vad_percentile / vad_min_region_s / vad_max_gap_s`、
`params.f0.octave_suppress`、`params.p4.check_dry_content / require_distinct_syllables`、
`params.p6.check_acoustic_change / require_acoustic_change`。两个 `require_*`
默认 false（只告警 + 写报告），避免误伤合法演示与真 TTS 的同音字；置 true 则
硬失败并给可执行 hint。

**诚实边界**：框架不判断「波形里有没有正确歌词」，也不把「有 N 段声音」当「有歌词」；
中文发音与真变声仍必须接模型。框架保证的是这两格**不被静默冒充**，且
`demo_only` 结论会明确写进报告与 CLI 输出。

**自检**（`tests/test_quality_general.py`，零权重）：VAD 跳过 2 s 前奏且字边界单调、
区间覆盖文件的合法/非法格式、强二次谐波下倍频抑制 220 vs 440 Hz 对照、
干声全静音与雷同片段检出、SVC 复制检出、内置分离等长与泄漏告警落盘、
`demo_only` 报告含 `svc_passthrough` 阻断项。

---

## 第九节：字长不该全相等

第八节修完时间轴后，真歌复跑的槽位统计暴露下一层问题：263 字时长
`0.650–0.711 s`、中位 0.681、`cv≈0.02`——**前奏位置对了，节奏仍是等分假的**。
拖长音、快字连唱、气口在真实演唱里必然让每字时长不同。

**三层方案（全部通用，不含歌曲特例）**

| 层 | 做法 | 适用 |
| --- | --- | --- |
| `energy`（默认） | 段内按 `alpha + (1-alpha)*env` 累积密度切边界；钳制 `[min_ratio, max_ratio]` 倍后归一化回总长，保证总和守恒与单调 | 无权重跑通链路 |
| `uniform` | 段内等分（旧行为） | A/B 对照 |
| `input.char_timestamps` | 运行时注入逐字绝对秒，**优先于一切自动猜测**，P2 直接采用并跳过对齐 adapter | 成品：接强制对齐模型 / 人工标注 |

新增 `work/char_durations.json`：`source` / `mode` / min / median / max / std / cv；
`cv < 0.01` 且无精确注入时打告警，明确「这是猜测不是真实节奏」。

**P4 契约扩展**：新增 `char_durations_s`（JSON 数组）与 `char_durations_json`（路径）
两个 inputs，TTS 可按逐字目标时长控时，让 P5 伸缩比接近 1。注意这是**时长**，
不是音高——`_check_tts` 的禁令不变，命令模板出现 `{pitch}` 仍直接拒绝启动，
原曲旋律仍只在 P6 由外部 f0 曲线注入。这条澄清同时回应了「P4 和 P6 都是 TTS 吗」：
P4 管「有没有字」，P6 管「有没有真的转换」，两者不是同一类能力。

**自检**（新增 3 项，全量 101 passed）：能量衰减信号下 `energy` 字长标准差 >0.02、
`uniform` <0.02，且单调 / 总和守恒 / 不越活跃段；`char_timestamps` 数量不等、
区间倒退、非法 JSON 三类错误；`{char_durations_json}` 不被误判为音高参数而
`{pitch}` 仍被拦。

---

## 第十节：契约与自检加固（A 组）

代码评审后列出的 A 组五项，都是「自检结果能不能信」的问题，与接入什么模型无关。
本轮全部修复并推送；不含歌曲名、路径或写死时间。

| # | 旧问题 | 修复 |
| --- | --- | --- |
| A1 | `align_boundaries.json` 的 `realized_*` 抄名义值、`error_ms` 装切口偏移，30ms 断言实际没生效 | 双契约：`cut_shift_ms ≤5ms` 确定性硬断言 + 对成品波形实测起音跃变的 `onset_error_ms`（P90 ≤30ms 硬断言）；不可测槽位标 `null` 并写 `boundary_unmeasurable`，不伪装通过 |
| A2 | `enforce_monotonic` 倒退时把字压成 10ms 并连锁挤出歌曲 | 整体平移保持时长 → 越界按比例重分配 → 活跃段断言；修正明细落 `monotonic_corrections` |
| A3 | `char_durations.json` 在第二次单调修正/精对齐**之前**算，与最终 `slots.json` 可能不一致 | 改为从最终 slots 生成，并加条数 + 逐条时间一致性断言 |
| A4 | `--skip` 不检查新增产物，改了配置也静默复用旧时间轴 | 新增必需产物清单；校验 `mode` / `count` / override 状态 / `vocal_regions.source` / boundaries 格式，任一不符即重跑该阶段 |
| A5 | `doctor` 只看 backend 类型，精确注入时间轴时仍把 `align` 列为 blocking | 拆 `backend_weightless` 与 `timeline_source`；`exact_override` 时移出 blocking 并注明「未调用对齐 adapter」 |

**A1 的实现取舍（重要）**：第一版直接用「窗口内找能量最低点」测起音，在真歌上 P90 顶到
搜索半径 45ms、E2E 直接失败——句首字左侧是静音、中间字两侧都有声，低能量点必然落到
窗口边缘，误差被半径主导。改为**能量起音跃变 + 可测性透明**：只有 `left < 0.55*right`
（名义起点前 5ms 以上 vs 后 5ms 以上）才判定可测，取包络首次越过中值的位置；恒定音量、
连续有声、全静音一律标不可测。可测槽位 ≥3 才执行 P90 硬断言，否则写 review + warning
明确「断言未生效」。这样既不误伤纯音冒烟测试，也不把「测不出来」包装成「通过」。
另加 `validate_tts_char_timestamps` 做确定性交叉校验（数量/单调/区间合法性），
替代「用名义值自证」的那部分。

**真歌复跑（commit 6397d84 之后）**：239.36s 全曲、263 槽位、改 2 句 8+8 字，
`all --force` exit=0；P5 `onset_measurable_ratio=1.0`、`onset_p90_ms=24.037ms`、
`max_onset_error_ms=26.687ms`、`max_cut_shift_ms=4.989ms`（双硬断言均生效）。
`--skip` 七阶段全复用；原配置 `doctor` → `demo_only` / `时间轴：auto_guess`；
另建 `input.char_timestamps` 精确注入配置跑 P2 后，`doctor` 的 blocking 从
`[separate, align, f0, svc_passthrough]` 变为 `[separate, f0]`，`align` 标注
`input.char_timestamps (exact_override)`。

**自检**：`pytest -q` **117 passed**（新增 `tests/test_group_a.py` 14 项 + `test_align.py`
3 项 + e2e 收尾断言），`compileall` 通过。测试全部零权重，覆盖可测/不可测起音、
P90 超阈值确实非 0 退出、P4 时间戳契约、`--skip` 五类拒绝场景、`doctor` 两种时间轴来源。

---

## 第十一节：配置生效路径加固（B 组）

代码评审列出的 B 组五项，与「接入什么模型」无关，全是配置只在半数路径生效、
日志与实际行为不符、文档没跟上。本轮全部修复，不含歌曲名、路径或写死时间。

| # | 旧问题 | 修复 |
| --- | --- | --- |
| B1 | `BuiltinAlignAdapter`（P4 的 TTS 字级时间戳回退入口）没透传 `char_duration_*`，`uniform` 在那条路径是死键 | 与 P2 coarse 读同一组 `mode/energy_alpha/min_ratio/max_ratio`；新增 mock 捕获 kwargs 的测试，补上「只在一半路径接线」这类 `test_no_phantom_config_keys` 扫不到的漏洞 |
| B2 | `--set` 只注册在主解析器，`p2 --set k=v` 报 `unrecognized arguments` | 所有子解析器（含 `validate`/`doctor`）用独立 `dest=sub_set` + `SUPPRESS` 收集后合并，`--skip`/`--force`/`all --tui` 同理；同一键靠后优先；`--help` epilog 与 README 写明其余全局参数仍须在 stage 之前 |
| B3 | P2 无条件打印「对齐切片 N 段」并构建 align adapter，即使 exact 注入 / builtin 时对齐根本不分片 | 决策提前到 `use_align_adapter/chunked`；只在真分片时构建与打印；其余情况给明确理由并注明 f0 仍分片；`vocal_regions.json` / `state.json` 落 `align_adapter`、`used_for_timeline` 审计字段 |
| B4 | `char_timestamps` 与 `vocal_regions` 同时注入且矛盾时，P2 用 exact 但审计文件记另一套 | 逐字校验是否落在活跃段内；矛盾写 warning + `exact_regions_conflict` review + `char_timestamps_consistency` 明细；以精确标注为权威，不硬失败（自动 VAD 本就是猜测） |
| B5 | README 配置项表格缺 14 个运行期键，用户以表格为准就找不到 | 全局表补 2 个 input 注入键，阶段参数表补 12 个 `params.*` 键；加文档同步测试，漏键即 CI 红 |

**真歌复跑（239.36s / 263 槽位 / 改 2 句各 8 字，commit ddc7cfc 之后）**

- `all --force` exit=0；日志从误导性的「对齐切片 5 段」改为
  `对齐不分片：builtin 对齐直接使用全曲静音感知时间轴；f0 仍按 5 段分片推理`；
  `vocal_regions.json` 记 `align_adapter.called=false / reason=builtin 全曲时间轴`、
  `used_for_timeline=true`。
- `p2 --force --set params.p2.char_duration_mode=uniform`（`--set` 写在 stage 后）
  → `char_durations.json` 的 `mode=uniform`、cv 从 0.1205 降到 0.0278；
  随后用原 energy 配置跑 `--skip`，A 组的来源校验正确报
  「时间轴来源 'uniform' 与当前配置 'energy' 不一致」并拒绝复用（A/B 联动生效）。
- `config_exact.yaml`（精确注入 263 条 + 继承的 vocal_regions）跑 P2：
  日志 `对齐不分片：已注入精确逐字时间戳，跳过对齐 adapter`，
  `align_adapter.called=false / reason=精确标注优先`、`used_for_timeline=false`，
  一致性检查 `checked=true / chars_outside_regions=0`。
- 另造矛盾配置（活跃段只覆盖 24~26s）跑 P2：`261/263 字不落在任何活跃段内` 的
  warning、`exact_regions_conflict` 写入 review、明细含前 5 个样例；
  `slots.json` 首末字仍是 24.015 / 202.985s（精确标注为权威）。
- `all --force` 恢复后 `all --skip` 七阶段全复用；`validate --set ...` 与
  `doctor --set ...` 均 exit=0；`all --tui` 写在 stage 后正确报「需要终端 TTY」
  而非参数错误。

**自检**：`pytest -q` **134 passed**（新增 `tests/test_group_b.py` 17 项），
`compileall` 通过。B1 特意用 mock 捕获 kwargs 而非间接看 cv——
`align_chars_in_regions` 后续会把边界吸附到低能量点，会把非均匀分配部分抹平，
用统计值判断「参数有没有接线」并不可靠。

---

## 第十二节：上游产物契约加固（C 组）

代码评审的第三批。A 组修「自检能不能信」，B 组修「配置说了算不算」，
C 组修「上游交回脏数据 / 没写产物时，框架会不会静默放行」。
五项都是运行时契约，与接入什么模型无关，不含歌曲名、路径或写死时间。

| # | 旧问题 | 修复 |
| --- | --- | --- |
| C1 | P1/P4/P6/P7/旁路 reverb 的 `expected_outputs` 都包在 `if isinstance(adapter, CommandAdapter)` 里，python 后端从不校验输出文件 | 必须落盘的输出对 command / python 一视同仁；`BaseAdapter._check_outputs` 两类都会跑。唯一例外是 align/f0 的 python 后端（允许内联返回数组），保留条件式并写明原因。`lyric_edit.py` 本来就是统一写法，作为对照 |
| C2 | P7 与旁路各有一句 `if tmp_out.exists(): 加载`，外部混响没写出 `{dst}` 时静默跳过，产物照样标完成 | adapter 层先拦（C1），阶段层再兜底抛 `QupaiError`，给出「检查 `{dst}` / 或删 `backends.reverb` 用内置混响」的下一步 |
| C3 | P4 直接 `float(c["end"])` / `c["char"]`，脏 chars 要么抛裸 `KeyError` 要么写进 manifest 到 P5 才难懂地失败；P4/P5/P6 直接 `grouped[lid]`，句 id 越界抛裸 `KeyError` | 写盘前复用 A 组 `validate_tts_char_timestamps`（数量/单调/区间合法），不合法记 `tts_char_ts_rejected` 并回退重新对齐，回退结果再硬校验；错误信息带 `source`。新增 `require_changed_lines()` 给三阶段统一的可读报错 |
| C4 | `apply_new_lyrics` 只比 `orig_chars == new_chars`：只改读音的新词不进 `changed_lines.json`（新读音静默失效）；同字位置的自动拼音覆盖人工标注 | `tokenize` 标记 `pinyin_explicit`（内联 / overrides 命中），判定改为比较 `(char, pinyin)`；只有显式拼音或换字才更新 pinyin。删掉 `f0_suspect` 自赋值死代码 |
| C5 | P6 `curve[a:b]` 曲末被静默截断，空切片 `continue` 丢掉整个改词分片；静音分片无声无息跳过 | 按分片算 `expect` 帧、缺帧补 0 + 写 `f0_curve_padded`；起点超出整曲帧数直接报配置错误；静音分片计数 + 写 `svc_silent_chunk`。明细落 `state.json` 的 `f0_curve_contract` |

**真歌复跑（239.36s / 263 槽位 / 改 2 句各 8 字，commit 89cc32d 之后）**

- `all --force` **exit=0**；A 组指标不变：`onset_p90_ms=24.037`、`max_cut_shift_ms=4.989`；
  P4 未触发 `tts_char_ts_rejected`（真 TTS 返回的时间戳合法）。
- P6 落盘 `f0_curve_contract`：`total_frames=23936`、`expected_frames=1010`、
  `from_curve_frames=1010`、`padded_frames=0`、`skipped_silent_chunks=0`、`chunks=2`。
- C1/C2 对照实验：派生配置加一个 python reverb 后端。
  **不写 dst** → exit=3、`reverb 适配器退出码为 0，但没有生成预期产物 dst=...`
  （旧实现会静默跳过并 exit=0）；**正常写 dst** → exit=0，未被契约误伤。
- C4 真歌验证：派生配置把第 16 句改成同字 + 内联拼音 `问(xin1)`，
  `p3 --force` → `changed_lines=[16]`、`slots_new` 首字 `pinyin=xin1`，
  其余同字位置保留原 pinyin。
- 恢复原配置 `all --force` 后 `all --skip` 七阶段全复用；`doctor` 原配置
  `demo_only / auto_guess`，精确注入配置 blocking 仍正确去掉 `align`。

**自检**：`pytest -q` **153 passed**（新增 `tests/test_group_c.py` 19 项），
`compileall` 通过。C2 特意用 stub 绕过 adapter 层检查，单独验证阶段层兜底；
C5 用「槽位尾超出音频长度」和「静音分片」两种构造验证补帧与计数，
不是只看正常路径的零值。

---

## 第十三节：复用一致性与 SVC 有效性边界（D 组）

第四批。A 组「自检能不能信」、B 组「配置说了算不算」、C 组「上游脏数据会不会静默放行」，
D 组修两件最容易让人误判成功的事：**换了歌词/参数却 `--skip` 复用旧产物**，
以及 **P6 跑通了但改词段仍是念白**。全部是运行时契约与可观测边界，不含歌曲特例。

| # | 旧问题 | 修复 |
| --- | --- | --- |
| D1 | `--skip` 只校验本阶段产物自身 + 时间轴来源，不看输入变没变：改 `input.new_lyrics` / 参考音色 / `mix_ratio` 后 `all --skip` 七阶段全复用，新配置静默失效 | 新增 `utils/fingerprint.py`，按阶段声明白名单依赖（配置子集 + 外部输入文件 + 上游产物），按内容 SHA256 写 `state.json` 的 `inputs_fingerprint`；`--skip` 比对，不一致拒绝复用并自动重跑，记 `reuse_fingerprint_mismatch` |
| D2 | `state.json` 顶层单一配置指纹，只跑单阶段时会误报「与当前配置一致」 | 顶层 + 逐阶段都记 `config_fingerprint`；`doctor` 逐阶段比对，能识别 `partial_mismatch` 并列出不一致阶段。旧 state 无指纹只放行一次并补齐，升级不强制全量重跑 |
| D3 | 真歌上 `svc_effect_check.json` 已判 `passthrough=true`（后端只是复制），但 `--skip` 只看 `vocals_new.wav` 存在且 WAV 合法，一路复用「念白冒充歌唱」的伪成品 | P6 复用前读 `svc_effect_check.json`，passthrough 拒绝复用并给可操作提示；`f0_usage_check.json` 结构不完整同样拒绝。真模型（passthrough=false）不受影响 |
| D4 | `supports_external_f0` 只验「声明 + 注入通道」；`svc_effect_check` 只抓逐样本复制，抓不到「输出变了但没用注入 f0」 | P6 写 `f0_usage_check.json` 四层证据：声明 / 曲线逐帧送达 / 输出变化 / **第 4 层明确 `pitch_verified_by_framework: false`**，逐条列出 `not_verifiable` 与 `how_to_verify`。不伪造验证，也不硬失败误伤真模型 |
| D5 | `doctor` 只列五类 backend 的已知失真，没把「改词段仍念白」的排查链串起来 | 报告新增 `singing_chain`（P4 念白 → P5 锁时仍念白 → P6 唯一产生歌唱性 → P7 只搬运）、`config_fingerprint` 状态；passthrough 时直接给结论与人工试听/后端自检步骤 |

**真歌复跑（239.36s / 263 槽位 / 改 2 句各 8 字，commit 11cfb11 之后）**

- `all --force` **exit=0**：`state.json` 顶层 `config_fingerprint` 与七个阶段
  `inputs_fingerprint` / `config_fingerprint` 全部落盘；P6 写 `f0_usage_check.json`
  （`declared=true`、`curve_delivered=true`、`curve_frames=1010`、
  `output_changed=false`、`pitch_verified_by_framework=false`、`not_verifiable` 3 条）。
- `all --skip`：P1~P5 / P7 正常复用；**P6 被拒复用并重跑**，日志
  `svc_effect_check.json 显示 SVC 后端只是复制输入（改词段仍是念白）`。
  这是 D3 的预期行为——假 SVC 后端不能靠 `--skip` 一直冒充成品。
- 派生配置实验：把新歌词替换一个字后 `p3 --skip` → 警告
  「输入/配置指纹与上次运行不一致…旧产物不能冒充当前配置的结果」并自动重跑，
  `log.jsonl` 出现 `reuse_fingerprint_mismatch`；把 `params.p6.mix_ratio` 改成 0.3
  后 `p6 --skip` 同样触发（累计 2 条 mismatch 事件）。
- 恢复原配置 `all --force` 后 `doctor` → `产物指纹：与当前配置一致`，
  并打印四阶段念白排查链、`结论：P6 输出与输入逐样本相同 → 后端只是复制，
  改词段必然仍是念白`、`框架验证边界：f0 曲线已送达 ≠ 后端已使用`。
- C 组及之前的指标不变：`onset_p90_ms=24.037`、`max_cut_shift_ms=4.989`、
  `padded_frames=0`、`skipped_silent_chunks=0`、`chunks=2`。

**自检**：`pytest -q` **169 passed**（新增 `tests/test_group_d.py` 16 项），
`compileall` 通过。D1 特意验证「无关配置/无关上游不触发重跑」，
避免修成「任何风吹草动都全链路重跑」；D2 特意验证 `partial_mismatch`，
避免顶层单一指纹在混合产物上误报一致。

**关于 SVC 与念白（README 有完整一节）**：P4 产念白、P5 只锁时不加音高、
P7 只搬运结果，**唯一产生歌唱性的是 P6**。念白三种成因按频率是：
① 后端只是复制输入（第 3 层就断，`svc_effect_check.passthrough=true`）；
② 曲线送到了但后端没读（第 4 层，框架无法自动验证，须后端自检 + 人工试听）；
③ `vocals_dry.wav` 不干净导致原曲 f0 本身就提错。
`mix_ratio` 不产生歌唱性，说话音色也不等于歌唱音色。
框架的验证边界写进 `quality_report.json` / `f0_usage_check.json`，
`verdict` 对无权重兜底与复制冒充一律 `demo_only`，不把 exit=0 当成品验收。
