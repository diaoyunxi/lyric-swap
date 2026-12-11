# qupai（曲牌）

保旋律、保伴奏、换歌词、换音色的本地歌声改词流水线。

> 这是一个**编排框架 + 纯代码 DSP 实现**：配置校验、切片、f0 后处理、切字伸缩、
> DTW 锁时、局部替换、响度归一化、混音与自检全部内置；分离、字级对齐、f0 提取、
> TTS、SVC 五类模型能力通过 adapter 在运行时接入。项目不携带任何权重，也不会
> 伪造推理结果——没有接好模型时会在对应阶段明确报错并给出下一步。
>
> 另有**歌词编辑旁路**（`lyric-edit`）：跨语言 / 整首全改 / 字数不等一次交给模型完成，
> 绕开 P2–P6。它与主链路是两条独立路线，见下文专章。

## 流水线

```
原曲 ──P1 分离──> instrumental.wav + vocals.wav + vocals_dry.wav
                     │
                     ├─P2 对齐 + f0──> slots.json / review.json / slots_preview.wav
                     │
新歌词 ──P3 适配──> slots_new.json（只换 char/pinyin，时间与 f0 原样保留）
                     │
                     ├─P4 逐句 TTS──> tts_dry.wav + tts_manifest.json
                     │
                     ├─P5 切字/伸缩/DTW──> aligned_dry.wav（仍是念白）
                     │
                     ├─P6 SVC 注入原曲 f0──> vocals_new.wav（念白 → 歌唱）
                     │
原唱人声 ──P7 局部替换 + 混音──> final.wav / ab_compare.wav

────────── 独立旁路（跨语言 / 整首全改 / 字数不等）──────────
原唱片段 + 新词 + 参考音色 ──lyric-edit adapter──> 整条人声
                                                   │
                    伴奏（P1 产物或 input.instrumental）──混音──> final.wav / ab_compare.wav
```

旁路**不注入原曲 f0、不建槽位表、不校验字数**；P1–P7 与 `all` 完全没改。

核心不变量（针对 P1–P7 主链路）：

1. 音高只在 P6 通过外部 f0 曲线注入，TTS 阶段绝不设置音高，也不做整体变调。
2. 只重绘新歌词里出现的句子，未改句子直接复用原唱波形。
3. 每句槽位数必须等于新词音节数（中文一字一槽），否则打印计数并以非 0 退出。
4. 全曲 44.1 kHz；内部时间一律用绝对秒（float），不用帧号、LRC 或小节拍号。
5. 槽位表用 JSON；分离模型直接给出双轨，不做「原曲减伴奏」。
6. 伴奏只做响度归一化与最终混音，不改内容。

## 安装

```bash
python -m pip install -e .
# 或只装运行依赖
python -m pip install -r requirements.txt
```

要求 Python >= 3.10。读取 mp3/flac 等格式依赖 `soundfile` 背后的 libsndfile/ffmpeg。

### 更名说明

本项目已更名为 **qupai（曲牌）**。如果你的环境里还留着旧版，迁移时改三处即可：

| 旧 | 新 |
| --- | --- |
| 仓库 `.../lyric-swap` | `.../qupai`（旧 URL 由 GitHub 自动重定向） |
| 命令 `lyric-swap` | `qupai` |
| 环境变量 `LYRIC_SWAP_CONFIG` / `LYRIC_SWAP__*` | `QUPAI_CONFIG` / `QUPAI__*` |

Python 包名由 `lyric_swap` 改为 `qupai`（`from qupai import ...`）。**旧环境变量前缀不再生效**，
旧配置里的 `LYRIC_SWAP__*` 需改成 `QUPAI__*`；`work/` 下的产物文件名、阶段名
（`p1`~`p7` / `tui` / `lyric-edit`）与数据契约全部不变，历史产物可直接继续用。

## 快速开始

```bash
cp config.example.yaml my.yaml
# 编辑 my.yaml：填 input.* 四个必填路径，以及五类 backend
qupai --config my.yaml validate
qupai --config my.yaml all
```

分阶段运行（每阶段可独立重跑，产物落盘可复用）：

```bash
qupai --config my.yaml p1
qupai --config my.yaml p2 --skip      # 已有产物则复用
qupai --config my.yaml p3
qupai --config my.yaml p4
qupai --config my.yaml p5
qupai --config my.yaml tui       # 可选：交互式微调每个字的位置（需要 TTY）
qupai --config my.yaml p6
qupai --config my.yaml p7
```

跨语言 / 整首全改 / 字数不等走**独立旁路**，不进 `all`：

```bash
qupai --config my.yaml lyric-edit
```

`all` 默认**不**进入交互界面（无人值守/CI 会被 TTY 卡住）。要插在 P5 之后：

```bash
qupai --config my.yaml --all --tui
# 或 config 里设 params.tui.auto_in_all: true
# 重跑且不想再进界面：加 --skip 复用 work/tui_offsets.json
```

配置覆盖优先级：`--config` 文件 < 环境变量 < CLI 参数。

```bash
QUPAI__INPUT__SONG=path/to/song.wav \
QUPAI__PARAMS__P7__VOCAL_GAIN=1.1 \
qupai --config my.yaml p7

qupai --config my.yaml --song path/to/song.wav --new-lyrics path/to/new.txt all
qupai --config my.yaml --set params.p6.mix_ratio=0.2 p6
qupai --config my.yaml p2 --set params.p2.char_duration_mode=uniform   # 也能写在 stage 之后
qupai --config my.yaml --set params.p2.chunk_s=45 p2 --set params.p2.overlap_s=2
```

**参数位置**：`--config` / `--song` / `--lyrics` / `--new-lyrics` / `--reference-voice` /
`--model-dir` / `--work-dir` / `--log-level` 必须写在 `<stage>` 之前；
`--set` / `--skip` / `--force` 以及 `all` 的 `--tui` 两边都能写。
两处都给 `--set` 时按先后顺序合并，**靠后的覆盖同名键**。

## 交互式字级微调（TUI）

位置：**P5 切好字之后、P6 注入原曲 f0 之前**。此时 `aligned_dry.wav` 已经是按字切分、
伸缩、锁时过的**念白干声**（不是唱），正好是人工微调每个字读音位置的时机；再往后的 SVC
会把原曲旋律压上去，改位置就晚了。

```bash
qupai --config my.yaml tui          # 单独运行，需先跑完 P5
qupai --config my.yaml --all --tui  # 全链路，在 P5 后自动插入
```

界面（curses，标准库，无新增依赖）：

```
qupai · 字级位置微调（P5 之后 / SVC 之前）
 #  idx 句 字  拼音    名义start   end      偏移   实际start
>1   3  2  你  ni3      1.200   1.550   +10.0ms   1.210
 2   4  2  好  hao3     1.550   1.900    +0.0ms   1.550
 3   5  2  吗  ma5      1.900   2.250    -5.0ms   1.895
状态：就绪。左右键移动当前字，空格试听，s 保存。
↑↓选字  ←→移动(±step)  [ ]粗调  Space试听当前字  L试听整句
r复位当前  R全部复位  s保存并继续  q放弃  ?帮助
```

| 按键 | 作用 |
| --- | --- |
| `↑` `↓`（或 `k` `j`） | 选中上一个 / 下一个字 |
| `←` `→`（或 `h` `l`） | 把当前字的**读音**前后挪一步（`→` 变晚、`←` 变早） |
| `Shift+←/→`、`[` `]` | 粗调（步长 = `step_ms × coarse_factor`） |
| `Space` / `p` | 试听当前字片段（带 `preview_context_ms` 上下文） |
| `L` | 试听当前整句 |
| `r` / `R` | 复位当前字 / 全部字为 0ms |
| `s` | 保存并继续下游阶段 |
| `q` | 放弃（需再按一次确认），**不写任何产物、非 0 退出** |

**试听**：片段写到 `work/tui/preview_char_<idx>.wav` / `preview_line_<句id>.wav`。
自动播放要在 config 里填播放器命令模板，例如：

```yaml
params:
  tui:
    audio_player: "ffplay -nodisp -autoexit {file}"   # 必须含 {file}
```

可用占位：`{file}` `{sr}` `{start}` `{end}` `{duration}`；模板用 `shlex.split` 解析后按
单元素替换，不做 shell 二次解释。留空/`null` 时**仍会写出试听 WAV**，只是不自动播放，
界面状态栏会提示文件路径。播放器失败时原样显示上游 stderr，编辑不受影响。

**保存做了什么**（不是只改元数据）：

1. 从 `work/aligned_dry.p5.wav`（P5 原始基线）重算，避免多次编辑把偏移层层叠加；
2. **槽位区间 `[start, end]` 保持不动**，改的是从基线里取哪一段音频：第 i 个字取
   `baseline[start-off, end-off]` 放回自己的槽位。于是听感上读音前后移动，但相邻字
   永远不会互相压进对方区间、不会把响亮字尾在重叠处归一化衰减掉；相邻槽位只在
   5ms 淡化窗内交叠，用与 P5 同构的等幅交叉淡化；**未改句子区间逐样本保持不变**；
3. 校验偏移上限、长度、44.1 kHz、无削波后写回 `aligned_dry.wav`；
4. 写 `work/tui_offsets.json`（版本 + 步长 + 每字偏移），在
   `align_boundaries.json` 增加 `tui_shift_ms`（`realized_*` 与 `error_ms` 保持 P5 原值，
   因为槽位边界没动），并让 `aligned_manifest.json` 指向这两个文件。

**不变量**：TUI **不碰** `slots.json` / `slots_new.json` 的时间与 `f0_hz`；P6 仍按
`slots_new.json` 注入原曲旋律，绝不会用 TTS 语气覆盖。因为槽位边界本身不移动，
字级边界误差天然保持 P5 原值；偏移上限默认 ±20ms，加上 P5 切口 ±5ms 仍小于 30ms
契约，`validate` 会拒绝更大的配置。

**无人值守**：`tui` 需要 stdin/stdout 都是 TTY；CI / 管道里会明确报错并提示用
`--skip` 复用 `tui_offsets.json`，或不带 `--tui` 直接 `all`。`all` 未插入 TUI 时也会在
结尾打印一行提示，不会静默略过这个能力。

## 跨语言 / 整首全改：歌词编辑旁路

P1–P7 建立在「**一字一槽、字数严格相等、原曲 f0 逐帧注入**」之上。跨语言是 N→M 的
音节重分配，整首全改会让 P7 的「未改句逐样本复用」失去意义。硬塞进去要推翻至少三条
核心不变量，所以另开一条**独立旁路**，把「原唱片段 + 新词 + 参考音色」一次交给
歌词编辑模型完成，绕开槽位表、切字、DTW 与 SVC。

```bash
qupai --config my.yaml lyric-edit         # 单独运行，不进 all
qupai --config my.yaml lyric-edit --skip  # 复用已生成的产物
```

P1–P7 与 `all` **完全没改**；`lyric-edit` 不写 `slots.json` / `slots_new.json` /
`changed_lines.json` / `aligned_dry.wav` / `align_boundaries.json` / `tui_offsets.json`，
也不调用 P2~P6 的任何函数。它只复用 P1 的伴奏（若已生成）和 P7 的混音 / A/B 函数。

### 配置

在 `my.yaml` 里加第八类 backend（**可选**，不填不影响原有流水线）：

```yaml
input:
  instrumental: null   # 可选：伴奏文件；不填则复用 work/instrumental.wav（先跑 p1）
  vocals: null          # 可选：原唱人声，用于 A/B 与局部替换；不填则复用 work/vocals.wav

params:
  lyric_edit:
    mode: vocals                       # vocals | full_mix
    language: ""                       # 目标语言提示，原样透传，不解析
    whole_song: false                  # true 时整条人声都用模型输出
    segments_json: lyric_edit_segments.json
    max_length_diff_s: 0.5

backends:
  lyric_edit:
    backend: command
    command: "python /your/wrappers/lyric_edit.py --src {src} --dst {dst} --text-file {text_file} --ref {ref} --lang {language} --segments {segments_json}"
    params: {}
```

上面 `/your/...` 是**示意**，必须换成你自己的 wrapper；项目里不携带任何真实路径或权重。
`backend: python` 时填 `module: your_pkg.lyric_edit:edit`，签名
`def edit(inputs: dict, params: dict) -> dict`，把 WAV 写到 `inputs["dst"]`。

**命令模板可用占位**（按需取用，不必全写；`{src}` `{dst}` 为必填）：

| 占位 | 含义 |
| --- | --- |
| `{src}` | 原唱片段（`work/vocals.wav` 或原曲） |
| `{dst}` | **模型输出 WAV 路径**，必须写到这个路径 |
| `{song}` `{instrumental}` `{ref}` | 原曲 / 伴奏 / 参考音色 |
| `{new_lyrics}` `{text_file}` `{text}` | 新歌词文件路径（两个同义）/ 新歌词文本内容 |
| `{original_lyrics}` | 原歌词路径 |
| `{model_dir}` `{sr}` `{out_dir}` | 权重目录 / 44100 / 产物目录 |
| `{language}` `{whole_song}` `{duration_hint_s}` | 目标语言 / true\|false / 参考时长秒 |
| `{segments_json}` | 可选输出：句级区间 JSON 路径 |

占位用 `shlex.split` 解析后替换成**单个 argv 元素**，不做 shell 二次解释，路径带空格、
歌词带换行都安全。上游 stderr 原样透传；退出码 0 但没写出 `{dst}` 会报错，不伪装成功。

### 两种 mode

- **`vocals`（默认，推荐）**：模型只输出**整条人声轨**，伴奏由本工具做 LUFS / TP 归一化后
  混音，**伴奏内容不被修改**。需要先跑 `p1` 生成 `work/instrumental.wav`，或填
  `input.instrumental`；缺伴奏会明确报错并给出这两种提供方式。
- **`full_mix`**：模型直接输出完整成品（含伴奏）。本工具只做 44.1k / 等长 / 无削波校验与
  立体声转换，**不再做伴奏归一化，也无法保证「不改伴奏内容」**——日志会告警，
  `lyric_edit_manifest.json` 里也会记下这一点。

### 可选 segments（局部替换与 A/B）

模型可以在 `{segments_json}` 写出改过的区间（**绝对秒**，不是帧号 / LRC / 拍号）：

```json
{"segments": [{"start": 1.2, "end": 2.3, "text": "..."}, {"start": 5.0, "end": 6.1}]}
```

给了 segments：只在那些区间用新唱替换原唱，**未改区间逐样本复用原唱波形**，A/B 也只
在这些区间交替。没给（或 `whole_song: true`）：整条人声都用模型输出，A/B 覆盖全曲。
格式非法（缺 start/end、非数值、倒序、重叠、超出曲长）会明确报错并给出正确格式，
不会静默忽略。

### 产物

| 文件 | 说明 |
| --- | --- |
| `lyric_edit_raw.wav` | 模型原始输出，保留原始采样率便于排查 |
| `vocals_new.wav` | 规整后的 44.1k 人声（与参考等长） |
| `final.wav` | 44.1k 立体声成品 |
| `ab_compare.wav` | 原唱 ↔ 改词交替试听 |
| `lyric_edit_manifest.json` | mode / 语言 / 区间数 / 原始采样率 / 时长偏差 / 关键告警 |
| `lyric_edit_segments.json` | 上游可选写出的句级区间 |

`state.json` 登记 `lyric-edit` 阶段，`log.jsonl` 记录 start/done 与长度调整、full_mix 告警。

### ⚠️ 与主链路的根本差异（别当成等价替代）

1. **不注入原曲 f0 曲线**。P1–P7 的「保旋律」是从 `slots.json` 逐帧拼出 f0 再喂给 SVC；
   这条旁路里旋律保持完全由模型自己负责，`external_f0_injected: false` 会写进 manifest。
   所以**不提供逐帧保旋律保证**，成品必须靠 A/B 试听验收。
2. **不做字数 / 槽位校验**。跨语言、字数不等、整首全改正是由它承接的，程序刻意不检查
   `assert_slot_count`，但也不会自动改词、补字或截断。
3. 输出时长与参考音频偏差超过 `max_length_diff_s`（默认 0.5s）会**报错**，小偏差才
   pad/trim 并写 `review.json`，绝不静默伪装对齐成功。
4. 上游没配 `backends.lyric_edit` 时，`lyric-edit` 会明确报「缺什么 + 怎么填」，不会退回
   P1–P7 假装跑通；`all` 也不会偷偷把它插进去。

P3 遇到「字数不等 / 跨语言 / 整首全改」时，回退提示现在直接指向这条命令。

## 输入格式

原歌词与新歌词都支持：

```
1|第一句歌词
2|第二句歌词
```

也支持每行一句（自动从 1 编号）。句 id 必须唯一且与原曲一致。新歌词只需列出要改的句子；
未列出的句子保持原唱。多音字可在字后内联拼音：`2|重(zhong4)要`，也可用
`params.p3.pinyin_overrides` 全局覆盖。**只改读音也算改词**：该句会进
`changed_lines.json` 并重合成；同字且未显式给拼音时，自动拼音不会覆盖
`slots.json` 里人工修过的 pinyin。

## 产物说明（默认在 `work/`）

| 文件 | 说明 |
| --- | --- |
| `instrumental.wav` / `vocals.wav` | P1 分离双轨，单声道 44.1k |
| `vocals_dry.wav` | 去混响/去和声后的人声，专供 f0 提取 |
| `slots.json` | 每字一条：时间、f0（10ms/帧）、vuv、能量、可疑标记 |
| `review.json` | 需人工抽查的槽位：f0 八度可疑、边界落在静音、伸缩比超限、高音闭口音等 |
| `slots_preview.wav` | 每字 f0 合成正弦叠加伴奏，用来听边界是否卡准 |
| `char_durations.json` | **从最终 `slots.json` 生成**的字长统计（min/median/max/std/cv）、时间轴来源 `mode` 与 `monotonic_corrections` |
| `vocal_regions.json` | 人声活跃段（绝对秒）、VAD 参数、`timeline_source` 与嵌套的字长统计 |
| `slots_new.json` | 新词适配结果，时间/f0 与原槽位完全一致 |
| `changed_lines.json` | 被改写的句 id 列表 |
| `tts_dry.wav` / `tts_manifest.json` | 逐句 TTS 干声与字级时间戳 |
| `aligned_dry.wav` / `aligned_manifest.json` | 切字、伸缩、DTW 锁时后的念白（不是唱） |
| `aligned_dry.p5.wav` | P5 原始基线；TUI 每次编辑都从它重算，避免偏移叠加 |
| `align_boundaries.json` | 每字边界审计：`cut_shift_ms`、`error_ms`（=切口偏移）、`realized_start/end`（**仅可测槽位**为波形实测）、`onset_error_ms`、`onset_measurable`。`aligned_manifest.json` 里附 `boundary_contract` |
| `tui_offsets.json` | TUI 保存的每字读音偏移（毫秒），`--skip` 可复用 |
| `work/tui/preview_char_*.wav` / `preview_line_*.wav` | TUI 试听片段（当前字 / 当前句） |
| `vocals_new.wav` | P6 注入原曲 f0 后的新唱段（仅改词区间有内容） |
| `final.wav` | 最终 44.1k 立体声成品 |
| `ab_compare.wav` | 改词区间内原唱 ↔ 新唱交替，便于验收 |
| `state.json` | 阶段状态、耗时、失败信息（断点续跑依据）；P6 另记 `f0_curve_contract`（逐帧期望/实得/补零帧数、跳过的静音分片） |
| `lyric_edit_raw.wav` / `lyric_edit_manifest.json` | 歌词编辑旁路：模型原始输出与运行元数据 |
| `lyric_edit_segments.json` | 旁路模型可选写出的句级区间（绝对秒） |

## 配置项

完整示例见 `config.example.yaml`（只含键名、类型与注释，不含真实路径）。

### 全局

| 键 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `input.song` | str(path) | 必填 | 原曲音频路径 |
| `input.lyrics` | str(path) | 必填 | 原歌词文本 |
| `input.new_lyrics` | str(path) | 必填 | 新歌词文本 |
| `input.reference_voice` | str(path) | 必填 | 参考音色音频 |
| `input.model_dir` | str(path) | null | 模型权重根目录，可选 |
| `input.instrumental` | str(path) | null | 伴奏文件，歌词编辑旁路 `mode=vocals` 用；不填则复用 `work/instrumental.wav` |
| `input.vocals` | str(path) | null | 原唱人声，旁路做 A/B / 局部替换用；不填则复用 `work/vocals.wav` |
| `input.weights` | list[str] | [] | 需校验存在的权重文件列表 |
| `input.vocal_regions` | str(path) | null | 人声活跃段 JSON，绝对秒 `[[start,end],...]`；不填走自动 VAD。注入精确字级时间戳时它只作审计，不参与时间轴 |
| `input.char_timestamps` | str(path) | null | 精确逐字时间戳 JSON，条数必须等于原歌词字数；**优先于一切自动猜测**，P2 直接采用并跳过对齐 adapter |
| `work_dir` | str | `work` | 产物目录，相对配置文件解析 |
| `sr` | int | 44100 | 必须是 44100 |
| `log_level` | str | INFO | 日志级别 |

### 阶段参数（`params.*`）

| 键 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `p1.allow_vocals_as_dry` | bool | false | 无 dereverb 时是否允许湿声当干声（不建议） |
| `f0.hop_s` | float | 0.01 | f0 帧移，固定 10ms（唯一不可调的核心不变量） |
| `f0.confidence_threshold` | float | 0.03 | 置信度阈值，低于置 0 |
| `f0.median_ms` | float | 30 | 中值滤波窗长 |
| `f0.max_hole_s` | float | 0.05 | 可插值的最长空洞 |
| `f0.octave_jump_ratio` | float | 1.6 | 倍频跳变判定比 |
| `f0.vibrato_min_hz` / `max_hz` | float | 4 / 8 | 颤音频率范围 |
| `f0.vibrato_max_depth_st` | float | 1.0 | 颤音最大深度（半音） |
| `f0.energy_floor` | float | 0.002 | 能量下限 |
| `f0.octave_suppress` | bool | true | 内置 f0 候选阶段回落基频，专治整段一致倍频 |
| `p2.chunk_s` / `overlap_s` | float | 30 / 2 | 长曲切片与重叠（默认值可调：`5<=chunk_s<=300`、`0<=overlap<chunk_s/2`）。**f0 始终分片**；对齐是否分片另见 `chunked_align` |
| `p2.chunked_align` | bool | true | 是否分片对齐（仅对真实对齐模型生效；`builtin` 或注入 `char_timestamps` 时不分片、不调用 adapter） |
| `p2.preview_gain` | float | 0.25 | 预览正弦增益 |
| `p2.vad_percentile` | float | 35 | VAD 能量百分位（1~99，越低越容易判为有声） |
| `p2.vad_min_region_s` | float | 0.4 | VAD 最短活跃段秒，更短的碎段丢弃 |
| `p2.vad_max_gap_s` | float | 0.35 | VAD 最大合并空洞秒，更长的静音保持断开 |
| `p2.char_duration_mode` | str | `energy` | 段内字长分配：`energy`（时间+能量密度非均匀）/ `uniform`（等分，做 A/B）。**P2 coarse 与 builtin 对齐回退（P4）都读它** |
| `p2.char_duration_energy_alpha` | float | 0.35 | `energy` 模式里「时间」占比（0~1，越大越接近等分） |
| `p2.char_duration_min_ratio` | float | 0.45 | 单字时长下限，相对段内均值 |
| `p2.char_duration_max_ratio` | float | 2.2 | 单字时长上限，相对段内均值；必须大于下限 |
| `p3.high_note_semitones` | float | 5 | 高音判定阈值 |
| `p3.long_note_s` | float | 0.4 | 长音判定 |
| `p3.pinyin_overrides` | dict | {} | 多音字拼音覆盖 |
| `p4.duration_tolerance` | float | 0.2 | 单句时长偏差容忍度 |
| `p4.max_attempts` | int | 2 | 单句最多合成次数 |
| `p4.speech_min_s` / `speech_confidence` | float | 1.0 / 0.35 | 参考音频说话判定：最短分析时长 / 自相关置信度 |
| `p4.speech_f0_hz` / `speech_max_stable_s` | float | 220 / 0.6 | 说话判定：中位 f0 上限 Hz / 最长稳定音秒（不是歌曲音高） |
| `p4.check_dry_content` | bool | true | 干声内容体检，写 `work/tts_content_check.json` |
| `p4.require_distinct_syllables` | bool | false | 体检不合格时非 0 退出（默认只告警，避免误伤真 TTS 的同音字） |
| `p5.crossfade_ms` | float | 7 | 切字交叉淡化 |
| `p5.cut_search_ms` | float | 20 | 切口搜索半径 |
| `p5.stretch_min` / `max` | float | 0.8 / 1.25 | 伸缩比硬限制 |
| `p5.dtw` | bool | true | 是否 DTW 锁时 |
| `p5.stretch_method` | str | phase_vocoder | `phase_vocoder` 或 `wsola` |
| `p6.mix_ratio` | float | 0.0 | 特征检索混合比，0~1 |
| `p6.chunk_s` | float | 20 | SVC 分片长度 |
| `p6.crossfade_ms` | float | 12 | 分片拼接淡化（0~50ms，已接线生效） |
| `p6.check_acoustic_change` | bool | true | SVC 声学变化体检，写 `work/svc_effect_check.json` |
| `p6.require_acoustic_change` | bool | false | 检出「复制冒充 SVC」时非 0 退出（默认告警并写质量报告） |
| `tui.step_ms` | float | 5 | 左右键单步偏移毫秒（1~20） |
| `tui.coarse_factor` | int | 5 | 粗调倍率（2~10） |
| `tui.max_offset_ms` | float | 20 | 单字读音偏移上限毫秒（1~20） |
| `tui.preview_context_ms` | float | 80 | 试听当前字时的前后上下文（0~500ms） |
| `tui.preview_fade_ms` | float | 5 | 试听片段与重绘接缝淡化（1~20ms） |
| `tui.audio_player` | str | 空 | 试听播放器命令模板，必须含 `{file}`；留空只写 WAV 不自动播放 |
| `tui.player_timeout_s` | float | 30 | 播放器超时秒（1~300） |
| `tui.auto_in_all` | bool | false | `all` 是否自动插入 TUI（默认否，建议用 `--tui`） |
| `lyric_edit.mode` | str | `vocals` | 旁路输出模式：`vocals`（模型出人声、本工具混音）/ `full_mix`（模型出成品） |
| `lyric_edit.language` | str | 空 | 目标语言提示，原样透传给上游，不解析 |
| `lyric_edit.whole_song` | bool | false | true 时忽略上游 segments，整条人声用模型输出 |
| `lyric_edit.segments_json` | str | `lyric_edit_segments.json` | 上游可选写出的句级区间文件名（纯文件名） |
| `lyric_edit.max_length_diff_s` | float | 0.5 | 输出与参考音频的允许时长偏差（0~30s），超限报错 |
| `p7.vocal_gain` | float | 1.2 | 人声增益 |
| `p7.lufs` / `true_peak` / `lra` | float | -16 / -1.5 / 11 | 伴奏响度目标 |
| `p7.fade_ms` | float | 20 | 句边界淡化 |
| `p7.boundary_shift_ms` | float | 0 | 句边界微调（±50ms） |
| `p7.reverb_wet` | float | 0.12 | 内置混响湿度 |
| `p7.reverb_taps` | list | `[[31,0.55],[47,0.42],[71,0.32],[103,0.22]]` | 混响抽头 `[延迟毫秒, 增益]`，可增删 |
| `p7.ab_segment_s` | float | 2 | A/B 每段时长 |

### 后端键

每个 `backends.<kind>`（`separate` / `dereverb` / `reverb` / `align` / `f0` / `tts` / `svc` / `lyric_edit`）支持。
其中前五类（`separate` / `align` / `f0` / `tts` / `svc`）是 P1–P7 必填；`dereverb` / `reverb`
可选；`lyric_edit` 是**独立旁路专用**，不填不影响主链路，`all` 也不会用到它：

| 键 | 类型 | 含义 |
| --- | --- | --- |
| `backend` | str | `command` / `python`；`align`、`f0` 额外支持 `builtin` |
| `command` | str | 命令模板，含具名占位符 |
| `module` | str | `module:callable`，Python 入口 |
| `params` | dict | 透传给上游的额外参数（如 `timeout_s`） |
| `supports_external_f0` | bool | 仅 `svc` 需要为 true |
| `f0_format` | str | `json` / `npy`，命令行后端 f0 曲线格式 |
| `f0_callable` | str | 可选，`module:callable`，用于外部 f0 注入 |

## adapter 接入（P1–P7 五类必填 + 三类可选/旁路）

### 通用契约

```python
def run(inputs: dict, params: dict) -> dict
```

`inputs` 同时包含源路径和目标路径，`params` 包含阶段参数与 `expected_outputs`。
**凡是必须落盘的输出**（分离双轨、去混响、TTS 逐句 WAV、SVC 分片、外部混响、旁路输出），
command / python 后端都会在 `run()` 末尾检查 `expected_outputs` 里的文件是否真的生成，
没有生成即报错，不静默当成功。唯一例外是 align / f0 的 python 后端——它们允许直接
返回 `{"chars": ...}` / `{"f0_hz": ...}` 而不写文件，这两类不传该键。

**CommandAdapter** 用 `shlex.split` 解析模板，再用 `{name}` 占位替换成单个 argv 元素
（不做 shell 二次解释）。执行失败会原样打印上游 stdout/stderr，并提示检查 backend 命令。

**PythonAdapter** 支持两种签名：

1. `def fn(inputs: dict, params: dict)` —— 推荐；
2. 关键字参数签名，参数名必须能从 `inputs`/`params` 取到。

导入失败、签名不匹配、返回值不是 dict 都会抛出带修复提示的异常。

`backend=builtin` 仅用于 `align` 与 `f0`，是**无权重兜底**（能量对齐 / 自相关 f0），
精度明显低于专用模型，适合自检和跑通链路，不建议用于成品。

### 分离（separate）

命令行可用占位：`{src}` `{out_dir}` `{instrumental}` `{vocals}` `{model_dir}`。
必须生成等长的 instrumental 与 vocals 两轨，44.1k（程序会重采样并校验长度/削波）。
可选 `dereverb` 后端用 `{src}` `{dst}` 生成 `vocals_dry.wav`。

### 字级对齐（align）

传入 `{audio}`、`{chars_file}`（UTF-8 文本，每行一个字）、`{text}`、`{alignment_json}`。
Python 后端还可直接读取 `{chars}` 数组。
命令行后端应把结果写到 `{alignment_json}`，格式：

```json
{"chars": [{"char": "你", "start": 0.0, "end": 0.23}]}
```

Python 后端可直接返回 `{"chars": [...]}`。时间相对传入音频，程序会加回全局 offset。

长曲默认按 30s/2s 重叠切片（`params.p2.chunk_s` / `overlap_s` 可调），切点吸附低能量点；每片只带与该片相交的字。某片失败会回退到
能量对齐并记录日志，不会静默丢字。

### f0（f0）

传入 `{audio}`（必须是 `vocals_dry.wav`）、`{hop_s}`、`{f0_npz}`。
命令行后端写 npz（`f0_hz`、`confidence`）；Python 后端返回数组。
置信度低于阈值置 0，随后执行倍频修正、中值滤波、短空洞插值、VUV、颤音合并、
滑音保留与八度打标。

### TTS（tts）

传入 `{text}`、`{out_wav}`、`{ref}`、`{model_dir}`、`{line_id}`、`{duration_hint_s}`、
`{char_json}`。**逐句调用**，不传任何音高/旋律参数。

- 若返回 `{"chars": [...]}` 或写出 `{char_json}`，直接使用；否则用对齐 adapter 再对一次。
- 参考音频疑似说话样本时只提示，不阻断。
- 单句时长偏差超过 20% 会自动重合成一次，仍超则报错（可在 config 调整）。

#### 用 llama.cpp / llama-tts 当 TTS 后端

llama.cpp 通过 `libmtmd` 支持音频生成，`llama-tts` 能把文本直接写成 WAV，主线已支持
Qwen3-TTS-12Hz-Base 一类的模型（含参考音色克隆）；`llama-server` 另有 `/tts` 与
OpenAI 兼容的 `/v1/audio/speech`。**所以 TTS 这一格完全可以填 llama.cpp**——框架不挑
实现，只检查 `out_wav` 是否真落盘、能否重采样到 44.1 kHz、时长偏差，以及字级时间戳
数量相等 / 逐字有合法且单调的 `start`/`end`（不合法会明确告警并回退重新对齐，
不会把脏数据写进 `tts_manifest.json`）。

几个容易误会的点：

- **「12Hz」是 codec 帧率，不是音频采样率**（每帧约 80ms 音频）。输出 WAV 常见为
  24 kHz 单声道，框架 `load_audio(..., sr=44100)` 会自动重采样，不需要你先转格式。
- Base 类模型的 GGUF 通常**要两个文件**（模型本体 + mmproj），缺一不可。可以把两者
  列进 `input.weights` 让 `validate` 启动时检查存在。
- 参考音色要接到 `--tts-speaker-file`（即框架的 `{ref}`），否则「换音色」就落空，
  而且官方明确说明不提供参考音频会明显降低效果。
- 它产的是**念白/朗读**，正好是 P4 需要的干声；P5 之后仍是念白，歌唱性靠 P6 注入
  原曲 f0。TTS 自带的语气韵律必须被 P6 的 `auto_f0=False` 覆盖掉。

**接法 A：零 wrapper，直接填命令模板**（权重路径仍由你自己提供，这里不写死）：

```yaml
backends:
  tts:
    backend: command
    command: "llama-tts -m {model_dir}/model.gguf -mm {model_dir}/mmproj.gguf -p {text} --tts-lang zh --tts-speaker-file {ref} --output {out_wav}"
```

`{text}` 由 `shlex.split` 后替换成**单个 argv 元素**，中文带空格也不会被拆开。

**接法 B：用 `examples/llama_cpp_tts.py` 薄 wrapper**，多两件事：把
`{duration_hint_s}` 换算成生成帧数上限、把上游 stderr 与产物检查做干净：

```yaml
backends:
  tts:
    backend: command
    command: "python <wrapper脚本绝对路径>/llama_cpp_tts.py --text={text} --out-wav={out_wav} --ref={ref} --duration-hint-s={duration_hint_s} --line-id={line_id} --attempt={attempt} --char-json={char_json}"
```

```bash
export LLAMA_TTS_BIN=llama-tts
export LLAMA_TTS_MODEL=<模型本体.gguf 的绝对路径>
export LLAMA_TTS_MMPROJ=<mmproj.gguf 的绝对路径>
export LLAMA_TTS_LANG=zh
export LLAMA_TTS_MS_PER_FRAME=80      # 可选：每帧毫秒数，按你本地模型核对，文档说明该值随模型变化
export LLAMA_TTS_EXTRA_ARGS='["--temp","0.9"]'   # 可选：按本地版本补采样/推理参数
qupai --config my.yaml validate && qupai --config my.yaml p4
```

wrapper 的**参数名可用 `LLAMA_TTS_ARG_*` 覆盖**（如 `LLAMA_TTS_ARG_OUTPUT`），因为
llama.cpp 各版本增删过 TTS 选项，这里不把任何 CLI 签名写死；用 `llama-tts --help`
核对后填即可。若你的构建走 `llama-server` 的 HTTP 端点，改 wrapper 里的 `_run()`
即可，输入输出契约不变。

**契约核对（都会被框架检查）**：

| 项 | llama-tts 这边怎么满足 |
| --- | --- |
| 不传音高 | 命令模板不能出现 `{pitch}/{f0}/{key}/{melody}`；wrapper 也会拒绝 `EXTRA_ARGS` 里的音高参数 |
| 逐句调用 | P4 本来逐句调，长文本不会跑飞 |
| 纯干声 | 输出单声道语音 WAV；不要在 `backends.tts.params` 里开 `reverb/bgm` |
| 字级时间戳 | llama-tts 不返回时**不写 `char_json`**，框架自动回退到 align adapter 再对一次（可配 `builtin` 或 whisper.cpp） |
| 时长偏差 | `-n` 只是帧数上限、不是精确控时；偏差 >20% 会重合成一次，仍超则报错。可放宽 `params.p4.duration_tolerance`，但 P5 伸缩比仍锁在 0.8–1.25 |

**已知坑**：说话音色 ≠ 歌唱音色，参考音频若本身是说话样本，P4 会 warning 但不阻断；
部分早期构建存在重复朗读的 bug，建议用较新的 llama.cpp 构建。

**其余四格仍不能靠 llama.cpp**：`separate` / `align` / `f0` / `svc` 需要分离、强制对齐、
逐帧 f0 与「接受外部 f0 曲线」的歌声转换能力。同门的 whisper.cpp 若能给出**字级**
时间戳可包一层当 `align`；llama.cpp 的音乐生成模型不是 SVC，不接外部 f0 曲线，P6 会
按契约拒绝并提示改用歌词编辑模型，不会伪装成功。

### SVC（svc）

命令行可用：`{src}` `{dst}` `{ref}` `{model_dir}` `{f0}` `{mix_ratio}` `{chunk_index}`。
Python 后端需实现模块级函数：

```python
def set_f0_curve(values, hop_s=0.01):
    ...
```

程序会先调用它注入原曲 f0，再调用推理入口；同时传入
`auto_f0=False`、`key_shift=0`、`feature_retrieval_mix=<mix_ratio>`。
适配器必须真正关闭自动 f0 预测/自动变调，否则 TTS 的语气会覆盖原旋律。

`supports_external_f0` 必须为 true，且命令模板里要出现 `{f0}`（或 Python 模块提供
`set_f0_curve`）。否则 P6 会打印替代方案并以非 0 退出，不会伪装成功。

`mix_ratio` 越大音色越像参考、咬字越糊，建议从 0~0.3 起步。

### 歌词编辑（lyric_edit，独立旁路）

**不属于 P1–P7**，由 `qupai --config my.yaml lyric-edit` 单独调用。契约、占位符、
两种 mode 与 segments 格式见上面「跨语言 / 整首全改：歌词编辑旁路」一节。

最低要求：`command` 模板含 `{src}` `{dst}`，模型把 WAV 写到 `{dst}`；Python 后端签名为
`def edit(inputs: dict, params: dict) -> dict`。框架不认识任何模型名、不加载权重、不
臆造第三方参数，只做路径替换、进程/函数调用、产物存在性与音频契约校验。

与主链路的关键差别：**不调用 `set_f0_curve`**，不传 `{f0}` 曲线，不做字数校验。
`lyric_edit_manifest.json` 会记 `external_f0_injected: false`。

## 失败回退（已写进代码）

| 现象 | 程序行为 / 建议 |
| --- | --- |
| f0 八度乱跳 | `review.json` 标记 `f0_suspect`，提示重提 vocals_dry 或人工修 slots.json |
| 成品仍有念白感 / 和声对不上 | 检查 P6 是否真的关闭 auto_f0、key 是否为 0 |
| 咬字糊 | 降低 `p6.mix_ratio` 或换 SVC 后端 |
| 金属声 | 缩小伸缩比，或让 P4 按目标时长重合成 |
| 字数不等 / 跨语言 / 整首全改 | 不硬对齐，打印句 id 与两侧计数，提示运行 `qupai --config <cfg> lyric-edit` 后退出 |
| 旁路缺伴奏 / 缺 backend / 没写出 `{dst}` | 明确列出缺什么与提供方式（先跑 `p1` 或填 `input.instrumental` / `backends.lyric_edit`），非 0 退出 |
| 旁路输出时长偏差超限 / 削波 / segments 非法 | 报错并给出正确格式或正确输出方式，不静默截断、不忽略 |
| adapter 上游报错 | 原样透传 stderr，并提示检查 config 里的 backend 命令/模块 |
| 缺配置/类型错/文件不存在 | 启动时一次性列出所有问题，非 0 退出 |

## 自检测试

```bash
python -m pytest -q
```

测试不依赖任何模型权重，覆盖：

1. slots 时间合法且单调；
2. 改词句槽位数等于新词音节数；
3. aligned_dry 字边界误差 < 30ms（对可测槽位做 P90 硬断言；不可测时写 review 告警，不静默通过）；
4. f0 倍频跳变/空洞/VUV/八度打标/颤音合并；
5. 未改句区间与 `vocals.wav` 逐样本一致；
6. final.wav 等长、无削波、44.1k；
7. 配置缺项/类型错/路径不存在时报错可读；
8. TUI：偏移钳制/复位、序列化校验、渲染确实移动音频、保存不叠加、未改句逐样本一致、无 TTY 报错；
9. 歌词编辑旁路：跨语言/字数不等不被误拦、两种 mode、segments 合法与非法、缺伴奏可执行报错、
   上游没写出 `{dst}` 报错、削波/时长偏差拒绝、旁路不写 P2~P6 产物、`all` 不含旁路；
10. 另有一条 P1→P7 的端到端冒烟测试（假后端，仅验证接线）；
11. A 组契约（`tests/test_group_a.py`）：起音实测能测出真实延迟、恒定音量标不可测、
    P4 字级时间戳交叉校验、P90 超限确实非 0 退出、`--skip` 拒绝缺产物/模式变更/精确注入
    状态变化/旧格式边界、`doctor` 在 `exact_override` 时把 `align` 移出 blocking；
12. 单调修正：倒退保持时长、连续边界不撑开、越界重分配、活跃段断言；
13. e2e 收尾断言 `char_durations.json` 与最终 `slots.json` 的条数/cv 一致，
    `align_boundaries.json` 的 `realized_*` 不再是名义值副本；
14. B 组（`tests/test_group_b.py`）：字长参数在 builtin 对齐回退里确实透传（mock 捕获
    kwargs + 端到端两种模式不同）、`--set` 写在 stage 之后/两处合并/靠后优先、
    `validate`/`doctor`/`all --tui` 的子命令参数、精确注入与 builtin 都不构建 align adapter、
    两个注入键一致/矛盾/自动 VAD 三种场景、README 与示例配置不漏键；
15. C 组（`tests/test_group_c.py`）：python 后端没写产物在 adapter 层被拦、
    五个阶段不再把 `expected_outputs` 只给 command、P7 与旁路外部混响静默失败→报错、
    正常 reverb 后端不被误伤、脏字级时间戳被P4拒收并回退、`changed_lines` 越界是可读错误、
    只改拼音算改词且人工 pinyin 保住、f0 曲线缺帧补齐/越界报错/静音分片计数；
16. D 组（`tests/test_group_d.py`）：改新词/参数后 `--skip` 拒绝复用并自动重跑、
    无关配置与无关上游不触发重跑、旧 state 无指纹向后兼容、逐阶段配置指纹能识别
    `partial_mismatch`、SVC 复制冒充时 P6 复用被拒、`f0_usage_check.json` 四层证据齐全、
    `doctor` 打印念白排查链与验证边界。

## 本次加固（相对初版）

保留初版的 `input.*` 分层、`builtin` 无权重兜底、`state.json` 与 CLI 形态，补上了几处会破坏核心不变量或让断点续跑不可靠的缺口，完整评审见 [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md)。

**启动校验（`qupai --config my.yaml validate` 现在会拦）**
- 依赖 numpy / scipy / yaml / soundfile；可选 `input.weights` 与 `backends.*.params` 里的权重路径必须存在
- 核心不变量：`params.f0.hop_s=0.01`、伸缩比 0.8–1.25、交叉淡化 5–10ms、句边界淡化 10–30ms、边界微调 ±50ms、`mix_ratio` 0–1；`p2.chunk_s/overlap_s` 只做范围/关系校验（默认 30/2 可调）
- TTS 禁令：命令模板出现 `{pitch}/{f0}/{key}/{melody}`、params 出现音高键、或开启 `reverb/bgm` → 直接拒绝启动（音高只在 P6 注入）
- SVC 契约：声明 `supports_external_f0: true` 时命令模板必须含 `{f0}`；`auto_f0` / `key_shift` 不允许被打开
- 命令模板按后端种类校验必需占位：`{src}` / `{audio}` / `{out_wav}` / `{dst}`

**运行期**
- `slots_new.json` 只允许改 `char/pinyin`，九个保留字段（含 `idx/line/editable/f0_suspect`）逐条比对；`review.json` 有结构校验并按 `(idx,type)` 去重累积
- P5 切口钳制 ±5ms，`work/align_boundaries.json` 落盘每字切口偏移/伸缩比/实测起音；边界双契约见下「契约与自检加固」一节
- P7 `boundary_shift_ms` 钳制回名义句区间，不再侵占未改句子；`ab_compare.wav` 切换处加 smoothstep 淡化
- `--skip` 复用前按阶段校验 WAV 采样率/长度/削波与 JSON 数据契约，不通过就打日志并自动重跑该阶段
- P2 重叠切片的 f0 改为逐帧平均 + 置信度取最大，不再后片覆盖前片
- `work/log.jsonl` 记录阶段 start/done/error 与耗时；失败时按现象追加回退建议（八度乱跳 / 念白感 / 咬字糊 / 金属声 / 字数不等）
- 修复全局 `--skip/--force` 被子解析器同名参数覆盖的问题

**新增/变更项**
- 可选键：`input.weights`（list[str]，相对配置文件解析）
- 新增产物：`work/align_boundaries.json`、`work/log.jsonl`
- `state.json` 增加 `hint` 与 `reuse_validated` 字段

**后续修正：假可调键与阈值外提**
- 删除 3 个从不生效的死键：`params.p2.force`（CLI 已有 `--force`）、`params.p2.silence_db` / `params.p6.silence_db`（切点吸附用能量最小点，无 dB 阈值语义）。旧配置写了只告警、不阻断
- `params.p6.crossfade_ms` 真正接线（抽出 `crossfade_samples()`，不再是硬编码 `0.012*sr`），实际值写进 `state.json`
- `p2.chunk_s/overlap_s` 从「必须等于 30/2」降级为范围与关系校验；`hop_s=0.01` 仍是唯一写死的核心不变量
- 经验阈值改为可配：`params.p7.reverb_taps`（混响抽头）、`params.p4.speech_min_s` / `speech_confidence` / `speech_f0_hz` / `speech_max_stable_s`（参考音频「像说话」判定）
- 新增 `test_no_phantom_config_keys`：扫描 KEYSPEC 与 `ctx.param/cfg.get`，任何「声明了没接线」的键都会让 CI 失败
- 关于「写死的频率」：`44100` 采样率、`440.0` A4 基准、`builtin` 自相关 `fmin=55/fmax=1100` 是度量衡，写死合理；旋律 f0 来自运行时提取的 `slots.json`，`220Hz` 现只是 `speech_f0_hz` 的默认值，测试里的 `220+20*i` 是假数据

## 契约与自检加固（A 组）

这五项修的是「自检结果能不能信」，不涉及任何模型或歌曲特例，全部有零权重回归测试
（`tests/test_group_a.py` + `tests/test_align.py` + e2e 断言）。

**① P5 边界：不再拿名义值自证**
旧实现把 `realized_start/end` 直接抄成 `expected_start/end`，`error_ms` 装的是切口偏移，
真正的起音检测只是 advisory，所谓「<30ms 硬断言」从未生效。现在拆成两条独立指标：

| 指标 | 来源 | 判定 |
| --- | --- | --- |
| `cut_shift_ms` / `error_ms` | P5 切口相对 P4 字级时间戳（代码 ±5ms 钳制） | **硬断言** ≤5ms |
| `onset_error_ms` | 对成品 `aligned_dry.wav` 测能量起音跃变 | 可测槽位 ≥3 时对 **P90** 做 ≤30ms 硬断言 |

另加**确定性交叉校验**：P4 交回的 `chars` 时间戳必须数量等于槽位、严格单调、每字非空，
否则 P5 非 0 退出。起音跃变测不出来的槽位（恒定音量 / 连续有声 / 全静音）标
`onset_measurable=false` 且 `realized_start=null`，**不把名义值伪装成实测值**；可测数不足
时写 `boundary_unmeasurable` 到 `review.json` 并打 warning，明确说明 30ms 断言未生效。
P90 而非最大值，避免单个噪声点把整句判死。`aligned_manifest.json` 附 `boundary_contract`。

**② 单调修正不再连锁压缩**
`enforce_monotonic` 旧逻辑把倒退的 `start` 推到 `prev_end+gap` 却保留 `end`，会把该字压成
10ms 并连锁把末尾挤出歌曲。现在：倒退时**整体平移**（时长不变）→ 越过歌曲总长时按原时长
比例重分配 → 给了活跃段时断言每个字完整落在某个段内。修正明细写入
`char_durations.json` 的 `monotonic_corrections`。精确注入的标注是权威数据，不受 VAD 反向约束。

**③ 字长统计取自最终 `slots.json`**
旧实现在精对齐 / 第二次单调修正**之前**算统计，注入 `input.char_timestamps` 或切片对齐回退时
统计会与产物不符。现在从最终 slots 生成并加一致性断言（条数 + 逐条时间）。

**④ `--skip` 覆盖新增产物与配置来源**
`char_durations.json` / `vocal_regions.json` 纳入 P2 必需产物，缺任一都拒绝复用并触发重跑
（阶段自身只看 `slots.json`，缺了不会自动补）。还会校验：
- `char_durations.mode` 与当前 `params.p2.char_duration_mode` / `input.char_timestamps` 状态一致
- `char_durations.count` 与 `slots.json` 条数一致
- `vocal_regions.source`（override / auto_vad）与 `input.vocal_regions` 一致
- `align_boundaries.json` 不是缺 `onset_error_ms` 的旧格式

改了字长模式、新填精确时间戳、换活跃段来源，旧时间轴都不会被静默复用。

**⑤ `doctor` 拆开 backend 类型与时间轴来源**
旧逻辑只要 `backends.align.backend=builtin` 就把 `align` 列为 blocking。填了
`input.char_timestamps` 且 P2 实际跳过对齐 adapter 时，字边界来自运行时标注而不是猜测，
`align` 应从 blocking 移除。报告新增 `timeline_source` / `backend_weightless` /
`weightless_timelines` / `timeline_exact_override` 四个字段；`weightless_backends` 仍如实记录
backend 类型。文本报告会打印「时间轴：input.char_timestamps (exact_override)」。

## 配置生效路径加固（B 组）

A 组修的是「自检结果能不能信」，B 组修的是「配置项说了算不算」——
五个问题都是**只在一半路径生效 / 日志与实际行为不符 / 文档没跟上**，
全部零权重回归测试（`tests/test_group_b.py`）。

**① 字长参数在所有对齐路径生效**
`params.p2.char_duration_*` 原先只被 P2 粗对齐读取；`BuiltinAlignAdapter` 是 P4
在 TTS 没返回字级时间戳时的回退入口，却完全没透传，`uniform` 在那一半路径里是死键。
现在两条路径读同一组配置（mode / energy_alpha / min_ratio / max_ratio），
并加 mock 捕获 kwargs 的测试——`test_no_phantom_config_keys` 只能扫「声明了没接线」，
扫不到「只在一半路径接线」。

**② `--set` 不再强制写在 `<stage>` 之前**
`qupai --config my.yaml p2 --set params.p2.char_duration_mode=uniform` 现在可用；
`--skip` / `--force` 以及 `all` 的 `--tui` 同样两边都能写。子解析器用独立
`dest` + `SUPPRESS` 收集，再在 `_collect_overrides` 里合并，避免同名默认值把
主解析器的 `--set` 冲掉；同一键出现两次时**靠后的优先**。
`--config` / `--song` / `--lyrics` / `--new-lyrics` / `--reference-voice` /
`--model-dir` / `--work-dir` / `--log-level` 仍须写在 `<stage>` 之前
（`--help` 的 epilog 与快速开始一节都写明了）。

**③ P2 分片决策提前，日志不再误导**
旧实现无条件 `plan_chunks` + 打印「对齐切片 N 段」+ 构建 align adapter，
即便注入了精确时间戳或用 `builtin`（这两种情况下对齐根本不分片、不调 adapter）。
现在先算 `use_align_adapter / chunked`，只在真分片时构建 adapter 并打印；
其余情况打印明确理由（`精确标注优先` / `builtin 全曲时间轴` / `整曲单次对齐`），
并注明 **f0 始终按 N 段分片**。`vocal_regions.json` 新增
`align_adapter` / `used_for_timeline` 两个审计字段，`state.json` 同步。

**④ 两个注入键的一致性校验**
`input.char_timestamps` 是权威时间轴，`input.vocal_regions`（或自动 VAD）只作审计。
两者同时存在时逐字校验是否落在某个活跃段内：矛盾则打 warning、写
`exact_regions_conflict` 到 `review.json`，并在 `vocal_regions.json` 的
`char_timestamps_consistency` 里给出数量与样例；**时间轴仍以精确标注为准**，
不硬失败（自动 VAD 本就是猜测，矛盾是预期内）。一致时 `checked=true`、
`chars_outside_regions=0`，日志不再自相矛盾。

**⑤ 配置项表格补齐**
`input.vocal_regions` / `input.char_timestamps` 与 12 个 `params.*` 运行期键
（字长 4 + VAD 3 + `f0.octave_suppress` + P4 体检 2 + P6 体检 2）全部进
README 表格与 `config.example.yaml`；加文档同步测试，键名漏写会让 CI 红。

## 上游产物契约加固（C 组）

A 组修「自检能不能信」，B 组修「配置说了算不算」，C 组修
**「上游交回脏数据 / 没写产物时，框架会不会静默放行」**。
五项都是运行时契约，零权重回归测试在 `tests/test_group_c.py`。

**① `expected_outputs` 不再只给命令行后端**
P1（分离/去混响）、P4（逐句 TTS）、P6（SVC 分片）、P7 与旁路的外部混响，
原先都写成 `{"expected_outputs": [...]} if isinstance(adapter, CommandAdapter) else {}`；
python 后端从不校验，靠各阶段散落的 `.exists()` 兜底。现在与 `lyric-edit` 旁路看齐，
**必须落盘的输出对 command / python 一视同仁**地在 `BaseAdapter._check_outputs` 里检查。
唯一例外是 align / f0 的 python 后端（允许内联返回数组而不写 JSON/NPZ），这两处保留
条件式并写明原因。旁路 `lyric_edit.py` 本来就是统一写法，正好作为对照。

**② 外部混响不再「文件不存在就静默跳过」**
P7 与歌词编辑旁路都有一句 `if tmp_out.exists(): 加载`，上游返回成功却没写出 `{dst}`
时，配置里配了 reverb、产物里却没有任何混响，日志照样标完成。现在 adapter 层先拦
一次（见 ①），阶段层再兜底一次，抛 `QupaiError` 并给出「检查 `{dst}` 占位 /
或删除 `backends.reverb` 改用内置混响」的下一步。正常写出 dst 的后端不受影响
（真歌上用假 reverb 后端验证过：不写 → exit=3，写 → exit=0）。

**③ 字级时间戳结构契约前置到 P4，句 id 越界不再抛裸 `KeyError`**
P4 旧实现直接 `float(c["end"])` / `c["char"]`：上游交回缺字段、倒退、区间非法的时间戳，
要么抛裸 `KeyError`，要么一路写进 `tts_manifest.json`，到 P5 才以难懂的方式失败。
现在在写盘前复用 A 组的 `validate_tts_char_timestamps`（数量/单调/区间合法），
不合法就记 `tts_char_ts_rejected` 到 `review.json` 并回退重新对齐，回退结果再硬校验一次；
错误信息带 `source`（`TTS adapter` / `对齐 adapter 回退` / `P4 tts_manifest.json`）。
另加 `require_changed_lines()`：P4/P5/P6 统一校验 `changed_lines.json` 的句 id 在
`slots_new.json` 中存在且非空，越界时给「重跑 p3」的可操作提示，不再是 traceback。

**④ 只改拼音也是改词；自动拼音不覆盖人工标注**
`apply_new_lyrics` 旧判定只比 `orig_chars == new_chars`：在 `new_lyrics` 里写
`16|问(xin1)世间…` 这种**只改读音**的新词，句子不进 `changed_lines.json`，
下游完全不重合成，用户的新读音静默失效；同时同字位置的 pinyin 会被自动拼音覆盖掉
人工标注。现在 `tokenize` 标记 `pinyin_explicit`（内联拼音 / `pinyin_overrides` 命中），
判定改为比较 `(char, pinyin)` 二元组，只有显式拼音或换字才更新 pinyin。
顺带删掉一行 `slot["f0_suspect"] = bool(slot.get("f0_suspect", False))` 自赋值死代码。

**⑤ 外部 f0 曲线与分片逐帧对齐**
P6 旧实现 `curve[a:b]` 在曲末被 numpy 静默截断（SVC 收到比音频短的曲线），
切片为空时甚至 `continue` 丢掉整个改词分片而 `processed` 仍可能 >0。
现在按分片时长算 `expect` 帧、缺帧补 0 并写 `f0_curve_padded` 到 review；
分片起点超出整曲帧数直接报配置错误（不再被「静音跳过」掩盖）；
空/近静音分片仍跳过但计数并写 `svc_silent_chunk`。全部明细落在
`state.json` 的 `f0_curve_contract`：`expected_frames / from_curve_frames /
padded_frames / skipped_silent_chunks`。`supports_external_f0` 只证明曲线送到了，
这一条补上「长度对得上、分片没被丢」。

## 复用一致性与 SVC 有效性边界（D 组）

A 组修「自检能不能信」，B 组修「配置说了算不算」，C 组修「上游脏数据会不会静默放行」，
D 组修**「换了歌词/参数却 `--skip` 复用旧产物」**以及**「P6 跑通了但成品仍是念白」**
这两件最容易让人误判成功的事。零权重回归测试在 `tests/test_group_d.py`。

**① 阶段输入指纹**
`--skip` 原先只校验「本阶段产物自身合法 + 时间轴来源与配置一致」（A/B 组），
完全不看**输入变了没有**：改了 `input.new_lyrics`、换了参考音色、调了 `params.p6.mix_ratio`，
`all --skip` 照样七阶段全复用，用户以为新配置生效了，其实是拿旧结果冒充。
现在 `qupai/utils/fingerprint.py` 为每个阶段声明白名单依赖：
配置子集 + 外部输入文件内容 + 上游产物文件内容，按内容算 SHA256（`stage_fingerprint`）。
写进 `state.json` 的 `inputs_fingerprint`；`--skip` 时比对，不一致就拒绝复用、自动重跑该阶段，
并在 `log.jsonl` 记 `reuse_fingerprint_mismatch`。白名单按阶段声明，
改 `log_level` 不会触发全链路重跑，改 `tts_dry.wav` 也不会让 P7 无谓重跑。

**② 逐阶段配置指纹**
`state.json` 顶层与每个阶段都记 `config_fingerprint`。只跑过单阶段（例如用另一套配置
重跑 `p3`）时顶层会误报「一致」，所以 `doctor` **逐阶段**比对：
`match` / `partial_mismatch`（列出配置不一致的阶段）/ `mismatch` / `not_recorded`。
旧 `state.json` 没有指纹时只放行一次并补齐，升级不强制全量重跑。

**③ 复用不再掩盖「念白冒充歌唱」**
真歌上 `svc_effect_check.json` 已判定 `passthrough=true`（后端只是复制输入），
但 `--skip` 此前只看 `vocals_new.wav` 存在且 WAV 合法，`doctor` 报了、复用路径却毫无感觉。
现在 P6 复用前读 `svc_effect_check.json`，`passthrough` 时拒绝复用并给出
「重跑 P6 / 换真正支持外部 f0 的歌声转换模型」的提示；
`f0_usage_check.json` 结构不完整也拒绝复用。换真模型（`passthrough=false`）后不受影响。

**④ f0 使用审计：四层证据，逐层减弱**
`supports_external_f0` 只回答「后端声明了且注入通道存在」，不等于「后端用上了」。
P6 现在写 `work/f0_usage_check.json`，把这件事拆成四层：

| 层 | 内容 | 框架能否验证 |
| --- | --- | --- |
| 1 | `declared_supports_external_f0`：声明 + `{f0}` 占位 / `set_f0_curve` | ✅ 能 |
| 2 | `curve_delivered`：曲线按分片逐帧送达，帧数、缺帧补齐见 `f0_curve_contract` | ✅ 能 |
| 3 | `output_changed`：输出相对输入是否发生声学变化（只排除逐样本复制） | ✅ 能（弱证据） |
| 4 | 后端是否真读了曲线 / 输出旋律是否等于原曲 f0 / 音色是否换成参考 / 是否从念白变歌唱 | ❌ **明确标 `pitch_verified_by_framework: false`** |

第 4 层框架无权验证，文件里逐条列出 `not_verifiable` 与 `how_to_verify`（人工试听
`ab_compare.wav`、后端自检 `auto_f0=False`/`key_shift=0`、必要时重提 f0 逐帧比对）。
**把四层混为一谈，就是「P6 跑通了但成品仍是念白」的根因。**

**⑤ `doctor` 把排查链串起来**
当 `svc_passthrough` 或第 4 层标为不可验证时，报告直接打印四阶段链路：
P4 念白 → P5 锁时仍念白 → P6 唯一产生歌唱性 → P7 只搬运结果；
并给出「产物指纹」状态与可执行下一步。详见下一节。

## SVC 的逻辑与「念白」问题

### 为什么整条流水线里只有 P6 能产生歌唱

| 阶段 | 产物 | 有没有旋律 |
| --- | --- | --- |
| P4 | `tts_dry.wav` | ❌ 逐句 TTS 按新词发音的**念白**。本阶段严禁传任何音高/旋律参数 |
| P5 | `aligned_dry.wav` | ❌ 切字、伸缩、DTW 锁时，只是把念白**卡准到原曲时间轴**，仍无音高 |
| P6 | `vocals_new.wav` | ✅ 注入原曲 f0 + 歌声转换，唯一把念白变成歌唱的阶段 |
| P7 | `final.wav` | ❌ 局部替换 + 混音，只搬运 P6 结果；伴奏归一化不改变人声内容 |

**核心不变量**：音高只在 P6 通过外部 f0 曲线注入。P4 设 pitch 会让 TTS 的语气曲线
覆盖原旋律；P5 只是时间轴对齐；P7 不产生歌唱性。所以「改词段听起来还是念白」
**几乎一定是 P6 没真正生效**，与 P3/P4/P5/P7 的参数无关，调 `mix_ratio`、伸缩比、
句边界淡化都救不回来。

### P6 具体做了什么

1. **建整曲 f0 曲线**：`build_curve_from_slots(slots_new, total_frames, hop_s=0.01)`
   按绝对秒把每个槽位的 `f0_hz` / `vuv` 拼成 100fps 曲线，静音处为 0。
   曲线来自 P2 对 `vocals_dry.wav` 的提取结果（原唱的旋律），不是 TTS 生成的。
2. **圈改词区间**：从 `changed_lines.json` 取句 id，按 `slots_new.json` 的首尾时间得到
   spans，合并相邻段，再按 `params.p6.chunk_s` 切成分片（切点吸附低能量点）。
3. **逐分片注入**：对每个分片按 `f0_curve_contract` 取**等帧数**的曲线片段
   （缺帧补 0 并告警，不再静默截断），调用 `adapter.set_f0_curve(f0_vals, hop_s)`：
   - `command` 后端 → 落盘 `work/f0/f0_curve.json|npy`，路径填进命令模板的 `{f0}`；
   - `python` 后端 → 调用模块级 `set_f0_curve(values, hop_s=0.01)`。
4. **推理时强制**：`params` 传 `auto_f0=False`、`key_shift=0`、
   `feature_retrieval_mix=<mix_ratio>` —— 关闭自动 f0 预测与自动变调，
   否则 TTS 的语气 f0 会覆盖原旋律。`supports_external_f0` 必须为 `true`。
5. **拼回与体检**：分片交叉淡化拼回全长 `vocals_new.wav`；
   `svc_effect_check.json` 检查「输出是否逐样本相同」，
   `f0_usage_check.json` 记录四层证据；可配 `require_acoustic_change=true` 硬失败。

### 「念白」的三种成因（按出现频率）

1. **后端只是复制输入**（最常见，真歌自检就是这个）：
   `svc_effect_check.json` 报 `passthrough=true`，`doctor` 把它列进 `blocking` 的
   `svc_passthrough`。此时四层里第 3 层就断了，改词段必然是念白。
   → 换支持显式外部 f0 条件的歌声转换模型；只想跑通链路可保留默认告警，
   但**不能当成品**（`--skip` 现在也会拒绝复用这份伪产物）。
2. **曲线送到了，后端没读**：`declared=true`、`curve_delivered=true`、
   `output_changed=true`，但后端自行预测 f0 或仍按源音频的韵律走。
   框架**无法自动验证**这一层（第 4 层），只能靠 `how_to_verify`：
   后端内部自检是否读了 `set_f0_curve` / `{f0}` 文件，人工试听 `ab_compare.wav`，
   必要时对 `vocals_new.wav` 重提 f0 与 `slots.json` 逐帧比对（辅证，不是证明）。
   还要确认后端真的把 `auto_f0=False`、`key_shift=0` 接进推理入口，而不只是收下参数。
3. **输入本身太差**：`vocals_dry.wav` 带伴奏残留/混响 → 原曲 f0 提错（倍频、断帧），
   注入的曲线本身就是错的。看 `review.json` 的 `f0_suspect` 与
   `separation_quality.json`；先接真实分离 + dereverb + RMVPE 类 f0 模型。
   这一层即使 SVC 完美也唱不准。

另外两个容易误判的点：
- **说话音色 ≠ 歌唱音色**：参考音频即使很像，零样本 TTS 唱起来也会偏念白，
  这是模型能力问题，不是参数能完全解决的（P4 会告警但不阻断）。
- **`mix_ratio` 不产生歌唱性**：它只控制特征检索混合比（越大越像参考音色、咬字越糊），
  调它不会把念白变歌唱。

### 验证边界（必须说清）

框架能验证：声明、曲线送达与逐帧长度、输出是否发生声学变化、是否逐样本复制。
框架**不能**验证：后端是否真的按注入的 f0 生成了旋律、音色是否换成参考、
改词段是否像在唱歌。`quality_report.json` 的 `verdict` 对无权重兜底/复制冒充一律给
`demo_only`，并明确写「产物只能用于验证链路，不能当成品」。任何「P6 exit=0」
都不等于「成品是唱出来的」。

## 通用质量保障（不针对任何具体歌曲）

真实歌曲上用「全 builtin / 无权重」跑通后，暴露的不是某一首歌的参数问题，而是
框架层的通用缺陷。下面五项已修进代码，对任意歌曲生效，配置里不含任何歌曲名、
路径或写死时间。

**① 时间轴：静音感知 VAD，不再把字均分到全曲**
`P2` 先用双阈值能量包络找出人声活跃段，字只在这些段内按「压缩时间轴」分配，
前奏 / 间奏 / 尾奏的长静音不占字时间。结果写 `work/vocal_regions.json`（可审计）。
接了强制对齐模型或人工标注时，用运行时输入覆盖自动 VAD：

```yaml
input:
  vocal_regions: null   # 改成你自己的 JSON：[[24.0, 48.5], [62.0, 90.0]]（绝对秒）
```

支持 `[[start,end], ...]` 或 `{"regions": [...]}`；非法格式会打印「应以什么形式提供」并非 0 退出。
调 `params.p2.vad_percentile / vad_min_region_s / vad_max_gap_s` 可改 VAD 灵敏度。

**② f0：修「整段一致倍频」**
后处理 `_octave_fix` 依赖邻域参考；当整段都被倍频污染时参考自己也错，
`diff≈0` 检测不到。内置提取改为在 `[argmax_lag, 2*argmax_lag]` 内取「强度接近最大值」
的局部峰中 **lag 最大（频率最低）** 者，从候选阶段把高八度拉回基频。
`params.f0.octave_suppress`（默认 true）可关掉做 A/B。

**③ 分离：内置 `builtin` 后端 + 泄漏自检**
`backends.separate.backend: builtin` 用中置声道抵消做无权重粗分离（需立体声），
自适应 beta，并写 `work/separation_quality.json`（两轨相关系数、泄漏告警）。
**它如实标注「两轨互相泄漏、非模型输出」**，不伪装成分离模型结果。

**④ 堵住「假成功」**
- `P4` 干声体检 → `work/tts_content_check.json`：全静音、字片段缺失、各字片段
  频带特征几乎完全相同（疑似「按字数造 N 段嗡嗡声」）都告警。
  `params.p4.require_distinct_syllables: true` 可改成非 0 退出。
  ⚠️ 体检**不判断波形里有没有正确歌词**——那需要真实 TTS，框架不会把
  「有 N 段声音」当成「有歌词」。
- `P6` 声学变化体检 → `work/svc_effect_check.json`：`supports_external_f0` 只证明
  f0 曲线送到了，不证明后端做了转换。若输出与输入逐样本相同，识别为「复制冒充 SVC」，
  告警并写进质量报告；`params.p6.require_acoustic_change: true` 可改成非 0 退出。

**⑤ `doctor`：把失真表变成程序输出**

```bash
qupai --config my.yaml doctor          # 只体检，写 work/quality_report.json
qupai --config my.yaml all             # 跑完自动打印质量结论并写同一份报告
```

报告按当前 config 列出每类 backend 是不是无权重兜底、对应已知失真、该换什么模型，
并给出 `verdict`（`demo_only` / `model_dependent`）与 `blocking` 列表。
`demo_only` 的含义是：**产物只能用于验证链路，不能当成品**。

剩余两类必须靠模型，框架不假装解决：中文正确发音（接中文零样本 TTS）、
真正换音色并把念白转成歌唱（接支持显式外部 f0 的 SVC）。框架能做的是
确保这两格**不被复制/嗡嗡声静默冒充**，并把缺口明确列出来。

## 字长：不该全相等

真实演唱里拖长音、快字连唱、气口都会改变每字时长。上一版 VAD 把活跃段**等分**给
所有字（263 字一律 0.681 s），时间轴贴对了，节奏仍是假的。现在分三层：

**① 默认 `energy`：信号驱动的非均匀分配**
段内按 `w(t) = alpha + (1-alpha)*env(t)` 的累积密度切边界，能量高的快字更密（短）、
能量衰减的长音更疏（长），再钳制到段均值的 `[min_ratio, max_ratio]` 倍并归一化回总长。
边界仍吸附低能量点。这只是**无权重猜测**，不是真实发音边界。

**② `uniform`：保留旧行为做 A/B**

```yaml
params:
  p2:
    char_duration_mode: energy   # energy | uniform
    char_duration_energy_alpha: 0.35  # 0~1，越大越接近等分
    char_duration_min_ratio: 0.45     # 单字时长下限（相对段内均值）
    char_duration_max_ratio: 2.2      # 上限，必须大于下限
```

统计写 `work/char_durations.json`（min / median / max / std / cv）。若 `cv≈0` 且未注入
精确时间戳，会告警「这是无权重猜测而不是真实演唱节奏」。

**③ 正解：`input.char_timestamps` 精确注入**
接了 CTC 强制对齐 / 带字级时间戳的 WhisperX 类，或人工标注后，把逐字绝对秒写进
JSON 填这个键。它**优先于一切自动猜测**，P2 直接采用标注时间轴并跳过对齐 adapter：

```yaml
input:
  char_timestamps: null   # [[24.10,24.65],[24.65,25.20],...]
                          # 或 {"chars":[{"start":..,"end":..}, ...]}
```

条数必须严格等于原歌词字数（一字一槽，不自动截断/补字）；倒退/重叠/非数值/超歌曲时长
都会打印「应以什么形式提供」并非 0 退出。字数不等请走 `lyric-edit` 旁路。

**P4 会收到逐字目标时长**：新增 `char_durations_s`（JSON 数组）与
`char_durations_json`（文件路径）两个 inputs，TTS 可按它控时，让 P5 伸缩比接近 1。

> ⚠️ **这是「时长」，不是音高**。TTS 阶段仍禁止 `{pitch}/{f0}/{key}/{melody}` 等占位，
> `validate` 照常拦截；原曲旋律依旧只在 P6 通过外部 f0 曲线注入。逐字时长不产生、
> 不修改、不替代任何音高。P4 的活始终是「把字念出来」，P6 才负责「把念白弯成唱」。

## 已知限制

- 说话音色 ≠ 歌唱音色：零样本 TTS 的参考音频即使很像，唱起来也会变；这是模型能力问题，不是参数能完全解决的。
- **P1–P7 主链路**要求字数严格相等（中文一字一槽）。多字/少字、跨语言、整首全改请走
  `lyric-edit` 旁路（见上文），不要硬改主链路的槽位契约。
- **歌词编辑旁路**不注入原曲 f0，旋律保持完全由模型负责，不提供 P1–P7 那种逐帧保旋律
  保证；`full_mix` 模式连伴奏也由模型生成。成品必须靠 `ab_compare.wav` 人工验收。
- P5 产物只是对齐后的念白，不是唱；歌唱性完全依赖 P6 的外部 f0 注入。
- 内置 align/f0 只是兜底，成品质量取决于你接入的模型。
- 颤音合并、八度修正都是规则型 DSP，极端演唱（强颤音、真假声快速切换）需要人工复核 `review.json`。
