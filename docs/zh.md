# StepRelay 中文快速开始

仓库提供两个可独立安装的包。`steprelay-video` 负责调度与生成，`seam-metrics` 负责接缝评测。下面的安装命令在仓库根目录执行。

**模型范围。** SolarWM Wan2.2-5B SGF Stage 2 和 minWM Hunyuan 1.5 Action2V DMD 支持单卡验证和两至四卡流水线。SolarWM-H3 提供实验性回调，沿用上游序列并行。[每个模型 64 对的质量复核](validation.md#paired-quality-checks)中，Wan、Hunyuan 和 H3 分别有 2、0、3 对出现明显的额外退化。Hunyuan 有 15 对在两侧都出现失真。复核基于关键帧与局部窗口，不能据此推断总体失败率或保证无损。

## 在 CPU 上跑通调度和评测

```sh
python -m pip install ./steprelay ./seam_metrics
python examples/custom_model.py --report review
```

打开 `review/index.html` 查看逐边界结果。示例用合成数据核对原生串行输出、首块一致性和报告生成。重复运行时请换一个新目录。在 Apple 芯片的 Mac 上，若导入 PyTorch 2.16 时出现 Xbyak 错误，可在独立的 Python 3.12 环境中安装 `torch==2.8.0`，见[已验证环境](validation.md#installed-package-checks)。单独评测视频可直接跳到[评测说明](../seam_metrics/README.md)。

![三个视频块的四卡调度](schedule.svg)

以 A、B、C 三个视频块为例。第 3 个时间槽中，B 用 A 第一次干净预测的重编码结果启动。第 4 个时间槽中，B 的第二步已经可以读取 A 更新后的预测。图中 D 表示去噪，KV 表示重编码，下标从零开始。每格表示逻辑顺序，实际耗时取决于算子和通信。

## 接入自己的自回归视频模型

安装 `python -m pip install ./steprelay`，再运行 `python examples/custom_model.py`。这个[完整示例](../examples/custom_model.py)用 CPU 即可执行，包含独立的串行对照，不需要下载权重。

模型需要支持单步去噪和干净历史编码。已有推理代码可以保留模型加载、文本编码、采样器和视频解码逻辑。假设已有 `sample_step(x, step, prompt, past)` 和 `update_history(clean, past)` 两个方法，可以直接绑定。首次验证时，先用相同的噪声和条件生成原生串行输出 `native_latents`。

```python
from steprelay import accelerate, bind_step

runner = accelerate(
    model,
    num_steps=4,
    chunk_size=3,
    denoise_fn=bind_step(model.sample_step, "step", "condition", "cache"),
    encode_fn=bind_step(model.update_history, "cache"),
)
candidate, standard = runner.compare(
    noise, condition=condition, reference=native_latents, seed=42
)
```

- `bind_step` 自动传入第一个张量，后续参数按顺序取自 `StepContext`。需要关键字时可写成 `bind_step(model.sample_step, "step", prompt="condition", past="cache")`。
- `sample_step` 返回 `(干净预测, 下一步输入)`，最后一步可直接返回最终潜变量。`step` 是从零开始的索引。若需转换实际时间步或从速度预测还原干净潜变量，可以传入自定义函数 `denoise_fn(model, x, ctx)`。
- `update_history` 按原生串行方式重编码干净预测，可返回当前块的 KV 或追加当前块后的完整可见缓存。需要额外处理时可传入 `encode_fn(model, clean, ctx)`。两次前向各自使用该次的 `ctx.cache`，重编码时可能读到更新的历史。
- `ctx.condition` 是本次请求的条件。`ctx.chunk` 是块编号。`ctx.frame_start` 和 `ctx.history_start` 分别是当前块与可见历史的起始潜帧索引。`window` 的单位是块。
- 如果模型已有 `denoise_step(x, ctx)` 和 `encode_clean(clean, ctx)`，并声明了 `num_steps` 和 `chunk_size`，直接调用 `accelerate(model)` 即可。缺少的参数可在接入时显式传入。

### 选择缓存格式

通过 `from steprelay import KVCache` 导入预设，在 `accelerate` 里传入 `cache=...`。`dim` 是单个 K 或 V 张量中 token 所在的轴。

| 现有模型的缓存 | 预设 | 第一块读取的历史 |
| --- | --- | --- |
| 单独一对 `(K,V)`，形状 `[B,H,T,D]` | `KVCache.pair()` | `None` |
| 每层一对 `(K,V)`，形状 `[B,H,T,D]` | `KVCache.pairs()`，默认 | `None` |
| 统一打包的张量 | `KVCache.tensor(dim=1)` | `None` |
| 每层一个字典 | `KVCache.layers(dim=2, keys=("k_vision","v_vision"))` | 空列表或初始化的各层字典 |
| 原地写入、预分配缓存 | `KVCache.preallocated(init_cache, tokens_per_frame=n)` | 已分配的缓冲区，有效历史长度为零 |

预分配模式额外需要 `init_cache(model, noise, condition)`，每次请求只调用一次。它应返回每层含 `k`、`v` 的字典列表，容量要能容纳可见历史和当前块。每次前向前都会清空当前块的写入位置，避免沿用带噪的 KV。编码函数将当前块写到有效历史的末尾后可返回 `None`。参考[原地写入缓存的测试](../tests/test_adapters.py)。

### 验证结果

在单进程上用至少两个块运行上述 `compare`。它会先核对整个标准分支与原生串行输出，再运行 StepRelay 并核对首块。两项检查复用同一次标准推理。设置 `rtol=0, atol=0` 可逐元素严格比较。随机采样需对齐每一步的噪声。若只验证串行分支，使用 `runner.check_reference(noise, native_latents, condition=condition, seed=42)`。

后续配对可省略 `reference`。只做一次生成时用 `runner.generate(noise, condition=condition, seed=42)`。多卡时每个进程绑定 `distributed=True`，用相同的模型、条件和噪声与单卡 StepRelay 比较。

安装 `python -m pip install ./seam_metrics` 后，可以直接评测上面的两个输出，保留每条视频的独立结果。

```python
from seam_metrics import evaluate_batch, rank_clips, write_report

scores = evaluate_batch(candidate, reference=standard, chunk_size=runner.chunk_size)
print(rank_clips(scores, by="peak")[:8])
write_report(scores, "review")
```

通用执行器要求分块等长，输入输出使用 `[B,T,C,H,W]`。各层传输的 KV 需要能打包为固定形状的张量，与本卡潜变量放在同一设备上。KV 精度允许独立选择 FP16、BF16、FP32 或 FP64，同一次生成的各层、各步和各卡须一致。特殊首块、注意力汇聚 token、环形缓存等情形需要定制处理。详见[接口指南](adapters.md)和[底层适配器协议](../steprelay/README.md#adapter-contract)。

用下面的命令验证多卡通信，无需下载权重。它会把多卡输出与单卡 StepRelay 逐块做精确比较。把进程数改成 3 或 4 可以验证其他分配方式。

```sh
torchrun --standalone --nnodes=1 --node-rank=0 --nproc-per-node=2 examples/custom_model.py --distributed
```

## 按卡数选择运行方式

先用 `steprelay-run wan --dry-run` 或 `steprelay-run hunyuan --dry-run` 查看分配。无需权重。在没有 CUDA 的机器上也能预览，`cuda_count_sufficient=false` 表示本机可见卡数不足。默认 `--gpus auto` 依次选择可见 GPU，最多用 `4 - offset` 张。每张卡都要能放下完整模型。共享机器请先用 `CUDA_VISIBLE_DEVICES` 限定可用卡，程序不会判断卡是否空闲。

**单请求优先用四卡。** 下表使用 H100 80 GB，按默认四步调度（`offset=0`）运行。每个模型各测 8 条输入，加速比取逐条配对结果的中位数，基线为采用相同算子优化的单卡标准解码。

在完整生成命令后加 `--preflight` 可检查可见卡数、模块和所需文件路径，不加载权重、启动进程或创建目录。运行 `steprelay-run --version` 和 `seam-eval --version` 可查看两个包各自的版本。下表沿用 0.8.x 的实测数据。

| 卡数 | 第 0 至 3 步对应的卡 | Wan 2.2（81 帧） | Hunyuan 1.5（77 帧） | 配置建议 |
| ---: | --- | ---: | ---: | --- |
| 1 | `0 0 0 0` | 0.65× | 0.69× | 用于验证输出。单卡无法重叠计算，重编码会增加耗时。需要低延迟时用标准解码 `--gpus 1 --offset 3`。 |
| 2 | `0 0 1 1` | 1.08× | 1.04× | 能启动流水线，收益较小，建议在目标机器上复测。 |
| 3 | `0 0 1 2` | 1.17× | 1.15× | 前两步仍共享一张卡，适合只有三张卡可用的情况。 |
| 4 | `0 1 2 3` | **1.92×** | **1.76×** | 每卡负责一步。指定 `--gpus 4` 或用默认的 `--gpus auto`。多余的卡可分组处理其他请求。 |

**输出一致性。** 在同一输入和种子下，两种模型的 2、3、4 卡完整 BF16 潜变量均与单卡 StepRelay 逐元素一致（48/48，最大绝对误差为 0）。64 次运行的首块均与标准解码一致。后续块会提前读取历史，完整输出与标准解码有差异。[验收细节](validation.md#gpu-scaling-checks)

`--gpus 1` 到 `--gpus 4` 可以手动选卡数。调度策略与卡数分别控制。`--benchmark` 会自动做配对对照，双方各预热一次、测三次。每次取最慢进程的耗时，按两边中位数计算加速比。计时包括去噪、重编码和通信，不含进程启动、模型加载、输入编码和视频解码。小于 1 表示串行更快。`run.json` 保存原始计时、设备名、PyTorch 与 CUDA 版本，以及各轮、各卡中最高的 PyTorch 显存分配量。报告的 `clips.csv` 提供峰值显存（GiB）和去噪帧率（解码帧数除以去噪秒数）。该帧率不包含 VAE 解码时间。建议固定条件、种子和算子，在不同输出目录复测。

### Wan 的工程优化和测速口径

默认 `--wan-optimizations auto`。在适配的 NVIDIA BF16 环境中，程序只更新变化的 KV，把索引留在 CPU 上，并在一次前向的各层间共享相机投影和旋转位置网格。默认用 PyTorch 应用旋转位置编码。显式指定 `torch` 的行为与 `auto` 相同，选 `off` 可关闭这组优化。通过 Python 接入时使用 `accelerate(runtime, wan_optimizations="auto")`。需要完整缓存优化时使用 `torch.no_grad()`。Hunyuan 和 H3 的算子不受影响。

| 选项 | 测量内容 |
| --- | --- |
| `--benchmark` | 双方都用默认优化，比较各自去噪耗时 |
| `--benchmark --stock-reference` | 对单卡完整历史参照关闭工程优化，计算部署总加速比 |
| `--benchmark --wan-optimizations off` | 双方都关闭这组工程优化，复测原适配器 |

四卡 Wan 在双方均开启优化时为 **1.92×**。仅对单卡标准参照关闭优化时为 **3.26×**，包含调度与算子优化的共同收益。参照使用包内标准调度。`run.json` 和评测 CSV 会记录双方的优化模式。每种测速口径请放在独立目录。

## 用首帧和提示词生成视频

先按[模型安装说明](models.md)准备上游代码、依赖与权重。两个模型可以使用各自的上游环境。仓库不分发权重，也不会自动下载模型。以下命令使用 Linux 和 CUDA，由启动器根据可见卡数分配步骤，无需另套 `torchrun`。

```sh
python -m pip install './steprelay[run]' './seam_metrics[video,tensors]'
```

**SolarWM Wan2.2-5B** 使用 81 帧 SGF Stage 2 学生模型。把 `BASE` 指向包含 `vae`、`text_encoder`、`tokenizer` 的基础模型目录，`CHECKPOINT` 指向学生模型的 `model.pt` 文件。将 SolarWM 代码目录加入 `PYTHONPATH`。

```sh
steprelay-run wan --base "$BASE" --checkpoint "$CHECKPOINT" \
  --image first.png --prompt "The camera moves forward along the street." \
  --camera camera.npz --seed 42 --compare --out wan/clip01
seam-eval --run wan/clip01 --report wan-scores --plots wan-plots
```

相机文件需包含 `c2w`，至少提供按 16 fps 采样的 81 个相机位姿。省略 `--camera` 时相机固定。首帧按比例居中裁剪至 864 × 480。

**minWM Hunyuan 1.5** 使用 Action2V DMD 模型。将 `HY_BASE` 指向包含 `vae`、`text_encoder/llm`、`vision_encoder/siglip` 的模型目录，`DMD` 指向 DMD 权重与配置所在目录。

```sh
steprelay-run hunyuan --base "$HY_BASE" --checkpoint "$DMD" \
  --image first.png --prompt "A smooth tracking shot." \
  --camera 'w*19' --seed 42 --compare --out hy/clip01
seam-eval --run hy/clip01 --plots hy-plots --out hy-scores.json
```

`--camera` 接受 minWM 的轨迹语法，默认使用 `w*19`。这套配置生成 20 个潜帧，解码后得到 77 帧视频。

- `--compare` 复用同一份输入和随机噪声，额外生成一条完整历史的单卡参照。两条视频的首块没有历史可读，通常应一致。`run.json` 中的 `first_chunk` 记录是否完全一致和最大绝对差，出现差异时会提示检查输入、随机数、计算精度与算子。去掉 `--compare` 即可只生成候选视频。
- `--latents-only` 跳过视频解码。准备好了条件张量时可用 `--condition input.safetensors` 代替首帧、提示词和相机。
- 输出使用新目录。`candidate` 和 `standard` 分别对应候选与参照，各有 MP4 与 safetensors 文件。`run.json` 保存调度、种子和分块信息。生成失败时不保留半成品。

## 直接复用现有推理对象

在对应的上游环境中安装 `python -m pip install ./steprelay`。根据已加载的模型选择下列一种写法。

```python
from steprelay import accelerate

# SolarWM Wan2.2-5B
z = accelerate(runtime).generate(
    noise, condition=condition, camera=camera, first_latent=first_latent, seed=42
)

# minWM Hunyuan 1.5
z = accelerate(model).generate(noise, batch=batch)
```

两者均使用 `[B,T,C,H,W]`。多卡时每个进程加载相同权重，初始化通信组，再向 `accelerate` 传入 `distributed=True`。四步模型默认按 0、1、2、3 读取前一块的预测。`offset=3` 始终读取最终历史。具体参数见[模型接口](models.md)。

### SolarWM-H3

请固定序列并行卡数、算子和精度，在同一配置内生成配对结果。H3 使用上游的 `h3_sgf_rollout`。每次生成新建一个 `SolarH3()`，传给 `inference_forward`。这条路径只改变各步读取的历史，不提供跨去噪步的流水线加速。

使用配对接口时，按上游方式准备输入和 25 个潜帧的噪声。每个序列并行进程都要调用 `compare_h3`。两次采样从相同的随机数状态开始，分别使用完整历史与默认调度。用前 22 个潜帧评测，布局为 `[B,C,T,H,W]`，最后一个块只有两个潜帧。

```python
import torch.distributed as dist
from steprelay.adapters import compare_h3

candidate, standard = compare_h3(model, inputs, noise, generator)
if not dist.is_initialized() or dist.get_rank() == 0:
    from seam_metrics import evaluate

    scores = evaluate(candidate, reference=standard, profile="h3")
    print(scores["delta_R"], scores["delta_per_boundary"])
```

## 一次导出分数和边界明细

`seam-eval --runs wan --report wan-report --top 8` 会逐个读取 `wan` 目录下的运行子目录。单次实验可换成 `--run wan/clip01`。报告请放到输入目录之外的新目录。

- 打开 `index.html` 可离线搜索、切换整段均值和局部峰值排序，点击边界查看两条逐帧变化曲线。`--top 8` 在终端分别列出潜变量和像素的前八条，完整结果仍全部写入报告。
- `ranking.csv` 同时保留两种排名。配对时按 ΔR 排序，峰值为带符号的最大单边界增量。未配对时按 R 排序。峰值适合安排复看顺序，不能凭高分判定接缝，也应抽查低分视频。
- `clips.csv` 每行给出一条视频在一个评测空间的结果。用 `--benchmark` 时还会列出卡数、两种去噪时间和加速比。
- `boundaries.csv` 列出每次跨块过渡。按 `delta_R` 降序查找局部跳变。潜帧和像素帧的下标分别从零开始。
- `scores.json` 保留完整数据和按卡数汇总的测速结果。重复测同一条输入时，不能把它当成多个独立的质量样本。

## 单独评测自己的模型

只处理 NumPy 数组时安装 `python -m pip install ./seam_metrics` 即可。处理视频与 safetensors 时，安装两个可选依赖。评测不需要 PyTorch 或 GPU。每个文件夹内按同名文件配对，输入视频保持相同帧率、分辨率和边界约定。

```sh
python -m pip install './seam_metrics[video,tensors]'
seam-eval --video generated.mp4 --reference standard.mp4 --profile wan --out pixel.json
seam-eval --latents generated.safetensors --reference standard.safetensors --chunk-size 3 --bands --out latent.json
```

批量打分可直接用 `seam-eval --videos candidate/ --reference standard/ --profile wan --report review --top 8`。两边按同名文件配对。只需单表时，将 `--report review` 换为 `--out scores.csv`。CSV 为每条视频的每种评测类型各写一行。`delta_R` 是整段增量，`max_delta_frame` 和 `max_delta_R` 给出增量最大的边界位置和局部增量。潜变量帧号与解码视频帧号分别计算。改用 `--out scores.json` 可查看逐边界明细和汇总统计。

`--profile wan` 对应上述 81 帧方案，`--profile hunyuan` 对应 77 帧方案。`--profile h3` 仅适用于上述 22 个潜帧，边界在 5、10、15、20。H3 的解码时间轴不满足固定步幅假设，评测像素时请自行核实对应帧。其他分块方式请通过 `--boundaries` 指定新块首帧从零开始的索引。可以对一个生成目录使用 `--run`，也可以将同一配置的多个目录放在一个父目录下，使用 `seam-eval --runs hy --out summary.json --plots reports` 汇总。图表请放在待测目录外。

- `R` 衡量边界变化相对块内变化的强度。提供配对参照时，`delta_R` 是候选 R 减去标准 R。`boundaries` 和 `delta_per_boundary` 按顺序对应，可定位增幅较大的边界。
- 参照应固定模型、首帧、提示词、相机、采样器和噪声。块内运动增大会影响分母，负的 ΔR 不能单独证明整体质量更好。
- 像素评测默认每条边裁掉 12 像素，在各边界前后 4 帧处选择块内参考过渡。潜变量评测使用全部块内过渡，另支持低、中、高三个空间频段。两类结果应分别报告。

[完整评测协议](../seam_metrics/README.md) · [自定义适配器](../steprelay/README.md#adapter-contract) · [验证范围](validation.md)

本仓库代码采用 [Apache-2.0](../LICENSE) 许可证。模型代码、权重与数据的许可见[上游项目](attribution.md)。
