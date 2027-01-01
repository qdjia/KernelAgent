# KernelAgent

在 Windows 上分析 PyTorch 推理源码，用真实 GPU 测量决定是否采用补丁。提供一个可信的 Python 文件，输出热点、候选 diff、正确性结果、逐轮延迟和可离线核验的证据包。

## 证据驱动的搜索

```mermaid
flowchart LR
    S[源码与输入] --> G[Visible 计算图与 GPU 证据]
    G --> P[区域约束与本地候选]
    P --> V[正确性与完整入口配对]
    V -->|反事实评测| C[冻结 Visible 并收齐各策略提案]
    C -->|去重后测量| H
    V -->|未通过且预算足够| A[本地搜索或模型组合调度]
    A --> V
    V -->|冻结候选| H[Selection 独立筛选]
    H --> I[每条策略冻结一个实现]
    I -->|两次新进程确认都通过| F[新进程 Final 与部署成本]
    F --> R[发布补丁或保留原实现]
```

`optimize discover` 默认在本机决策。加 `--agent early` 可在 Visible 完整入口通过后结束探索，`--agent grid` 使用同一提前停止条件，按固定顺序试启动配置。`--agent adaptive` 先测本地候选，存在可验证的替代路线时才请求模型。加 `--memory` 可读入[已验证经验](#跨任务经验)。历史失败可以延后候选，无法否决本次实测。数值冲突优先降序，其余矛盾仅参考。只有相同布局或相同语义的兼容连续尺度可优先测试，存储偏移、连续性或广播语义变化不给予优先级。

模型只接收 Visible 区域、已测记录、可选历史提示与剩余预算，在 adaptive 模式组合合法变换或停止。程序校验引用，将同区域修订关联到实际父候选的最后测量阶段。解释里的硬件原因是待验证假设。Selection 和 Final 不进入搜索反馈。每轮的 `default / effective / proposed / executed / deployed` 依次记录本地默认、应用策略后的默认、模型提案、执行动作和部署状态。只有执行了不同于有效默认的模型提案才计为改变决策。

### 在本机运行与核验

```powershell
# 在仓库根目录，无需 GPU、模型权重或 API。保留 portfolio 下的历史依赖包。
uv run --locked --isolated python -m benchmarks.counterfactual portfolio/semantic.zip
uv run --locked --isolated python -m benchmarks.counterfactual portfolio/matched.zip
uv run --locked --isolated python -m benchmarks.counterfactual portfolio/economy.zip
uv run --locked --isolated python -m benchmarks.counterfactual portfolio/confirmation.zip
uv run --locked --isolated python -m benchmarks.counterfactual portfolio/verified.zip

# 已配置 CUDA 和编译依赖的环境。换成自己的可信单文件即可，重复同一命令可续跑。
$src = 'examples/source/gated_projection.py'
uv run --no-sync kernelagent optimize discover $src --run results/local12 --agent adaptive --max-model-calls 0 --expected-calls 1000000 --max-candidates 3 --pair-budget 258
uv run --no-sync kernelagent optimize verify results/local12

# 可选，三候选预算内最多两次模型请求，包含修正，只发送 Visible 信息和合法操作
uv run --no-sync --env-file .env kernelagent optimize discover $src --run results/agent12 --agent adaptive --expected-calls 1000000 --max-model-calls 2
uv run --no-sync kernelagent optimize verify results/agent12
```

在运行目录查看 `region.json` 的 `decisions`、`trials`、`reason` 和 `economics`。只有 `recommended=true` 时才在根目录发布 `experiment.py` 和 `experiment.diff`。复制前者可导出实现，保留相同的 PyTorch、Triton、设备和输入契约。对可重新生成输入的可信推荐运行 `uv run --no-sync kernelagent optimize rebuild results/agent12`。候选子目录仅供审查。

**验证执行**　用 Kineto 将标记范围内同线程的 CUDA 启动按 correlation ID 连到设备活动。Triton 核对调用次数、源码与编译身份、符号、grid、线程块和 warp 配置。Inductor 检查编译图数和 FX 调用范围，允许一次图执行包含多个 Kernel。空记录或关联缺失只复核一次。Windows 长进程可能缺失追踪开头的设备记录。基线在独立范围预热 64 次，候选在独立范围用 32 次 CUDA 加法自检，仅在关联不完整时再用 256 次。自检不参与目标身份确认、区域耗时或 CUDA Events 计时。自检和目标均无记录时标记采集不可用。旧包按原协议核验。归档保留关联凭据，不能从中重建整条原始时间线。

新任务采用 v12，旧归档按原协议复算。零时长活动无效，完整替换核对全部启动，部分替换允许入口的其他辅助计算。程序从冻结的输入端口、设备编号、生成符号和调度参数推导各场景的启动形状，部署与重建分别核对。Inductor 在追踪前和追踪中交叉核对实际调用包装器的 FX 缓存键与生成符号。无法观测的外部库路径不计为已确认。旧记录没有设备编号时，固定对照只能交叉核对独立局部追踪。这些检查用于发现证据矛盾，无法鉴定采集机器的真实性。

**判断收益**　探索阶段的局部波动不直接否决后续候选。只有执行和数值通过、Visible 和 Selection 局部与完整入口点估计均超过 2% 才能入围。按较弱场景的入口点估计选定一个实现，连同输入、代码和预算封存。只重测这一个，结果不回流给模型。确认沿用这两个场景的张量，独立性来自新的进程和样本。Final 另留一组数据，只用于最终验证。

默认两个新进程各用 Visible 原实现两轮 A/A 选择块大小（目标 2 ms，每块 32、64 或 128 次），再在两个场景做完整入口双侧 A/A 和换序 A/B。每组预热 128 次，每轮 21 块、3 轮，每轮差都要超过噪声和基线的 2%。共预留 40 对，禁止加测翻盘。确认内不稳定、跨进程同负载基线漂移、混合进程的中断样本均不能发布。Final 和重建另起进程。中断导致的缺失墙钟记作未知。

### 何时继续搜索，何时部署

`neighbor` 不调用模型，优先测试已测有效配置附近的行数、块和 warp 数。若入口回退，尝试不同执行路径。`adaptive` 可请求模型，`--max-model-calls 0` 禁用请求。候选、配对和请求是硬上限。开始新候选前按最坏情况保留局部、完整入口、Selection 和两轮确认的配对额度。默认摘要显示决策及证据路径，`--full` 查看完整记录。

- **启动**　以原实现的 Visible 延迟乘预计调用次数，估算在原延迟不变且候选耗时为零时最多能节省的时间。v12 仅将它与下一次 Visible 实验的同机历史中位数（2,248 ms）比较。这个预算启发式不能证明一定亏损。selection 和 feedback 保留显式请求行为。
- **继续**　局部与完整入口都通过初筛才计入暂定最快实现，仍不能抵扣上述上限。单条稳定结果旁还有可试配置时，先试一个不同的本地配置；已有多个入围选项且其中一个稳定，或历史方案本次重新入围时，可提前送审。数值失败、候选冲突等有选择的情况才考虑请求模型。下一条路径的估计包含 Visible、Selection，尚无可送审路径时再计确认、Final 与重建。模型等待另计。已花费时间只影响总账。估计取自 v10 同机小样本，不能替代实测。
- **部署**　新进程确认、Final 与独立重建有否决权。已完成搜索后按部署启动和稳态差额决定是否替换。完整投资回本量 `full_payback` 另计已发生的搜索、API、确认、Final 和重建。中断丢失的墙钟保持未知。

### 从陌生代码找到可测的改动

先看 `region.json` 的 `hotspots` 和 `regions`。按源码行和图依赖分段，库调用保留，共享结果只能从边界输出。检查 `skip` 可看到跳过的原因。按可归因的单次 GPU 活动时长乘以「可能省去的启动比例 + 内部写回和一次重读占逻辑流量的比例」排序，逐元素除以 2，含归约除以 3。最多保留三个区域。逻辑字节、算术强度和瓶颈假设均为估算，不代表实测带宽或加速比。只在支持的连续二维 FP16/FP32 输入上生成行融合，宽度不超过 4096，可广播列向量、行向量或每特征权重。浮点顺序和每步半精度舍入仍须验证。

[三项新入口与实测证据](portfolio/semantic.zip)使用 SmolLM2-135M-Instruct 的 Prefill 输入。前两项使用真实激活构造新计算，第三项提取第 12 层 MLP 门控至下一层输入归一化，包含投影与残差，边界输出逐元素对齐。下表是首个候选在 Visible 上的完整入口点估计，单位 µs。配对加速比按逐轮比值汇总。

| 入口 | 可执行区域 | 原实现 → 候选 | 结果 |
|---|---:|---:|---|
| modulate | 1 | 38.96 → 26.62 | FP16 特征广播门控从四次启动融合到一次，Selection 局部收益不足 |
| pool | 2 | 85.53 → 96.74 | 保留 Softmax，前后区域各自尝试，测量不确定 |
| join | 2 | 142.62 → 100.20 | 优先替换残差归一化，两次新进程确认均不稳定 |

关闭经验迁移。相同控制器下，本地策略和模型策略均交付 0/3，按各自路径累计成本为 80.82 和 62.34 秒。模型两次提前停止，另一个任务两次调度无效后使用默认方案。固定编译首选区域的 Inductor 对照也交付 0/3。没有新增部署收益或可报告的回本次数。复算时按区域排名查看候选的 `observations`，用候选 ID 在包内定位 `experiment.diff` 和配对记录。包中试验代码不代表发布推荐。

```powershell
# 真实采集需要已固定的本地权重和 API，最多六次请求。中断后保持目录和参数不变。
uv run --no-sync --env-file .env python -m benchmarks.semantic results/semantic-new --assets results/model-assets --live --publish results/semantic-new.zip
```

### 模型改变了哪些决策

[匹配对照与原始样本](portfolio/matched.zip)使用 RTX 4060 Laptop 的 SmolLM2 真实 Prefill 输入。先冻结六项任务和来自 [v10](portfolio/confirmation.zip) 的一份已交付配置。每组最多三个候选、258 对，模型策略每任务最多两次请求含纠错。各策略共享首个测量，之后只读自身历史，每轮先封存动作再合并执行。Adaptive-Local 和 Adaptive-Model 共用控制器，只有后者可采用模型建议。Combined 有独立抽样，仅描述整体效果。

| 策略 | 交付 | 逻辑配对 | 完整成本（秒） | 百万次净节省（秒） |
|---|---:|---:|---:|---:|
| Early | 0/6 | 111 | 22.13 | −22.13 |
| Local | 2/6 | 362 | 76.99 | 31.06 |
| Grid | 2/6 | 353 | 75.88 | 32.17 |
| Neighbor | 2/6 | 362 | 75.67 | 46.21 |
| Memory | 2/6 | 326 | 73.03 | 35.02 |
| Adaptive-Local | 2/6 | 326 | 72.41 | 53.50 |
| Adaptive-Model | 2/6 | 272 | 89.11 | 30.04 |
| Combined | 2/6 | 290 | 77.55 | 48.36 |

每项按 100 万次调用取两个场景中较低的节省，扣除准备、搜索、API、确认、部署与重建，失败任务只扣成本。八组共同完整 6/6，缺失 0。跨组复用测量，逻辑成本不相加。相同 GPU 预算不等于相同墙钟预算。

- Qwen4-35B-A3B 在 Adaptive-Model 请求 10 次，6 次改变执行，涉及 5 个任务，新增独立交付 0。与 Adaptive-Local 相比净节省减少 23.46 秒。两组均交付 PreNorm 和残差归一化。PreNorm 模型选择 Inductor 后遇到重编译，实际交付来自后续本地回退。候选间 12 组换序直测均无明确胜者。
- 第 17 层 PreNorm 同任务复用相对 Local 提前测试了同一胜者，132 → 96 对，节省 3.80 秒。跨层 0/3。第 9 层有一个元素跨过 FP16 舍入边界，第 6、13 层缺少足够的分派证据。陌生的第 11 层 MLP 尾段也缺少分派证据。无法据此判断这些候选的真实速度。
- 查看 `round-*.json` 的共同历史指纹与执行动作、`choices.json` 的冻结选择及 `metrics.json` 的明细。离线命令从相同前缀的首次分歧重建归因。仅同意默认动作、回退和停止不算新增实现。模型是否收到经验另计。

有模型资产和 API 授权时可重新采集，最多 24 次请求。中断后重复同一命令，保留运行目录。已落盘请求可复用，请求发出但响应尚未持久化时无法保证只计费一次。已生成的 ZIP 不覆盖。

```powershell
uv run --no-sync --env-file .env python -m benchmarks.matched results/k-new12 --assets results/model-assets --live --publish results/k-new12.zip
```

### 历史实测 · v11 七组对照

[七组实测](portfolio/economy.zip)使用第 17 层 PreNorm、SwiGLU 回归及两个新增入口，另行冻结第 9 层 PreNorm 迁移。每组每任务最多 3 候选、258 对，按每场景 100 万次调用评估部署。SmolLM2-135M-Instruct 权重版本 `c134cb42e51e0d1f29041149173377c623c99b25`。前向捕获 Prefill，适配输出与 [Transformers 4.57.6 Llama](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py)（Apache-2.0）逐元素核对。残差归一化只返回归一化结果，不包含后续残差消费者。RoPE 只测一个真实查询头的乘加，旋转与布局准备在计时外。

| 策略 | 已交付 / 任务 | 逻辑配对 | PreNorm 部署比 | 残差归一化部署比 |
|---|---:|---:|---:|---:|
| Early | 0/5 | 158 | — | — |
| Local | 2/5 | 486 | 3.143× | 3.495× |
| Grid | 2/5 | 432 | 3.143× | 3.540× |
| Neighbor | 2/5 | 441 | 3.700× | 3.495× |
| Memory | 2/5 | 423 | 3.143× | 3.495× |
| Agent | 0/5 | 158 | — | — |
| Agent + Memory | 1/5 | 234 | 3.143× | — |

PreNorm 同任务复用从 150 对降至 114 对，交付 30.67 → 26.66 秒。跨层复用遭遇数值否决。其余三项均未发布。真实 Qwen4-35B-A3B 的 4 次调用全部选择停止，共 3659 tokens、3.27 秒。所有已交付的不同方案及三个历史配置在 Visible、Selection 上分别换向直测，10 组场景对照均无法区分胜者。相对基线的比值不能证明候选间胜负。核对归档中的 `metrics.json`、`round-*.json`、`releases.json` 与 `direct.json`。离线复算保留同目录的 confirmation.zip 和 verified.zip。

重新采集需本地模型资产、相同 GPU 软件环境和 API 授权，最多 20 次请求。已有记录只读复核请用上面的离线命令。

```powershell
uv run --no-sync --env-file .env python -m benchmarks.economy results/k-new --assets results/model-assets --live --publish results/k-new.zip
```

### 历史实测 · 一次可复核的 PreNorm 发布

[v10 归档](portfolio/confirmation.zip)复用[旧归档](portfolio/verified.zip)核对三个历史实现。Windows RTX 4060 Laptop 8 GB、PyTorch 2.11.0+cu128、triton-windows 3.6.0.post26。SmolLM2-135M-Instruct 第 17 层实际 Prefill 输入，测量下列入口，不代表整模型生成加速。

```python
def prenorm(x, weight):
    hidden = x.float()
    variance = hidden.pow(2).mean(-1, keepdim=True)
    return weight * (hidden * torch.rsqrt(variance + 1e-5)).half()
```

在另换提示词的 transfer 任务中，未提供记忆的 Qwen4-35B-A3B 选择每 CTA 8 行、4 warp，区别于确定性组的 2 行、2 warp。本地生成器实现融合并保留 FP16 舍入，核心代码节选如下。

```python
row = tl.program_id(0) * 8 + tl.arange(0, 8)[:, None]
col = tl.arange(0, BLOCK)[None, :]
mask = (row < rows) & (col < width)
# v1 是提升到 FP32 的输入，v0 是权重
v3 = v2 * v2  # v2 = v1
v4 = tl.div_rn(tl.sum(tl.where(mask, v3, 0.0), axis=1)[:, None], width * 1.0)
v5 = v4 + 1e-05
v6 = tl.rsqrt(v5)
v7 = v2 * v6
v8 = (v7).to(tl.float16).to(tl.float32)
v9 = (v0 * v8).to(tl.float16).to(tl.float32)
tl.store(out + idx, v9, mask)
```

| 连续 FP16 输入 | 进程 1 原版 → 候选 µs | 进程 2 原版 → 候选 µs | 逐对加速比中位数 | 最大绝对误差 |
|---|---:|---:|---:|---:|
| Visible 17 × 576 | 88.90 → 24.31 | 76.74 → 23.22 | 3.806× / 3.368× | 0 |
| Selection 14 × 576 | 90.34 → 23.72 | 90.23 → 24.42 | 3.817× / 3.642× | 0.00024414 |

Final 为另一组 17 × 576，最大绝对误差 0，独立重建通过。准备 70.29 ms、首次候选调用 134.61 ms。按 10 万次调用摊销部署启动，保守估算为 3.038×。计入搜索及重建共 26.36 秒，完整回本需约 49.62 万次。Grid 同样通过，交付用时 29.08 秒，完整回本约 45.02 万次。只运行 10 万次时两者都收不回全部实验成本。另两组任务中，首组 PreNorm 的模型候选确认不稳定，SwiGLU 无候选入围。没有证据说明模型普遍优于 Grid 或记忆提高了成功率。

```powershell
# 先执行上面的离线核验。仅导出 releases.json 列出的实现，选择新的解压目录
Expand-Archive -LiteralPath portfolio/confirmation.zip -DestinationPath results/j-review
$id = '48f03aab98d23082bea8'
$released = (Get-Content results/j-review/transfer/releases.json -Raw | ConvertFrom-Json).result
if (!$released.$id) { throw 'not released' }
Copy-Item "results/j-review/transfer/$id/experiment.py" results/prenorm.py
Copy-Item "results/j-review/transfer/$id/experiment.diff" results/prenorm.diff
```

原始采样位于各候选的 `confirm/{0,1}/`。每组先冻结提案再共享同一实现的物理测量，逻辑成本按策略各自计入。公开包包含复算用的元数据与样本，重新采集需要原模型。使用已配置的环境和原设备运行六组对照会实际调用模型，最多 18 次。

```powershell
uv run --no-sync --env-file .env python -m benchmarks.confirmation results/j-new --live --assets results/model-assets --publish results/j-new.zip
```

### 历史协议 v9 · 四行分块的 RMSNorm 为什么没有发布

[实验包](portfolio/verified.zip)的根目录为最终对照，`before/` 保留短预热下的原始失败。两组独立请求 Qwen4-35B-A3B。Windows，RTX 4060 Laptop，PyTorch 2.11.0+cu128，triton-windows 3.6.0.post26。Gemma 使用 Transformers 4.57.6 的计算片段与合成 FP32 张量。另两个任务使用 SmolLM2-135M-Instruct 实际 Prefill 捕获的归一化和门控输入。权重版本、层号与上游来源见 `protocol.json`。这里测量单个适配入口。

```python
def offset_norm(x, weight):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return y * (1.0 + weight)
```

Agent 和 Combined 都读到第一轮事实 E1，认为宽度 1537 的行归约可让一个 CTA 处理 4 行，用 8 个 warp 分摊工作。两组共同提出 [同一实现](portfolio/verified.zip) `gemma/6cac6af48a953685c26e/experiment.py`，去重后只测一次。以下摘自入口差异和生成的 Kernel。

```diff
-    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
-    return y * (1.0 + weight)
+    return _ka_cut_266848ce74ebf088(weight, x)
```

```python
row = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
col = tl.arange(0, BLOCK)[None, :]
mask = (row < rows) & (col < width)
```

原入口的均方、倒平方根和缩放都进入融合实现。记录中设备 0、流 7，符号 `_ka_442a99502d629379_w8_tile4_r1`，线程块 256，Visible 和 Selection 的 grid 分别为 97、48。两组数值最大绝对误差均为 1.91×10⁻⁶。下表为无追踪 CUDA Events，配对比与两个边际中位数之比可能不同。

| FP32 输入 | 原入口 µs | 候选 µs | 配对点估计 | 局部判定 |
|---|---:|---:|---:|---|
| Visible 385 × 1537 | 75.58 | 28.52 | 2.756× | 通过 |
| Selection 191 × 1537 | 74.12 | 31.59 | 2.690× | 未确认 |

Selection 局部复测差为 36.05、43.04、45.93 µs，均低于 79.41 µs 的 A/A 门槛。与原生父候选直接对比，两次换序折算的点估计约为 1.33×、2.00×，判定均不确定；与 Local 的两行四 warp 候选也未分胜负。该任务 Agent 路径花费 50.04 秒，未进入部署，计入的节省为零，没有可报告的回本点。

独立的 `fixed/` 复验历史四行两 warp 版本。Final 数值和重建均通过，但 Visible 局部不稳定、Selection 入口未确认，保留原实现。该对照不计入本轮模型生成成绩。

| 真实输入任务或合成对照 | 首次执行确认 / 编译实现 | 进入 Selection | 最终部署 |
|---|---:|---:|---:|
| Gemma 合成 | 5/5 | 1 | 0 |
| SmolLM2 PreNorm | 5/5 | 2 | 0 |
| SmolLM2 SwiGLU | 4/4 | 0 | 0 |

修复前组为 4/15，另有 11 个候选未关联到 Kernel。两组候选集合不同，不能将差值全部归因于预热。最终组 12 次模型请求共 24,937 tokens，9 次合法，3 次回退。四种模型独有实现均无独立部署收益。15 条开发经验在三题均未命中。

**独立诊断**　在本机先开启一次追踪，再对单元素 CUDA 张量执行 260 万次原地加法。对 6 类实现、8 组形状与后端组合，逐组按 1、8、1、8 次标记外预热交替采集。一次预热时确认 0/16，八次时确认 16/16。缺口出现在会话开头，CPU 启动仍可见，导出记录中缺少对应设备活动。这项压力测试未计入正式搜索，归档也不含其原始追踪。不同驱动或更长会话仍可能缺失活动。

**复算范围**　`fixed/` 对照[历史实现](portfolio/synthesis.zip)逐字节核对源码。三个任务按轮冻结各策略选择，再测去重后的实现。每组独立记逻辑成本，双向直接对照只用于事后比较。模型共有候选只计一次。没有检索命中时，模型间的差异无法证明经验增量。研究采集使用 `uv run --no-sync --env-file .env python -m benchmarks.counterfactual results/new9 --synthesis --live --assets results/model-assets --publish results/new9.zip`，需要本地模型资产与编译环境，会产生真实请求。每个任务单独启动进程，基线追踪为空时同目录续跑仅允许补采一次。

历史对照可按同一入口复算 [八任务共享首轮](portfolio/counterfactual.zip) 和 [三任务生成](portfolio/synthesis.zip)。其他原始数据见 [迁移](portfolio/transfer.zip)、[独立搜索](portfolio/adaptive.zip) 和 [开放算子](portfolio/open-ops.zip)。

## 一个真实入口

SmolLM2 第 6 层注意力后的残差分支包含三个 Linear、归一化和门控。将参数显式化后，`optimize discover` 从真实 GPU 图中识别出两处可尝试的区域，保留三个矩阵库调用。归一化补丁的计算变化如下，完整的原件、候选和 diff 见 [公开实验包](portfolio/open-ops.zip)。

```diff
- variance = x.pow(2).mean(-1, keepdim=True)
- hidden = weight * (x * torch.rsqrt(variance + 1e-5))
+ hidden = weight * torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=1e-5)
```

RTX 4060 Laptop、FP32、单 token Decode 历史案例中，完整分支 Visible / Selection 配对加速比为 **1.432× / 1.524×**。胜者来自模型动作无效后的本地回退。当前公开实验的 Prefill 本地组为 **1.362× / 1.343×**。两次实验的输入、模型决策与测量条件不同。加速范围仅限分支。作为反例，中心化乘法在 Selection 的完整入口点估计为 1.26×，配对差未超过噪声门槛，保留原实现。

**离线复核** 使用 Python 3.12 和 uv，无需显卡、模型权重或 API。结果只在正式推荐时发布到任务根目录。

```powershell
$r = "results/open-$([guid]::NewGuid().ToString('N'))"
Expand-Archive portfolio/open-ops.zip $r
uv run --locked --isolated python -m benchmarks.open_ops "$r/open"
uv run --locked --isolated kernelagent optimize verify "$r/legacy-branch"
Get-Content "$r/open/branch/local/experiment.diff"
```

**运行自己的可信代码** 支持连续 CUDA 张量、直线函数和无状态模块，当前生成范围以逐元素和末轴归约为主。原地修改、动态控制流、无法证明的别名和共享中间值会被拒绝。模型默认关闭。

```powershell
uv sync --locked --python 3.12 --extra cuda --extra compiler --extra llm --extra graph --extra ui
uv run --no-sync kernelagent optimize discover examples/source/gated_projection.py --run results/gates
```

[跨任务经验](#跨任务经验) · [开放基准与归因](#开放基准与归因) · [计算图](#复核计算图和优化机会) · [优化区域与预算](#从整段入口发现可尝试的区域) · [工作台截图](portfolio/workbench.png)

## 快速开始

在 Windows x64 安装 Python 3.12 和 uv，在仓库根目录运行 PowerShell。只看已有案例无需 CUDA、模型权重或 API 密钥。

```powershell
uv run --locked --extra ui kernelagent workbench
```

打开 [本地工作台](http://127.0.0.1:8501)。点击 **打开实测演示** 查看 Attention 任务。也可以在 **优化源码** 选择残差更新或 Normalized Blend，点击 **查看已核验的归档结果**，对比推荐和保留原实现的依据。

## 只提供源码开始优化

实际测量需要 NVIDIA GPU 和兼容 CUDA 12.8 的驱动。以下命令安装 Eager 实验与界面依赖。仅运行可信代码，独立进程拥有当前用户权限。

```powershell
uv sync --locked --python 3.12 --extra cuda --extra graph --extra llm --extra ui
uv run --no-sync kernelagent optimize start examples/source/fused_softmax.py
```

在工作台用 `uv run --no-sync kernelagent workbench` 打开 **运行记录**。默认任务目录为 `results/w`。中断后点击 **续跑此任务** 或执行 `uv run --no-sync kernelagent optimize resume $id`。恢复时核对封存输入和已提交配对。

支持单文件、同步顶层函数与直线张量计算，包括同文件 helper、字面量标量默认值、矩阵收缩、归约、广播、基本布局变换和 mask。静态预览不执行源码。多个独立入口时用 `--entry` 指定函数，或在页面选择。动态分支、复杂装饰器、依赖实例状态的类及不可解析表达式需要先提取独立入口。

在 **优化源码** 上传或粘贴代码，默认自动推断。可按参数名补充 `shape`、`rank`、`dtype`、`scalar`、`layout` 或 `distribution`。界面也保留专家 JSON 和已捕获案例。CLI 示例使用 Windows PowerShell。

```powershell
$src = "examples/source/projection.py"
uv run --no-sync kernelagent optimize preview $src
uv run --no-sync kernelagent optimize start $src --entry transform --mode rules
uv run --no-sync kernelagent optimize start $src --constraints '{\"a\":{\"shape\":[16,48],\"dtype\":\"float16\"},\"b\":{\"shape\":[48,24],\"dtype\":\"float16\"}}'
# 专家模式
uv run --no-sync kernelagent optimize start examples/source/fused_softmax.py --entry probabilities --inputs examples/source/fused_softmax.json --mode rules
```

自动和专家模式默认 `rules`，无需 API。目标和源码只在明确启用相应模型功能时发送给配置的平台。`--assist-inputs` 只允许在有推断假设时请求一次输入建议，后续仍按所选策略搜索。`--mode planner` 允许多候选排序，`planner+reviewer` 或 `adaptive` 还允许按需复审。可以单独用 `--model-proposal` 授权补丁提案。各授权可组合，已记录的请求在续跑时复用。仅在授权发送源码时执行以下示例。

```powershell
uv run --no-sync --env-file .env kernelagent optimize start $src --assist-inputs --goal "FP16，矩阵乘法 M=16 K=48 N=24，向量偏置"
uv run --no-sync --env-file .env kernelagent optimize start $src --model-proposal --max-candidates 1
```

形状是实验假设或用户约束，张量数值由确定性种子合成。真实模型输入需使用捕获回放。worker 先以小输入试运行，默认最多 3 次（`--probes`）。试运行和三组正式输入按各自尺度推断，切片后重排会在 CPU 上有界调整自由维度，缩小规模后重新求解。矩阵乘法与 Linear 的类型约束沿保留类型的变换传播。明确指定的形状与类型不自动修改。输入与可推断中间结果的预算为可用显存的四分之一，上限 256 MiB。未知临时空间与库工作区可能使实际占用超出估算。

`visible` 可用于提案，`selection` 仅在本地验证和筛选。两者参与计时。独立 `final` 在搜索前封存，仅验证已选补丁一次，失败则撤销推荐。没有胜者时跳过盲测。三组输入不代表真实业务分布。运行成功不等于性能提升。

把启动返回的 `job.run_id` 赋给 `$id`。在 **结果与证据** 下载输入规格和 ZIP，或使用任务目录中的文件。仅对中断任务执行 resume。已冻结的输入不会重新生成，约束冲突、试运行预算耗尽或已知的输入错误需修正后新建任务。

```powershell
$id = "<run_id>"
uv run --no-sync kernelagent optimize status $id
uv run --no-sync kernelagent optimize resume $id
Expand-Archive "results/w/$id/evidence.zip" "results/view-$id"
Get-Content -Raw -Encoding UTF8 "results/view-$id/intake.json"
uv run --no-sync kernelagent optimize start $src --entry transform --inputs "results/view-$id/input-spec.json" --mode rules
uv run --no-sync kernelagent optimize verify .\evidence.zip
```

复跑时使用与该任务相同的源码和入口。离线核验检查清单、约束、输入身份、配对和盲测决策的一致性。确认实际张量与计算结果仍需在同一环境重放。冻结接入评测可用 `uv run --no-sync python benchmarks/evaluate_intake.py results/intake-eval` 在新目录执行，分项记录在 `metrics.json`。

规则覆盖末轴手写 Softmax、满足条件的无 mask Attention、Llama RMSNorm 和 Eager GQA。[带 mask 的反例](examples/source/masked_attention.py) 可用于检查适用边界。

### 保存与清理

独立 Worker 在源码任务完成后核验 `results/w/<run_id>/evidence.zip`，先发布归档，再移除归档覆盖且逐字节相同的运行文件。报告、原始配对、失败记录、Final 和部署结论均按原证据契约核验。任务登记、锁和进度留在工作目录。未完成的任务保留检查点。研究脚本可以继续使用展开目录。仅查看结果时用 `optimize status` 或工作台，无需手动解压。

```powershell
uv run --no-sync kernelagent artifacts inspect --root results
uv run --no-sync kernelagent artifacts prune --root results/w --dry-run
```

默认仅预览。确认没有外部脚本直接读取展开文件后，才将 `--dry-run` 改为 `--apply`。清理限于指定工作台中已登记、完成、可加锁并通过核验的源码任务。跳过联接和符号链接。历史研究与模型资产请保留原目录。

接入、图分析、候选生成和反馈评测先保存任务 ID、原始墙钟和峰值显存，再发布具名 ZIP。优先用硬链接，权限或文件系统受限时改用目标目录内的临时副本，核对 SHA-256 后改名。两个路径都应视为只读。发布中断可按相同命令和目录重试，已有成本记录的实验不会重测，异名内容冲突会报错。

归档损坏时状态为 `invalid_evidence`。只有仍保有完整散落证据时，才可用 `uv run --no-sync kernelagent artifacts recover $id --root results/w`。核验完整替代包与运行身份后，原件保存在同目录的 `evidence.damaged`。只有损坏 ZIP 时需要从备份恢复。

## 复核计算图和优化机会

自动模式和专家 JSON 都会采集可见场景的计算图。完成上面的 `projection.py` 任务后，使用它的 `$id`，或从工作台 **结果与证据 → 计算图与优化机会** 查看同一份分析。下载 ZIP 后可在没有 GPU 和模型 API 的环境复核。也可以用下列命令从默认任务目录导出。

```powershell
uv run --no-sync kernelagent optimize graph $id
uv run --no-sync kernelagent optimize status $id --export .\evidence.zip
Expand-Archive .\evidence.zip "results/diff-$id"
Get-Content "results/diff-$id/trials/*/patch.diff"
uv run --no-sync kernelagent optimize graph .\evidence.zip --json
uv run --no-sync kernelagent optimize verify .\evidence.zip
```

- **图的边界**。在已有 Profiler 重复执行中，TorchDispatch 按调用顺序记录实际经过的 ATen 操作、参数、来源行和张量布局。同一行的两次调用仍有各自的节点。仅分析可见输入。普通专家 JSON 可用 `--holdout 场景名` 排除本地筛选输入。遇到可变操作、未知来源或重复间依赖变化，保留原热点并注明降级原因。图或检查点不一致会终止任务，需排查原因后新建。真实中断可原目录续跑。
- **时间的分母**。Kineto 按 CPU 提交关联设备活动。`coverage.all` 统计记录到的 Kernel、memcpy、memset，`coverage.kernel` 仅统计 Kernel。各自给出关联条数、累计时长及占比。缺失时用 `null`。热点和区域的每次活动耗时按追踪次数均摊，CPU 范围含追踪开销，GPU 跨度可含空隙与重叠。活动按 ID 去重，重叠区域不可相加。只有无追踪配对可用于性能判定。
- **排序与决策**。逐元素链、矩阵后处理、归约、布局物化、纯计算复用按证据强度、输出存储约束、受影响活动占比、风险、可能减少的提交与物化、稳定 ID 排序。搜索只从已关联的合法策略中选取。矩阵主计算另列。逻辑字节按元素数与元素大小估算，不代表 DRAM 流量。没有合法实现时保留分析和原实现。只有显式授权才向模型提供可见摘要。
- **图版本**。新任务使用 v2。返回树中 `dict` 保存有序键值对，`list` 和 `tuple` 分别保存子项，只有内部 `ref` 指向张量。普通字符串和用户键按原值保存。`return_count` 表示返回引用次数。`materialization` 区分独立复制、布局、精度转换和类型往返。保留返回值的独立存储、步幅、目标类型及中间舍入。机会的 `logical_bytes` 与假设可减少的 `potential_bytes` 分开，重叠的 `alternatives` 不能累加。v1 沿用原编码及排序规则。未采集图的历史包仍可核验。
- **离线接口**。`--json` 的 `scenarios.<场景>` 提供图、热点、活动和带验证状态的 `opportunities`。在包内，`profile.json` 的 `result[].graph` 保存实际依赖，`activity_ids` 索引同场景的 `activities`。`selection.json` 的 `result.analysis` 保存区域、引用、重叠和排序。核验会重建分析并与摘要比对，无法证明采集机器上的原始事件未经伪造。

专项评测使用新目录。首条命令在 CUDA 上执行，第二条只重放封存证据。参考类别、禁止项和目标 ATen 区域在运行前保存到 `suite.json`，逐例结果见 `comparison.json`，额外追踪开销见 `overhead.json`。

```powershell
uv run --no-sync python benchmarks/evaluate_graph.py results/graph-eval --overhead
uv run --no-sync python benchmarks/evaluate_graph.py results/graph-eval --replay
```

启用通用生成前，RTX 4060 Laptop 在图 v2 的一次 20 例复测中，规则覆盖 1 个，19 个有设备热点，14 个有图机会。14 个有人工参考的正例里，按活动耗时排单节点的 Top-1 / Top-3 命中 8 / 12 个，图区域覆盖目标操作的为 14 / 14 个，机会类别命中 13 / 14 个。单节点与区域粒度不同。6 个反例未报机会。参考项不穷举所有可行优化。唯一进入配对的双 Softmax 因配对测量不稳定而停止，本轮没有推荐补丁。

## 从图机会生成代码

`--generation graph` 为默认策略，同时评估已有规则和图引导改写。`--generation local` 仅使用通用生成，`--generation rules` 仅保留已有规则。模型权限由 `--mode`、`--model-proposal`、`--assist-inputs` 分别控制。默认模型调用数为零。

```powershell
$job = uv run --no-sync kernelagent optimize start examples/source/projection.py --generation local --max-candidates 2 --pair-budget 36 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 完成后导出到新文件。只有获推荐的任务才在 ZIP 根目录提供 candidate.py 和 patch.diff
uv run --no-sync kernelagent optimize status $id --export "$id.zip"
uv run --no-sync kernelagent optimize verify "$id.zip"
uv run --no-sync python benchmarks/evaluate_generation.py results/generation
uv run --no-sync python benchmarks/evaluate_generation.py results/generation --replay
```

本地生成将可见场景的 ATen 调用、依赖边与入口 AST 对齐。仅对可绑定的直线表达式尝试纯计算复用、重复精度转换复用和二维矩阵乘加合并。复用保留首次舍入。矩阵乘加要求操作数同设备、同浮点类型、连续且偏置广播不扩大输出，激活留在原处。共享输出、动态分支、不能可靠映射的 helper 内部和没有可归因工作的区域会跳过。普通字节估算、Kernel 数和 Profiler 耗时均不作为加速结论。

每次尝试从原文件开始。按可见图机会排名调度，用 AST 指纹去重。授权混合生成时，Planner 可以调整本地顺序。若候选和配对预算只够再试一个候选，尚未尝试的首个模型提案优先。配对不足或测量不稳定时仍会停止。提案最多两次，包含可见依赖、外部消费者、返回与存储约束及活动摘要。结构化请求载荷上限 32 KiB，超限停止该请求。AST 检查无法提供安全沙箱，仅在信任源码和模型服务时授权。

整数与布尔张量必须精确相等，有限浮点与复数张量按输入规格的容差比较。输出须保持容器类型、字典键及插入顺序、形状、设备、类型、步幅、存储偏移和别名关系。候选不得修改输入或消耗随机状态。

恢复时从冻结源码、输入、Profile 与计划重新推导候选目录，核对后才继续选择和执行。契约 3 开始执行上述精确比较和字典顺序检查。恢复契约 2 的搜索时会复查要复用的成功校验。离线 verify 只核对归档内部的一致性，不会重新执行张量计算，旧归档的通过记录无法证明符合新数值契约。

### 可选的 Inductor 执行方案

默认 `--backend eager` 不探测编译器。Windows x64、Python 3.12 和 PyTorch 2.11.0+cu128 可选装第三方 [triton-windows 3.6.0.post26](https://pypi.org/project/triton-windows/3.6.0.post26/)。在新 PowerShell 会话中使用项目虚拟环境，初始化时也可给上面的 `uv sync` 加 `--extra compiler`。编译器和缓存无需从 `results` 引入。Windows 如果出现 WinError 623（系统 DLL 重定位冲突），请保留失败状态，用新进程和空缓存单独复查。

```powershell
$dir = Join-Path $env:TEMP ("ka-" + [guid]::NewGuid().ToString("N"))
uv pip install --index-url https://pypi.org/simple --only-binary :all: triton-windows==3.6.0.post26
$env:CC = (Resolve-Path .venv/Lib/site-packages/triton/runtime/tcc/tcc.exe).Path
$env:TORCHINDUCTOR_CACHE_DIR = "$dir/ic"
$env:TRITON_CACHE_DIR = "$dir/tc"
$env:TORCHINDUCTOR_COMPILE_THREADS = '1'
uv run --no-sync kernelagent optimize probe
$job = uv run --no-sync kernelagent optimize start examples/source/competing_softmax.py --backend auto --expected-calls 100000 --compile-budget 1 --max-candidates 2 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 等待 finished。可在工作台按同一 ID 查看，或在中断后运行 optimize resume $id
uv run --no-sync kernelagent optimize status $id --export "$id.zip"
uv run --no-sync kernelagent optimize verify "$id.zip"
# 仅当 ZIP 含 deployment.json 且信任其中的源码时执行
uv run --no-sync kernelagent optimize rebuild "$id.zip"
```

`auto` 根据可见活动选择图生成、完整入口编译与已有源码候选。单次调用或未观察到多 kernel 链时跳过编译候选。`inductor` 只考虑 Inductor，`triton` 只尝试图生成。参照均为原始 Eager，默认进入 feedback，也可选 staged。需要自动输入或独立的 visible、selection、final 合成输入。模型授权不变，编译搜索中的模型提案只在 auto 中作为 Eager 候选参与。编译预算限制逻辑方案数，默认 1，设 0 禁止探测及编译。每个方案仍占候选名额。能力探测至多一次，各形状验证和恢复重建单列成本，无硬超时。

契约 9 在 Visible 分析后才进行必要的编译探测。使用 [torch.compile](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html) 的 Inductor 默认模式、完整图和静态形状。正式计时为无追踪整段入口的 A/A 与交替 A/B，含调用分派与输出整理。分派改变、漂移、数值不符或独立验证失败均不推荐。契约 6–8 归档按原覆盖范围核验，契约 8 仍可续跑。已封存的重建语义错误持续否决该候选，之前提交的配对计入预算，不能用于推荐。

冻结时按整组参数摘要为 Visible、Selection、Final 预留独立样本。每场景逐个改变最多 8 个可变张量，每个位置最多尝试 8 种确定性取值。标量与固定单值索引不占名额。查看 `plan.json` 的 `alternates` 和各阶段检查中的 `witnesses`。覆盖不全、无法产生独立样本或无法区分输出时，记录证据不足并停止推荐。有限测试不能证明任意输入等价。

已初始化进程按每个特化估算 `N × Eager 稳态` 与 `包装 + 同步首次调用 + (N−1) × 编译稳态`。稳态取配对中位数，Eager 假设已热。持平次数取总成本首次不高于 Eager 的整数次数，严格获益要求更低。仅在可靠加速时估算，缺少 N 时只给条件式建议。预热、追踪、探测、搜索及断点重建开销单列。

编译胜者通过 Final 后另启新进程，不预探测。模型导入、CUDA 初始化和输入生成在计时外，编译器首次初始化计入包装或首调。每个 Visible 和 Selection 特化分别同步测一次首调和一批 99 次后续调用，Eager 同口径，编译包装只计一次。`process.json` 记录主机墙钟、显式缓存目录初态及实际 FX 命中。按各场景等次数、后续平均耗时不变估算总成本。缓存未知或新进程收益未确认时，建议仅适用于已初始化且已摊销的环境。新进程不保证空缓存。更换输入、环境或缓存应重新测量。

新部署测量抽查计时序列第 1、2、50、100 次输出，后续批次每侧最多保留 3 个抽样输出。全部场景计时结束后，每个场景再连续验证 100 次，单列最大误差与耗时，不计入摊销。抽样之外只发生一次的瞬态错误可能漏检。

部署子进程直接读取试验候选。输出错误、输入修改、执行路径异常、超时、损坏或缺失的回复均否决推荐，不再改选。只有明确未能使用 CUDA 的环境限制允许保留已初始化条件式建议。失败记录留在 `process.json` 和 `trials/`。核验通过后逐文件发布根目录的 `deployment.json`、`candidate.py` 和 `patch.diff`，源码未变时 diff 为空。以最后写入的 `summary.json` 且 `recommended=true` 为准。中断后续跑会清理未提交的推荐文件。离线 verify 只复算证据一致性。rebuild 会执行可信源码并逐场景核对实际输入内容与布局。probe 和 rebuild 的标准输出为单份 JSON，失败时退出码非零。

固定消融使用上方生成评测的 12 份 graph 归档，预先锁定首份候选，空缺时仅比较原始 Eager 和编译版。真实 RMSNorm 用已有采集输入。每轮独立进程分组，轮换任务和对照顺序。A/B 为原始及改写 Eager，C/D 为相应编译版。原始配对与首次成本在各场景 result.json 中。加 `--replay` 可离线复算。

```powershell
0..2 | ForEach-Object { uv run --no-sync python benchmarks/evaluate_backend.py results/generation results/arms $_ }
uv run --no-sync python benchmarks/evaluate_backend.py results/generation results/arms --replay
```

新实验使用空输出目录。固定消融 v2 预先绑定三轮共 18 个分组的身份和环境，每侧预热 48 次，每块 32 次，21 个样本，3 轮配对。离线复算检查完整覆盖、顺序、分派及原始配对。旧消融缺少事前分组身份和逐侧分派，只能核对已有字段。摘要能发现内部矛盾，无法证明采集来源。

### 可见反馈搜索

默认 `--search static` 沿用逐候选完整测量。自动输入或含 visible、selection、final 的三组独立合成输入可选以下协议。捕获输入及封存补丁回放仍使用 static。

- `--search staged` 按原顺序搜索，只先测 visible。通过者预留 selection 配对，搜索封存后本地筛选，按两场景最差加速比选优。未用预留退回余额，不能重新开启搜索。final 仅验证胜者一次，失败就保留原实现。
- `--search feedback` 在相同分阶段协议上，根据可见错误、回退和噪声改变后续选择。两个直接依赖入口输入且源码范围分离的重复计算区域可以组合。每次都从原文件构造，和原实现配对。测量漂移停止搜索并阻止推荐。可加 `--execution-feedback` 在收益不确定且还能继续时额外追踪一次，和计时分开。仅在另加 `--model-proposal` 时允许模型生成，最多两次。模型只获取可见证据，最近两轮反馈用于修订。

```powershell
New-Item -ItemType Directory -Force results | Out-Null
@'
import torch
def compute(x):
    a = x + x.relu() * x.relu()
    b = x.abs() + x.abs()
    return a - b
'@ | Set-Content -Encoding ascii results/repeats.py
$job = uv run --no-sync kernelagent optimize start results/repeats.py --search feedback --execution-feedback --max-candidates 2 --pair-budget 36 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 仅中断后运行
uv run --no-sync kernelagent optimize resume $id
# 完成后查看搜索历程、导出并离线复算
uv run --no-sync kernelagent optimize status $id --export "results/$id.zip"
uv run --no-sync kernelagent optimize verify "results/$id.zip"
```

工作台在「优化源码」选择搜索协议。结果页和 `status` 共用搜索历程。分阶段契约 5 会参考较早的 Visible 记录，优先扩展已测得收益的独立区域，降低同一区域已失败方向的优先级。契约 4 按原策略恢复和复算。`trials/NN/attempt.json` 记录可见试验，`feedback.json` 绑定候选 AST、诊断与计时，下一轮 `choice.json` 引用事实 ID。`freeze.json` 封存入围名单、决策与预留，`screen.json` 保存本地筛选。Selection 和 Final 不回流到搜索。

可选的 `trace.json` 只采集 Visible。新追踪记录三次调用的签名，相同序列只存一份。序列变化时保留分次证据，停用该侧的执行签名比较。在线、续跑、离线复算都先核对源码行、输入摘要、调用次数和设备活动，再使用反馈。旧追踪未保存逐次签名，只能交叉核对已有字段。核验检查证据内部一致性，不能认证采集机器或证明实验真实发生。相同签名也不能证明数值或性能相同。

运行 `uv run --no-sync python benchmarks/evaluate_feedback.py results/feedback` 使用新目录完成 8 例 × 3 种协议 × 3 次轮换顺序的独立进程实验。每次重复单独启动进程，不调用模型。`schedule.json` 预先绑定顺序和唯一运行 ID。加 `--replay` 可离线复核 ZIP，列出缺失项并核对已有汇总。条件加速比只统计获推荐任务，全组几何平均按共同完成任务计算，未推荐计 1×。配对成本来自包内记录。墙钟和峰值显存是按运行 ID 关联的旁路观测，不能从 ZIP 复算。墙钟包含输入、采集、搜索与报告，不含 Python 启动和导出。旧批次无法证明成本与重复顺序的绑定。固定计时和模拟模型只用于机制测试。

独立计时研究使用 `optimize timing-study <spec.json> --output-dir <新目录>`。在原研究配置中指定 `"quality_version": 1`，各原协议沿用其归档块大小，两组均启用正式质量门槛。可用 `additional` 列出额外案例名，并像 `main`、`positive` 一样提供 `bundle` 和 `candidate`。只按主案例可见基线的 A/A 阈值从预设块大小中选择，随后冻结，轮换执行。相同实现负对照沿用主案例输入。研究结果不会改写生产计时配置。

评测保存三种本地策略的独立运行，原实现是每对 A/B 的同步对照。每任务至多两次尝试，测量不稳定时停止。20 个任务包含 18 个自动接入、1 个显式非连续输入和 1 个 [Transformers 4.57.6 官方 LlamaRMSNorm 回放](portfolio/source-rmsnorm/evidence.zip)。后者将 self 展开为权重和 epsilon，原函数与适配版的误差、上游路径及哈希见捕获记录。它使用已有规则和两个真实场景，没有独立 Final。查看 metrics.json、每项 ZIP 与独立的可见追踪。时间、显存旁路统计来自评测进程，ZIP 复算检查试验记录的一致性。不同策略的单次运行可能受噪声影响。

### 从可见计算图生成 Triton

沿用上面的可选编译环境。在仓库根目录执行以下命令。任务在后台运行，用 `status` 或工作台的运行记录查看。

```powershell
@'
import torch
def boost(x):
    return (x.sigmoid() * x + x) * 0.5
'@ | Set-Content -Encoding ascii "$env:TEMP/boost.py"
$job = uv run --no-sync kernelagent optimize start "$env:TEMP/boost.py" --backend triton --max-candidates 1 --expected-calls 100000 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# finished 后导出
uv run --no-sync kernelagent optimize status $id --export "results/$id.zip"
uv run --no-sync kernelagent optimize verify "results/$id.zip"
```

融合生成器使用完整的 Visible Graph V2 和实测 GPU 活动。对单一入口、同形状连续 CUDA FP16/FP32 张量、单一新张量返回值，按依赖顺序生成加减乘除、取负、绝对值、ReLU、sigmoid、SiLU、exp 和显式精度转换的组合。用 FP32 算术，每个半精度节点结果舍入回 FP16，禁止乘加收缩。初始每块 256 个元素，尾块掩码，按调用时形状分配输出。纯逐元素程序要求等形。动态分支、随机或原地操作、非连续输入和矩阵运算不在生成范围内。

### 从整段入口发现可尝试的区域

```powershell
$src = 'examples/source/gated_projection.py'
uv run --no-sync kernelagent optimize discover $src
uv run --no-sync kernelagent optimize discover $src --run results/gates --max-candidates 3 --pair-budget 254
uv run --no-sync kernelagent optimize verify results/gates
```

不带 `--run` 只解析。执行限可信、无状态的直线函数或 `nn.Module.forward`，显式传入权重和连续 CUDA 张量，子进程限时 900 秒。可用 `--constraints` 或 `--inputs` 指定三场景输入。重跑同一命令续跑。混合表达式按计算顺序拆分，保留源码行映射。Visible 实际依赖和别名决定切分边界，按活动时间及启动次数排优先级。最多保留三个区域、尝试两个区域，最多再测一次无依赖的双区域组合，共享配对预算。

默认 `--agent local` 无模型请求。显式授权示例为 `uv run --no-sync --env-file .env kernelagent optimize discover $src --run results/gates-agent --agent feedback`。会发送相关表达式和公开测量，最多三次请求，可能计费。`selection` 仅选现有路线，`feedback` 可另提合法启动参数或归一化权重合并，`cost-aware` 在模型累计耗时超过公开配对耗时后改用本地选择。无效动作记入审计并回退。模型只看 Visible。候选冻结后才做 Selection，按最差场景选胜者，独立进程检查最终实现和 Final。

局部和整个入口分别做 A/A 和交替 A/B。部署按 `--expected-calls`（默认每种输入 10 万次）核算准备及首调成本，搜索成本另计。查看 `region.json` 的 `result`，试验子目录仅供诊断。只有整段推荐才在任务根目录发布 `experiment.py` 和 `experiment.diff`，可用 `kernelagent optimize rebuild results/gates` 在本机重建合成输入并验证。原件始终保留。旧区域目录按旧证据范围复算。

真实 SmolLM2 对照使用显式参数适配入口，逐次核对官方输出。包含第 6 层 MLP、注意力后归一化至残差相加、末层归一化，分别测 Prefill 和单 token Decode。结果限定在对应入口。以下三组对照共用每个任务的输入和 Visible 图，首条命令只运行本地组，第二条明确授权最多 36 次模型请求。第三条离线复算完整三组，无需权重或 GPU，最后一条用权重重新捕获并验证推荐。

```powershell
$r = 'results/new-study'
uv run --no-sync python -m benchmarks.discover_mlp $r --study --assets results/model-assets/smol
uv run --no-sync --env-file .env python -m benchmarks.discover_mlp $r --study --assets results/model-assets/smol --live
uv run --no-sync python -m benchmarks.discover_mlp $r --study
uv run --no-sync python -m benchmarks.discover_mlp $r --rebuild --assets results/model-assets/smol
```

### 跨任务经验

`optimize discover` 默认离线决策，不读写经验。可以显式从已完成的区域实验建立本地 SQLite 库。学习时重放证据验证，保存区域指纹、候选配置、已观察结果及来源摘要。库中没有源码、模型权重和激活。只有完整入口通过筛选、独立验证和部署判定的单区域候选才能成为正向建议。

**复核公开对照**。解压 [迁移实验](portfolio/transfer.zip) 后可以离线重建开发快照、核对每次检索、复算 4 组实验。需要 Python 3.12，无需 GPU 或 API。

```powershell
$r = "results/transfer-$([guid]::NewGuid().ToString('N'))"
Expand-Archive portfolio/transfer.zip $r
uv run --locked --isolated python -m benchmarks.transfer $r
uv run --locked --isolated kernelagent optimize verify "$r/wider/memory"
Get-Content "$r/layer/memory/experiment.diff"
```

**迁移到新任务**。下面先从宽度 1024 的缩放 Softmax 学习，再用 1536 列重测。最后一步需要上文的 CUDA 编译环境。也可把 `--run` 目录放在工作台根目录下，在“优化源码 → 区域实验与跨任务经验”核验并导入。用 `optimize memory <库> --forget <观察ID>` 移除指定记录。已开始的任务从自身检查点恢复，不受库的后续增删影响。

```powershell
$db = "$r/private.db"
uv run --no-sync kernelagent optimize memory $db --learn "$r/scaled"
uv run --no-sync kernelagent optimize memory $db
(Get-Content "$r/wider/local/plan.json" -Raw -Encoding UTF8 | ConvertFrom-Json).result.origin |
    ConvertTo-Json -Depth 10 | Set-Content "$r/inputs.json" -Encoding UTF8
uv run --no-sync kernelagent optimize discover "$r/wider/local/original.py" --memory $db --run "$r/retest" --inputs "$r/inputs.json" --max-candidates 2 --pair-budget 90
```

检索只使用 Visible 的已验证单输出子图。按首次使用重新编号参数，保留操作顺序、常量、精度、广播、归约及输出约束。设备、软件、生成器和计时协议必须匹配。同布局精确匹配或同语义跨尺度匹配才可能优先复验。元素量与归约宽度变化均不超过 4 倍且复用周期足够时，先测历史胜者，当前 Visible 完整入口通过后可提前结束探索。常量不同只作结构参考。数值失败和适用的负收益只能降序。GPU 复测、Selection 和独立 Final 仍有否决权。

**历史四组实测**。8 个开发任务和 8 个新任务，另有单列数值压力测试。4 个任务轮换执行顺序，最多 2 个候选、90 对。共用本机磁盘编译缓存，每次独立进程，模型只收到本次公开事实和允许的历史摘要。下表计入全部 4 个可比较任务，未推荐按 1×，每场景 10 万次取较保守部署比。优化时间从接收源码与输入到最终判定，包含图采集、1024 次预稳定、模型等待及部署验证，不含外部激活采集和额外重建。

| 策略 | 推荐 | 候选 | GPU 配对 | 模型调用 | 优化秒数 | 部署几何均值 |
|---|---:|---:|---:|---:|---:|---:|
| Local | 3/4 | 8 | 180 | 0 | 58.45 | 1.468× |
| Local + Memory | 2/4 | 6 | 126 | 0 | 44.43 | 1.422× |
| Agent | 0/4 | 8 | 108 | 8 | 41.47 | 1.000× |
| Agent + Memory | 2/4 | 6 | 144 | 4 | 45.47 | 1.443× |

两条优先建议均通过复验，分别为缩放 Softmax 和 SmolLM2 第 6 层迁移到第 8 层的归一化。两者均跳过模型。小尺寸 QuickGELU 的本地与记忆组选了相同路线，但后者完整入口测量不稳定，保留原实现。12 次模型调用中 2 次引用了有效父实验并修订配置，均未成为正式推荐。没有证据支持把两次成功迁移归为模型收益。

重新采集使用下节的模型资产。换用空目录，执行 `uv run --no-sync --env-file .env python -m benchmarks.transfer results/new-transfer --assets results/model-assets --live` 会授权最多 16 次 API 请求。省略 `--live` 仅运行本地两组。两次实验应使用不同目录。原始样本见每个候选下的 `local/pairs` 和 `entry/pairs`，检索记录见 `experience.json`，决策见 `region.json`。

### 开放基准与归因

[冻结任务定义和运行入口](benchmarks/open_ops.py) 包含开发 5 例、验证 4 例和留出 5 例。14 例全部进入分母，两个不安全入口静态拒绝。轻量任务限一个候选、9 对，6 个深入任务限三个候选、126 对。实际计时均采用 128 次预热、21 个块、每块 16 次、三轮 A/A 和交替 A/B。区域协议 v3 在每个比较前额外运行 1024 次基线并同步，耗时独立记录。正式实验在 i9-14900HX 上将实验进程固定到逻辑 CPU 24，其他机器应独立验证亲和性。GPU 锁仅覆盖 GPU 阶段，同一目录仍由任务锁互斥。

- [KernelBench](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1) 的 23 Softmax、25 Swish 为 MIT 许可。只适配数学表达，改用小规模正态输入和三个种子，避免官方大张量超过显存。许可随包提供。没有使用官方排行榜协议。
- [Transformers 4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/activations.py) 的 QuickGELU 用独立表达式对照已安装的官方实现。SmolLM2 分支使用真实权重、三条文本及 Prefill 激活。项目采用 Apache-2.0 许可。
- [TorchVision 0.26.0](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/resnet.py) 采用 BSD-3-Clause。用 ResNet-18 的 layer2.0 两路真实激活，截取加法与 ReLU，核对输出值。适配边界排除模块内部原地写入，三组输入是同一图像及其水平和垂直翻转。其余任务为自建结构测试。包内没有第三方模型、图片或激活。

以下在线组使用相同的四个任务与 Visible 图。每组均有完整本地验证。Selection 仅选择已有路线，Feedback 可另外提出权重合并和启动配置。审计见 `region.json` 的 `result.decisions`，按候选 ID 关联 `trials` 和 `calls`。只有引用同区域已执行父候选和实际结果的不同动作才认作修订。旧协议缺少引用时标为 unknown。

| 策略 | 候选 | 配对 | 请求 | 正式推荐 | 模型直接胜出 |
|---|---:|---:|---:|---:|---:|
| Local | 9 | 189 | 0 | 3/4 | — |
| Selection | 10 | 162 | 10 | 2/4 | 0 |
| Feedback | 8 | 108 | 9 | 1/4 | 0 |

另有 9 次固定证据请求，只按选择逐步揭示 Local 已测路线的 Visible 结果，覆盖已知胜者不代表创造收益。离线报告同时给出正式推荐条件均值与全部可比较任务均值，后者未推荐按 1×。按每形状 10 万次、两场景较差值计算，不计搜索。实验按 Local 先行、两模型组交替顺序执行，可能受缓存影响。ResNet 本地任务从检查点恢复，缺失的整段搜索时间单列。

**重新采集** 需要前述编译环境、下文 SmolLM2 权重目录、匹配的 TorchVision 0.26.0+cu128 和 Pillow。在 `results/model-assets` 放置 [公开图片 dog.jpg](https://github.com/pytorch/hub/raw/master/images/dog.jpg) 和 [ResNet-18 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)。TorchVision 仅供研究入口使用。可用 `uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 torchvision==0.26.0+cu128` 安装。最后一条命令显式授权外部 API，最多 36 次，无自动重试。复算已有归档时请省略 `--assets` 与 `--live`。

```powershell
$r = 'results/new-open'
uv run --no-sync python -m benchmarks.open_ops $r --assets results/model-assets
uv run --no-sync --env-file .env python -m benchmarks.open_ops $r --assets results/model-assets --live
```

### 真实模型上的路线选择

`--backend auto` 使用同一张 Visible 行归约图匹配稳定 Softmax 和 RMSNorm 的 FP32 计算核心。保留前后缩放、偏置、舍入和权重乘法，整段参与计时。匹配要求连续矩阵、末轴保维归约和相同的数据依赖。未证明等价的表达式不增加 Native 路线。编译失败、数值失败或不稳定时可在剩余预算内比较其他合法路线。不稳定数据不能支持推荐。

三条独立自然语言请求分别作为 Visible、Selection、Final。在 Transformers 4.57.6、SDPA 下采集 SmolLM2-135M-Instruct 第 6 层（从零开始）的 FP32 和 FP16 Prefill 与首个缓存 Decode。只用 Visible 的 FP32 区域占比在支持独立回放的归一化位置中排序。模块钩子的 CUDA Events 与 Kineto 单独采集，嵌套区域不可相加。区域占比仅估算其他开销不变时能消除的延迟上限。

契约 22 对照 Local、Feedback、Cost-aware。每任务最多两个候选、两次编译、36 对测量。Prefill 和 Decode 分别按每种输入 1,000 和 100,000 次调用判断部署成本。冷启动先验为每请求 3.88 秒、每次实验 2.2 秒，随后使用本任务有效调用和已完成 Visible 准备与配对的中位成本，受剩余预算限制。估计只用于调度。每个联网任务最多两次请求，不重试。候选独有的不稳定不能取消已预留的 Selection 确认。基线漂移、缺少稳定性证据、直接复测失败仍能否决推荐。契约 21 及以前的归档按原规则复算。

在项目根目录使用上面的 Windows 编译环境和本地固定权重。实测用独立 PowerShell 会话固定在本机逻辑处理器 6，其他机器应先确认可用核心。此设置仅影响该会话及子进程。没有模型授权时，用独立新目录将下列两行联网命令换成 `uv run --no-sync python -m benchmarks.evaluate_agent $r --real --local`。

```powershell
$assets = 'results/model-assets/smol'
$r = 'results/new-real'
$process = Get-Process -Id $PID
$originalMask = $process.ProcessorAffinity
$process.ProcessorAffinity = [intptr]0x40
uv run --no-sync python -m benchmarks.real_workload $r --capture $assets
# 以下两行授权调用 .env 的模型，首个任务计入全组
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent $r --real --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent $r --real --live
$process.ProcessorAffinity = $originalMask
uv run --no-sync python -m benchmarks.real_workload $r --assets $assets
# 以下只复算，不需要权重、GPU 或 API
uv run --no-sync python -m benchmarks.evaluate_agent $r --real --replay --brief
uv run --no-sync python -m benchmarks.real_workload $r
```

附加的控制变量实验用 `uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent $r --real --fixed --live` 显式授权，对 Local 前两个公开候选逐步揭示 Visible 证据。换成 `--fixed --replay` 可离线核对。两批最多共 32 次请求。覆盖已验证胜者仅表示路径包含它。模型级单核对照须在单核进程中给 `benchmarks.real_workload` 加 `--pinned`，复算也用同一选项。显存为配对期间进程的峰值已分配量，包含常驻权重和校验张量。

`suite.json` 绑定采集摘要、模型和轮换顺序。ZIP 保存决策、源码、配对和裁决。用 `kernelagent optimize verify <ZIP>` 核验，通过后可从推荐包提取根目录 `candidate.py`，Native 和编译推荐可用 `kernelagent optimize rebuild <ZIP>` 复查。保留原实现按 1× 统计，推荐取较慢场景的配对加速比。部署和搜索回收期按各形状等量调用，短横线表示没有相应估计。搜索时间已包含请求、准备和配对，不要再次相加。去掉 `--brief` 查看逐任务审计。

对照输出依次为负载、路线、基线与候选延迟中位数、A/A 门槛（µs）、逐对加速比中位数、质量及判定。算子是每块 16 次的稳态均摊时间。FP32 模型对照优先使用 Local 选中实现，其次按预先冻结的组序使用首个获推荐的实现。若均未推荐，只能进行标注为诊断的实验。用临时替换核对命中与回退、logits 容差极值、三个 greedy token 及恢复后的输出。另测较长的 Selection 请求和同层双位置替换，两处各用自身权重。单步 Decode 在计时外重建 KV cache。该阶段结果不代表生成吞吐，不能改变算子裁决。旧契约 19/20 缺少命中与误差见证，只作历史诊断。捕获和实验文件含真实激活及层权重，请留在本地。

用已有四组 Local 归档隔离测量噪声时，运行 `uv run --no-sync python -m benchmarks.real_workload results/pilot --pilot measure --reference $r` 对比块大小 1、16、64。在单核亲和性进程中追加 `--pinned` 单测块大小 16。各自保留相同实现的负对照。将 `measure` 换成 `replay` 可离线复算。

### 从同一张图生成行归约

从契约 16 起支持连续 CUDA FP16/FP32 矩阵上的单个末轴 `sum` 或 `mean`，要求 `keepdim=True`。输入可包含多个 `[B,N]`、行值 `[B,1]`、特征 `[N]` 或 `[1,N]` 和源码中的标量常量。输出为新分配的 `[B,N]` 或 `[B,1]`。根据 ATen 依赖传播广播方向，可组合平方、rsqrt、sqrt、reciprocal 和上述逐元素运算。每行一个 program，固定 4 warps，BLOCK 为覆盖实际列数的最小 2 次幂，宽度 1–4096。归约前重新屏蔽无效列，FP32 累加，mean 除以实际列数。契约 17 的生成器按 `dtype=` 先转换每个有效元素，再以 FP32 累加，按结果类型舍入。逐元素 FP16 节点也分别舍入。归约顺序变化可能在半精度边界放大误差，仍须通过原数值门槛。契约 16 的旧证据按原算法复算，不应据此采用旧版显式半精度归约。

输入角色和 dtype 从 Visible 冻结。运行时按每个场景实际行数与宽度分派并核对二进制。多个矩阵在 Visible 只有一行或一列时，固定该单例轴，不向其他尺寸推断有歧义的角色。暂不支持跨行、相互独立或三次以上的归约、带索引的 max、未展开的模块依赖和动态标量参数。自动推断不支持的表达式可用 `--inputs` 指定三组场景。

`--rows` 使用 [Transformers 4.57.6 的 LlamaRMSNorm.forward](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L53)（Apache-2.0），将权重提为参数，固定默认 epsilon 为 1e-6。使用合成张量，测量完整算子入口。另有六个不同计算或布局组合和一个跨行负例。三组各 8 项，最多 24 次真实请求，预检计入原组。每项最多两候选、两编译方案、36 个配对，预计每场景调用 10 万次。本组采用 128 次预热、21 个样本、每样本 64 次调用、三轮 A/A 和交替 A/B。预热后同步。同一流的 CUDA Events 夹住完整入口调用块，结束事件同步后将毫秒数除以 64。区间可包含主机提交间隙。单核活动、编译、首次调用和搜索墙钟分开记录。

契约 18 沿 Graph V2 的实际依赖支持最多两次串联末轴归约。第二次必须读取依赖第一次的矩阵值。显式稳定 Softmax 依次执行 `amax → sub → exp → sum → div`，最大值用负无穷屏蔽越界列，求和前再次屏蔽为零。保持源码的转换和舍入顺序，不自动平移未减最大值的表达式。仅验证有限输入和有限输出，NaN、全负无穷行、零分母等不在适用范围。标准库 Softmax 单独对照。

`--dual` 固定 10 项 × Local / Planner / Feedback，沿用每项预算，最多 30 次真实请求。九项为合成数据。Decode 从 [SmolLM2 冻结层输入](portfolio/source-eager-attention/evidence.zip) 恢复 [Transformers 4.57.6 eager_attention_forward 第 189 行](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L189)（Apache-2.0）前的已掩码 logits。先核对 FP32 Softmax 转回 FP16 与归档权重完全相等，再按头将 9×129 切成三个互不重叠的 3×129 分区。只测归一化片段，三组来自同一条消息。压缩数值只在本地证据里，模型只见公开布局、源码和执行事实。

计时对照用四个冻结负载各跑正反序。仅用正序选择，限制在最低配对墙钟的 1.5 倍内，依次优先可分辨数、稳定数、较低相对噪声和较少时间。可分辨要求稳定且阈值低于两侧延迟。反序只作独立复测。已有本地 `kb1` 和 `kaf` 归档时可运行 `uv run --no-sync python -m benchmarks.row_protocol results/protocol.json --collect results`，去掉 `--collect results` 只复算。历史无轮次标识的协议仅接受已知冻结序列。校验能发现证据矛盾，不能证明采集来源真实。

双归约实验以 128 次预热、21 个样本、每块 16 次调用、三轮配对计时。每块记录同一流的事件间隔、主机提交到结束事件入队、等待结束事件同步并读取时间后的墙钟，均折算每次调用。普通入口含分派和输出分配，事件间隔可能含提交空隙。三个时间范围重叠，不相加。Profiler 单独确认活动。Graph 诊断限可信纯函数、固定形状和地址，输出仅在下次重放前有效。`graph` 不含输入复制，`graph_copy` 包含原位刷新。只在相同模式内比较，捕获成本另列。图结果、冷缓存和缓存复用诊断都不能替代 Final。

```powershell
# 新建实验会按 .env 配置调用模型。预检计入原组
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/dual --dual --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/dual --dual --live --cache-check
uv run --no-sync python -m benchmarks.device_control results/dual/softmax-0-local.zip results/control.json --native --collect
# 离线复算
uv run --no-sync python -m benchmarks.evaluate_agent results/dual --dual --replay --cache-check
uv run --no-sync python -m benchmarks.device_control results/dual/softmax-0-local.zip results/control.json --native
```

```powershell
# 在上述编译环境中。前两条允许使用配置的模型，最后一条只读
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/row-study --rows --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/row-study --rows --live
uv run --no-sync python -m benchmarks.evaluate_agent results/row-study --rows --replay
```

`control.json` 独立测量 Llama Visible 的三个后端配对。`deployment.json` 仅在生成候选通过检查后对已检查的形状做新进程诊断，不使用 Final，也不改变推荐。本机 RTX 4060 Laptop 的契约 17 实验中，21/24 项生成行归约，17 项通过 Visible 数值与执行检查，3 项加权 FP16 超差，1 项未确认 GPU 活动。16 项在 Visible、1 项在 Selection 因计时不稳定停止。独立对照中 Llama Visible 的 Eager / Triton 配对中位比为 2.492×，不构成部署结论。三组均未推荐，8 次真实模型决策均与默认动作一致。

`auto` 分别记录 Inductor 探测和直接 Triton 可用性。单个实现编译失败时仍可在剩余预算内尝试其他合法方案，测量不稳定则停止。生成器 v2 隔离入口名、参数名与内部名称。恢复与部署按场景核对实际启动的 Triton 二进制摘要。旧归档沿用原生成器与验证范围。

代码由确定性生成器产生，无需模型。准备检查记录 JIT 缓存、编译产物哈希和独立追踪的同名 GPU 活动。正式测量检查分派次数与二进制身份。成本中的包装时间已包含 JIT。只有通过独立验收的实现才在归档根目录提供 `candidate.py` 和 `deployment.json`。用 `optimize rebuild` 在匹配环境中重建可信的推荐包。离线 `verify` 从冻结图复算生成代码和判定，不运行用户源码。

```powershell
# 选用尚不存在的目录
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-study
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-study --replay
# 小型复验，使用 gate、amber 和 FP16 的 zip
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-audit --audit
uv run --no-sync python -m benchmarks.evaluate_triton results/triton-audit --audit --replay
```

固定 4 个开发正例、5 个泛化正例与 4 个反例。每例独立进程，最多一个候选、18 对测量。每份 ZIP 可独立核验。`control.json` 另存公开 gate 的三组同输入直接对照样本，回放重算 A/A 门槛和配对判定。此诊断不参与候选选择。相对 Eager 的推荐只适用于对应负载及调用成本假设。

直接对照 v2 依据冻结计划和后端准备结果核对预期组。每次测量绑定左右实现、调用次数、输入、顺序与原始样本。Inductor 记录生成代码摘要，Triton 记录 JIT 产物摘要。缺组或身份不符时拒绝复算。旧对照只展示历史比值，缺少双侧执行身份。离线检查能发现记录之间的矛盾，无法证明采集机器可信。

### 按 Visible 证据修订一次 Triton 配置

沿用上面的编译环境和 `boost.py`。普通任务默认本地执行。CLI 与工作台新建的 triton 和 auto 任务统一使用契约 22，省略 `--kernel-search` 等同于 `single`。以下 BLOCK 修订仅适用于逐元素程序，行归约始终按宽度调度。仅 triton 支持另选计时预校准。旧任务按原计划恢复和复算。新任务记录当前进程复用的准备、调用和验证阶段，即使总搜索时间未知，仍核对当前进程新增的串行开销。

```powershell
$job = uv run --no-sync kernelagent optimize start "$env:TEMP/boost.py" --backend triton --kernel-search feedback --expected-calls 100000 | ConvertFrom-Json
$id = $job.job.run_id
uv run --no-sync kernelagent optimize status $id
# 使用新目录。再次运行可跳过已核验的整项任务
uv run --no-sync python -m benchmarks.evaluate_schedule results/schedule --adaptive
uv run --no-sync python -m benchmarks.evaluate_schedule results/schedule --adaptive --replay
```

- `feedback` 仅在首轮 Visible 测量可信、预计调用次数已知、较快一侧的延迟上界超过 A/A 门槛且可能覆盖首轮准备和配对成本时考虑修订。只有网格程序数少于设备 SM 数，且改成 128 能增加程序数时才试一次。该条件无法证明实际占用率或提速。`fixed` 仅供实验对照，第二版为 512。历史契约 12 按原策略复算。
- 三轮时每场景 9 对。默认编译上限为单轮 1 个、修订 2 个。两候选修订默认 45 对，包括两版 Visible、预留的 Selection 和一次 Visible 直接对照。显式上限优先，预算不足可提前停止。两版均过筛时，修订版还须在直接比较中获胜才能取代首版。冻结后只做一次 Final，失败不重选。
- 可选 `--calibrate` 仅用 Visible 原始 Eager 做 A/A。先测原计时批量，质量不稳定或噪声门槛不低于中位延迟时再试 64，重复批量只测一次。每档两对，每侧最多 9 个样本，最多额外 4 对，单列配对墙钟。首个合格批量冻结给所有正式测量，都失败则停止。`block_size` 表示每个计时区间内的调用数，独立于 Triton BLOCK。
- 搜索墙钟从搜索入口到赢家冻结，包含校准和准备，JIT 不重复计入。Final 与新进程部署另计。新契约仅在缓存状态明确且预计部署有收益时估算含搜索的回本次数，假设各场景调用等量。中断导致总搜索时间未知时不补估。回放的 `known_search_ms` 仅汇总已知项，任一未知则 `search_ms` 为 null。`process_ms` 只累计各包最后进程的记录。
- `--adaptive` 按冻结顺序串行轮换 5 个合成负载 × 3 次独立进程 × 单轮、预校准单轮、反馈三组。前两组各限 1 个方案和 18 对正式测量，反馈组限 2 个方案和 45 对。A/A 稳定性取正式首轮 Visible 基线，`stable` 要求候选所有已测场景稳定。未推荐计 1×，推荐取两场景较小配对加速比。省略该选项使用含 fixed 的 33 项消融，`--reference` 可另测 gate 后端对照。

离线核验支持已发布的作品集和正式图契约。早期开发批次 `g2b/base1`、`g2b/suite1` 的热点与机会字段早于正式图格式，不能按正式候选目录重建。保留原始记录，不纳入可复算案例。

### 授权模型选择实验

仅对可发送的源码使用 `--agent`。在已有编译环境中，`planner` 允许一次初始选择，`feedback` 再允许一次基于 Visible 实测的选择。`cost-aware` 在反馈模式下先比较剩余实验的预计成本和请求成本。独立源码没有上层占比时，不推测整模型收益。没有合法候选时不请求模型。它与本地 `--kernel-search feedback` 调度相互独立，不同时开启输入辅助、源码提案或其他模型模式。

```powershell
uv run --no-sync --env-file .env kernelagent optimize start "$env:TEMP/boost.py" --backend auto --agent feedback --kernel-search feedback --expected-calls 100000 --max-candidates 2 --compile-budget 2 --pair-budget 45
# 新目录先跑一个真实任务。确认结构化响应可用后再继续
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/agent-study --first
uv run --no-sync --env-file .env python -m benchmarks.evaluate_agent results/agent-study --live
uv run --no-sync python -m benchmarks.evaluate_agent results/agent-study --replay
```

模型只能从程序列出的候选或停止中选择，引用可见热点和上次实验事实。停止只结束探索，已有候选仍须本地筛选、Final 与部署验收。模型请求发生在计时区间外，耗时计入搜索。归档中的 `summary.json` 记录 `agent_decisions`、默认动作、采用的动作及回退原因。中断未确认的调用不自动重发。离线验证重建请求摘要与行动约束，无法认证远端服务身份。

从契约 15 起，在存在路线选择、短调用周期、网格不足或可继续验证的 Visible 结果时请求模型。普通单路径交给本地执行，跳过原因见 `agent_skips`。反馈只评价已测的配对延迟。启动次数由追踪记录，显存读写减少仍是假设。编译分派计数符合计划且首次 GPU 追踪为空时仅复查一次，`empty_trace_ms` 记录首次空追踪耗时，两次都计入准备成本。仍未确认则否决。历史契约 14 按原请求与判定复算。

省略 `--rows` 时评测固定 9 个负载，chain、reuse 和 4,099 元素的小网格各重复一次。每组 12 个任务，共 36 次串行运行。每任务最多 2 个候选、2 个编译方案、45 对测量，含可能的修订直接对照。预热 128 次，21 个样本，每样本 16 次完整入口调用，沿用 3 轮 A/A、交替 A/B 和原稳定性门槛。预检计入原组，整批最多 36 次请求。服务不可用时用 `--local` 补齐本地组。保留每项 ZIP、`suite.json` 和全组完成后的 `metrics.json`，`--replay` 重算并核对，不调用模型或执行候选。

- `counts` 分开记录验证、采用、实测和提前停止。采用要求执行记录对应模型选择，停止要求 Visible 搜索封存。两场景均通过才计入完整正确，稳定率按各场景实际计时数报告。
- `cohorts.all` 包含回退与跳过，未推荐计 1×，推荐取两场景最小配对加速比。匹配组核对输入、环境、预算、候选源码与调度配置。按行动划分的子集可跨轮重叠。
- `comparison` 给出相对 Local 的观测差。只有同一前缀的 Local 实际尝试过默认项时才标记 `aligned_change`。路径变化也可能来自测量波动。配对墙钟包含预热与同步，模型等待已计入搜索时间，中断后总时长未知的记录不参与均值。部署按同缓存条件单独估算。

### 手写 Triton 可行性对照

在仓库根目录用 Python 3.12 和已有 NVIDIA 环境运行。可选依赖使用锁定的 triton-windows。

```powershell
uv run --locked --extra cuda --extra compiler python -m benchmarks.triton_reference results/triton.json
uv run --no-sync kernelagent optimize verify portfolio/compiled-chain/evidence.zip
```

人工参考核只处理同设备、同形状、连续的 CUDA FP32 或 FP16 向量。FP32 计算 `sigmoid(x) * x + residual` 后转回原 dtype。三组两两对照各自执行 A/A 和交替 A/B。报告区分缓存状态、JIT 或缓存查询、首次同步调用与预热后 CUDA Events。按每组的质量和判定读取结果，不能跨组拼接基线。该参考核不参与自动推荐。

## 代码组织

`cli` 和 `workbench` 提交任务，`agent` 编排搜索，`analysis` 分析源码和执行图，`optimization` 构造候选。`runtime` 管理执行、编译和验证，`benchmarking` 负责测量与成本。`evidence` 通过共享决策函数离线核验和归档。`capture`、`studies` 分别承载采集与研究命令。研究评测在 `benchmarks/`，自动回归运行 `uv run --no-sync python -m unittest discover -s tests`。

## Agent 如何做决定

1. PyTorch Profiler 将实际 ATen 活动关联到源码。每次从原文件生成一处改写，用 `--max-candidates` 和 `--pair-budget` 限制尝试与测量。
2. 专家模式可显式启用 `--model-proposal --holdout held_out`。模型接收源码、可见输入摘要和热点，无本地候选时，失败后最多修订一次。隐藏场景留在本地参与验收。候选限定为入口内的 PyTorch 改写。
3. 先核对结构、shape、dtype、布局、数值和输入变更。通过后用无追踪 CUDA Events 测量预热后的完整入口。块采样按调用次数均摊，分别做同实现 A/A 和交替顺序 A/B。全部场景通过收益门槛才推荐。
4. 计划任务由 LangGraph 和 SQLite 记录待执行动作与检查点。Planner 和 Reviewer 只能在合法动作内选择。程序核对证据、预算和最终判定。`rules` 模式无需模型。

使用兼容 API 时，在本地 `.env` 配置 `KERNELAGENT_BASE_URL`、`KERNELAGENT_API_KEY`、`KERNELAGENT_PLANNER_MODEL` 和 `KERNELAGENT_REVIEWER_MODEL`，建议使用 HTTPS。运行 `uv run --no-sync --env-file .env kernelagent workbench`。仅向获准接收源码的服务发送提案。

## 判断当前测量能否支持推荐

新任务的 `optimize status`、工作台结果页和 `summary.json` 共用同一结论。展开“测量质量与归因”，可按候选和场景查看 `quality.issues`。历史归档按原协议核验，旧 Profiler 范围不能补算成新口径。

- `profile.json` 与模型 `survey.json` 使用 Kineto CPU 标注范围。按线程包含关系和启动相关 ID 关联设备活动，`activity_ids` 索引同一 trace 的 `activities`。CPU 总时间含子调用，self 扣除子区间。CUDA 标注和 Runtime API 不计为 kernel。设备累计活动含 kernel、复制和置零，按追踪调用总数累计。阶段占比只比较同一 trace 中的子集。嵌套范围不能相加，多流重叠时累计活动可能大于首尾跨度。无法关联时显示空值或限制原因。
- 正式计时使用当前流上无追踪的 CUDA Events，块耗时除以调用次数。预热、输入恢复和 Decode 缓存准备在区间外。主机提交包含入队和事件记录，同步墙钟还含等待。任务墙钟另含初始化、检查、调度等。可用 `uv run --no-sync kernelagent optimize profile-timing <解包目录> --output-dir results/trace` 分别观察。不同采样范围不能直接相减推算调度开销。
- 先保留原 A/A 最大绝对差的两倍作为经验门槛，A/B 中位差须跨过门槛且各轮同向。新增质量检查只比较同一实现。每侧至少 5 个样本，比较首尾各三分之一窗口（至少 3 个）、A/A 两侧，以及同实现至少 4 批时首尾批次中位数窗口（至少 2 批）。高低比超过 1.5 且差值超过两侧较大 MAD 的 3 倍时标为漂移。双门槛用于识别幅度大且高于局部散布的变化。单个超过中位数 3 倍的尖峰单列，所有样本保留。小样本、预热过渡或中段短暂变化可能难以区分。这些阈值没有统计显著性保证。
- 样本不足或漂移阻止推荐，源码搜索停止后续候选，配对 Agent 排除该对照的补测。质量合格但收益不明确时，仍可按原预算补测。规则模式无需联网。

### SmolLM2 单层 Decode 预校准

在下文下载权重后，设置 `$model` 为包含固定模型文件的目录。以下步骤仅替换第 6 层输入 RMSNorm，保持 SDPA。首次运行会创建新目录，恢复时只重复 run 命令。

```powershell
$study = "results/study-$([guid]::NewGuid().ToString('N'))"
uv run --no-sync python -m kernelagent.studies.model_transfer survey $model --output "$study.json"
uv run --no-sync python -m kernelagent.studies.model_transfer plan "$study.json" $study --decode-only --calibrate
uv run --no-sync python -m kernelagent.studies.model_transfer run $model $study
uv run --no-sync python -m kernelagent.studies.model_transfer verify $study
```

省略 `--calibrate` 使用完整配对调度。新诊断从缓存长度区分 Prefill 和 Decode。固定 token 与 greedy 独立重建缓存。新 logits 记录非有限计数与逐元素最大容差余量 `max(abs(actual-expected)-atol-rtol*abs(expected))`，应不大于零。旧包只有保存的通过标志和最大绝对误差，离线不能重做逐元素比较。

新计划请重新执行 `survey`。v3 在原模型上预先确定输入，按角色封存模型与 tokenizer 资产、prompt、生成方式、实际 token、左填充、mask 和固定 Decode 序列的联合指纹。主输入、独立留出与实验后复核的有效 token 序列必须两两不同。单 token 和域外长度用例可以复用主输入来源。额外生成和数值取证均在正式计时外进行。

`verify` 显示验证版本、是否已核对输入承诺及数值证据级别。v1 和 v2 仍可复算，缺少事前输入承诺。v2 可检查 FP16 范围与误差余量的数学关系，v3 还会按 FP32 精度复核两个极值位置的参考值与候选值。离线检查不能重建完整 logits 或证明模型实际执行，需重新运行才能确认。SHA-256 清单可检查文件一致性，无法鉴别整包连同计划和哈希一起重写的情形。

Windows 下若临时目录包含非 ASCII 字符，Kineto 会在当前可写工作目录下使用独立的相对路径导出，读取后自动清理。源码和输出目录可含中文，无需修改系统 TEMP。

预校准在每个进程正式测量前单独预算 2 对基线 A/A，每对另测 9 次同输入局部基线。漂移最多重校一次，共不超过 4 对。硬件快照位于校准前后，仅作辅助。对这处假设无重叠、其余路径不变的单层替换，用局部最大样本 L 作偏保守的条件式可消除时间，历史同补丁加速比 S 给出预计减时 L × (1 − 1/S)。经验门槛超过 4L 才因分辨能力停止，留出倍数余量。这个筛查不适用于跨区域融合、仅有活动占比或未知执行边界。继续探索与停止都不改变原始样本。查看 `summary.json` 的 `pilot`、`stop_reason` 和 `unexecuted_pairs`，或在工作台“结果与证据”输入相对于 results 的实验目录。

离线复核正式历史样例时，不需要模型权重。replay 的反事实决策只读取各进程当时已完成的局部基线与前两对整段基线，潜在节省不能当作实测收益。

```powershell
$old = "results/replay-$([guid]::NewGuid().ToString('N'))"
Expand-Archive portfolio/model-transfer/evidence.zip $old
uv run --no-sync python -m kernelagent.studies.model_transfer replay $old
```

## RTX 4060 Laptop 实测

下表是归档样例的结果。前三行测量单次入口调用，最后一行测量模型阶段。模型吞吐量需要单独验证。

| 负载 | 输入 | 结果与证据 |
|---|---|---|
| 手写 Softmax → PyTorch | 合成 FP32，1024×2048 / 2048×2048 | [4.28× / 9.42×](portfolio/source-softmax.zip) |
| 残差更新 → `torch.addcmul` | 合成可见 / 留出 | [四次运行](portfolio/source-model-proposal/summary.json)均越过噪声门槛，分别为 1.527–1.542× / 1.626–1.642× |
| Normalized Blend 删除冗余 clamp | 合成可见 / 本地选择 | [数值正确](portfolio/source-proposal-revision/normalized_blend/evidence.zip)，两个场景的配对差均低于 A/A 门槛，保留原实现 |
| SmolLM2 第 6 层 RMSNorm 补丁 | 真实模型单 token 缓存 Decode | [阶段延迟](portfolio/model-transfer/README.md) 0/3 次确认收益，保留原实现 |

## 复现与测试

```powershell
uv run --no-sync kernelagent evidence verify portfolio/attention
uv run --no-sync kernelagent compare examples/results/softmax-torch-builtin.json examples/results/softmax-torch-eager.json
uv run --no-sync python -m unittest discover -s tests
```

[作品集与复算命令](portfolio/README.md) 包含源码 ZIP 核验、独立复测、真实输入采集和历史研究入口。使用 `kernelagent --help` 查看 `bench`、`compare`、`pair`、`experiment`、`task` 等命令。`profile` 采集需要 Nsight Systems，`import-profile` 和 `report` 可离线分析已有记录。

### 从固定权重采集并运行

仅重新采集和模型级复跑需要下载 [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) 权重。采集工具校验六个文件的 SHA-256。使用全量环境执行下列命令。

```powershell
$revision = 'c134cb42e51e0d1f29041149173377c623c99b25'
$model = 'results/model-assets/smol'
New-Item -ItemType Directory -Force $model | Out-Null
foreach ($name in @('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','generation_config.json','model.safetensors')) {
    curl.exe -fL --retry 1 -o "$model/$name" "https://www.modelscope.cn/api/v1/models/HuggingFaceTB/SmolLM2-135M-Instruct/repo?Revision=$revision&FilePath=$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
}
uv run --no-sync kernelagent attention capture $model --output-dir results/at2
uv run --no-sync kernelagent attention plan results/at2 --output results/at2/plan.json
```

### 性能实验与贡献约定

- 开始前固定负载、基线、耗时占比、优化假设和停止条件。标明适用布局与域外行为，覆盖留出输入和错误候选。
- 局部与模型阶段分别复测，保留原始样本、环境、计时边界、阈值、采用或保留的依据及最短复跑步骤。
- 研究输出写入 `results/`。仅将有独立展示或复核价值的成果连同一份可信证据放入 `portfolio/`。逻辑测试优先用最小样例，实验过程与使用文档分开维护。
