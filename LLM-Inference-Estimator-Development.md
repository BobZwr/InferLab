# LLM Inference Estimator 开发与联调手册

**版本** v1.0 · **适用基线** [交互原型 v0.1](./Inference-Lab.html) · [设计说明书 v1.1](./LLM-Inference-Estimator-v1.1.html)

本文面向前端、性能建模、数据和测试开发。当前目录已有单文件原型与设计稿。下文的 TypeScript 工程、命令、接口和测试套件是待实施方案。第 13 节的 JavaScript 校验脚本可单独运行。

## 目录

1. [交付边界与原型迁移](#migration)
2. [工程初始化](#setup)
3. [模块依赖与运行时序](#arch)
4. [输入契约与最小场景](#schema)
5. [模型和硬件适配](#catalog)
6. [算子引擎](#cost)
7. [并行、通信和显存](#placement)
8. [调度和延迟指标](#schedule)
9. [候选搜索与 PD 分离](#search)
10. [页面与交互联调](#ui)
11. [实测隔离和流量回放](#data)
12. [性能、导出与发布](#release)
13. [可执行验算与测试矩阵](#qa)
14. [开发任务与交付顺序](#plan)

<a id="migration"></a>
## 1. 交付边界与原型迁移

首个可运行里程碑只使用一个合成模型和设备。用户导入场景后，应能从结果反查某层某个 rank 的张量大小、执行次数、计算时间、流量、固定开销与公式参数。跑通后再接真实设备和模型。不得将合成结果标为校准值。

| 原型函数 | 保留的交互 | 生产实现需要替换的部分 |
|---|---|---|
| `config / apply / mode` | 配置面板、模式切换 | 全局 S 改为经过校验的草稿与不可变快照。模式切换重新计算 |
| `points / scale` | 三设备选择、Batch 扫描 | 删除设备倍率和固定 54 点生成逻辑，由候选生成器逐项调用引擎 |
| `scatter / choose / toggle` | 图例、双前沿、选择点 | 用稳定 candidateId 代替数组位置。显示原始值与拒绝原因 |
| `structure / ops / jump` | 层序、融合、跨页定位 | 删除固定 40 层与静态算子名数组，读取编译后的层序和语义 ID |
| `operators` | P/D 页签和明细 | 删除按比例拆时间的方法。先估算各节点，再按调度图聚合 |
| `parallel / focusRank` | 方块、颜色与通信组 | 删除固定 DP4、EP8、64 头。使用实际 placement |
| `capacity / splits / optimize` | 滑块、方案对照 | 删除 4096、64 tok/s/卡和固定 8 卡实例假设。双侧独立搜索 |
| `measured` | 行联动和矩阵 | 删除正弦扰动及模拟耗时，缺样单元显示“未采集” |
| `requests / upload / simulate` | 请求预览、回放和分位数 | 模拟预设独立编译到 demo；真实数据经解析器进入事件队列 |
| `report` | 本地下载 | 持久化足以复算的版本、资产与假设，默认不附请求正文 |

**完成判据**：生产入口不引用 demo 模块。缺少设备峰值或未知算子时，结果区列出待补字段，不能自动回到原型公式。

<a id="setup"></a>
## 2. 工程初始化

建议在空目录中使用 Vue 3、TypeScript、Vite、Pinia、ECharts 和 Web Worker。该技术栈是工程建议，可保留纯 TypeScript 引擎并独立更换视图层。以下命令用于新工程，不在原型目录直接覆盖文件。

```powershell
npm create vite@latest inference-estimator -- --template vue-ts
Set-Location inference-estimator
npm install
npm install pinia vue-router echarts zod papaparse exceljs
npm install -D vitest @playwright/test @types/papaparse vite-plugin-singlefile
npx playwright install chromium
npm run dev
```

初始化后固定实际验证的 Node 和 npm 版本，提交 lockfile。后续环境使用 `npm ci`。构建阶段可安装依赖，交付包运行时无需联网。

```text
src/
  app/             router.ts  scenarioStore.ts  runStore.ts
  schema/          scene.ts  model.ts  device.ts  trace.ts  migrate.ts
  catalog/         adapters/  models/  devices/  profiles/  manifest.json
  core/
    ir/            compile.ts  shapes.ts  fusion.ts
    placement/     ranks.ts  shard.ts  groups.ts
    cost/          gemm.ts  attention.ts  vector.ts  comm.ts  host.ts
    schedule/      timeline.ts  memory.ts  pipeline.ts  speculative.ts
  search/          candidates.ts  frontier.ts  sensitivity.ts  pd.ts
  replay/          parser.ts  events.ts  statistics.ts
  compare/         measured.ts  matrix.ts
  workers/         engine.worker.ts  controller.ts  messages.ts
  views/           Overview  Structure  Operators  Parallel  PD  Bench  Trace
  components/      ChartFrame  CostTable  RankGrid  ScenarioDrawer
  export/          report.ts  workbook.ts  png.ts
  demo/            synthetic.ts
tools/             calibrate/  validate-assets/  check-reference.mjs
tests/             fixtures/  unit/  integration/  e2e/
```

添加脚本 `test = vitest run`、`test:e2e = playwright test`、`typecheck = vue-tsc -b`、`build:offline = vite build --mode offline`。保留模板中的 dev 和 build。离线构建设置相对资源路径、内联 Worker 与字体、Hash 路由，关闭外部请求。单文件插件不保证自动内联 Worker，必须在 file:// 环境验证。

<a id="arch"></a>
## 3. 模块依赖与运行时序

```mermaid
flowchart LR
 A[场景草稿] --> B[校验与快照]
 B --> C[候选生成]
 C --> D[层序编译]
 D --> E[分片与通信组]
 E --> F[算子成本]
 F --> G[调度与显存]
 G --> H[结果仓库]
 H --> I[前沿与页面]
 H --> J[实测对照]
 K[只读实测文件] --> J
 H --> L[报告]
```

- **依赖方向**：core 仅依赖 schema 与数学工具。不得导入 DOM、Pinia、compare、demo、实测文件或网络客户端。CI 检查直接和传递依赖。
- **状态分离**：draft 可编辑，snapshot 冻结，result 按 runId 分区。输入变更立即将旧结果标为过期。仅改图例、排序与缩放不触发估算。
- **缓存分层**：结构图以模型修订和编译选项为键，放置结果增加拓扑与并行配置，成本结果再增加 shape、精度、效率、缓存、阶段和引擎版本。按规范化 JSON 排序后做 SHA-256，保留数组顺序。
- **取消**：Worker 每完成一个候选或一个分片主动让出执行权以处理取消消息。长任务超时则终止 Worker。主线程只接收当前 runId，按 batchId 去重。未完成的前沿显示“搜索中”。

```ts
type RequestMsg =
  | { type: "run"; runId: string; scene: Scene; job: "single"|"scan"|"pd"|"replay" }
  | { type: "cancel"; runId: string };

type ReplyMsg =
  | { type: "partial"; runId: string; batchId: number; done: number;
      total: number | null; rows: Candidate[] }
  | { type: "done"; runId: string; rejected: Record<string, number> }
  | { type: "error"; runId: string; code: string; path: string; message: string }
  | { type: "cancelled"; runId: string };
```

<a id="schema"></a>
## 4. 输入契约与最小场景

### 4.1 联调输入

将下列 JSON 保存为 `tests/fixtures/smoke.json`。ID 指向本节定义的合成资产，不能用于设备选型。

```json
{
  "schemaVersion": 1,
  "modelId": "toy-dense-v1",
  "deviceId": "toy-chip-v1",
  "mode": "theory",
  "efficiencyId": null,
  "precision": { "w": "BF16", "a": "BF16", "q": "BF16", "kv": "BF16", "linear": "BF16" },
  "parallel": { "tp": 2, "pp": 1, "dp": 1, "pcp": 1, "dcp": 1, "ep": 1 },
  "workload": { "prompt": 128, "output": 16, "batchPerReplica": 2, "arrivalRps": 1 },
  "runtime": { "blockTokens": 16, "prefixTokens": 0, "chunkTokens": 64, "firstToken": "P" },
  "slo": { "ttftP99Ms": 2000, "itlP99Ms": 60, "e2eP99Ms": null },
  "seed": 42
}
```

| 资产 | 最小定义 |
|---|---|
| toy-dense-v1 | 2 层，H=128，4 个 Q 头、2 个 KV 头，头维 32，SwiGLU 中间维 256，词表 1024，输入输出权重共享，RMSNorm，无偏置、无窗口 |
| toy-chip-v1 | 16 GiB，BF16 稠密 10 TFLOP/s，向量 1 TFLOP/s，HBM 500 GB/s，L2 4 MiB、2 TB/s，8 个执行单元，tile 64×64×32，launch 1.5 µs |
| 拓扑 | 8 卡域，域内单向 100 GB/s，单次启动 2 µs。无跨域规格，跨域候选返回缺失错误 |
| 理论默认 | 硬件效率上限为 1，split-K=1，Kfill=0，无额外保留内存。固定开销保留 |

### 4.2 类型和错误

```ts
type Phase = "P" | "D";
type Bound = "compute" | "hbm" | "l2" | "network" | "host" | "fixed";
type Status = "OK" | "INVALID" | "OOM" | "UNSUPPORTED" | "UNKNOWN" | "SLO_FAIL";
interface OpCost {
  id: string; layer: number; rank: number; phase: Phase; kind: string;
  shape: Record<string, number>; dtype: string; unit: string; calls: number;
  flops: number; hbmBytes: number; l2Bytes: number; wireBytes: number;
  computeS: number; hbmS: number; l2S: number; fixedS: number;
  durationS: number; bound: Bound; formulaId: string;
  inputs: Record<string, number | string>; assumptions: string[];
}
interface Candidate {
  id: string; sceneHash: string; cards: number; status: Status;
  peakBytes: number | null; ttftS: number | null; tpotS: number | null;
  promptTps: number | null; outputTps: number | null; qps: number | null;
  reasons: {code: string; path: string; detail: string}[];
}
```

使用 Zod 定义运行时 SceneSchema，以 `type Scene = z.infer<typeof SceneSchema>` 生成类型。并行轴、长度、批量、块长必须是正整数，prefixTokens 不超过 prompt。arrivalRps 非负，未知门限为 null。错误须能定位，如 `E_DCP_DIVISIBILITY → parallel.dcp → TP=8 无法整除 DCP=3`。不允许 NaN、Infinity 混入报告。

内部统一使用秒、byte、FLOP、单向 B/s。表中 OpCost 数值均为单次调用；列表累计乘 calls 一次。每个节点的关键路径贡献单独保存，不能用全 rank 的 durationS 之和表示墙钟时间。

<a id="catalog"></a>
## 5. 模型和硬件适配

### 5.1 模型编译

1. 拖放 HuggingFace 或 ModelScope 的 config.json。保留根对象，优先读 text_config，vision_config 创建独立分支。不执行 auto_map 指向的代码。
2. 规范化层数、隐藏维、投影维、Q/KV 头、词表、专家数、topK 与共享专家。显式 head_dim 优先。mlp_layer_types、layer_types 优先于周期规则，swa_pattern 与 compress_ratios 按架构解释。
3. 建立 LayerSpec[]，记录真实下标、attentionKind、ffnKind、window、kvSource 和权重 storageId。按原始顺序展开计算，重复片段仅用于显示。
4. 创建 Input、Block、Output 节点和依赖边。语义 ID 例如 `P/L03/attn.out_reduce/0/r2`。融合保留 sourceIds，支持从原节点回跳。
5. 对 engram_*、超连接、视觉塔和 speculative_config 逐项登记支持程度。未覆盖的关键字段返回 UNKNOWN。训练专用字段标记为忽略，代理项写明受影响指标。

### 5.2 资产发布与精度解析

每条资产记录 id、revision、sourceUrl、sourceHash、verifiedAt、license、support、fixtures。目标为 45 个模型、29 款芯片、11 组画像。只有验证过的独立版本计数。默认 DeepSeek-V4.1 552B 场景在得到对应配置前仅用于演示。

设备表按 SKU 和指令组合存峰值、原生精度、向量规格、tile、并发单元、缓存层级、带宽方向、域大小、启动和效率。明确双向对称带宽才折半，明确 2 倍稀疏峰值才除 2。硬件编辑产生新修订，不改历史快照。

精度解析返回 storageDtype、computeDtype、accumDtype、conversionOps、support。权重、激活、Q、KV、线性状态分别选择。FP4 不可用时尝试支持的 FP8 内核，然后 BF16/FP16；计解包、转换和缓冲开销。不存在可执行路径则拒绝。MXFP4 每 32 元素附 1 B scale 的示例占 17 B，尾块按真实打包规则处理。

<a id="cost"></a>
## 6. 算子引擎

推荐函数签名为 `estimateOp(node, placement, device, policy): OpCost`。输入为单 rank 的真实局部 shape，禁止内部再次除 TP。所有成本函数返回可展示的中间量，公式由 formulaId 和参数表生成，页面不另算一份。

### 6.1 GEMM

设 A[M,K]、B[K,N]，输出 C[M,N]，同形状组数 G，tile 为 m,n,k，执行单元 U，split-K 份数 s。下式假设每组使用独立权重且 C 无需先读。

```text
F      = 2 G M N K
T      = G ceil(M/m) ceil(N/n) s
ηwave  = T / (ceil(T/U) U)
ηpad   = M N / (ceil(M/m) m ceil(N/n) n)
ηK     = K / (s ceil(K/(s k)) k) × K / (K + s Kfill)
Peff   = Pdense × ηISA × ηglobal × ηwave × ηpad × ηK
HBM    = G (M K bA + K N bW + M N bC) + metadata + workspaceIO
L2     = G (M K bA ceil(N/n) + K N bW ceil(M/m) + M N bC) + splitIO
computeS = F / Peff
memS     = max(HBM / effectiveHBM, L2 / effectiveL2)
durationS = launch + dispatch + tail + max(computeS, memS) + reduction
```

- 理论模式去掉经验折减，保留 ISA、协议上限、shape 和启动。预期模式读取审核效率档，缺失时显示“假设预期”。相同方案下理论耗时不得更慢。
- 枚举合法 tile 和 s，剔除共享内存或寄存器超限项。s>1 时计部分和往返与归约；若归约单建节点，上式 reduction 置零。scale 已含在有效字节时 metadata 不再重复计入。
- Grouped GEMM 为每组保存 Mᵢ，按非空组累计有效 FLOPs 和实际填充 tile。权重只对活跃组产生本轮读取，显存按全部本地专家累计。
- 每项返回 F/HBM、有效算力、HBM/L2 利用率与固定占比。分母为 0 时返回 null。融合仅移除有证据能消除的启动与激活往返，重新排程后计算差值。

### 6.2 其他算子

| 算子族 | 成本驱动 | 容易重复计入的项 |
|---|---|---|
| GQA/MQA | 有效对数 A=Σᵢ min(prefix+i,window)，QK+AV 为 2 A Hq (dq+dv)，另计 softmax | 读取 KV 由实际 KV 头和 tile 复用决定 |
| MLA | 分离低秩、RoPE、吸收或解压路径 | 压缩缓存与完整 KV 不可同时常驻计费，除非实际需要两份 |
| DSA/CSA | 压缩、Indexer、TopK、Gather、局部与远程注意力 | 选中集合与局部窗口先去重 |
| KDA/GDN | 卷积、门控、段内扫描、递推状态更新 | 线性状态按形状存储，不随历史长度线性增长 |
| Vector | 元素数×指令量，经验命中 h=1/(1+(工作集/可用L2)²) 只用于可复用流量 | 必需读写不可乘 1−h，理论档单列复用假设 |
| MoE | Router、TopK、Dispatch、Grouped GEMM、Combine、共享专家 | 路由前去重 TP 副本，按最慢 rank 聚合 |
| Engram / mHC | 哈希、DDR、主机回传、残差混合和投影 | 共享表按 storageId 去重，流数改变激活峰值 |
| 视觉塔 | patch 数、合并比例、投影、文本侧新增 token | 纯文本跳过视觉计算，常驻权重仍计容量 |

专家容量为 ceil(capacityFactor × assignments / E)。丢弃率为超额分配数除以总分配数；不丢弃时改为分轮处理。EPLB 接收专家负载直方图，按负载降序放到最空 rank，比较前后最大负载、均值、额外副本和重排通信。

<a id="placement"></a>
## 7. 并行、通信和显存

### 7.1 放置

```text
world = TP × PP × DP × PCP
rank  = (((pp × DP + dp) × PCP + cp) × TP + tp)
epRank = (dp × TP + tp) mod EP
dcpRank = tp mod DCP
```

默认规则分组要求 (TP×DP) % EP = 0、TP % DCP = 0。EP 分组固定 pp、cp，按连续 EP 个局部编号切组，不能只用 epRank 当全局组 ID。DCP 也需保留组序号。Q 头按 TP 切，KV 头不足时显式记录复制和历史分片。PP 按连续层分配，PCP 拆 Prefill 序列，分离部署 D 侧默认 PCP=1。

每个通信节点返回 groupId、members、payloadBytes、remoteBytes、algorithm、linkIds、startS、endS。p=1 时通信为 0。基线 Ring AllReduce 为 2(p−1)α + 2(p−1)B/(p BW)。AllToAll 采用 (p−1)α + remoteBytes/BW。跨域归约拆为域内 ReduceScatter、域间分片归约、域内 AllGather，按共享端口检查拥塞。

每个标准 TP 块在 O、Down 后各放一次归约，MoE 增加 Dispatch 和 Combine。后端若以其他集合通信替代，保留逻辑语义映射并删除原执行节点。不能同时收费。

### 7.2 峰值扫描

1. 实例化每个 rank 的常驻权重、专家、运行时预留和缓存池。建立张量表 `{storageId, rank, bytes, born, lastUse, pool}`。
2. 普通 KV 每 token 每层字节数为 localKVHeads × (dk+dv) × bytesKV。按实际分片长度以 blockTokens 向上取整。共享前缀按物理块引用计数。
3. 对工作区、通信缓冲和临时张量做生命周期扫描，采用半开区间 [born,lastUse)。同一时刻先释放可复用空间，再分配。池已预留时不再加池内块。
4. 输出最坏 rank、峰值时刻及当时的权重、KV、激活、工作区、通信、预留构成。超限返回 OOM 与差额，不纳入正常前沿。

**联调基准**：第 4 节样例每 rank 有 1 个 KV 头。仅统计 128 token 的 Prefill 结束态，2 请求 × 2 层 × 128 token × 1 头 × 2 个 K/V × 32 维 × 2 B = 65,536 B。不含 Decode 增量和其他显存。

<a id="schedule"></a>
## 8. 调度和延迟指标

- 每个事件的开始时间取前置完成、资源可用和请求可用时间的最大值。只允许不同可并发资源重叠。流水同形微批总时长为 Σ stageTime + (微批数−1) × max(stageTime)。一个微批不除以 PP。
- Prefix Cache 有效命中为 floor(prefixTokens/blockTokens)×blockTokens。远端加载计启动、传输与排队。完全命中但缺少 logits 时重算末 token。KV 卸载按实际访问块产生取回和写回事件。
- Chunked Prefill 每段只计算新增 query，历史 KV 仍参与。连续批处理每轮先给在途 Decode 留位置，再用余量接纳 Prefill，记录等待上限与公平策略。
- 投机步长 0 回到普通解码。链式平均产出为 1+Σᵢ∏ⱼ≤ᵢ pⱼ，末轮截断。EAGLE-3 按树节点计验证、按接受路径计产出，记录草稿和回滚成本。
- 首 token 归 P 时 D 只服务 O−1 个后续 token；归 D 时交接和首步都进入 TTFT。O=1 时 ITL、TPOT 返回 null。端到端按每请求时间戳计算，再取分位数。
- 无回放时，M/M/1 仅用于平稳单服务台。ρ=λ/μ，0<ρ<1 时等待 p99=max(0,ln(ρ/0.01)/(μ−λ))。λ=0 时等待为 0，ρ≥1 标不稳定。不要把等待 p99、计算 p99 和传输 p99 直接相加。

| 指标 | 定义 | 界面提示 |
|---|---|---|
| TTFT | 首次发出时间 − 到达时间 | 标明是否含排队 |
| ITL | 相邻两次输出的时间差 | 原始间隔与请求均值分开 |
| TPOT | (最后发出 − 首次发出)/(O−1) | 单用户速度取倒数 |
| E2E | 完成时间 − 到达时间 | 明确超时与未完成比例 |
| 每卡吞吐 | 观测窗内 token 数 / 秒数 / 实占卡数 | 预算分母另列 |

<a id="search"></a>
## 9. 候选搜索与 PD 分离

### 9.1 前沿和敏感性

P 点为 (TTFT, prompt tok/s/卡)，按 x 升序。D 点为 (单用户 tok/s, output tok/s/卡)，按 x 降序。相同 x 先取最大 y，沿途只保留严格刷新最高 y 的点。重复坐标保留候选列表，比较前不舍入。图例筛选后对可见设备重算。被隐藏的固定点解除高亮并提示。

| 页签 | 默认扫描 | 固定项与输出 |
|---|---|---|
| 硬件 | 算力、HBM 带宽、容量、通信各 0.5/0.75/1/1.25/1.5/1.75/2/2.25/2.5/3 倍；域 2–128 卡 | 每次只动一个量，容量变化标记 OOM。预算 8–2048 卡另做逐点重选 |
| 序列 | 1 Ki–1 Mi，按 2 倍递增 | 固定输出与 Batch，显示 TTFT、ITL、KV |
| EP | 1–256，过滤非法组合 | 固定 TP×DP，对比专家权重和 AllToAll |
| EPLB | 偏斜、容量因子、热专家副本 | 显示最慢 rank、丢弃和副本开销 |

### 9.2 PD 搜索伪代码

```text
P = 枚举合法的 P 设备、TP/PP/DP/PCP/EP、Batch 和实例布局
D = 枚举合法的 D 设备、TP/PP/DP/DCP/EP、Batch 和实例布局
for pBudget in 1 .. totalCards-1:
    for (p, d) in 可装入两侧预算且 KV 布局可互转的实例组合:
        计算实占卡、剩余卡、物理交接字节、量化和重分片
        Qp = 聚合 promptTps / prompt
        Qd = 聚合 D 阶段 tokenTps / 每请求 D 服务 token 数
        Qkv = 连接器可服务请求数 / 秒
        Q = min(Qp, Qd, Qkv)
        校验目标流量、显存和 SLO；保存瓶颈和拒绝理由
    选可行候选，按 Q 降序、实占卡升序、尾延迟升序、稳定 ID 排序
```

D 工作量为 0 时跳过该约束。单串行连接器 Qkv=1/(setupS+bytes/BW)。多通道还受共享带宽和网卡注入限制。不得为每一对实例重复分配整个网络带宽。原始的 1024 卡、512:512 是初始场景，不代表最优。

每侧实例上界为 floor(预算/world)。存在共享竞争时保留较少实例候选。精确模式声明有限搜索空间，快速模式报告采样网格、覆盖率和剪枝原因。无可行解显示差额。端到端默认复用已选配置并扫描长度，逐点重新寻优必须独立标识。

<a id="ui"></a>
## 10. 页面与交互联调

路由用 Hash，便于离线打开。公共选择状态保存 runId、candidateId、phase、layer、rank 和 opId。后退时恢复筛选、滚动位置及图表视窗。URL 只含本地标识，敏感原始数据不进入 URL。

| 路由 | 输入与操作 | 验收条件 |
|---|---|---|
| #/overview | 切换设备，点前沿或候选行 | KPI、明细和拓扑引用同一 candidateId，OOM 不进前沿 |
| #/structure | 按真实层号展开 ×N，点击融合节点 | 显示原始层号，蓝色虚框给出可省启动和流量，能定位明细 |
| #/operators | 切 P/D，查看 shape、循环、执行单元、计时、强度、利用率 | 区分两次 TP AllReduce，Dispatch / Combine 可回跳；ITL 构成不重复计重叠 |
| #/parallel | 切换 PP/DP/TP/EP/DCP 着色和选卡 | 超节点边框、组成员、专家和头分配与 placement 一致 |
| #/pd | 调整配比，切异构，保存方案，查看 SLO | 最多 5 组，第六组选择替换；不同输入标记不可直接排名 |
| #/bench | 选择设备、形状、精度和对照曲线 | 切换实测文件不改变估算摘要 |
| #/trace | 导入、预览、回放、定位尾请求 | 可逐条追到事件时间戳与资源等待原因 |

敏感性、端到端与资产管理可先作为总览、PD 和配置面板的二级路由。所有页面必须有空态、计算中、部分完成、过期、不可行、错误和取消状态。禁用按钮附理由。

**通用组件**：ChartFrame 支持 Ctrl+滚轮、框选、右键平移、复位、全屏、暗亮 PNG 和触屏按钮。CostTable 支持数值排序、虚拟行、定位、筛选与导出。ScenarioDrawer 在提交前显示字段差异和精度回退。所有颜色标识附文字或形状，表格可键盘访问。

<a id="data"></a>
## 11. 实测隔离和流量回放

### 11.1 实测

只读快照可由 js/measured.js 经 compare 适配器加载，用户导入使用 JSON/CSV 数据文件，不执行外部 JS。联合键包括设备修订、驱动、框架、kernel、shape、dtype、layout、并行组和计时边界。保留 warmup、重复次数、统计量、deviceUs、eagerUs、来源与日期。

误差=(预测−device)/device，达成率=理论/device。device≤0 的样本拒绝。超过 100% 保留原值并标记审计。eager 单列，不用固定百分比修正。离线校准输出版本化效率文件，按 shape 分组留出验证。只有显式导入后才可改变预期结果。

矩阵按 67 个算子 × BF16、FP16、W8A8、MXFP8、W4A8、MXFP4、W4A4 生成 469 个状态单元。状态为原生、回退、代理、不支持或不适用，实测缺失独立记录。950PR 和 950DT 分列。正式算子清单未确定前使用设计稿第 13 节的建议注册表，不能宣称已实测覆盖。

### 11.2 请求导入与回放

```csv
id,arrivalMs,inputTokens,outputTokens,prefixId
r1,0,4096,128,a
r2,25,2048,64,
```

支持 JSON 数组、JSONL、带引号的 CSV 和版本化 AgentX 适配器。缺少紧凑格式样本时进入映射页。校验 ID、时间单位、整数长度和上限，按到达时间及原行号稳定排序。无时间戳时标明合成方法与种子。统计画像不可冒充原始 trace。

使用最小堆维护 `(time, priority, sequence)`。同一时刻先完成和释放，再处理到达，最后统一调度。事件链为 arrival → admit → prefill_done → kv_ready → decode_done → emit → free。阶梯式分块和多轮 Decode 允许重复。若请求单独都放不下，记录拒绝并移出队首。

按最近秩法计算 p50/p90/p99，保留样本数、观察窗、排空规则、未完成和超时比例。显存可行率为可单独装入的请求数除以有效请求数，实际接纳率另列。混部、分离与自动取优使用同一请求序列和预算口径，按满足 SLO 的最少卡数排序。原始流量文件默认仅驻留当前会话。

<a id="release"></a>
## 12. 性能、导出与发布

1. 扫描优先返回摘要，只有选中候选才物化完整 OpCost。表格分页、长列表虚拟化。Worker 池按环境限流，缓存设置字节上限。建议以指定测试机上取消响应小于 500 ms 为初始测试目标。
2. 配置导入拒绝原型污染键、非法数值、超深嵌套与超限数组。用户文本不通过 innerHTML 拼接。XLSX 使用真实文本单元格，禁止把用户字符串当公式。
3. JSON 报告包括 schemaVersion、engineVersion、构建标识、规范化场景、资产快照、效率版本、假设、种子、搜索空间、覆盖率、拒绝统计、候选和选中算子账。私有 trace 默认只保存摘要，复算时需要重新提供相同哈希的数据。
4. 旧版本通过逐级迁移函数处理，未来未知版本拒绝导入。迁移失败保留原文件。存储不可用时回退会话内存，提示手动导出。
5. 构建后在断网环境验证双击打开、Worker 启动、七页导航、导入、图表、XLSX、PNG、JSON 和刷新。记录浏览器版本与测试资产哈希。

```powershell
npm ci
npm run typecheck
npm test
npm run build:offline
npm run test:e2e
```

<a id="qa"></a>
## 13. 可执行验算与测试矩阵

以下代码可直接保存为 `check-reference.mjs`，执行 `node check-reference.mjs`。仅依赖 Node 内置模块。它验证独立手算基准；实现引擎后，对同一组输入调用正式函数做对照，不能用脚本替代产品测试。

```js
import assert from "node:assert/strict";
let checked = 0;
function eq(actual, expected) {
  assert.deepEqual(actual, expected);
  checked++;
}
const M = 128, N = 128, K = 128;
const F = 2 * M * N * K;
const bytes = 2 * (M*K + K*N + M*N);
eq(F, 4194304);
eq(bytes, 98304);
eq(Number((F / bytes).toFixed(2)), 42.67);
eq(1.5 + Math.max(8, 12, 10), 13.5);
eq(2 * 2 * 128 * 1 * 2 * 32 * 2, 65536);
eq(Math.floor(101 / 16) * 16, 96);
eq(4 * 2 * 2 * 1, 16);
eq(3 + 5 + (4 - 1) * Math.max(3, 5), 23);
eq(Math.min(16, 32, 25), 16);
const configs = [];
for (let p = 8; p < 1024; p += 8) {
  const d = 1024 - p;
  const q = Math.min(p*4096/131072, d*64/1024, 1/(4/100 + 0.00001));
  configs.push({ p, d, q });
}
configs.sort((a,b) => b.q - a.q || a.p - b.p);
eq(configs[0], {p:680, d:344, q:21.25});
const emitted = [10,14,20];
const gaps = emitted.slice(1).map((x,i) => x - emitted[i]);
eq(gaps, [4,6]);
eq((emitted.at(-1)-emitted[0])/(emitted.length-1), 5);
console.log(checked + " reference checks passed");
```

| 测试层 | 输入变化 | 预期 |
|---|---|---|
| 单元 | TP=4，DCP=3；EP 大于 TP×DP | 返回对应字段错误，不调度 |
| 单元 | 因果长度 4 分为 2+2 | 有效注意力对数 3+7=10 |
| 单元 | 同时多个 rank 达峰，权重绑定 | 取最坏单卡，绑定权重只计一次 |
| 属性 | 同图同方案，经验效率不超过 1 | 理论时间不高于预期 |
| 属性 | 前沿随机小集合、同坐标、空集 | 与两两比较的非支配集合一致 |
| 集成 | 调整 EP 与 DCP，其他轴不变 | world 不变，组和通信正确更新 |
| 集成 | 清空、替换、污染对比样本 | 核心预测摘要不变 |
| 集成 | 小规模 PD 全量与剪枝 | 最优值和并列解相同 |
| 回放 | 输出 1、队首 OOM、超时、同时到达 | 无虚构 ITL、无死循环，失败可追溯 |
| 端到端 | 扫描中改场景，旧 Worker 迟到 | 只显示当前运行，旧结果有过期标识 |
| 端到端 | 导出再导入，屏蔽网络 | 输入与有效结果一致，忽略生成时间戳 |

<a id="plan"></a>
## 14. 开发任务与交付顺序

| 工单 | 前置 | 交付物 | 合并门槛 |
|---|---|---|---|
| DEV-01 | 无 | 工程骨架、离线构建、测试流水线 | 断网可打开七页空壳并运行 Worker |
| DEV-02 | 01 | SceneSchema、合成资产、错误字典、快照 | 第 4 节场景通过，非法字段可定位 |
| DEV-03 | 02 | Dense 编译、rank 放置、GEMM、向量、Attention | 可逐层查看 FLOPs、字节、耗时和形状 |
| DEV-04 | 03 | 通信、内存、流水、P/D 调度 | KV 与流水夹具通过，峰值可解释 |
| DEV-05 | 04 | 总览、结构、算子和拓扑联动 | 候选 → 层 → 算子 → rank 链路闭合 |
| DEV-06 | 03、04 | MoE、MLA、稀疏和线性适配器 | 每种架构有独立夹具，未知路径明确拒绝 |
| DEV-07 | 05、06 | 前沿、敏感性、取消与断点结果 | 图例重算、过期消息、小网格对照通过 |
| DEV-08 | 07 | PD 组合搜索、异构交接和 SLO | 五方案对照、边界预算、连接器受限验证 |
| DEV-09 | 04 | 实测隔离、精度矩阵、离线校准入口 | 数据隔离与缺样测试通过 |
| DEV-10 | 08 | 请求导入、事件回放和预算搜索 | 固定种子重放一致，统计口径可追溯 |
| DEV-11 | 05–10 | 资产审查、全量导出、性能与发布测试 | 发布清单、许可、来源、覆盖率与限制齐全 |

**建议首轮合并范围**：DEV-01 至 DEV-05。先用合成资产证明“输入 → 分片 → 算子 → 关键路径 → 页面”可复算。真实资产收集可同步开展。对尚未核验的芯片、模型和 trace 保留独立状态，避免影响首轮工程验证。
