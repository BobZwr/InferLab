# LLM Inference Estimator · InferLab

**给定模型、硬件、并行方式和工作负载，判断能不能部署、瓶颈在哪、需要多少卡。**

InferLab 是一个可复算、离线运行的大模型推理部署估算器。它不只给一个 QPS 数字，而是把结果拆到 **candidate → rank → layer → op → formula**，并严格隔离理论值、预期值和实测值。

![总览与帕累托](docs/assets/overview.png)

> 默认场景：DeepSeek-V4.1-Flash **W8A8（INT8）** + 8×Ascend 910C / **16 die**（每 die 64GB），Atlas 900 A3，**TP4 / DP4 / EP16，16 die**，**总 batch 256（DP4 × 64/副本）**，预期模式，`assumed-v1` 效率档。16 个逻辑 die 刚好覆盖一个 A3 节点；PD 预算 32 die 按 2 节点枚举。910C 单 die 与效率档仍是推导/估算值。

| 可估算模型 | 硬件 | 测试 | 离线产物 |
|---:|---:|---:|---:|
| 5 + 2 待补 config | 11 台（8 datasheet / 3 estimated） | 84 tests · 10 E2E | 单文件约 1.6 MB |

> 想先理解这个单文件 HTML 的结构、页面、交互和调试方式？见 [docs/HTML_APP_GUIDE.md](docs/HTML_APP_GUIDE.md)。

## 目录

- [为什么是 InferLab](#为什么是-inferlab)
- [界面一览](#界面一览)
- [功能概览](#功能概览)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [使用流程](#使用流程)
- [资产与预置](#资产与预置)
- [硬件数据与校准](#硬件数据与校准)
- [测试与验收](#测试与验收)
- [目录结构](#目录结构)
- [已知限制与路线](#已知限制与路线)
- [数据来源与许可](#数据来源与许可)

## 为什么是 InferLab

大多数估算器停在“一个 QPS / 一个显存数字”。InferLab 更关心**这个数字从哪来、什么条件下成立、错了能否复算**。

1. **可追溯**：每个候选保存完整 plan；每个算子保存 shape、FLOPs、HBM/L2 流量、启动开销、公式 ID 和假设。
2. **不猜**：缺设备规格返回 `UNKNOWN`，非法并行返回稳定错误码和字段路径；OOM、连接器不可用不会混进正常前沿。
3. **三线隔离**：理论值只保留物理上界；预期值读取效率档；实测值只进对比模块，不反向修改预测。
4. **可复现**：规范化 JSON + SHA-256、稳定 candidateId、固定排序与随机种子；报告内嵌完整资产规格与哈希。
5. **离线优先**：Hash 路由、相对资源、单文件内联；http(s) 下使用 Web Worker，`file://` 下自动回退主线程。

## 界面一览

<table>
  <tr>
    <td width="50%"><img src="docs/assets/operators.png" alt="算子分析"><br><sub><b>算子账</b>：shape、循环、FLOPs、HBM/L2、强度、代入式与假设逐项可查。</sub></td>
    <td width="50%"><img src="docs/assets/parallel.png" alt="并行策略"><br><sub><b>并行策略</b>：TP/PP/DP/PCP/DCP/EP 着色、域边框、通信组与层内放置。</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/pd.png" alt="PD 分离配置"><br><sub><b>PD 分离</b>：预算、P/D 设备、KV 链路、首 token 与容量 KPI。</sub></td>
    <td width="50%"><img src="docs/assets/pd-results.png" alt="PD 预算扫描"><br><sub><b>PD 寻优</b>：默认 32 die 下只有 P16:D16 一个可行配比；下图为文档算例的容量下包络。</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/endtoend.png" alt="端到端 SLO"><br><sub><b>端到端 SLO</b>：复用已选配置扫描长度，TTFT/ITL/E2E 与独立 SLO 门限。</sub></td>
    <td width="50%"><img src="docs/assets/replay.png" alt="真实数据集回放"><br><sub><b>请求回放</b>：JSON/JSONL/CSV/AgentX 导入、分位数、尾请求与显存可行率。</sub></td>
  </tr>
</table>

## 功能概览

| 页面 | 主要能力 |
|---|---|
| 总览与帕累托 | 阶段 KPI、MFU/MBU/MCU/CBU、Workload 四比值、内存模块 Capacity vs Read 对比图、瓶颈构成、卡级拓扑、Prefill/Decode 双前沿、候选表、拒绝原因、状态/排序过滤 |
| 模型结构 | 真实层号与 PP stage、Input/Block/Output、Norm/QKV/Attention/MoE 节点、融合机会、点击跳算子账 |
| 算子分析 | P/D 切换、shape、循环、执行单元、FLOPs、HBM/L2、强度、MFU/MBU、算力/带宽利用率、代入式、Batch-ITL 曲线、依赖 DAG Graph IR 导出 |
| 并行策略 | TP/PP/DP/PCP/DCP/EP 着色、域边框、通信组、Q 头/专家放置、TP AllReduce、EP Dispatch/Combine、LM Head logits AllGather、PP stage 与显存 |
| PD 分离 | 预算、P/D 设备、预算步长、首 token、到达率、KV 链路、容量曲线、配比明细、最多 5 组方案 |
| 敏感性 | 硬件 compute/vector/HBM/L2/容量/通信倍率、序列长度、EP、Batch、精度、投机 Pareto、EPLB；扫描点带 MFU/MBU/MCU/CBU 与瓶颈；Batch 页签支持按 TPOT 反解最大 batch |
| 端到端 SLO | 复用已选配置扫描长度，TTFT/ITL/E2E 曲线、SLO 门限、逐长度表 |
| 实测对比 | JSON/CSV 实测导入、同形状误差/达成率、67×7 精度矩阵、独立设备选择 |
| 真实数据集 | JSON/JSONL/CSV/AgentX 导入、坏行隔离、合成流量种子、事件回放、分位数、尾请求 |
| 资产管理 | 场景预置、模型 config 导入、设备/拓扑 JSON 导入、完整资产包导入导出、效率档导入、报告/场景再导入、硬件来源与校准状态 |

公共组件：

- **图表**：滚轮缩放、左键拖拽框选、放大后右键拖拽平移；缩放只改变可见数据域，坐标轴固定并重绘刻度。另支持悬停十字线与逐系列数值、点击图例显示/隐藏、双击复位、全屏、2× PNG（亮/暗背景，导出时内联样式）。
- **表格**：排序、筛选、增量加载与当前筛选结果 XLSX 导出。
- **场景抽屉**：模型/精度、并行/负载、运行时/SLO、PD 四个页签，提交前显示字段差异与精度回退。

### MFU / MBU / MCU / CBU

算子和阶段都输出四种利用率：

- **MFU** = `Σ(FLOPs_i / 该算子计算峰值_i) / Σ(算子账时长_i)`
- **MBU** = `Σ HBM 字节_i / (Σ 算子账时长_i × HBM 带宽)`
- **MCU** = `常驻峰值（权重 + KV + 线性状态）/ 设备显存容量`
- **CBU** = `Σ(通信字节_i / 瓶颈链路带宽_i) / Σ(算子账时长_i)`

算子页按每个算子的实际计算精度选峰值：GEMM/Attention 用 FP8/FP4/INT8/BF16 的对应峰值，Vector 用 `vectorFlops`，不会把 INT8/FP8 算子拿 BF16 峰值比较。总览候选表同时显示 `MFU/MBU/MCU/CBU(P)` 和 `(D)`；当前候选卡片还显示 Decode 的 Workload 四比值与 FP8/INT8 等效 FLOPs。

这些值是**账内效率**：分母是算子账时长，包含 launch 和当前算子的 HBM/L2 stall，但**不包含**排队、请求间隙和跨算子调度空洞。因此适合回答“这个候选是计算受限、带宽受限、显存容量受限还是通信受限”，不等同于集群端到端的实测值。容量判定按常驻（权重+KV+线性状态）与设备显存比较；若含激活/通信/workspace 的运行缓冲峰值超限，会给出独立警告而不直接判 OOM。

MoE 的活跃专家读取按 `min(experts, tokens × topK)` 饱和；每个 EP rank 的本地活跃专家为 `min(localExperts, tokens × topK / EP)`，避免 batch 增大后仍按全部专家读取。

判断方法：

- MFU 低、MBU 高 → 典型 memory-bound，优先看 HBM 流量、KV 读取和 batch。
- MFU 高、MBU 低 → compute-bound，优先看 tile/wave/精度路径。
- MCU 接近 100% → 容量受限，优先看权重/KV/workspace。
- CBU 高 → 通信受限，优先看 TP/EP/PP 通信和拓扑。
- 四项都低 → 固定开销、小 shape 或调度空洞主导。

### 内存模块 Capacity vs Read

总览页在显存 KPI 下方新增**模型模块级**对比图：

- 每个模型模块显示两条水平条：**Capacity**（峰值时该模块占用）与 **Read / step**（decode 单步 HBM 流量）；
- 模型模块包括：Attention、GDN / Linear、MoE / FFN、Embedding / Head、MTP / DSpark、Vision、Engram / PLE、Norm / HC / Other；
- 另有 KV Cache（V4.1 悬停可看持久/窗口/草稿窗/Hash 构成）、Linear State（GDN/PLE conv state）与 Host 表（如 Qwen4 PLE n-gram）；
- Capacity 来自权重账本/模块拆分（每卡按 TP/EP 分片）；Read 从 decode 算子账按同一模块归属：Attention KV 读取单独归入 KV Cache，MTP/DSpark 含自身算子与草稿 KV 读取，Host 查表归入 Host 表；
- 支持线性/对数刻度切换；悬停显示 Capacity、Read、Read/Capacity 倍数与模块说明；运行缓冲/workspace/预留仍见上方显存 KPI。

### Workload 四比值与等效 FLOPs

总览的“当前候选”卡片提供 Decode 阶段四个系统比值：

- **计算强度** = FLOPs / HBM 字节（FLOP/B）
- **FLOPS/容量** = FLOPs / 峰值显存（FLOP/B；同时给出 /s 口径）
- **BW/容量** = HBM 字节 / 峰值显存（同时给出 /s 口径）
- **FLOPS/通信** = FLOPs / 通信字节（FLOP/B）

当前候选卡片还给出 Decode **FLOPs 构成**：Attention、MoE、FFN、Head、Other 的占比，按算子账中的 kind 分类聚合。

同时给出 **FP8 / INT8 等效 FLOPs**：按 `FP4:FP8:BF16:FP32 = 4:2:1:0.5` 的 Tensor Core 吞吐比，把混合精度算子折算到目标精度口径。该值用于跨精度比较，不改变算子原始 FLOPs 或时延。

### 算子账 Graph IR（依赖 DAG）

算子分析页可导出 `inferlab-op-graph-ir.json`：

- P/D 两个 phase 分别包含 `nodes` 和 `edges`；
- 节点带 shape、dtype、formulaId、FLOPs、HBM/L2、wire bytes、duration、assumptions；
- 边为 `data` / `comm` / `control` 依赖：投影 → Attention 核心 → O 投影/AllReduce → 残差 → Norm/HC → MLP → 残差，以及 indexer、Engram、PLE、hyper-connection、MTP/DSpark 草稿层和输出头；
- `irVersion = 2.0`，`graphKind = dependency-dag`；只连接已发射节点，保证无环，但仍是算子账推导的 DAG，不等同官方运行时 trace。

### TPOT 约束反解 batch 与投机 Pareto

敏感性页的 Batch 页签提供“TPOT 约束反解 batch”：

- 固定当前场景的并行策略；
- 在 1→256 的 2 次幂 batch 阶梯上逐个估算；
- 返回满足 `TPOT ≤ 目标值` 的最大 batch；
- 结果只改变 batch，不改变场景并行，也不会自动写入场景。

“投机 Pareto”页签提供投机解码扫描与约束反解：

- `runtime.includeMtp` 控制是否生成 MTP/DSpark decode 算子与 MTP/DSpark KV（权重容量仍含 MTP，与 modelysis 口径一致）；
- `draftSteps = k`、`draftAcceptance = p` 采用链式接受 `E = 1 + p + ... + p^k`；
- 每步目标模型验证 `k+1` 个位置：GEMM 按 tile padding 修正 compute 缩放，Attention/Vector 按验证位置缩放，权重读保持一次；
- 草稿头轮次：Qwen MTP 为 `k` 次 pass，DSpark 为 `ceil(k / blockSize)` 轮；无草稿头模型会忽略投机参数并给出 warning；
- 扫描页输出单用户 TPS vs 每卡 TPS 的散点与 Pareto 前沿，并支持给定 TPOT 目标反解最大 batch。

## 系统架构

```mermaid
flowchart LR
  subgraph UI[Vue 3 视图层]
    V[10 个页面 / ChartFrame / CostTable]
  end
  S[ScenarioStore 冻结快照] --> C[候选生成]
  C --> W[Web Worker]
  W --> IR[IR 编译]
  IR --> P[Placement 分片/通信组]
  P --> O[算子成本]
  O --> M[显存/调度]
  M --> R[ResultStore 按 runId 分区]
  R --> F[前沿 / 敏感性 / PD]
  R --> D[实测对比 / 报告]
  CAT[模型/设备/拓扑/效率档] --> IR
  TRACE[请求导入] --> RP[事件回放]
  RP --> R
  V --> S
  R --> V
```

关键边界：

- `core` 的数值路径只依赖 schema、IR、成本与调度模型；资产查找集中在 `engine` 入口，禁止导入 DOM、Pinia、实测数据或网络客户端。
- 主线程不跑全量扫描；Worker 边计算候选边分批回传，主线程只接收当前 `runId`、按 `batchId` 去重。`file://` 或 Worker 不可用时回退主线程，扫描期间 UI 会同步计算。
- 输入变更立即清空旧结果并触发重算；图例、排序、缩放不触发重算。
- 结果按 `runId` 分区；跨请求的结构/放置/成本缓存尚未实现，当前只有 Vue `computed` 的单次渲染缓存。

## 快速开始

要求 Node.js 22+（建议 24）与 npm。仓库已提交 `package-lock.json`。

```bash
cd app
npm ci
npm run dev          # http://127.0.0.1:5173
```

离线单文件：

```bash
npm run build:offline
# 产物：app/dist/index.html（脚本/样式/Worker 已内联）
```

双击 `dist/index.html` 即可断网运行；Worker 构造失败时自动回退主线程。

> **不要直接双击 `app/index.html`。** 它是 Vite 的源码入口，只包含 `<script type="module" src="/src/main.ts">`，没有经过构建；用 `file://` 打开会白屏。开发模式请用 `npm run dev` 访问 `http://127.0.0.1:5173`；离线模式只打开构建产物 `app/dist/index.html`（约 1.6 MB）。

### 为什么打开 index.html 是空白？

| 打开的路径 | 结果 | 原因 |
|---|---|---|
| `app/index.html` | 白屏 | Vite 源码入口，`/src/main.ts` 需要开发服务器编译 |
| `app/dist/index.html` | 正常 | `build:offline` 生成的单文件，脚本已内联 |
| 仓库根目录 `index.html` | 不存在 | 应用入口只在 `app/` 下 |

如果 `dist/index.html` 仍然空白，先确认文件约 1.6 MB，再按 `Ctrl+F5` 强制刷新；仍未加载时查看 DevTools Console 的报错。

### 常用命令

| 命令 | 说明 |
|---|---|
| `npm run dev` | Vite 开发服务器 |
| `npm run build` | 普通生产构建 |
| `npm run build:offline` | 单文件离线构建 |
| `npm run typecheck` | `vue-tsc -b` 严格类型检查 |
| `npm test` | Vitest：单元 + 集成 + 参考夹具 |
| `npm run test:reference` | 独立运行 `tools/check-reference.mjs` |
| `npm run test:e2e` | 先 build:offline，再用 Playwright 从 `file://` 冒烟 |
| `npm run calibrate -- --input ...` | 离线效率校准 CLI |
| `npm run preview` | 预览普通构建 |

## 使用流程

1. **选数据源**：顶部“图表数据源”选择模型、硬件（可多选）、拓扑和精度；点“应用并重算”。
2. **选候选**：总览前沿或候选表点击一个点，KPI、拓扑、算子账同步到同一 `candidateId`。
3. **下钻**：模型结构 → 算子分析 → 公式/假设；并行策略看 rank 与通信组。
4. **调布局**：场景配置里改 TP/PP/DP/PCP/DCP/EP、Batch、长度、首 token、SLO、PD 预算/链路。`blockTokens`/`chunkTokens` 目前只进入真实数据集回放，解析估算按整段 prefill 计。
5. **做决策**：看 Pareto 前沿、PD 配比和 SLO；保存最多 5 组方案做同屏对比。
6. **用实测/回放验证**：实测只进对比页；真实请求导入后回放，查看 TTFT/ITL/E2E 分位数与尾请求。
7. **导出**：报告 JSON（含 `reportVersion`、内嵌资产规格与 `assetHash`）、候选/算子/实测 XLSX、图表 PNG。

“图表数据源”当前是**共享**选择：所有图表跟随同一份快照。若需要两个图各自选不同模型同屏对比，需要多模型并行扫描，尚在路线图中。

## 资产与预置

### 可见资产

| 类别 | 数量 | 内容 |
|---|---|---|
| 可估算模型 | 5 | DeepSeek-V4.1-Flash；Qwen3.5-27B / 35B-A3B / 397B-A17B；Qwen4-35B-A3B |
| 待补配置 | 2 | Qwen3.8-Flash、Qwen3.8-Max（公开 config 未取得，未进入估算目录） |
| 硬件 | 11 | NVIDIA H100/H200/B200/A100/L40S/RTX 4090/H20；昇腾 910B/910C（128GB 封装 + 64GB 单 die）/950DT |
| 拓扑 | 6 | HGX H100/B200 8 卡域、1024 卡集群；Atlas 800T A2 / 900 A3 / 650E |
| 效率档 | 5 | `theory-v1`、`assumed-v1`、`conservative-v1`、`balanced-v1`、`aggressive-v1` |

旧模型（DeepSeek-V3/R1、Qwen2.5/Qwen3.0、Kimi、GLM、Llama、Mistral、Mixtral 等）已从可见目录移除；7 个 toy 模型、8 个合成设备、6 个合成拓扑仅作为内部测试夹具，不出现在选择器或资产页。

真实模型的架构与精度方案放在 `app/src/catalog/configs/*.json`；`models.ts` 只负责加载，不在代码里重复硬编码。这些是归一化后的估算配置，只保留架构与精度字段，不是权重仓库的完整原始 `config.json`。

### 精度方案

不再提供自由组合的输入精度。每个模型只列出 config 声明的方案，切换模型时自动套用：

- **DeepSeek-V4.1-Flash**：提供两个口径。
  - `official-fp8-fp4`（官方）：FP8 block W8A8 + dynamic activation、routed experts FP4、KV cache FP4；H100/H200 没有 FP4 路径时回退到 FP8。这里的 W8A8 指官方 FP8 方案，不是独立 INT8 checkpoint。
  - `w8a8-int8`（部署对照，默认）：权重/激活/专家 INT8，KV/Q/线性层 BF16；用于无 FP8 路径的设备（如 Atlas A3 / 910C），不是官方发布的权重。
- **Qwen3.5-27B / 35B-A3B / 397B-A17B / Qwen4-35B-A3B**：官方权重为 BF16，没有声明其他量化版本，因此只提供 BF16。
- `expert` 只作用于 routed experts；router 和 shared experts 仍按 `w/a` 计费。

### DeepSeek-V4.1-Flash 预置

| 预置 | 精度 | 说明 |
|---|---|---|
| **W8A8 · Atlas A3（默认）** | `w/a/expert = INT8`，`kv/q/linear = BF16` | 8×910C / 16 die（64GB/die）；TP4/PP1/DP4/EP16；总 batch 256（64/副本）；PD 预算 32 die = 2 节点 |
| 官方原生 FP8/FP4 | `w/a = FP8`，`expert/kv = FP4`，`q/linear = BF16` | 对应官方 `quantization_config`；TP8 / PP1 / DP4 / EP32，32 卡；H100/H200 的 FP4 回退到 FP8 |

入口：顶部“更多”、资产管理页“预置场景”、场景配置 → 模型与精度。

V4.1-Flash 的权重、KV 与 decode 成本已按官方架构对齐：

- **权重**：W8A8 checkpoint 797.413 GB、官方 FP8/FP4 510.286 GB；按 replicated / TP-sharded / EP-distributed 分区（TP4/DP4/EP16 下 W8A8 约 57.71 GB/卡、官方 FP4 约 38.28 GB/卡）。设备缺少 FP4 时使用解析回退账本：H100/H200 等 FP8 路径约 788.872 GB（TP4/DP4/EP16 55.69 GB/卡），A100/910B 等 BF16 路径约 1,526.495 GB。
- **KV 细分**：持久 KV（压缩 KV + 索引 K）官方 890 B/token、W8A8 A3 布局 2,885 B/token、W8A8 + `sparseKvInt8` 1,765 B/token；另计每层 128 槽窗口 ring、DSpark 窗口、Engram int64 hash state。`MemoryBreakdown` 提供 `kvPersistentBytes / kvWindowBytes / kvDraftWindowBytes / kvHashStateBytes`。
- **Decode 算子**：40 层 CSA2（2 SWA + 4 Full + 4 Reindex + 30 Reuse，window=128、compressed top-k、indexer、compressor）、O-LoRA `wo_a/wo_b`、HC pre-linear、Engram wkv/gate（W8A8 含 QuaRot gate 反旋转）、3 阶段 DSpark（block=5、128 专家 top-3、Markov/Confidence head）；`includeMtp=false` 时剔除 DSpark 算子与窗口 KV。
- **视觉塔**：权重已计入账本，但视觉编码算子仍未进入 decode 成本路径。

容量判定按常驻权重+KV；若含激活/通信/workspace 的运行缓冲峰值超限，会单独告警。结果标记 `partial`。

### 权重口径（五个可估算模型逐一核对）

根目录 `app/src/catalog/configs/*.json` 中的 `weightLedgers` 来自官方 checkpoint 的 safetensors 张量头（逐张量统计，而非按模型名估参数量），并按推理切分规则拆为 replicated / TP-sharded / K-V-head-sharded / EP-distributed；`kvSharded` 按 `min(TP, kvHeads)` 切分，MTP 的 full-attention KV 也计入 KV 容量。PP>1 或导入配置走通用公式，覆盖 GDN（`in_proj_qkv/z/a/b`、`conv1d`、`A_log/dt_bias`、`RMSNormGated`）、full-attention Q/K norm、SwiGLU/MoE、shared-expert gate、MTP 与完整视觉塔（ViT + PatchMerger）。

| 模型 | checkpoint 参数 / 字节 | BF16 checkpoint | 单卡权重示例 | 构成 |
|---|---:|---:|---:|---|
| Qwen3.5-27B | 27,781,427,952 | 55.56 GB | 14.58 GB（TP4/KV4） | 主干 26.90B + MTP 0.425B + 视觉塔 0.461B |
| Qwen3.5-35B-A3B | 35,951,822,704 | 71.90 GB | 6.31 GB（TP4/DP4/EP16） | 主干 34.66B（256 专家）+ MTP 0.845B + 视觉塔 0.447B |
| Qwen3.5-397B-A17B | 403,397,928,944 | 806.80 GB | 28.24 GB（TP8/DP4/EP32） | 主干 396.35B（512 专家）+ MTP 6.596B + 视觉塔 0.456B |
| Qwen4-35B-A3B | 56,823,261,843 | 113.65 GB | 6.50 GB（TP4/DP4/EP16）+ Host 表 40.96 GB | 主干 34.66B + n-gram 表 20.48B + MTP 0.859B + 视觉塔 0.447B + hyper 0.356B + PLE 0.021B + indexer 0.014B |
| DeepSeek-V4.1-Flash W8A8 | 797,413,430,664 B | — | 57.71 GB（TP4/DP4/EP16） | 含 Engram 表、DSpark 草稿头、视觉塔 |
| DeepSeek-V4.1-Flash 官方 FP8/FP4 | 510,286,023,000 B | — | — | 同上 |

Qwen4 的 PLE `ngram_embedding` 表（20.48B 参数 / 40.96 GB）按官方 `_no_placement_params` / vLLM `--engram-config cpu_offload` 口径计入 `hostWeightBytes`，不计入加速器常驻权重；若需要全表驻留 GPU，容量判断需额外加上该 40.96 GB。DeepSeek 官方方案在无 FP4 设备上另有按解析后存储 dtype 匹配的回退账本（`weightLedgerByStorage`）。通用权重公式在 TP1/EP1 下可逐模型重建 checkpoint 账本（忽略 F32 小参数与 I64 元数据，相对误差 < 1e-6），测试用例逐模型锁定。

### Qwen3.5（dense + MoE）

三个官方 config 已核对：

| 模型 | 架构 | 层数 | 注意力 | FFN |
|---|---|---|---|---|
| Qwen3.5-27B | dense | 64 | 16 full + 48 linear | 17408 |
| Qwen3.5-35B-A3B | MoE 256 专家 top-8 + 1 共享 | 40 | 10 full + 30 linear | 512 |
| Qwen3.5-397B-A17B | MoE 512 专家 top-10 + 1 共享 | 60 | 15 full + 45 linear | 1024 |

三者都开启 `attn_output_gate`：full 层 Q 投影按双倍宽度计入 FLOPs 和权重，并单独生成 `attn_gate` 向量算子。GDN 线性层已拆出 `linear_qkv / linear_z / linear_a / linear_b / linear_conv / linear_gating / linear_attention(recurrent) / linear_norm` 算子（recurrent 按 `7·dk·dv + 2·dv`/head/token，状态与 conv state 均计入显存）；1 层 MTP 按 `includeMtp` 计入或剔除 decode 算子与 KV，视觉塔权重计入容量；视觉编码算子仍未进入 decode 成本路径，状态 `partial`。

### Qwen4-35B-A3B

官方 config 为 40 层、hidden 2048、16 Q / 2 KV 头、head_dim 256、256 专家 top-8、vocab 248320。注意力是 **30 层 linear_attention + 10 层 indexed full_attention**（每 4 层一次 full），full 层含 qGate、QK norm 与 QSA indexer；线性层采用与 Qwen3.5 相同的 GDN 算子拆分，只有 full 层写 KV。权重账本按 checkpoint 逐张量核对（见上表，含 n-gram/PLE、hyper-connection、indexer、MTP、视觉塔）；算子侧已接入 indexer qk 投影/打分/top-k、压缩组上下文预算、hyper-connection 混合/注入、PLE n-gram 查表/key/value 投影/norm/gate/conv 与 MTP 层。n-gram 表默认 Host offload，MTP 权重与 KV 可随 `includeMtp` 开关切换，状态 `partial`。

## 硬件数据与校准

逐字段来源、折算方式和缺口见 [docs/HARDWARE.md](docs/HARDWARE.md)。

- **11 台设备**：8 台 `datasheet`（官方规格/折算）、3 台 `estimated`（910B、910C 封装、910C 单 die）、0 台 `measured`。
- **A3 口径**：Atlas 900 A3 = 8×910C 双 die 封装 = 16 个逻辑 die；单 die 规格按封装/2 推导，跨节点 fabric 未建模。
- **效率档**：所有设备当前使用 `assumed-v1`（compute 0.7 / HBM 0.7 / L2 0.8 / network 0.85），`efficiencyStatus = assumed`。
- **口径统一**：显存按 GB（10^9 B）；互联带宽存单向值；官方稀疏峰值除以 2 得 dense；H100/H200/B200/A100/L40S/4090/H20/950DT 的主要值有公开页依据。
- **未校准项**：L2 带宽、tile、vector 峰值、SM/AI Core 数、launch 开销大多是估算。

真正的 kernel 级校准需要目标设备上的逐算子日志：

```json
{
  "deviceId": "nvidia-h100-sxm-80gb",
  "samples": [
    {
      "id": "gemm-4096",
      "shape": "M=4096 N=4096 K=4096",
      "deviceUs": 123.4,
      "computeUs": 100.0,
      "hbmUs": 80.0,
      "l2Us": 40.0,
      "fixedUs": 1.5,
      "split": "train"
    }
  ]
}
```

```bash
cd app
node tools/calibrate.mjs --input samples.json --output efficiency.json --version calibrated-h100-v1
```

工具网格搜索 compute/HBM/L2 效率，输出 train/holdout 中位 APE、P90 和偏差方向；导入入口在“资产管理 → 导入离线校准效率档”。没有真实 `deviceUs` 时不会把设备标成 `measured`。

## 测试与验收

| 项 | 结果 |
|---|---|
| `npm test` | 92 tests passed（13 个测试文件） |
| `npm run test:e2e` | 11 项 `file://` 冒烟通过 |
| `npm run test:reference` | 12 reference checks passed |
| `npm run typecheck` | 通过 |
| `npm run build:offline` | 通过，单文件约 1.6 MB |
| 硬件数据 | 11 台：8 datasheet / 3 estimated / 0 measured |

参考夹具覆盖：

- GEMM：4,194,304 FLOP、98,304 B、42.67 FLOP/B
- KV：65,536 B
- 16 卡拓扑、DCP=3 拒绝
- Prefix 101 → 96
- PP 3+5 ms、4 微批 → 23 ms
- PD 容量 16、P=680
- 因果 4 分 2+2 → 10 对
- TTFT/ITL/TPOT 10/4,6/5
- 理论 ≤ 预期
- 并行布局生效：TP/PP 改变 shape、显存与阶段时延
- PD/回放 KV 按候选并行与 P/D 设备计
- 前沿与暴力非支配一致
- 实测隔离、损坏输入不渲染伪零值
- V4.1 CSA2/O-LoRA/HC/Engram/DSpark FLOPs 与权重回退账本
- V4.1 KV 细分（持久/窗口/草稿窗/Hash）与 sparse-KV INT8 1765 B/token
- Qwen GDN 完整算子、conv state、MTP 开关与投机 Pareto
- Graph IR 依赖 DAG 无环性与新算子节点

E2E 覆盖：全页导航、搜索因素、图表数据源切换、官方 FP8/FP4 预置与 Qwen3.5 目录、场景应用、报告/PNG/XLSX 下载、回放、PD、投机 Pareto 页签、模型/效率/流量/实测导入。

## 目录结构

```text
.
├─ app/
│  ├─ src/
│  │  ├─ schema/        Scene、错误码、SHA-256、迁移
│  │  ├─ catalog/       模型 config（configs/）、设备/拓扑/效率档、预置、自定义资产
│  │  ├─ core/
│  │  │  ├─ ir/         编译、shape、注意力对数、算子生成
│  │  │  ├─ placement/  rank、通信组、分片
│  │  │  ├─ cost/       GEMM、Attention、Vector、Comm
│  │  │  ├─ schedule/   显存生命周期、流水
│  │  │  ├─ kv.ts       V4.1 KV 细分布局与 sparse-KV INT8
│  │  │  └─ engine.ts   candidate 组装、指标、SLO、投机链式接受
│  │  ├─ search/        前沿、敏感性、PD、EPLB、投机 Pareto
│  │  ├─ replay/        解析、事件时钟、统计
│  │  ├─ compare/       实测误差、67×7 矩阵
│  │  ├─ workers/       Worker 协议、任务执行、退避
│  │  ├─ stores/        scenario / run / ui
│  │  ├─ components/    ChartFrame、CostTable、ScenarioDrawer、WorkspaceBar
│  │  ├─ views/         10 个页面
│  │  └─ export/        JSON / XLSX / PNG
│  ├─ tools/            check-reference.mjs、calibrate.mjs
│  └─ tests/            fixtures、unit、integration、e2e
├─ docs/
│  ├─ HARDWARE.md       硬件来源、折算与校准状态
│  ├─ HTML_APP_GUIDE.md 单文件 HTML 应用解读
│  └─ assets/           README 截图
```

## 已知限制与路线

- **效率未实测**：没有目标硬件的 per-op 日志；`assumed-v1` 只是假设档，不是校准值。
- **视觉塔算子未接入**：五个模型的视觉塔权重均已进入权重账本，但视觉编码仅在 prefill 发生，当前仍不计入 decode 算子成本。
- **V4.1 与 modelysis 的剩余边界**：CSA2/O-LoRA/HC/Engram/DSpark 与 KV 细分已接入；尚未实现 modelysis 的稀疏/稠密访问模式分类、DDR offload 放置求解器（容量/带宽预算与 Pareto 联动），KV 卸载仍按 `offloadTokens` host 带宽代理。
- **Qwen 算子边界**：Qwen3.5/Qwen4 的 GDN 投影、conv、门控、recurrent、QK norm、MTP、hyper-connection、PLE/indexer 与视觉塔权重已计入；GDN/indexer 仍是解析算子而非目标设备实测 kernel，Qwen4 n-gram 表默认按 Host offload 只计入 `hostWeightBytes`，Host 容量/带宽未建模。
- **投机解码**：已按链式接受与验证位置/草稿轮次缩放，并支持 includeMtp 开关、投机 Pareto 与 TPOT 约束反解；尚未实现 EAGLE-3 树验证、回滚与 draft 模型独立精度成本。
- **回放范围**：按单副本模拟，DP 副本按独立队列线性扩展；PD 多实例只进卡数口径，未并行模拟共享链路。
- **首 token 口径**：`runtime.firstToken` 显式记录；P-first 与 D-first 的 TTFT/ITL/工作量不同。
- **共享数据源**：图表当前跟随同一份场景；“两个图各选不同模型”需要多模型并行扫描。
- **依赖审计**：`unzipper` 已通过 overrides 升到 0.12.5；`exceljs` 仍传递 `glob`/`uuid` 两个 moderate 告警（6 个依赖节点）。应用只写 XLSX、不解析外部压缩包，暂不触发对应路径。
- **资产目标**：45 模型 / 29 SKU / 11 组流量仍是发布目标，当前是 5 个可估算模型 + 2 个待补配置 / 10 台设备 / 0 组真实流量。

路线优先级：

1. 多模型并行扫描与同屏对比。
2. 目标设备 per-op 校准数据接入，升级到 `measured`。
3. 稀疏/稠密访问分类与 V4.1 DDR offload 放置求解器（容量/带宽预算、Pareto 联动）。
4. 视觉塔 prefill 算子成本、EAGLE-3 树验证与 draft 模型独立成本。
5. 多实例 PD 回放与共享链路争用。

## 数据来源与许可

模型 config：DeepSeek-V4.1-Flash 与 Qwen4-35B-A3B 来自 ModelScope 官方；Qwen3.5-27B/35B-A3B/397B-A17B 来自 Hugging Face 官方仓库；Qwen3.8-Flash/Max 仅从公开页面确认存在，config 未取得，作为待补资产。硬件规格来自 NVIDIA / Huawei 公开产品页；逐条来源见 [docs/HARDWARE.md](docs/HARDWARE.md) 和 `src/catalog/*.ts` 的 `source` 字段。

真实资产统一标记 `partial`：字段已核对不等于权重、框架支持或性能已核验。默认场景、预置和报告都保留这一标记。

本仓库当前未附 `LICENSE` 文件；如需开源发布，请补充明确的许可证后再分发。
