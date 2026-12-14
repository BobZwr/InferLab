# InferLab 单文件 HTML 应用解读

这份文档解释 **`app/dist/index.html` 到底是什么、页面怎么读、交互怎么用、数据怎么流动、如何调试和二次开发**。它面向第一次打开这个 HTML 的人，也面向要改 UI 或排查问题的开发者。

> 先说结论：`dist/index.html` **不是手写页面**，而是 Vue 3 单页应用由 Vite 编译、把 JS/CSS/Worker 全部内联后得到的离线产物。业务源码在 `app/src/`。

![总览](assets/overview.png)

## 目录

- [1. 一页速览](#1-一页速览)
- [2. HTML 里到底有什么](#2-html-里到底有什么)
- [3. 路由与页面地图](#3-路由与页面地图)
- [4. 全局壳层怎么读](#4-全局壳层怎么读)
- [5. 页面逐页解读](#5-页面逐页解读)
- [6. 图表交互](#6-图表交互)
- [7. 表格与导出](#7-表格与导出)
- [8. 状态与数据流](#8-状态与数据流)
- [9. 默认场景读法](#9-默认场景读法)
- [10. 本地存储与重置](#10-本地存储与重置)
- [11. 调试手册](#11-调试手册)
- [12. 二次开发](#12-二次开发)
- [13. 安全与隐私](#13-安全与隐私)
- [14. FAQ](#14-faq)
- [15. 关键文件索引](#15-关键文件索引)

---

## 1. 一页速览

| 项 | 内容 |
|---|---|
| 应用形态 | Vue 3 + Vite + Pinia + vue-router 的单页应用 |
| 入口源码 | `app/src/main.ts` → `app/src/App.vue` |
| 路由 | Hash 路由（`#/overview`、`#/operators`…），刷新不依赖服务器 |
| 离线产物 | `app/dist/index.html`，约 1.6 MB，JS/CSS/Worker 内联 |
| 默认场景 | DeepSeek-V4.1-Flash W8A8，8×910C / 16 die，Atlas 900 A3，TP4/DP4/EP16，总 batch 256（64/副本） |
| 计算位置 | 浏览器 Web Worker；`file://` 下回退主线程 |
| 本地数据 | `localStorage`：场景、自定义模型/设备/拓扑/效率档 |
| 测试基线 | 81 个单元/集成测试，10 个 `file://` E2E |

---

## 2. HTML 里到底有什么

打开 `dist/index.html`，先看到的是：

```html
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>LLM Inference Estimator</title>
    <script type="module" crossorigin> ... 约 1.6 MB 的编译产物 ... </script>
  </head>
  <body>
    <div id="app"></div>
  </body>
</html>
```

- **`<div id="app">` 是唯一挂载点**，页面内容全部由 JavaScript 渲染。
- **没有外部 CSS/JS/字体请求**：`vite-plugin-singlefile` 把 JS、CSS 和 Worker 打进同一个文件。
- **模型、设备、拓扑、效率档的默认资产被编译进 bundle**；用户导入的资产在 `localStorage`。
- 构建后没有网络请求，断网也能运行。

### 挂载后的 DOM 骨架

运行时 `#app` 内部大致是：

```html
<div id="app">
  <div class="layout">
    <aside class="sidebar"> ... 导航 ... </aside>
    <div class="main">
      <header class="topbar">
        <div class="topbar-left"> ... 页面标题 / 模式 ... </div>
        <div class="topbar-right"> ... 状态 / 预期/理论 / 运行 / 取消 / 场景配置 / 更多 ... </div>
      </header>
      <div class="workspace-bar"> ... 模型 / 硬件 / 拓扑 / 精度 / 应用并重算 ... </div>
      <div class="content">
        <router-view /> ... 当前页面 ... </div>
    </div>
  </div>
  <div class="drawer-backdrop"> ... 场景抽屉 / 搜索因素弹窗 ... </div>
  <div class="toast"> ... 临时提示 ... </div>
</div>
```

关键 DOM 类名（DevTools 里直接可用）：

| 类名 | 用途 |
|---|---|
| `.sidebar` / `.nav` | 左侧导航 |
| `.topbar` / `.status-pill` | 顶栏与运行状态 |
| `.workspace-bar` | 图表数据源（模型/硬件/拓扑/精度） |
| `.content` | 当前页面内容 |
| `.card` / `.grid` | 页面卡片与栅格 |
| `.chart-frame` / `.chart-canvas` | 图表容器与绘图区 |
| `.chart-legend-item` | 可点击显隐的图例 |
| `.chart-tip-bg` / `.chart-tip-row` | 悬停数值气泡 |
| `.cost-table` 等表格类 | 候选/算子/实测表格 |
| `.drawer` / `.modal-card` | 场景抽屉、搜索因素弹窗 |
| `.toast` | 右下/底部的短暂提示 |

---

## 3. 路由与页面地图

| Hash 路由 | 页面 | 主要回答的问题 |
|---|---|---|
| `#/overview` | 总览与帕累托 | 哪些方案可行？卡效能和时延的权衡是什么？ |
| `#/structure` | 模型结构 | 模型有哪些层、PP 怎么切、哪些算子能融合？ |
| `#/operators` | 算子分析 | 某一层的某个算子为什么耗时？公式和假设是什么？ |
| `#/parallel` | 并行策略 | rank 怎么排、通信组是谁、头和专家怎么放？ |
| `#/pd` | PD 分离 | P/D 预算怎么分、谁是瓶颈、KV 链路够不够？ |
| `#/sensitivity` | 敏感性扫描 | 换硬件指标/长度/EP/Batch/精度会怎样？ |
| `#/endtoend` | 端到端 SLO | 已选配置在不同长度下的 TTFT/ITL/E2E 是否达标？ |
| `#/bench` | 实测对比 | 预测和实测差多少？哪些单元被审计？ |
| `#/trace` | 真实数据集 | 导入真实请求后，回放的时延分布和尾请求如何？ |
| `#/assets` | 资产管理 | 预置、导入模型/硬件/效率档、资产包与场景 |

路由使用 `createWebHashHistory()`，所以：

```text
http://127.0.0.1:5173/#/operators
file:///E:/.../app/dist/index.html#/operators
```

`#` 后面的部分不会发给文件系统或服务器，双击 HTML 也能直接切页。

---

## 4. 全局壳层怎么读

### 4.1 左侧导航

- 10 个页面入口，当前页高亮。
- 宽度 214px；窗口 ≤1080px 缩到 184px；≤820px 隐藏，顶栏出现下拉导航。

### 4.2 顶栏（`.topbar`）

| 元素 | 含义 |
|---|---|
| 面包屑 | 当前页面标题 |
| `预期 / 理论` | 运行模式。理论=物理上界；预期=读取效率档 |
| 状态胶囊 | 未运行 / 搜索中 / 部分结果 / 已完成 / 错误 / 已取消 / 待重算 |
| `运行` | 按当前冻结场景重新扫描 |
| `取消` | 终止当前 Worker 任务 |
| `场景配置` | 打开四个页签的场景抽屉 |
| `更多` | 切换主题、导出报告 JSON、导出算子 XLSX、应用官方预置 |

移动端（≤820px）顶栏会换行；数据源栏改为普通块，不再吸顶，避免遮挡。

### 4.3 数据源栏（`.workspace-bar`）

顶部选择 **模型 / 硬件（可多选）/ 拓扑 / 精度**，点“应用并重算”生成新的冻结场景并重新扫描。

- 资产管理页会隐藏该栏。
- 精度下拉只列模型 config 声明的方案；切换模型时自动套用第一个声明方案。
- 硬件最多同时选 12 台；图表、前沿、回放共用同一份快照。

### 4.4 场景抽屉与搜索因素

- **场景配置**：模型与精度、并行与负载、运行时与 SLO、PD 四个页签。
- 提交前显示“将修改”的字段；场景校验失败会在抽屉里显示错误码和字段路径。
- **搜索因素**：只改候选网格（TP/PP/DP/PCP/DCP/EP/Batch 与最大候选数），不改冻结场景；弹窗头/底固定，中间滚动。

---

## 5. 页面逐页解读

### 5.1 总览与帕累托

![总览](assets/overview.png)

看什么：

- **四个 KPI**：每卡输出、TTFT p99、TPOT、峰值显存。
- **瓶颈构成**：按 compute/HBM/L2/network/fixed 汇总算子耗时；不是墙钟总时长。
- **卡级拓扑**：当前候选的 rank 网格，按域分组。
- **Prefill/Decode 双前沿**：x/y 含义写在各图副标题；虚线是全局前沿。
- **候选表**：设备、并行、Batch、卡数、TTFT/TPOT、输入/输出每卡、显存、状态、拒绝码。
- **拒绝与缺失**：按错误码汇总，不混进正常前沿。
- **当前候选**：场景哈希、候选 ID、并行、告警和拒绝原因。

常用操作：

- 点前沿上的点或候选表行 → 所有页面切到同一 `candidateId`。
- 图例点硬件名 → 显示/隐藏序列；勾选框“仅满足 SLO”。
- “搜索因素” → 自定义网格；“重新搜索” → 按当前网格重跑。
- 首次进入默认扫描 240 个候选；总览“重新搜索”默认 400，可在搜索因素里调到 2000。

状态语义：

| 状态 | 含义 |
|---|---|
| `OK` | 可部署且满足 SLO |
| `SLO_FAIL` | 可运行但 TTFT/ITL/E2E 或队列稳定性不达标 |
| `OOM` | 峰值显存超过设备容量 |
| `INVALID` | 并行/字段非法 |
| `UNSUPPORTED` | 精度或跨域通信无路径 |
| `UNKNOWN` | 模型/设备/拓扑缺失或规格不足 |

### 5.2 模型结构

![模型结构](assets/structure.png)

- **Input/Block/Output** 独立节点；PP>1 时显示真实 layer → stage 对照。
- 层序是紧凑横向轨道：首尾各 4 层，中间折叠为 `L04–L35 / 32 层` 胶囊，避免 Output 被挤到下一行。
- 层组按 attention/FFN 类型合并显示（如 `full attention` + `moe` + `×40 层`）。
- Block 内按 **Attention / MoE(FFN)** 分组，以带编号的节点网格展示，顺序清晰且不再产生换行后的孤立箭头。
- 点击节点跳到算子账；右侧列出融合机会和逐节点时间。
- 注意：结构页的 **PP stage 跟随当前候选**，不是场景 baseline。

### 5.3 算子分析

![算子分析](assets/operators.png)

- 顶部切 Prefill/Decode、选层号（Input/Output/层）。
- 左卡片：shape、dtype、calls、FLOPs、HBM/L2/wire、时间、代入式 `inputs`、假设、来源节点。
- 右卡片：当前层瓶颈构成、ITL 随 Batch 曲线。
- 下方逐算子账：强度、MFU、MBU、瓶颈、公式 ID。
- 点表格行切换当前算子；“返回层序”跳回结构页。

读法建议：先看 `bound`，再看 `durationS`，最后对照 `inputs` 和 `assumptions`。**MFU 按算子实际计算精度选峰值，分母是算子账时长，已包含效率档和 launch；它是账内效率，不是集群端到端 MFU，也可能因模型近似超过 100%。**

### 5.4 并行策略

![并行策略](assets/parallel.png)

- 轴按钮：PP/DP/TP/EP/DCP，对应 rank 网格着色。
- 域边框：按拓扑 `cardsPerDomain` 分组。
- 右侧通信组：TP/PP/DP/EP/DCP/PCP 的成员列表和操作类型。
- 层内放置：Q 头范围、KV 头/复制份数、Stage 层列表、EP rank、本地专家、DCP rank、峰值显存。
- 逐层落位表：每层属于哪个 PP stage、是 full 还是 linear、FFN 是 dense 还是 moe。

### 5.5 PD 分离

![PD 配置](assets/pd.png)

![PD 寻优](assets/pd-results.png)

- **预算**：总 die/卡数；可以超过单节点，页面会提示按几个 A3 节点枚举。
- **P/D 设备**：两侧可以选不同设备（当前默认同为 910C die）。
- **KV 链路 GB/s / 连接启动 µs**：KV 交接成本和启动开销。
- **预算步长**：P 卡数的枚举步长。
- **首 token P/D**：P-first 与 D-first 的 TTFT/ITL 口径不同。
- **独立重扫**：勾选后 P/D 各自重新扫描候选，较慢。
- **交互算例 C**：固定常量（P 4096 / D 64 tok/s/卡、4 GB/请求、10 µs 启动），只验证单位和预算，不是引擎结果。
- **引擎 P:D 预算扫描**：按实际候选 shape 估算；默认 32 die 下通常只有一个可行配比 P16:D16。
- **配比明细**：P/D 实例、布局、Qp/Qd/Qkv/Q、瓶颈、TTFT/ITL、剩余卡、状态。
- **保存方案**：最多 5 组；保存在当前页面组件状态，刷新或切页会丢失。

### 5.6 敏感性扫描

- 页签：硬件规格 / 序列长度 / EP 规模 / Batch / 精度 / EPLB。
- 设备选择只影响本次扫描，不会改冻结场景。
- “运行当前页签”按当前页签发一个独立任务；取消后保留已完成点。
- 硬件页：compute/vector/HBM/L2/capacity/comm 倍率；图例可点显隐。
- 序列页：x 轴为对数；只复用已选配置，不逐点重新寻优。
- 顶部“效率 P/D”切换 MFU/MBU 的统计阶段；序列/EP/Batch/精度页会多一条 MFU/MBU 曲线。
- 扫描点表包含 TTFT、输出/卡、MFU、MBU、瓶颈、显存和卡数。
- EPLB：静态负载/丢弃率/不均衡表，不进入引擎搜索。

### 5.7 端到端 SLO

![端到端 SLO](assets/endtoend.png)

- 复用当前选中候选，只扫描 prompt 长度（1024 … 1M）。
- KPI：当前 TTFT/ITL/E2E、利用率、状态。
- 长度曲线：TTFT/ITL/E2E + **独立的 SLO 虚线**；OOM/非法长度只在表里，不把曲线拉到 1e8 量级。
- 逐长度表：状态、TTFT、ITL、E2E、输出/卡、峰值显存。
- 提示：不要直接把各阶段 p99 相加；表里仍是同一条配置的估算。

### 5.8 实测对比

- 导入 JSON/CSV 实测：`opId`、`shape`、`dtype`、`deviceUs` 等；坏行隔离。
- “加载演示实测”会按当前候选生成合成行，并明确标记不会被当作真实数据。
- 同形状对照：误差 =(预测−device)/device；达成率 = 理论/device；达成率 >100% 保留并标审计。
- 67×7 精度矩阵：67 个算子 × 7 种精度，状态为 native/fallback/proxy/unsupported/na；实测样本列按 `opId` 计数。
- 实测只进 compare 模块，不会反向修改预测；换文件不改变估算摘要。

### 5.9 真实数据集与回放

![请求回放](assets/replay.png)

- 支持 JSON / JSONL / CSV / AgentX（顶层数组、requests/traces/data 包装、紧凑数组）。
- 坏行隔离并显示行号；超过 10000 行拒绝导入。
- “生成演示流量”使用固定 seed 和 steady/burst 模式，明确标注不能冒充原始 trace。
- 回放模式：PD 混部（单副本）或 PD 分离（P+D）。
- 可调超时、chunk tokens、block tokens、混合/P/D 候选。
- 输出：TTFT/ITL/E2E 分位数、输出吞吐、完成/未完成/超时/拒绝、显存可行率、峰值并发/队列、尾请求、事件时间线。
- 回放只做单副本模拟；DP 按独立队列线性扩展，PD 多实例只进卡数口径。

### 5.10 资产管理

- **预置场景**：W8A8 Atlas A3（默认）与官方 FP8/FP4 NVIDIA。
- **导入模型 config.json**：只解析字段，不执行 auto_map 或远程代码；注册后进入本地目录。
- **导入设备/拓扑**：JSON，可单个或 `{devices,topologies}`；自动加 `custom-*` 前缀。
- **导入效率档**：JSON，字段必须在 (0,1]；内置效率档不可覆盖。
- **导入场景/报告**：报告会先校验 sceneHash/assetHash 和资产是否在当前目录。
- **导入完整资产包**：自定义模型/设备/拓扑/效率档一起迁移。
- 表格列出模型、设备、拓扑、效率档的来源、支持状态、校准状态和删除按钮。

---

## 6. 图表交互

所有图表共用 `ChartFrame` + `SvgPlot`：

| 操作 | 行为 |
|---|---|
| 滚轮 | 以指针为中心缩放**数据域** |
| 左键拖拽 | 框选区域并放大到该区域 |
| 右键拖拽 | 平移；仅在放大后生效，且夹紧数据边界 |
| 双击 / 复位 | 回到完整数据域 |
| 悬停 | 十字线 + 同一 x 上各可见系列的数值 |
| 点击图例 | 显示/隐藏系列，并重算可见域 |
| `＋ / −` | 以中心缩放；1× 时 `−` 禁用 |
| 全屏 | 浏览器 Fullscreen |
| PNG | 2× 导出当前视图，样式内联 |

重要：**坐标轴和刻度是固定的**。缩放/框选改变的是可见数据域，轴会重绘刻度，不会随内容被移出画布；数据点用 `clipPath` 裁剪在绘图区内。

---

## 7. 表格与导出

`CostTable` 是所有表格的公共组件：

- 点表头排序；再点切换升降序。
- 顶部搜索框按“格式化后的显示值”过滤。
- 底部“再显示 40 行”增量加载。
- “导出 XLSX”只导出**当前筛选后的行**。
- 表头在滚动区吸顶；窄屏通过横向滚动查看全部列。
- 文本以 `=`、`+`、`-`、`@`、Tab、CR 开头时会加 `'` 前缀，避免 XLSX 公式注入。

导出位置：

| 按钮 | 产物 |
|---|---|
| 更多 → 报告 JSON | `inference-report.json`，含 scene、完整 assets、assetHash、候选与选中算子账 |
| 更多 → 算子 XLSX | 当前选中候选的逐算子账 |
| 表格 → 导出 XLSX | 当前筛选行 |
| 图表 → PNG | 当前图表视图 2× PNG |
| 资产管理 → 资产包 | 自定义模型/设备/拓扑/效率档 |

---

## 8. 状态与数据流

### 8.1 三个 Pinia Store

| Store | 关键状态 | 作用 |
|---|---|---|
| `scenario` | `draft`、`snapshot`、`sceneHash`、`revision`、`lastError` | 草稿与冻结快照；校验后生成哈希 |
| `run` | `runId`、`status`、`candidates`、`selectedCandidateId`、`pdResults`、`sensitivityRows`、`replayResult` | 运行结果按 `runId` 分区，过滤旧回复 |
| `ui` | `page`、`visibleDevices`、`phase`、`selectedLayer`、`selectedOpId`、`selectedRank`、`axis`、`theme`、`toast` | 纯 UI 状态，不触发重算 |

场景提交流程：

```text
draft 修改
  → scenario.apply()
    → parseScene() 校验 schema/并行/前缀
    → validateSceneCatalog() 校验模型/设备/拓扑/精度/上下文
    → 生成 frozen snapshot + canonical SHA-256
    → 写入 localStorage（scene.v5）
  → run.startScan(snapshot)
```

### 8.2 Worker 协议

```mermaid
sequenceDiagram
  participant V as Vue View
  participant S as Pinia Store
  participant C as EngineController
  participant W as Web Worker
  participant E as core/engine
  V->>S: startScan(snapshot, grid)
  S->>C: run({runId, job:"scan", scene, options})
  C->>W: postMessage
  W->>E: scanCandidates() 边算边 yield
  E-->>W: Candidate
  W-->>S: partial {runId, batchId, rows}
  W-->>S: done {candidates, rejected, coverage}
  S-->>V: status/candidates 更新
```

- 任务类型：`single`、`scan`、`pd`、`replay`、`sensitivity`。
- 扫描每 10 个候选回传一次；`done` 再带完整结果。
- 主线程只接收当前 `runId` 的回复；旧任务回复会被丢弃。
- `file://` 下不创建 Worker，直接在主线程执行（**扫描会阻塞 UI**）。
- 取消会 terminate Worker 并重建；主线程回退时通过取消标记在批次间退出。

### 8.3 估算链路

```mermaid
flowchart LR
  S[Scene 快照] --> C[候选生成]
  C --> IR[compileModel]
  IR --> P[buildPlacement]
  P --> O[逐算子成本]
  O --> M[显存/流水]
  M --> R[指标/SLO/状态]
  R --> F[前沿/PD/敏感性]
```

- 每个候选 plan 包含 device/topology/parallel/batch/replicas。
- 每个算子保留 shape、FLOPs、HBM/L2/wire、compute/hbm/l2/fixed、duration、bound、formulaId、inputs、assumptions、sourceIds。
- 理论/预期/实测三线隔离；报告保存完整资产规格和哈希。

---

## 9. 默认场景读法

当前默认（`createRealScene()`）：

| 项 | 值 |
|---|---|
| 模型 | DeepSeek-V4.1-Flash |
| 精度 | `w8a8-int8`：w/a/expert INT8，kv/q/linear BF16 |
| 设备 | `huawei-ascend-910c-die-64gb`（8×910C 双 die 封装 / 16 die） |
| 拓扑 | `huawei-atlas-900-a3`，单节点 16 die |
| 并行 | TP4 / PP1 / DP4 / EP16 |
| Batch | 64/副本 × DP4 = **总 batch 256** |
| 负载 | prompt 2048 / output 256 / arrival 0.1 rps |
| SLO | TTFT 10s / ITL 80ms |
| PD | 预算 32 die（2 节点），链路 25 GB/s |

默认估算大致是：峰值 **49.93 GiB / 64 GiB die**，TTFT **4485 ms**，TPOT **51.32 ms**，状态 **SLO 可行**（以当前构建和数据为准）。

> 910C 单 die 规格、效率档都是推导/假设值，不是实测校准。

### 9.1 指标从哪里来

| 指标 | 计算口径 |
|---|---|
| `ttftS` | `serviceTtftS + queueWaitS`；D-first 时 service 包含交接和首个 decode step |
| `serviceTtftS` | Prefill 流水 + PD handoff + （D-first 时）一个 decode step |
| `tpotS` / `itlS` | `decodeEffectiveS / speculativeTokensPerStep` |
| `e2eS` | `ttftS + (output − 1) × itlS` |
| `promptTps` | `batch × DP × prompt / prefillPipelineS` |
| `outputTps` | `batch × DP × speculativeTokens / decodeEffectivePipelineS` |
| `qps` | `outputTps / outputTokens`（按 decode 容量折算请求率） |
| `utilization` | `arrivalRps / qps` |
| `peakBytes` | 所有 PP stage 的 P/D 峰值显存取最大 |
| `bottleneck` | 所有算子按 `bound` 汇总，取耗时最大的一类 |
| `status` | 先判 OOM，再判队列稳定，最后判 TTFT/ITL/E2E SLO |


---

## 10. 本地存储与重置

| Key | 内容 |
|---|---|
| `llm-infer-estimator.scene.v5` | 当前场景快照 |
| `llm-infer-estimator.custom-models.v1` | 自定义模型 |
| `llm-infer-estimator.custom-devices.v1` | 自定义设备 |
| `llm-infer-estimator.custom-topologies.v1` | 自定义拓扑 |
| `llm-infer-estimator.efficiencies.v1` | 自定义效率档 |

重置默认场景：

```js
localStorage.removeItem("llm-infer-estimator.scene.v5");
location.reload();
```

或在页面里点“恢复真实演示场景”。

---

## 11. 调试手册

### 11.1 先看三个地方

1. **状态胶囊**：是否“已完成”。搜索中/错误时，图表和表格可能不完整。
2. **Console**：Vue/Worker 错误、导入失败、下载失败都会在这里。
3. **localStorage**：场景是否被旧版本覆盖；必要时删 `scene.v5` 刷新。

### 11.2 图表常见问题

| 现象 | 检查 |
|---|---|
| 图表空白 | 是否有候选/是否选了设备；看 Console 是否有渲染错误 |
| 只有轴没有点 | 当前筛选/可见设备是否把系列隐藏了；点图例恢复 |
| 框选后刻度消失 | 当前版本应固定轴；若旧缓存，强制刷新 |
| 滚轮不能滚页面 | 指针在图表内时滚轮用于缩放；移到图表外 |
| 右键菜单弹出 | 图表区已 `contextmenu.prevent`；检查是否在图表外 |
| 导出 PNG 缺样式 | 使用当前构建；导出会内联 computed styles |

### 11.3 搜索/结果问题

- 默认扫描候选数：首次 240；总览“重新搜索”默认 400；搜索因素最大 2000。
- 覆盖率高但候选少：看“拒绝与缺失”的错误码。
- 结果不更新：确认场景 `revision` 变化后是否重新运行。
- Worker 在 `file://` 下不可用：回退主线程，扫描期间页面会卡；这是预期行为。

### 11.4 数据导入

- 模型 config：只解析 JSON 字段，不执行远程代码/auto_map。
- 实测：`deviceUs` 必须 >0；`opId` 必填。
- 请求：支持 JSON/JSONL/CSV/AgentX；坏行会隔离并显示行号。
- 效率档：字段必须在 (0,1]；内置 ID 会被拒绝。
- 资产包：只接受 `custom-*` 模型；设备/拓扑自动加前缀。

---

## 12. 二次开发

### 12.1 不要改 `dist/index.html`

```text
app/index.html        ← Vite 源码入口（直接双击会白屏）
app/src/              ← 业务源码
app/dist/index.html   ← build:offline 产物（不要手改）
```

改完源码后：

```bash
cd app
npm ci
npm run dev          # 开发
npm run typecheck
npm test
npm run build:offline
```

### 12.2 新增页面

1. 在 `app/src/views/` 新建 Vue 页面。
2. 在 `app/src/router.ts` 注册路由和 `meta.title`。
3. 在 `app/src/App.vue` 的 `nav` 增加入口。
4. 需要图表就复用 `ChartFrame` + `SvgPlot`；需要表格复用 `CostTable`。
5. 需要估算就在 Worker 任务里调用 `core/engine`，不要在视图里直接跑全量扫描。

### 12.3 新增模型/设备

- 模型：`app/src/catalog/configs/*.json` + `models.ts` 导入；或运行时导入 config。
- 设备/拓扑：`devices.ts` / `topologies.ts`，或资产管理导入。
- 精度方案：模型 config 的 `precisionOptions`；UI 不允许自由组合未声明精度。

---

## 13. 安全与隐私

- 所有计算在本地浏览器完成；没有上传接口。
- 导入文件只在当前会话内存处理；报告不包含原始请求/提示词。
- 模型 config 不会执行 `auto_map`、远程代码或自定义 Python。
- XLSX 导出对公式前缀做转义。
- `localStorage` 可被同源脚本读取，敏感数据不要放进去。
- 依赖审计：`exceljs` 仍有 `glob`/`uuid` 两个 moderate 告警（只写 XLSX，不解析外部压缩包）；`unzipper` 已通过 overrides 升级。

---

## 14. FAQ

**Q：为什么双击 `app/index.html` 是白屏？**  
A：它是 Vite 源码入口，`/src/main.ts` 需要开发服务器编译。请用 `npm run dev`，或打开 `dist/index.html`。

**Q：为什么 `dist/index.html` 有 1.6 MB？**  
A：Vue、路由、Pinia、Zod、ExcelJS、PapaParse 和所有默认资产都被内联了。

**Q：为什么 file:// 下扫描会卡？**  
A：浏览器不允许该场景创建 Worker，应用回退到主线程执行；在线 http(s) 下会走 Worker。

**Q：为什么默认是 910C die 64GB？**  
A：Atlas 900 A3 按 8 个 910C 双 die 封装建模，共 16 个逻辑 die；TP4/DP4=16 正好覆盖一个节点。

**Q：为什么图表坐标轴数值会变？**  
A：缩放/框选改变的是可见数据域，轴固定并按新域重绘刻度；这是预期行为。

**Q：为什么 PD 页可能没有结果？**  
A：单节点 16 die 可能放不下 P/D 两份完整权重；默认预算 32 die 按 2 节点枚举。若仍无结果，检查 P/D 候选、预算和链路。

---

## 15. 关键文件索引

| 路径 | 作用 |
|---|---|
| `app/src/main.ts` | 应用入口，加载自定义资产 |
| `app/src/App.vue` | 壳层：导航、顶栏、数据源栏、导出、场景抽屉 |
| `app/src/router.ts` | Hash 路由与标题 |
| `app/src/stores/scenario.ts` | 场景草稿/快照/哈希/持久化 |
| `app/src/stores/run.ts` | 运行结果、候选选择、任务编排 |
| `app/src/stores/ui.ts` | 页面/设备可见性/图表模式等 UI 状态 |
| `app/src/workers/controller.ts` | Worker 生命周期、取消、主线程回退 |
| `app/src/workers/runJob.ts` | scan/pd/replay/sensitivity 任务执行与分批回传 |
| `app/src/core/engine.ts` | 候选估算、扫描、指标、SLO、状态 |
| `app/src/core/ir/` | 模型编译、shape、算子生成 |
| `app/src/core/placement/ranks.ts` | rank、通信组、层切分、专家归属 |
| `app/src/core/cost/` | GEMM/Attention/Vector/Comm 成本 |
| `app/src/core/schedule/` | 显存生命周期、流水时间 |
| `app/src/search/` | 前沿、PD、敏感性、EPLB |
| `app/src/replay/` | 请求解析、事件回放、统计 |
| `app/src/compare/` | 实测误差、67×7 矩阵 |
| `app/src/components/ChartFrame.vue` | 图表壳、工具栏、全屏、PNG、缩放控制 |
| `app/src/components/SvgPlot.vue` | 坐标轴、数据域缩放、悬停、图例、框选 |
| `app/src/components/CostTable.vue` | 表格排序/筛选/加载/XLSX |
| `app/src/components/ScenarioDrawer.vue` | 场景配置抽屉 |
| `app/src/components/ScanFactorsDialog.vue` | 搜索因素弹窗 |
| `app/src/catalog/` | 模型/设备/拓扑/效率档/预置/自定义资产 |
| `app/tools/check-reference.mjs` | 独立公式参考校验 |
| `app/tools/calibrate.mjs` | 离线效率校准 CLI |
