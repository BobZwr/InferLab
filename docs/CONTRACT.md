# LLM Inference Estimator · 契约对齐表 v1

本文是设计说明书 v1.1 与开发手册 v1.0 之间的唯一实现契约。源码以本文为准；两份原始文档保留为需求与算法依据。

## 1. 规范决定

| 主题 | 决定 | 理由 |
|---|---|---|
| 内部单位 | 秒、byte、FLOP、单向 B/s；界面再转 µs / ms / GB/s | 开发手册第 4 节；避免 µs 字段在聚合时溢出 |
| GB / GiB | `GB = 10^9 B`，`GiB = 2^30 B`；设备容量用 GiB，带宽用 GB/s | 设计稿第 3 节 |
| FMA | 1 FMA = 2 FLOP | 两份文档一致 |
| 场景字段名 | `devices[]`、`workload`、`batchPerReplica`、`runtime.blockTokens/prefixTokens/chunkTokens/firstToken` | 合并设计稿的 `devices/load` 与开发手册的 `deviceId/workload` |
| 首 token | `runtime.firstToken: "P" \| "D"`，默认 `"P"`；必须写入报告 | 设计稿交互算例 C 为 D-first，开发手册 toy fixture 为 P-first，二者不可混用 |
| OpCost | 单次调用值；字段用 `hbmBytes/l2Bytes/computeS/hbmS/l2S/fixedS/durationS/formulaId` | 开发手册字段更完整，单位改为秒 |
| Candidate | 同时保存 `plan` 与扁平 KPI；`id` 为稳定哈希 | 设计稿的 `plan/usedCards` 与开发手册的 `cards/ttftS` 合并 |
| 效率 | 理论档：经验倍率=1；预期档：读取审核档，缺失时用 `assumed-v1` 并标注 | 设计稿第 5 节；理论耗时不得高于预期 |
| 融合 | 默认启用有证据的 `norm+qkv`；仅减启动与激活往返，FLOPs 不变；保留 `sourceIds` | 设计稿第 6 节 |
| 交叉域 | 拓扑声明 `interBw/interStartupS` 才允许跨域；否则返回 `E_UNSUPPORTED_CROSS_DOMAIN` | 开发手册第 4 节 toy 拓扑无跨域规格 |
| 随机性 | 只有合成请求生成使用种子；估算与调度完全确定 | 设计稿第 15 节可复现 |

## 2. Scene（schemaVersion = 1）

```ts
type DType = "BF16" | "FP16" | "FP8" | "MXFP4" | "FP4" | "W4A8" | "W4A4" | "INT8";
type Phase = "P" | "D";

interface Scene {
  schemaVersion: 1;
  modelId: string;
  devices: string[];                 // 1..4；第一个为主设备
  topologyId: string;
  mode: "theory" | "expected";
  efficiencyId: string | null;       // null + expected => assumed-v1
  precision: { w: DType; a: DType; q: DType; kv: DType; linear: DType };
  parallel: { tp: number; pp: number; dp: number; pcp: number; dcp: number; ep: number };
  workload: { prompt: number; output: number; batchPerReplica: number; arrivalRps: number };
  runtime: {
    blockTokens: number;
    prefixTokens: number;
    chunkTokens: number;
    firstToken: "P" | "D";
    offloadTokens: number;
    continuous: boolean;
    draftSteps: number;
  };
  slo: { ttftP99Ms: number | null; itlP99Ms: number | null; e2eP99Ms: number | null };
  pd: {
    mode: "mixed" | "split";
    budget: number;
    initialP: number;
    pDeviceId: string;
    dDeviceId: string;
    linkGBs: number;
    setupUs: number;
  };
  seed: number;
}
```

校验规则：

- 所有并行轴、长度、批量、块长为正整数；`output >= 1`；`arrivalRps >= 0`。
- `prefixTokens <= prompt`；`chunkTokens > 0`；`blockTokens > 0`。
- `(tp * dp) % ep === 0`，否则 `E_EP_DIVISIBILITY`。
- `tp % dcp === 0`，否则 `E_DCP_DIVISIBILITY`。
- `world = tp * pp * dp * pcp` 必须 `<= topology.cards`，否则 `E_WORLD_OVERFLOW`。
- 模型 `qHeads % tp === 0`；不满足返回 `E_HEAD_DIVISIBILITY`。KV 头不足时按复制处理并记录 `kvReplication`。
- SLO 门限为 `null` 表示未知；不得把未知当 0 或无穷。
- `expected` 模式但效率档缺失：允许计算，结果标注 `assumption: assumed-v1`。

## 3. OpCost（内部统一秒/byte/FLOP）

```ts
interface OpCost {
  id: string;                 // P/L03/attn.qkv/0/r2
  layer: number;              // -1 表示 Input/Output
  rank: number;
  phase: Phase;
  kind: string;               // gemm / attention / vector / comm / memory / host
  opClass: "gemm" | "attention" | "vector" | "comm" | "memory" | "host";
  shape: Record<string, number>;
  dtype: string;
  unit: string;               // FLOP / byte / interconnect
  calls: number;
  flops: number;
  hbmBytes: number;
  l2Bytes: number;
  wireBytes: number;
  computeS: number;
  hbmS: number;
  l2S: number;
  fixedS: number;
  durationS: number;
  bound: "compute" | "hbm" | "l2" | "network" | "host" | "fixed";
  formulaId: string;
  inputs: Record<string, number | string>;
  assumptions: string[];
  sourceIds: string[];
}
```

约定：列表累计乘 `calls` 一次；关键路径贡献单独保存，不能把全 rank 的 `durationS` 相加当墙钟。

## 4. Candidate

```ts
type Status = "OK" | "INVALID" | "OOM" | "UNSUPPORTED" | "UNKNOWN" | "SLO_FAIL";

interface CandidatePlan {
  id: string;                 // 稳定哈希
  deviceId: string;
  topologyId: string;
  parallel: Parallel;
  batchPerReplica: number;
  replicas: number;           // 实例数；单机扫描为 1
  usedCards: number;
}

interface Reason { code: string; path: string; detail: string }

interface Candidate {
  id: string;
  sceneHash: string;
  deviceId: string;
  plan: CandidatePlan;
  cards: number;
  status: Status;
  peakBytes: number | null;
  peakBreakdown: MemoryBreakdown | null;
  ttftS: number | null;       // p99，含排队；null 表示不可定义
  serviceTtftS: number | null;
  queueWaitS: number | null;
  tpotS: number | null;
  itlS: number | null;
  promptTps: number | null;
  outputTps: number | null;
  qps: number | null;
  singleUserTps: number | null;
  opCosts: OpCost[];
  fusionSavings: FusionSaving[];
  reasons: Reason[];
  warnings: string[];
}
```

`ttftS` 与 `itlS` 的界面提示必须分别说明是否含排队、是否为回放统计值。

## 5. 错误码（节选）

| code | path 示例 | 含义 |
|---|---|---|
| `E_SCHEMA_INVALID` | `workload.prompt` | Zod 校验失败 |
| `E_EP_DIVISIBILITY` | `parallel.ep` | `(TP×DP) % EP != 0` |
| `E_DCP_DIVISIBILITY` | `parallel.dcp` | `TP % DCP != 0` |
| `E_HEAD_DIVISIBILITY` | `parallel.tp` | Q 头无法被 TP 整除 |
| `E_WORLD_OVERFLOW` | `parallel` | world 超出拓扑总卡数 |
| `E_UNKNOWN_MODEL` | `modelId` | 资产不存在 |
| `E_UNKNOWN_DEVICE` | `devices[0]` | 设备不存在 |
| `E_UNKNOWN_TOPOLOGY` | `topologyId` | 拓扑不存在 |
| `E_UNKNOWN_SPEC` | `device.hbmBw` | 关键规格缺失 |
| `E_UNSUPPORTED_DTYPE` | `precision.w` | 无可执行精度路径 |
| `E_UNSUPPORTED_CROSS_DOMAIN` | `topology.interBw` | 跨域但无跨域规格 |
| `E_PREFIX_EXCEEDS_PROMPT` | `runtime.prefixTokens` | prefix > prompt |
| `E_TRACE_PARSE` | `trace.json` | 流量文件无法解析 |
| `E_TRACE_INVALID_ROW` | `trace.line[7]` | 坏行 |
| `E_TRACE_EMPTY` | `trace` | 空请求集 |
| `E_OOM` | `memory.peakBytes` | 显存不足 |
| `E_QUEUE_UNSTABLE` | `workload.arrivalRps` | ρ ≥ 1，无有限 p99 |
| `E_TIMEOUT` | `replay` | 回放超时/事件上限 |
| `E_CANCELLED` | `run` | 主动取消 |
| `E_STORAGE` | `storage` | 本地存储不可用 |

## 6. 公式口径

- GEMM：`F=2GMNK`；`T=G·ceil(M/m)·ceil(N/n)·s`；`ηwave=T/(ceil(T/U)·U)`；`ηpad=MN/(ceil(M/m)m·ceil(N/n)n)`；`ηK=K/(s·ceil(K/(s·k))·k)·K/(K+s·Kfill)`；`Peff=Pdense(dtype)·ηISA·ηglobal·ηwave·ηpad·ηK`；`HBM=G(MK·bA+KN·bW+MN·bC)+metadata+workspaceIO`；`L2=G(MK·bA·ceil(N/n)+KN·bW·ceil(M/m)+MN·bC)+splitIO`；`t=fixed+max(F/Peff, HBM/BW_HBM, L2/BW_L2)`。`dispatch=tail=0` 作为未校准前的显式假设；`fixed` 只含 launch。
- 注意力：`A=Σ_{i=1..L} min(prefix+i, window)`；`F=2A·Hq·(dq+dv)+5A·Hq`；`KV_token(layer)=localKVHeads·(dk+dv)·bytesKV`；FlashAttention 不物化完整分数矩阵，HBM 按 `KV_unique·ceil(Lq/64)` 计复用。
- 向量：`F=elements·instr`；HBM 必需读写全计；可复用字节在预期档用 `h=1/(1+(W/C)^2)`，理论档 h=0 并单列复用假设。
- 通信：`ringAR=2(p−1)α+2(p−1)B/(p·BW)`；`A2A=(p−1)α+remoteBytes/BW`；跨域=域内 RS + 域间分片 AR + 域内 AG；只有独立资源可重叠。
- 显存：`peak(rank)=max_t(weights+KV+linearState+active+workspace+commBuf+reserve)`；`[born,lastUse)` 半开；先释放再分配；共享前缀按唯一物理块引用计数。
- 调度：`start=max(前置完成, 资源可用, 请求可用)`；PP `ΣstageTime+(mb−1)·max(stageTime)`；单微批不除 PP。
- 指标：`TTFT` 含排队时单列 `serviceTtftS` 与 `queueWaitS`；`TPOT=(last−first)/(O−1)`；`O=1` 时 ITL/TPOT=null；M/M/1 的 p99 等待 `max(0,ln(ρ/0.01)/(μ−λ))`，ρ≥1 不稳定。
- 前沿：P `(TTFT↑差, promptTps/卡↓好)`；D `(单用户 tok/s↓好, outputTps/卡↓好)`；按 x 从好到差排序，同 x 取最大 y，只保留严格刷新最高 y 的点；用未舍入值；同坐标保留候选列表。
- PD：`Qp=P_prompt_tps/L_in`；`Qd=D_output_tps/L_out`（P 发首 token 时 `L_out=O−1`）；`Qkv=1/(setup+bytesKV/BW)`（单串行通道）；多通道取共享带宽与注入上限，不能按实例对重复分配整条链路。

## 7. 数据隔离

- 估算只读冻结场景 + 显式效率档；实测只进 compare 模块。
- 用户导入 JSON/CSV，不执行外部 JS；`device<=0` 拒绝；`>100%` 保留并审计。
- 报告默认不附原始请求、提示词和私有标识；私有 trace 只存摘要与哈希。

## 8. 实现落地记录（v1.0）

- 默认 `runtime.firstToken = "P"`；PD 交互算例 C 单独按 D-first 计算，不混用。
- 引擎 `dispatch/tail = 0`、`Kfill = 0`；所有页面与报告在假设中标注，待真实 kernel 校准。
- `norm1+qkv` 融合只减启动与激活往返，节省上限取两项耗时的 80%；不改变 FLOPs。
- MLA 走吸收路径代理：Q low-rank、KV latent、注意力核心按 `kvLoraRank+ropeDim` 计；压缩缓存不重复按完整 KV 计。
- Prefix 在引擎按 HBM 读取近似；回放按 `blockTokens` 对齐、至少重算末 token。
- 回放按单副本模拟；DP 副本按独立队列线性扩展；PD 页多实例只进卡数口径，不并行模拟共享链路。
- DSA/CSA/KDA/GDN、视觉塔、Engram/超连接、投机解码、KV 卸载未实现执行路径；页面/报告标注代理或未接入，不静默回退。
- UI 只展示 5 个可估算模型（DeepSeek-V4.1-Flash；Qwen3.5-27B/35B-A3B/397B-A17B；Qwen4-35B-A3B）与 2 个待补配置（Qwen3.8-Flash/Max）、10 个真实设备（7 NVIDIA + 3 昇腾）、6 个真实推导拓扑、5 个效率档；7 个 toy 模型/8 个合成设备/6 个合成拓扑仅保留为内部测试夹具。真实资产为 `partial`（config/公开规格已核对，L2/units/tile/vector/launch 部分估算），不是已校准资产。默认演示场景为 DeepSeek-V4.1-Flash + H100/H200/B200（TP8/DP4/EP32）。V4.1-Flash 的原生 BF16/W8A8/FP4 为预置部署口径，高级路径按 MLA-like 代理；Qwen3.5 的 full 层含 attn_output_gate，Qwen3.5/Qwen4 线性注意力按 conv/gate/scan 代理。
- 离线构建用 `?worker&inline` 打包 Worker；`file://` 或 Worker 构造失败时回退主线程；E2E 从 `dist/index.html` 直接验证。
