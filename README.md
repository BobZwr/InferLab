# LLM Inference Estimator

一个可复算、离线运行的大模型推理部署估算器。实现依据同目录下的设计说明书 v1.1 与开发手册 v1.0；契约对齐结论见 [docs/CONTRACT.md](docs/CONTRACT.md)。

## 快速开始

```bash
cd app
npm install
npm run dev          # http://127.0.0.1:5173
npm run typecheck    # vue-tsc -b
npm test             # vitest：单元 + 集成 + 参考夹具
npm run build:offline
npm run test:e2e     # 构建后从 file:// 打开 dist/index.html 做冒烟
```

`npm run build:offline` 产出 `app/dist/index.html` 单文件（Worker 以 inline 方式打包）；断网双击可运行，Worker 不可用时自动回退主线程。

## 已实现

- **契约层**：唯一 `Scene` Zod schema、迁移函数、错误码与定位路径、规范化 JSON + SHA-256、稳定 candidateId。
- **资产层**：UI 只展示 13 个真实模型配置（含 DeepSeek-V4.1-Flash）与 10 个真实设备（NVIDIA H100/H200/B200/A100/L40S/4090/H20；昇腾 910B/910C/950DT）、6 个真实推导拓扑、5 个效率档；用户可导入 HuggingFace 风格 `config.json` 与离线校准效率档。7 个 toy 模型/8 个合成设备/6 个合成拓扑仅保留为内部测试夹具，不在选择器中出现。真实资产状态为 `partial`：config/公开规格已核对，权重、框架支持与实测未核验。
- **预置**：顶部“更多”或资产管理页可一键切换 DeepSeek-V4.1-Flash 的 `原生 BF16` 与 `W8A8`（TP8/DP4/EP32，32 卡容量基线）。V4.1 的压缩注意力、DSA indexer、Engram、hc_mult、视觉塔未实现，按 MLA-like 代理。
- **可调因素**：所有图表页共享“图表数据源”栏，可切换模型、硬件多选、拓扑、精度，并重算前沿/PD/回放；总览可配置 TP/PP/DP/PCP/DCP/EP/Batch 网格与状态/排序；敏感性与 PD 页分别支持硬件、序列、EP、Batch、精度、EPLB、预算步长、首 token、到达率等扫描。
- **引擎**：IR 层序、placement（TP/PP/DP/PCP/DCP/EP）、分片、GEMM/Attention/GQA/MQA/MLA/Vector/Comm/MoE、融合节省、KV 与会话生命周期峰值、OOM、Prefix 命中、调度指标与 M/M/1 排队。
- **搜索**：候选网格、P/D Pareto 前沿、硬件/序列/EP 敏感性、EPLB 负载表、PD 预算与实例布局搜索。
- **页面**：总览、模型结构、算子分析、并行策略、PD 分离、敏感性、端到端、实测对比、真实数据集、资产管理；ChartFrame 支持 Ctrl+滚轮、框选、右键平移、复位、全屏、PNG 2×；CostTable 支持排序、筛选、分页与 XLSX。
- **实测隔离**：实测只进 compare 模块；67×7 精度矩阵；演示实测显式标记，不改变估算摘要。
- **回放**：JSON/JSONL/CSV 导入、坏行隔离、合成流量种子、最小堆事件时钟、连续批处理、P/D 分离与 KV 交接、超时/拒绝/未完成统计、最近秩分位数、尾请求。
- **导出**：报告 JSON、算子/候选/实测 XLSX、图表 PNG；报告默认不附原始请求。
- **离线**：Hash 路由、相对资源、inline Worker、`file://` E2E 通过。

## 关键验证

| 项 | 结果 |
|---|---|
| `node tools/check-reference.mjs` | 12 reference checks passed |
| `npm test` | 54 tests passed（引擎/参考/回放/解析/矩阵/校准/真实资产/离线契约） |
| `npm run typecheck` | 通过 |
| `npm run build:offline` | 通过，单文件 `dist/index.html` |
| `npm run test:e2e` | 7 项 file:// 冒烟通过（全页导航、搜索因素、图表数据源切换、场景应用、报告/PNG/XLSX 下载、回放、PD、模型/效率/流量/实测导入） |
| 硬件校准 | 10 台：8 datasheet / 2 estimated / 0 measured；效率档仍为 assumed-v1 |

参考夹具覆盖：GEMM 4,194,304 FLOP / 98,304 B / 42.67 FLOP/B；KV 65,536 B；16 卡拓扑与 DCP=3 拒绝；Prefix 101→96；PP 3+5 ms 四微批 23 ms；PD 容量 16 与 P=680；因果 4 分 2+2=10；TTFT/ITL/TPOT 10/4,6/5；理论不慢于预期；前沿与暴力非支配一致；实测隔离；损坏输入不渲染伪零值。

## 目录

```text
app/
  src/
    schema/        Scene、错误码、SHA-256
    catalog/       toy 资产、拓扑、效率档、自定义模型
    core/
      ir/          编译、shape、pairs、算子生成
      placement/   rank/组/分片
      cost/        GEMM、Attention、Vector、Comm
      schedule/    显存峰值、流水
      engine.ts    candidate 组装与指标
    search/        前沿、敏感性、PD、EPLB
    replay/        解析、事件回放、统计
    compare/       实测与 67×7 矩阵
    workers/       Worker 协议、任务执行、退避
    stores/        scenario / run / ui
    views/         10 个页面
    export/        JSON / XLSX / PNG
  tools/           check-reference.mjs、calibrate.mjs
  tests/           fixtures、unit、integration、e2e
docs/CONTRACT.md   契约对齐表
```

## 边界与未完成项

- **真实资产只到 config/公开规格层**：12 个真实模型来自 ModelScope 官方或镜像 `config.json`，7 个 NVIDIA 设备来自厂商公开页；L2/units/tile/vector/launch 仍有估算字段，状态统一为 `partial`。没有权重、框架支持矩阵和实测日志，不能把结果当成已校准值。45 模型 / 29 SKU / 11 画像仍是发布目标。
- **未校准项**：GEMM 的 `dispatch`/`tail` 按 0 计，`Kfill=0`；MLA 为吸收路径简化代理；attention HBM 复用按 64-token block 近似。
- **回放范围**：按单副本模拟，DP 副本按独立队列线性扩展；P/D 分离页的多实例只影响卡数口径，未并行模拟多实例共享链路。
- **未实现算子**：DSA/CSA/KDA/GDN、视觉塔、Engram/超连接、投机解码、KV 卸载只登记为代理/未接入，不静默回退。
- **首 token 口径**：已在 `runtime.firstToken` 显式记录；P-first 与 D-first 的 TTFT/ITL/工作量不同，报告会写入该选择。
- **数据缺口**：真实 `config.json`、SKU 规格、7 类设备原始日志、11 组流量与业务 SLO 未提供；首轮仍以 toy 夹具证明“输入 → 分片 → 算子 → 关键路径 → 页面”可复算。

## 校准工具

```bash
node tools/calibrate.mjs --input samples.json --output efficiency.json --version calibrated-v1
```

输入需要每条样本的 `deviceUs` 与引擎中间量 `computeUs/hbmUs/l2Us/fixedUs`，可带 `"split":"holdout"`。工具只拟合 compute/HBM/L2 效率，输出 train/holdout 的中位 APE、P90 与偏差方向；不会自动导入运行时。导入入口在「资产管理 → 导入离线校准效率档」。

## 真实资产来源

模型（config.json，状态 `partial`）：

- DeepSeek-V4.1-Flash：`modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash`
- DeepSeek-V3 / R1：`modelscope.cn/models/deepseek-ai/DeepSeek-V3`、`deepseek-ai/DeepSeek-R1`
- Kimi-K2-Instruct：`modelscope.cn/models/moonshotai/Kimi-K2-Instruct`
- Qwen2.5-72B/32B、Qwen3-32B/235B-A22B：`modelscope.cn/models/Qwen/...`
- GLM-4.5：`modelscope.cn/models/ZhipuAI/GLM-4.5`
- Llama-3.1-8B/70B、Mistral-7B-v0.3、Mixtral-8x7B：ModelScope 镜像 `LLM-Research/...`、`AI-ModelScope/...`

硬件（公开规格；compute/HBM 来自厂商页，L2/units/tile/vector/launch 有估算）：

- NVIDIA H100 SXM、H200 SXM、B200、A100 SXM、L40S、RTX 4090、H20 官方产品页。
- 昇腾 910B / 910C：Huawei Atlas 800T A2 / 900 A3 公开口径；昇腾 950DT：Huawei Atlas 650E 页面（8×950DT、768GB、4.0TB/s、3.40 PFLOPS FP16、6.43 PFLOPS FP8、12.48 PFLOPS FP4 整机）。
- 拓扑：8-GPU HGX H100/B200 NVLink 域 + 400Gb/s IB 的 1024 卡推导集群；inter/intra 启动为估算。

真实资产统一标记 `partial`：config/公开规格已核对，但权重、框架支持矩阵和实测日志未核验，不能当作已校准值。默认场景为 Llama-3.1-8B-Instruct + H100/H200/B200。
