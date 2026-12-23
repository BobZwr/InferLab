<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { getModel, precisionOptionsFor } from "../catalog";
import { eplbScan, expertLoadsFor, type EplbRow } from "../search/eplb";
import ChartFrame from "../components/ChartFrame.vue";
import SvgPlot, { type PlotSeries } from "../components/SvgPlot.vue";
import CostTable, { type Column } from "../components/CostTable.vue";
import { fmtBytes, fmtMs, fmtPct, fmtTps } from "../ui/format";
import { averageBytesPerElement } from "../core/ir/shapes";
import { solveMaxBatchForTpot, type TpotBatchResult } from "../core/engine";
import { speculativeFrontier, speculativeSweep, type SpeculativePoint } from "../search/speculative";
import type { SensitivityRow } from "../search/sensitivity";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();

const tab = ref<"hardware" | "sequence" | "ep" | "batch" | "precision" | "speculative" | "eplb">("hardware");
const deviceId = ref(run.selectedCandidate?.deviceId ?? scenario.snapshot.devices[0] ?? "");
const capacityFactor = ref(1.25);
const skew = ref(0.6);
const effPhase = ref<"P" | "D">("P");
const deviceTouched = ref(false);
const tpotTargetMs = ref(50);
const batchSolution = ref<TpotBatchResult | null>(null);
const specK = ref(3);
const specP = ref(0.85);
const specTargetTpotMs = ref(50);
const specPoints = ref<SpeculativePoint[]>([]);
const specFrontier = ref<SpeculativePoint[]>([]);
const specSolution = ref<TpotBatchResult | null>(null);

watch(
  () => run.selectedCandidate?.deviceId,
  (value) => {
    if (value && !deviceTouched.value) deviceId.value = value;
  },
);

const rows = computed(() => run.sensitivityRows);
const model = computed(() => getModel(scenario.snapshot.modelId));
const precisionOptions = computed(() => precisionOptionsFor(model.value));
const showPrecisionTab = computed(() => precisionOptions.value.length > 1);

watch(
  () => scenario.devices.map((device) => device.id).join(","),
  () => {
    if (!scenario.devices.some((device) => device.id === deviceId.value)) {
      deviceId.value = scenario.devices[0]?.id ?? "";
    }
  },
);

watch(showPrecisionTab, (show) => {
  if (!show && tab.value === "precision") tab.value = "hardware";
});

const xLabel = computed(() => {
  if (tab.value === "sequence") return "prompt tokens";
  if (tab.value === "ep") return "EP";
  if (tab.value === "batch") return "Batch";
  if (tab.value === "precision") return "精度方案";
  return "倍率";
});
const xSubtitle = computed(() => {
  if (tab.value === "sequence") return "x=prompt tokens（对数）";
  if (tab.value === "ep") return "x=EP";
  if (tab.value === "batch") return "x=Batch";
  if (tab.value === "precision") return "x=精度方案";
  return "x=倍率";
});

const hardwareRows = computed(() =>
  rows.value.filter((row) => row.metric !== "sequence" && row.metric !== "ep" && row.metric !== "batch" && row.metric !== "precision"),
);
const metricColors: Record<string, string> = {
  compute: "#365ee9",
  vector: "#38a8d8",
  hbm: "#06a390",
  l2: "#7bbf5a",
  capacity: "#965ed9",
  comm: "#f0a044",
};

const ttftSeries = computed<PlotSeries[]>(() => {
  if (tab.value === "sequence") {
    const points = rows.value
      .filter((row) => row.metric === "sequence" && row.candidate.ttftS !== null)
      .sort((a, b) => a.x - b.x)
      .map((row) => ({
        x: row.x,
        y: (row.candidate.ttftS ?? 0) * 1000,
        label: `prompt ${row.x}\nTTFT ${((row.candidate.ttftS ?? 0) * 1000).toFixed(1)} ms`,
      }));
    return [{ id: "seq-ttft", label: "TTFT p99", color: "#365ee9", kind: "line", points }];
  }
  if (tab.value === "ep" || tab.value === "batch" || tab.value === "precision") {
    const metric = tab.value;
    const points = rows.value
      .filter((row) => row.metric === metric && row.candidate.ttftS !== null)
      .sort((a, b) => a.x - b.x)
      .map((row) => ({
        x: row.x,
        y: (row.candidate.ttftS ?? 0) * 1000,
        label: `${row.label}
TTFT ${((row.candidate.ttftS ?? 0) * 1000).toFixed(1)} ms`,
      }));
    return [{ id: `${metric}-ttft`, label: "TTFT p99", color: "#365ee9", kind: "line", points }];
  }
  const metrics = ["compute", "vector", "hbm", "l2", "capacity", "comm"];
  return metrics.map((metric) => ({
    id: metric,
    label: metric,
    color: metricColors[metric] ?? "#365ee9",
    kind: "line" as const,
    points: hardwareRows.value
      .filter((row) => row.metric === metric && row.candidate.ttftS !== null)
      .sort((a, b) => a.x - b.x)
      .map((row) => ({
        x: row.x,
        y: (row.candidate.ttftS ?? 0) * 1000,
        label: `${metric} × ${row.x}
TTFT ${((row.candidate.ttftS ?? 0) * 1000).toFixed(1)} ms
${row.candidate.status}`,
      })),
  }));
});

const throughputSeries = computed<PlotSeries[]>(() => {
  if (tab.value === "sequence") {
    const points = rows.value
      .filter((row) => row.metric === "sequence" && row.candidate.outputTps !== null)
      .sort((a, b) => a.x - b.x)
      .map((row) => ({
        x: row.x,
        y: (row.candidate.outputTps ?? 0) / Math.max(1, row.candidate.cards),
        label: `prompt ${row.x}\n${((row.candidate.outputTps ?? 0) / Math.max(1, row.candidate.cards)).toFixed(1)} tok/s/卡`,
      }));
    return [{ id: "seq-out", label: "output/卡", color: "#06a390", kind: "line", points }];
  }
  if (tab.value === "ep" || tab.value === "batch" || tab.value === "precision") {
    const metric = tab.value;
    const points = rows.value
      .filter((row) => row.metric === metric && row.candidate.outputTps !== null)
      .sort((a, b) => a.x - b.x)
      .map((row) => ({
        x: row.x,
        y: (row.candidate.outputTps ?? 0) / Math.max(1, row.candidate.cards),
        label: `${row.label}
${((row.candidate.outputTps ?? 0) / Math.max(1, row.candidate.cards)).toFixed(1)} tok/s/卡`,
      }));
    return [{ id: `${metric}-out`, label: "output/卡", color: "#06a390", kind: "line", points }];
  }
  const metrics = ["compute", "vector", "hbm", "l2", "capacity", "comm"];
  return metrics.map((metric) => ({
    id: `${metric}-out`,
    label: metric,
    color: metricColors[metric] ?? "#365ee9",
    kind: "line" as const,
    points: hardwareRows.value
      .filter((row) => row.metric === metric && row.candidate.outputTps !== null)
      .sort((a, b) => a.x - b.x)
      .map((row) => ({
        x: row.x,
        y: (row.candidate.outputTps ?? 0) / Math.max(1, row.candidate.cards),
        label: `${metric} × ${row.x}
${((row.candidate.outputTps ?? 0) / Math.max(1, row.candidate.cards)).toFixed(1)} tok/s/卡
${row.candidate.status}`,
      })),
  }));
});

const efficiencySeries = computed<PlotSeries[]>(() => {
  if (tab.value === "hardware" || tab.value === "eplb") return [];
  const metric = tab.value;
  const points = rows.value
    .filter((row) => row.metric === metric)
    .sort((a, b) => a.x - b.x);
  const mfu = points
    .filter((row) => (effPhase.value === "P" ? row.candidate.prefillMfu : row.candidate.decodeMfu) !== null)
    .map((row) => ({
      x: row.x,
      y:
        (effPhase.value === "P" ? row.candidate.prefillMfu : row.candidate.decodeMfu) ?? 0,
      label: `${row.label}\nMFU ${fmtPct(effPhase.value === "P" ? row.candidate.prefillMfu : row.candidate.decodeMfu)}`,
    }));
  const mbu = points
    .filter((row) => (effPhase.value === "P" ? row.candidate.prefillMbu : row.candidate.decodeMbu) !== null)
    .map((row) => ({
      x: row.x,
      y:
        (effPhase.value === "P" ? row.candidate.prefillMbu : row.candidate.decodeMbu) ?? 0,
      label: `${row.label}\nMBU ${fmtPct(effPhase.value === "P" ? row.candidate.prefillMbu : row.candidate.decodeMbu)}`,
    }));
  const mcu = points
    .filter((row) => (effPhase.value === "P" ? row.candidate.prefillMcu : row.candidate.decodeMcu) !== null)
    .map((row) => ({
      x: row.x,
      y:
        (effPhase.value === "P" ? row.candidate.prefillMcu : row.candidate.decodeMcu) ?? 0,
      label: `${row.label}\nMCU ${fmtPct(effPhase.value === "P" ? row.candidate.prefillMcu : row.candidate.decodeMcu)}`,
    }));
  const cbu = points
    .filter((row) => (effPhase.value === "P" ? row.candidate.prefillCbu : row.candidate.decodeCbu) !== null)
    .map((row) => ({
      x: row.x,
      y:
        (effPhase.value === "P" ? row.candidate.prefillCbu : row.candidate.decodeCbu) ?? 0,
      label: `${row.label}\nCBU ${fmtPct(effPhase.value === "P" ? row.candidate.prefillCbu : row.candidate.decodeCbu)}`,
    }));
  return [
    { id: "mfu", label: "MFU", color: "#365ee9", kind: "line", points: mfu },
    { id: "mbu", label: "MBU", color: "#06a390", kind: "line", points: mbu },
    { id: "mcu", label: "MCU", color: "#965ed9", kind: "line", points: mcu },
    { id: "cbu", label: "CBU", color: "#f0a044", kind: "line", points: cbu },
  ];
});

function efficiencyFormat(value: number): string {
  return `${(value * 100).toFixed(0)}%`;
}

const sensitivityTableRows = computed(() =>
  rows.value.map((row: SensitivityRow) => ({
    __id: row.id,
    metric: row.metric,
    label: row.label,
    status: row.candidate.status,
    ttft: row.candidate.ttftS,
    output: row.candidate.outputTps === null ? null : row.candidate.outputTps / Math.max(1, row.candidate.cards),
    mfu: effPhase.value === "P" ? row.candidate.prefillMfu : row.candidate.decodeMfu,
    mbu: effPhase.value === "P" ? row.candidate.prefillMbu : row.candidate.decodeMbu,
    mcu: effPhase.value === "P" ? row.candidate.prefillMcu : row.candidate.decodeMcu,
    cbu: effPhase.value === "P" ? row.candidate.prefillCbu : row.candidate.decodeCbu,
    bottleneck: row.candidate.bottleneck,
    peak: row.candidate.peakBytes,
    cards: row.candidate.cards,
  })),
);

const sensitivityColumns: Column[] = [
  { key: "metric", label: "扫描" },
  { key: "label", label: "档位" },
  { key: "status", label: "状态" },
  { key: "ttft", label: "TTFT", align: "right", format: (row) => (row.ttft === null ? "—" : `${((row.ttft as number) * 1000).toFixed(1)} ms`) },
  { key: "output", label: "输出/卡", align: "right", format: (row) => fmtTps(row.output as number | null) },
  { key: "mfu", label: "MFU", align: "right", format: (row) => fmtPct(row.mfu as number | null) },
  { key: "mbu", label: "MBU", align: "right", format: (row) => fmtPct(row.mbu as number | null) },
  { key: "mcu", label: "MCU", align: "right", format: (row) => fmtPct(row.mcu as number | null) },
  { key: "cbu", label: "CBU", align: "right", format: (row) => fmtPct(row.cbu as number | null) },
  { key: "bottleneck", label: "瓶颈" },
  { key: "peak", label: "显存", align: "right", format: (row) => fmtBytes(row.peak as number | null) },
  { key: "cards", label: "卡", align: "right" },
];

const expertWeightBytes = computed(() => {
  if (!model.value) return 0;
  return (
    3 *
    model.value.hidden *
    model.value.moeIntermediate *
    averageBytesPerElement(scenario.snapshot.precision.expert)
  );
});

const eplbRows = computed<EplbRow[]>(() => {
  if (!model.value || model.value.ffn !== "moe") return [];
  const tokens = scenario.snapshot.workload.prompt * scenario.snapshot.workload.batchPerReplica;
  return eplbScan({
    tokens,
    experts: model.value.experts,
    topK: model.value.topK,
    capacityFactors: [...new Set([0.75, 1, 1.25, 1.5, 2, capacityFactor.value])].sort((a, b) => a - b),
    skews: [...new Set([0, 0.3, 0.6, 0.9, skew.value])].sort((a, b) => a - b),
    expertWeightBytes: expertWeightBytes.value,
  });
});

const eplbTableRows = computed(() =>
  eplbRows.value.map((row, index) => ({
    __index: index,
    skew: row.skew,
    capacityFactor: row.capacityFactor,
    capacity: row.capacity,
    drop: row.dropRatio,
    imbalance: row.imbalance,
    maxLoad: row.maxLoad,
    meanLoad: row.meanLoad,
    extra: row.extraReplicaBytes,
  })),
);

const eplbColumns: Column[] = [
  { key: "skew", label: "偏斜", align: "right" },
  { key: "capacityFactor", label: "容量因子", align: "right" },
  { key: "capacity", label: "容量/专家", align: "right" },
  { key: "drop", label: "丢弃率", align: "right", format: (row) => fmtPct(row.drop as number) },
  { key: "imbalance", label: "不均衡", align: "right", format: (row) => fmtNumber(row.imbalance as number, 2) },
  { key: "maxLoad", label: "最热", align: "right", format: (row) => fmtNumber(row.maxLoad as number, 1) },
  { key: "meanLoad", label: "均值", align: "right", format: (row) => fmtNumber(row.meanLoad as number, 1) },
  { key: "extra", label: "额外副本", align: "right", format: (row) => fmtBytes(row.extra as number) },
];

const eplbColors = ["#365ee9", "#06a390", "#965ed9", "#f0a044", "#cd5a87", "#7b8ba3"];

const eplbDropSeries = computed<PlotSeries[]>(() => {
  const groups = new Map<number, EplbRow[]>();
  for (const row of eplbRows.value) {
    const list = groups.get(row.skew) ?? [];
    list.push(row);
    groups.set(row.skew, list);
  }
  return [...groups.entries()]
    .sort(([a], [b]) => a - b)
    .map(([skew, list], index) => ({
      id: `eplb-drop-${skew}`,
      label: `偏斜 ${skew}`,
      color: eplbColors[index % eplbColors.length],
      kind: "line",
      points: [...list]
        .sort((a, b) => a.capacityFactor - b.capacityFactor)
        .map((row) => ({
          x: row.capacityFactor,
          y: row.dropRatio * 100,
          label: `偏斜 ${row.skew} · 容量因子 ${row.capacityFactor}\n丢弃率 ${(row.dropRatio * 100).toFixed(1)}% · 不均衡 ${row.imbalance.toFixed(2)}`,
        })),
    }));
});

const eplbLoadView = computed(() => {
  const spec = model.value;
  if (!spec || spec.ffn !== "moe") return null;
  const tokens = scenario.snapshot.workload.prompt * scenario.snapshot.workload.batchPerReplica;
  const loads = expertLoadsFor(tokens, spec.experts, spec.topK, skew.value);
  const assignments = tokens * spec.topK;
  const capacity = Math.ceil((capacityFactor.value * assignments) / Math.max(1, spec.experts));
  const mean = loads.reduce((sum, value) => sum + value, 0) / Math.max(1, loads.length);
  const maxLoad = Math.max(...loads, 1);
  const scale = Math.max(maxLoad, capacity, 1);
  return {
    expertCount: spec.experts,
    topK: spec.topK,
    tokens,
    assignments,
    capacity,
    mean,
    maxLoad,
    overloaded: loads.filter((load) => load > capacity).length,
    capacityPercent: (capacity / scale) * 100,
    bars: loads.map((load, index) => ({
      index,
      load,
      height: (load / scale) * 100,
      overload: load > capacity,
    })),
  };
});

function fmtNumber(value: number, digits = 1): string {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function runHardware(): void {
  run.startSensitivity(scenario.snapshot, { kind: "hardware", deviceId: deviceId.value });
}

function runSequence(): void {
  run.startSensitivity(scenario.snapshot, { kind: "sequence", deviceId: deviceId.value });
}

function runEp(): void {
  run.startSensitivity(scenario.snapshot, { kind: "ep", deviceId: deviceId.value });
}

function runBatch(): void {
  run.startSensitivity(scenario.snapshot, { kind: "batch", deviceId: deviceId.value });
}

function solveBatchTarget(): void {
  batchSolution.value = solveMaxBatchForTpot({
    scene: scenario.snapshot,
    deviceId: deviceId.value,
    targetTpotMs: tpotTargetMs.value,
    maxBatch: 256,
  });
  if (!batchSolution.value) {
    ui.toast("给定 TPOT 下没有可行 batch");
  }
}

function runPrecision(): void {
  run.startSensitivity(scenario.snapshot, { kind: "precision", deviceId: deviceId.value });
}

function precisionFormat(value: number): string {
  const row = rows.value.find((item) => item.metric === "precision" && item.x === value);
  return row?.label ?? String(value);
}

const specSeries = computed<PlotSeries[]>(() => {
  if (specPoints.value.length === 0) return [];
  const all = specPoints.value
    .filter((point) => point.userTps !== null && point.perGpuTps !== null)
    .map((point) => ({
      x: point.userTps!,
      y: point.perGpuTps!,
      label: `batch ${point.batch} · E=${point.tokensPerStep.toFixed(2)} tok/step\nTPOT ${fmtMs(point.candidate.tpotS, 2)} · ${fmtTps(point.perGpuTps)}/卡 · ${point.candidate.status}`,
    }));
  const front = specFrontier.value
    .filter((point) => point.userTps !== null && point.perGpuTps !== null)
    .map((point) => ({
      x: point.userTps!,
      y: point.perGpuTps!,
      label: `前沿 · batch ${point.batch} · E=${point.tokensPerStep.toFixed(2)} tok/step\nTPOT ${fmtMs(point.candidate.tpotS, 2)} · ${fmtTps(point.perGpuTps)}/卡`,
    }));
  return [
    { id: "spec-all", label: "全部可行点", color: "#7b8ba3", kind: "scatter", points: all },
    { id: "spec-front", label: "Pareto 前沿", color: "#365ee9", kind: "scatter", points: front },
  ];
});

const specTableRows = computed(() => {
  const frontierIds = new Set(specFrontier.value.map((point) => point.candidate.id));
  return specPoints.value.map((point) => ({
    __id: point.candidate.id,
    batch: point.batch,
    k: point.draftSteps,
    p: point.acceptance,
    tokensPerStep: point.tokensPerStep,
    tpot: point.candidate.tpotS,
    userTps: point.userTps,
    perGpuTps: point.perGpuTps,
    status: point.candidate.status,
    frontier: frontierIds.has(point.candidate.id) ? "是" : "",
    peak: point.candidate.peakBytes,
  }));
});

const specColumns: Column[] = [
  { key: "batch", label: "Batch", align: "right" },
  { key: "k", label: "k", align: "right" },
  { key: "p", label: "p", align: "right" },
  { key: "tokensPerStep", label: "tok/step", align: "right", format: (row) => fmtNumber(row.tokensPerStep as number, 2) },
  { key: "tpot", label: "TPOT", align: "right", format: (row) => fmtMs(row.tpot as number | null, 2) },
  { key: "userTps", label: "单用户 tok/s", align: "right", format: (row) => fmtTps(row.userTps as number | null) },
  { key: "perGpuTps", label: "每卡 tok/s", align: "right", format: (row) => fmtTps(row.perGpuTps as number | null) },
  { key: "frontier", label: "前沿" },
  { key: "status", label: "状态" },
  { key: "peak", label: "显存", align: "right", format: (row) => fmtBytes(row.peak as number | null) },
];

function runSpeculative(): void {
  const points = speculativeSweep(scenario.snapshot, {
    deviceId: deviceId.value,
    draftSteps: specK.value,
    acceptance: specP.value,
  });
  specPoints.value = points;
  specFrontier.value = speculativeFrontier(points);
  if (points.length === 0) ui.toast("当前模型没有可用投机点");
}

function solveSpecBatch(): void {
  const scene = {
    ...scenario.snapshot,
    runtime: {
      ...scenario.snapshot.runtime,
      includeMtp: true,
      draftSteps: specK.value,
      draftAcceptance: specP.value,
    },
  };
  specSolution.value = solveMaxBatchForTpot({
    scene,
    deviceId: deviceId.value,
    targetTpotMs: specTargetTpotMs.value,
    maxBatch: 256,
  });
  if (!specSolution.value) ui.toast("给定 TPOT 下没有可行投机 batch");
}

function runTab(): void {
  if (tab.value === "hardware") runHardware();
  else if (tab.value === "sequence") runSequence();
  else if (tab.value === "ep") runEp();
  else if (tab.value === "batch") runBatch();
  else if (tab.value === "precision") runPrecision();
  else if (tab.value === "speculative") runSpeculative();
  else ui.toast("EPLB 为静态负载表，不进入引擎搜索");
}

</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>敏感性扫描</h1>
        <div class="sub">
          基线 {{ run.selectedCandidate ? run.selectedCandidate.id : "未选择" }} · 每条曲线独立任务 · 结果保留部分完成
        </div>
      </div>
      <div class="page-actions">
        <select v-model="deviceId" aria-label="设备" @change="deviceTouched = true">
          <option v-for="device in scenario.devices" :key="device.id" :value="device.id">{{ device.name }}</option>
        </select>
        <select v-model="effPhase" aria-label="效率阶段">
          <option value="P">效率 Prefill</option>
          <option value="D">效率 Decode</option>
        </select>
        <button class="primary" :disabled="run.status === 'running' || run.status === 'partial'" @click="runTab">运行当前页签</button>
        <button :disabled="run.status !== 'running' && run.status !== 'partial'" @click="run.cancel()">取消</button>
      </div>
    </div>

    <div class="tabs" style="margin-bottom: 16px">
      <button :class="{ on: tab === 'hardware' }" @click="tab = 'hardware'">硬件规格</button>
      <button :class="{ on: tab === 'sequence' }" @click="tab = 'sequence'">序列长度</button>
      <button :class="{ on: tab === 'ep' }" @click="tab = 'ep'">EP 规模</button>
      <button :class="{ on: tab === 'batch' }" @click="tab = 'batch'">Batch</button>
      <button v-if="showPrecisionTab" :class="{ on: tab === 'precision' }" @click="tab = 'precision'">精度</button>
      <button :class="{ on: tab === 'speculative' }" @click="tab = 'speculative'">投机 Pareto</button>
      <button :class="{ on: tab === 'eplb' }" @click="tab = 'eplb'">EPLB</button>
    </div>

    <div v-if="tab === 'ep'" class="notice" style="margin-bottom: 16px">
      EP 必须整除 TP×DP = {{ scenario.snapshot.parallel.tp * scenario.snapshot.parallel.dp }}；非法项保留在拒绝表中，不会进入前沿。
    </div>
    <div v-if="tab === 'batch'" class="card" style="margin-bottom: 16px">
      <div class="card-head">
        <div>
          <h2>TPOT 约束反解 batch</h2>
          <div class="sub">固定当前场景并行策略，按 1→256 的 2 次幂阶梯找满足 TPOT 目标的最大 batch</div>
        </div>
        <button class="primary small" @click="solveBatchTarget">求解</button>
      </div>
      <div class="form-grid">
        <label class="field">
          TPOT 目标（ms）
          <input v-model.number="tpotTargetMs" type="number" min="0.1" step="1" />
        </label>
      </div>
      <div v-if="batchSolution" class="notice" style="margin-top: 10px">
        <b>最大可行 batch：{{ batchSolution.batch }}</b> ·
        TPOT {{ (batchSolution.candidate.tpotS! * 1000).toFixed(2) }} ms ·
        卡数 {{ batchSolution.candidate.cards }} ·
        状态 {{ batchSolution.candidate.status }} ·
        MFU {{ batchSolution.candidate.decodeMfu === null ? "—" : fmtPct(batchSolution.candidate.decodeMfu) }} ·
        MBU {{ batchSolution.candidate.decodeMbu === null ? "—" : fmtPct(batchSolution.candidate.decodeMbu) }} ·
        MCU {{ batchSolution.candidate.decodeMcu === null ? "—" : fmtPct(batchSolution.candidate.decodeMcu) }}
        <span class="sub">（评估 {{ batchSolution.evaluated }} 个 batch 点）</span>
      </div>
      <div v-else class="sub" style="margin-top: 10px">输入 TPOT 目标后点“求解”；结果只改变 batch，不改变场景并行。</div>
    </div>
    <div v-if="run.status === 'running' || run.status === 'partial'" class="notice" style="margin-bottom: 16px">
      扫描中：已收到 {{ rows.length }} 个点；取消后保留已完成点。
    </div>
    <div v-if="run.error" class="notice warn" style="margin-bottom: 16px">{{ run.error.code }} · {{ run.error.message }}</div>

    <template v-if="tab === 'speculative'">
      <div class="card" style="margin-bottom: 16px">
        <div class="card-head">
          <div>
            <h2>投机解码 Pareto 与 TPOT 约束</h2>
            <div class="sub">
              链式接受 E = 1 + p + ... + p^k；目标模型按 k+1 个验证位置缩放，MTP 每 pass 一次、DSpark 每 block 一轮。
              当前模型：{{ model?.name ?? "—" }}，MTP/DSpark 层数：{{ model?.mtpLayers ?? 0 }}
            </div>
          </div>
          <button class="primary small" @click="runSpeculative">扫描</button>
        </div>
        <div class="form-grid">
          <label class="field">
            草稿 tokens k
            <input v-model.number="specK" type="number" min="1" step="1" />
          </label>
          <label class="field">
            接受率 p（0–1）
            <input v-model.number="specP" type="number" min="0" max="1" step="0.05" />
          </label>
          <label class="field">
            TPOT 目标（ms）
            <input v-model.number="specTargetTpotMs" type="number" min="0.1" step="1" />
          </label>
          <div class="field">
            <span>&nbsp;</span>
            <button class="primary small" @click="solveSpecBatch">约束反解最大 batch</button>
          </div>
        </div>
        <div v-if="specSolution" class="notice" style="margin-top: 10px">
          <b>最大可行 batch：{{ specSolution.batch }}</b> ·
          TPOT {{ fmtMs(specSolution.candidate.tpotS, 2) }} ·
          状态 {{ specSolution.candidate.status }} ·
          每卡输出 {{ fmtTps(specSolution.candidate.outputTps === null ? null : specSolution.candidate.outputTps / Math.max(1, specSolution.candidate.cards)) }}
          <span class="sub">（评估 {{ specSolution.evaluated }} 个 batch 点）</span>
        </div>
      </div>
      <div class="grid charts" style="margin-bottom: 16px">
        <ChartFrame
          title="投机 Pareto 前沿"
          subtitle="x=单用户 tok/s，y=每卡输出 tok/s；每个点一个 batch"
          filename="speculative-pareto"
        >
          <SvgPlot
            v-if="specSeries.some((series) => series.points.length)"
            :series="specSeries"
            x-label="单用户 tok/s"
            y-label="每卡输出 tok/s"
          />
          <div v-else class="chart-empty">设置 k / p 后点击“扫描”</div>
        </ChartFrame>
      </div>
      <CostTable
        title="投机扫描点"
        :columns="specColumns"
        :rows="specTableRows"
        row-key="__id"
        filename="speculative-sweep"
      />
    </template>

    <template v-else-if="tab !== 'eplb'">
      <div class="grid charts">
        <ChartFrame title="TTFT 随扫描变化" :subtitle="xSubtitle" filename="sensitivity-ttft">
          <SvgPlot
            v-if="ttftSeries.some((series) => series.points.length)"
            :series="ttftSeries"
            :x-label="xLabel"
            y-label="TTFT p99 (ms)"
            :x-log="tab === 'sequence'"
            :x-format="tab === 'precision' ? precisionFormat : undefined"
          />
          <div v-else class="chart-empty">运行当前页签后显示</div>
        </ChartFrame>
        <ChartFrame title="每卡输出随扫描变化" :subtitle="xSubtitle" filename="sensitivity-output">
          <SvgPlot
            v-if="throughputSeries.some((series) => series.points.length)"
            :series="throughputSeries"
            :x-label="xLabel"
            y-label="output tok/s/卡"
            :x-log="tab === 'sequence'"
            :x-format="tab === 'precision' ? precisionFormat : undefined"
          />
          <div v-else class="chart-empty">运行当前页签后显示</div>
        </ChartFrame>
        <ChartFrame
          v-if="tab !== 'hardware'"
          :title="`${effPhase === 'P' ? 'Prefill' : 'Decode'} MFU / MBU / MCU / CBU 随扫描变化`"
          :subtitle="`${xSubtitle} · 账内效率`"
          filename="sensitivity-efficiency"
        >
          <SvgPlot
            v-if="efficiencySeries.some((series) => series.points.length)"
            :series="efficiencySeries"
            :x-label="xLabel"
            y-label="MFU / MBU / MCU / CBU"
            :x-log="tab === 'sequence'"
            :x-format="tab === 'precision' ? precisionFormat : undefined"
            :y-format="efficiencyFormat"
          />
          <div v-else class="chart-empty">运行当前页签后显示</div>
        </ChartFrame>
      </div>

      <CostTable
        title="扫描点"
        :columns="sensitivityColumns"
        :rows="sensitivityTableRows"
        row-key="__id"
        filename="sensitivity"
      />
    </template>

    <template v-else>
      <div class="card" style="margin-bottom: 16px">
        <div class="card-head">
          <h2>EPLB 是什么</h2>
          <span class="tag muted">静态负载估算</span>
        </div>
        <div class="stack">
          <div>
            <b>EPLB = Expert Parallel Load Balancer（专家并行负载均衡器）。</b>
            MoE 每个 token 只路由到 top-K 个专家；路由不均时，热专家排队或丢 token，冷专家闲置。
            EPLB 通过复制热专家、重排专家到不同 rank、调整专家容量，让各 rank 的负载更均衡。
          </div>
          <div class="sub">
            这张表不是 EPLB 调度算法本身，而是容量/偏斜敏感性：
            固定 tokens、专家数、top-K，扫描“容量因子 × 合成偏斜”，估算容量、丢弃率、不均衡和额外副本显存。
          </div>
          <div class="grid">
            <div><b>容量因子</b><div class="sub">每个专家可接收 token 上限相对平均负载的倍数。越大越少丢，但显存/通信开销更高。</div></div>
            <div><b>偏斜</b><div class="sub">合成负载不均程度；0 表示完全均匀，越高热专家越热。</div></div>
            <div><b>丢弃率</b><div class="sub">超出专家容量的 token 比例；是容量溢出，不是模型精度损失。</div></div>
            <div><b>额外副本</b><div class="sub">为热专家增加副本所需的专家权重显存。</div></div>
          </div>
          <div class="notice">
            读表顺序：先看偏斜和容量因子，再看丢弃率与不均衡，最后看额外副本显存。
            当前结果不进入引擎搜索，也不推断精度变化。
          </div>
        </div>
      </div>
      <div class="card" style="margin-bottom: 16px">
        <div class="form-grid">
          <label class="field">
            基础容量因子
            <input v-model.number="capacityFactor" type="number" min="0.1" step="0.05" />
          </label>
          <label class="field">
            基础偏斜
            <input v-model.number="skew" type="range" min="0" max="0.95" step="0.05" />
          </label>
          <div class="field full">
            <small>
              EPLB 表按 {{ model?.experts ?? "—" }} 专家、top-{{ model?.topK ?? "—" }}、{{ expertWeightBytes ? fmtBytes(expertWeightBytes) : "—" }}/专家权重估算。
              只报告负载与性能影响，不推断精度损失。
            </small>
          </div>
        </div>
      </div>
      <div class="grid charts" style="margin-bottom: 16px">
        <ChartFrame
          title="丢弃率 vs 容量因子"
          subtitle="每条线一个偏斜；x=容量因子，y=丢弃率"
          filename="eplb-drop"
        >
          <SvgPlot
            v-if="eplbDropSeries.some((series) => series.points.length)"
            :series="eplbDropSeries"
            x-label="容量因子"
            y-label="丢弃率 (%)"
          />
          <div v-else class="chart-empty">当前模型不是 MoE</div>
        </ChartFrame>
        <div class="card">
          <div class="card-head">
            <div>
              <h2>专家负载分布</h2>
              <div class="sub">当前偏斜 {{ skew }}、容量因子 {{ capacityFactor }}；每根柱=一个专家</div>
            </div>
            <span v-if="eplbLoadView" class="tag warn">超容 {{ eplbLoadView.overloaded }}</span>
          </div>
          <template v-if="eplbLoadView">
            <div class="legend" style="margin-bottom: 8px">
              <span class="tag">专家 {{ eplbLoadView.expertCount }}</span>
              <span class="tag">tokens {{ eplbLoadView.tokens }}</span>
              <span class="tag">容量/专家 {{ fmtNumber(eplbLoadView.capacity) }}</span>
              <span class="sub">均值 {{ fmtNumber(eplbLoadView.mean) }} · 最高 {{ fmtNumber(eplbLoadView.maxLoad) }}</span>
            </div>
            <div class="eplb-load-chart">
              <div class="eplb-capacity" :style="{ bottom: `${eplbLoadView.capacityPercent}%` }">
                <span>容量线 {{ fmtNumber(eplbLoadView.capacity) }}</span>
              </div>
              <div
                v-for="bar in eplbLoadView.bars"
                :key="bar.index"
                class="eplb-bar"
                :class="{ over: bar.overload }"
                :style="{ height: `${bar.height}%` }"
                :title="`E${bar.index} · load ${fmtNumber(bar.load)}${bar.overload ? ' · 超容量' : ''}`"
              ></div>
            </div>
            <div class="sub" style="margin-top: 8px">
              蓝色=容量内，红色=超容量；虚线为容量线。专家越多，可横向滚动查看。
            </div>
          </template>
          <div v-else class="empty">仅 MoE 模型显示专家级负载分布。</div>
        </div>
      </div>
      <CostTable
        title="EPLB 负载与丢弃"
        :columns="eplbColumns"
        :rows="eplbTableRows"
        filename="eplb"
      />
      <div class="notice" style="margin-top: 16px">
        上图仅覆盖容量因子与偏斜；热专家副本分配、重排通信与最慢 rank 需在算子/调度层接入。当前不把 EPLB 结果伪装成引擎搜索结论。
      </div>
    </template>
  </div>
</template>

<style scoped>
.eplb-load-chart {
  position: relative;
  display: flex;
  align-items: flex-end;
  gap: 1px;
  height: 180px;
  overflow-x: auto;
  padding: 0 4px;
  border-bottom: 1px solid var(--line);
  background: linear-gradient(to top, color-mix(in srgb, var(--panel) 88%, var(--line)) 0 1px, transparent 1px);
}
.eplb-bar {
  flex: 0 0 3px;
  min-width: 3px;
  border-radius: 1px 1px 0 0;
  background: #365ee9;
}
.eplb-bar.over {
  background: #d9534f;
}
.eplb-capacity {
  position: absolute;
  left: 0;
  right: 0;
  border-top: 1px dashed #f0a044;
  pointer-events: none;
  z-index: 1;
}
.eplb-capacity span {
  position: absolute;
  right: 4px;
  top: -16px;
  padding: 0 3px;
  font-size: 11px;
  color: var(--muted);
  background: var(--panel);
}
</style>
