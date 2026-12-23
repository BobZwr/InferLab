<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { paretoFrontier } from "../search/frontier";
import ChartFrame from "../components/ChartFrame.vue";
import SvgPlot, { type PlotPoint, type PlotSeries } from "../components/SvgPlot.vue";
import CostTable, { type Column } from "../components/CostTable.vue";
import ScanFactorsDialog from "../components/ScanFactorsDialog.vue";
import MemoryModuleChart from "../components/MemoryModuleChart.vue";
import { buildMemoryModuleRows } from "../core/memoryModules";
import type { ScanGrid } from "../core/engine";
import { getModel, getTopology } from "../catalog";
import { deviceColor, fmtBytes, fmtMs, fmtNumber, fmtPct, fmtTps, statusClass, statusLabel } from "../ui/format";
import { shortDeviceName } from "../ui/deviceNames";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();

const devices = computed(() => scenario.snapshot.devices);
const selected = computed(() => run.selectedCandidate);
const memoryModules = computed(() =>
  selected.value && modelSpec.value ? buildMemoryModuleRows(selected.value, modelSpec.value) : [],
);
const topology = computed(() => getTopology(scenario.snapshot.topologyId));
const modelSpec = computed(() => getModel(scenario.snapshot.modelId));
const scanOpen = ref(false);
const statusFilter = ref<"all" | "OK" | "SLO_FAIL" | "OOM">("all");
const sortBy = ref<"default" | "qps" | "ttft" | "output" | "peak">("default");
const scanMax = ref(400);
const scanGrid = ref<ScanGrid>({});

function divisors(value: number): number[] {
  const list: number[] = [];
  for (let i = 1; i <= value; i++) if (value % i === 0) list.push(i);
  return list;
}

const tpOptions = computed(() => divisors(modelSpec.value?.qHeads ?? 8).filter((tp) => tp <= 8));
const ppOptions = computed(() =>
  Array.from({ length: Math.min(8, modelSpec.value?.numLayers ?? 1) }, (_, index) => index + 1),
);
const dpOptions = [1, 2, 4, 8];
const pcpOptions = [1, 2, 4];
const dcpOptions = [1, 2, 4];
const epOptions = computed(() =>
  modelSpec.value?.ffn === "moe"
    ? [1, 2, 4, 8, 16, 32, 64].filter((ep) => ep <= Math.max(1, modelSpec.value?.experts ?? 1))
    : [1],
);
const batchOptions = [1, 2, 4, 8, 16, 32, 64];

function defaultGrid(): ScanGrid {
  return {
    tp: tpOptions.value,
    pp: ppOptions.value.filter((pp) => pp <= 2),
    dp: [1, 2, 4],
    pcp: [1],
    dcp: [1],
    ep:
      modelSpec.value?.ffn === "moe"
        ? [...new Set([...epOptions.value.filter((ep) => ep <= 8), scenario.snapshot.parallel.ep])].sort(
            (a, b) => a - b,
          )
        : [1],
    batch: [1, 2, 4, 8, 16],
  };
}

function openScanFactors(): void {
  if (!scanGrid.value.tp?.length) scanGrid.value = defaultGrid();
  scanOpen.value = true;
}

function applyScan(grid: ScanGrid, maxCandidates: number): void {
  scanGrid.value = grid;
  scanMax.value = maxCandidates;
  run.startScan(scenario.snapshot, maxCandidates, grid);
  scanOpen.value = false;
}

onMounted(() => {
  if (ui.visibleDevices.length === 0) ui.initDevices(devices.value);
});

watch(
  () => scenario.snapshot.modelId,
  () => {
    scanGrid.value = {};
  },
);

const frontierP = computed(() =>
  paretoFrontier(run.candidates, "P", {
    visibleDevices: ui.visibleDeviceSet,
    sloOnly: ui.sloOnly,
  }),
);
const frontierD = computed(() =>
  paretoFrontier(run.candidates, "D", {
    visibleDevices: ui.visibleDeviceSet,
    sloOnly: ui.sloOnly,
  }),
);
const frontierPIds = computed(() => new Set(frontierP.value.map((candidate) => candidate.id)));
const frontierDIds = computed(() => new Set(frontierD.value.map((candidate) => candidate.id)));

function pointLabel(candidateId: string, x: number, y: number, xUnit: string, yUnit: string): string {
  const candidate = run.candidates.find((item) => item.id === candidateId);
  if (!candidate) return candidateId;
  return `${shortDeviceName(candidate.deviceId)} · TP${candidate.plan.parallel.tp}/PP${candidate.plan.parallel.pp}/DP${candidate.plan.parallel.dp}/EP${candidate.plan.parallel.ep}\nBatch ${candidate.plan.batchPerReplica} · ${candidate.cards} 卡\n${x.toFixed(1)} ${xUnit} · ${y.toFixed(1)} ${yUnit}\n${statusLabel(candidate.status)}`;
}

const pSeries = computed<PlotSeries[]>(() => {
  const series: PlotSeries[] = [];
  for (const deviceId of devices.value) {
    if (!ui.visibleDevices.includes(deviceId)) continue;
    const points: PlotPoint[] = [];
    for (const candidate of run.candidates) {
      if (candidate.deviceId !== deviceId) continue;
      if (candidate.status === "OOM" || candidate.status === "INVALID" || candidate.status === "UNSUPPORTED" || candidate.status === "UNKNOWN") continue;
      if (candidate.ttftS === null || candidate.promptTps === null) continue;
      const x = candidate.ttftS * 1000;
      const y = candidate.promptTps / Math.max(1, candidate.cards);
      points.push({
        id: candidate.id,
        x,
        y,
        label: pointLabel(candidate.id, x, y, "ms", "tok/s/卡"),
        selected: candidate.id === run.selectedCandidateId,
        opacity: frontierPIds.value.has(candidate.id) ? 1 : 0.35,
      });
    }
    series.push({
      id: `p-${deviceId}`,
      label: shortDeviceName(deviceId),
      color: deviceColor(deviceId, devices.value),
      kind: "scatter",
      points,
    });
  }
  series.push({
    id: "p-frontier",
    label: "全局前沿",
    color: "#7b8ba3",
    kind: "dashed",
    points: frontierP.value
      .filter((candidate) => candidate.ttftS !== null && candidate.promptTps !== null)
      .map((candidate) => ({
        id: candidate.id,
        x: (candidate.ttftS ?? 0) * 1000,
        y: (candidate.promptTps ?? 0) / Math.max(1, candidate.cards),
        label: `前沿 · ${shortDeviceName(candidate.deviceId)}`,
      })),
  });
  return series;
});

const dSeries = computed<PlotSeries[]>(() => {
  const series: PlotSeries[] = [];
  for (const deviceId of devices.value) {
    if (!ui.visibleDevices.includes(deviceId)) continue;
    const points: PlotPoint[] = [];
    for (const candidate of run.candidates) {
      if (candidate.deviceId !== deviceId) continue;
      if (candidate.status === "OOM" || candidate.status === "INVALID" || candidate.status === "UNSUPPORTED" || candidate.status === "UNKNOWN") continue;
      if (candidate.tpotS === null || candidate.tpotS <= 0 || candidate.outputTps === null) continue;
      const x = 1 / candidate.tpotS;
      const y = candidate.outputTps / Math.max(1, candidate.cards);
      points.push({
        id: candidate.id,
        x,
        y,
        label: pointLabel(candidate.id, x, y, "tok/s", "tok/s/卡"),
        selected: candidate.id === run.selectedCandidateId,
        opacity: frontierDIds.value.has(candidate.id) ? 1 : 0.35,
      });
    }
    series.push({
      id: `d-${deviceId}`,
      label: shortDeviceName(deviceId),
      color: deviceColor(deviceId, devices.value),
      kind: "scatter",
      points,
    });
  }
  series.push({
    id: "d-frontier",
    label: "全局前沿",
    color: "#7b8ba3",
    kind: "dashed",
    points: frontierD.value
      .filter((candidate) => candidate.tpotS !== null && candidate.outputTps !== null)
      .map((candidate) => ({
        id: candidate.id,
        x: 1 / Math.max(1e-12, candidate.tpotS ?? 0),
        y: (candidate.outputTps ?? 0) / Math.max(1, candidate.cards),
        label: `前沿 · ${shortDeviceName(candidate.deviceId)}`,
      })),
  });
  return series;
});

function selectPoint(point: PlotPoint): void {
  if (point.id) run.selectCandidate(point.id);
}

const boundOrder = ["compute", "hbm", "l2", "network", "fixed"] as const;
const boundLabels: Record<string, string> = {
  compute: "计算",
  hbm: "HBM",
  l2: "L2",
  network: "通信",
  fixed: "固定开销",
  host: "主机",
};
const boundColors: Record<string, string> = {
  compute: "#365ee9",
  hbm: "#06a390",
  l2: "#965ed9",
  network: "#f0a044",
  fixed: "#8494aa",
  host: "#cd5a87",
};
const bounds = computed(() => {
  const totals: Record<string, number> = {};
  for (const op of selected.value?.opCosts ?? []) {
    totals[op.bound] = (totals[op.bound] ?? 0) + op.durationS;
  }
  const total = Object.values(totals).reduce((sum, value) => sum + value, 0);
  return boundOrder
    .map((key) => ({
      key,
      label: boundLabels[key] ?? key,
      color: boundColors[key] ?? "#8494aa",
      value: totals[key] ?? 0,
      percent: total > 0 ? ((totals[key] ?? 0) / total) * 100 : 0,
    }))
    .filter((item) => item.value > 0);
});

const kpis = computed(() => {
  const candidate = selected.value;
  if (!candidate) return [];
  const cards = Math.max(1, candidate.cards);
  return [
    {
      label: "每卡输出",
      value: candidate.outputTps === null ? "—" : fmtTps(candidate.outputTps / cards),
      unit: "tok/s/卡",
      foot: `总 ${fmtTps(candidate.outputTps)} tok/s · ${candidate.bottleneck ?? "—"}`,
      tag: "",
    },
    {
      label: "TTFT p99",
      value: candidate.ttftS === null ? "—" : fmtMs(candidate.ttftS, 0),
      unit: "",
      foot:
        candidate.serviceTtftS !== null
          ? `服务 ${fmtMs(candidate.serviceTtftS)} + 排队 ${candidate.queueWaitS === null ? "—" : fmtMs(candidate.queueWaitS)}`
          : "队列不稳定，p99 不可定义",
      tag: candidate.ttftS !== null && scenario.snapshot.slo.ttftP99Ms !== null && candidate.ttftS * 1000 > scenario.snapshot.slo.ttftP99Ms ? "超门限" : "门限内",
      tone:
        candidate.ttftS !== null && scenario.snapshot.slo.ttftP99Ms !== null && candidate.ttftS * 1000 > scenario.snapshot.slo.ttftP99Ms
          ? "warn"
          : "ok",
    },
    {
      label: "TPOT",
      value: candidate.tpotS === null ? "—" : fmtMs(candidate.tpotS, 2),
      unit: "",
      foot: `单用户 ${fmtTps(candidate.singleUserTps)} tok/s · ITL ${fmtMs(candidate.itlS, 2)}`,
      tag: "",
    },
    {
      label: "峰值显存",
      value: candidate.peakBytes === null ? "—" : fmtBytes(candidate.peakBytes),
      unit: "",
      foot: candidate.peakBreakdown
        ? `权重 ${fmtBytes(candidate.peakBreakdown.weightsBytes)}${candidate.peakBreakdown.hostWeightBytes > 0 ? ` + Host 表 ${fmtBytes(candidate.peakBreakdown.hostWeightBytes)}` : ""} · KV ${fmtBytes(candidate.peakBreakdown.kvBytes)} · ${candidate.peakBreakdown.peakPhase}`
        : "—",
      tag:
        candidate.status === "OOM"
          ? "OOM"
          : candidate.peakBreakdown &&
              candidate.peakBreakdown.totalBytes > candidate.peakBreakdown.capacityBytes
            ? "运行缓冲超限"
            : "可容纳",
      tone:
        candidate.status === "OOM"
          ? "bad"
          : candidate.peakBreakdown &&
              candidate.peakBreakdown.totalBytes > candidate.peakBreakdown.capacityBytes
            ? "warn"
            : "ok",
    },
    {
      label: "MFU / MBU · P",
      value:
        candidate.prefillMfu === null && candidate.prefillMbu === null
          ? "—"
          : `${fmtPct(candidate.prefillMfu)} / ${fmtPct(candidate.prefillMbu)}`,
      unit: "",
      foot: `D ${fmtPct(candidate.decodeMfu)} / ${fmtPct(candidate.decodeMbu)}`,
      tag: "账内",
      tone: "ok",
    },
  ];
});

const decodeFlopsMix = computed(() => {
  const breakdown = selected.value?.decodeFlopsBreakdown;
  if (!breakdown || breakdown.total <= 0) return "";
  const pct = (value: number) => `${((value / breakdown.total) * 100).toFixed(0)}%`;
  return `Attention ${pct(breakdown.attention)} · MoE ${pct(breakdown.moe)} · FFN ${pct(breakdown.ffn)} · Head ${pct(breakdown.head)} · Other ${pct(breakdown.other)}`;
});

const topologyRanks = computed(() => {
  if (!selected.value || !topology.value) return [];
  const world = selected.value.plan.usedCards;
  const limit = Math.min(world, 64);
  return Array.from({ length: limit }, (_, index) => ({
    rank: index,
    domain: Math.floor(index / topology.value!.cardsPerDomain),
    tp: index % selected.value!.plan.parallel.tp,
  }));
});

const candidateRows = computed(() => {
  const filtered = run.candidates.filter(
    (candidate) => statusFilter.value === "all" || candidate.status === statusFilter.value,
  );
  const rows = [...filtered];
  if (sortBy.value === "default")
    rows.sort(
      (a, b) =>
        Number(b.id === run.selectedCandidateId) - Number(a.id === run.selectedCandidateId) ||
        Number(b.status === "OK") - Number(a.status === "OK"),
    );
  else if (sortBy.value === "qps") rows.sort((a, b) => (b.qps ?? 0) - (a.qps ?? 0));
  else if (sortBy.value === "ttft") rows.sort((a, b) => (a.ttftS ?? Infinity) - (b.ttftS ?? Infinity));
  else if (sortBy.value === "output")
    rows.sort((a, b) => (b.outputTps ?? 0) / Math.max(1, b.cards) - (a.outputTps ?? 0) / Math.max(1, a.cards));
  else if (sortBy.value === "peak") rows.sort((a, b) => (a.peakBytes ?? Infinity) - (b.peakBytes ?? Infinity));
  return rows.map((candidate) => ({
    __id: candidate.id,
    __selected: candidate.id === run.selectedCandidateId,
    device: shortDeviceName(candidate.deviceId),
    plan: `TP${candidate.plan.parallel.tp}/PP${candidate.plan.parallel.pp}/DP${candidate.plan.parallel.dp}/EP${candidate.plan.parallel.ep}`,
    batch: candidate.plan.batchPerReplica,
    cards: candidate.cards,
    ttft: candidate.ttftS,
    tpot: candidate.tpotS,
    prompt: candidate.promptTps === null ? null : candidate.promptTps / Math.max(1, candidate.cards),
    output: candidate.outputTps === null ? null : candidate.outputTps / Math.max(1, candidate.cards),
    efficiency: `P ${fmtPct(candidate.prefillMfu)} / ${fmtPct(candidate.prefillMbu)} / ${fmtPct(candidate.prefillMcu)} / ${fmtPct(candidate.prefillCbu)}`,
    efficiencyD: `D ${fmtPct(candidate.decodeMfu)} / ${fmtPct(candidate.decodeMbu)} / ${fmtPct(candidate.decodeMcu)} / ${fmtPct(candidate.decodeCbu)}`,
    peak: candidate.peakBytes,
    status: candidate.status,
    reasons: candidate.reasons.map((item) => item.code).join(", "),
  }));
});

const candidateColumns: Column[] = [
  { key: "device", label: "设备" },
  { key: "plan", label: "TP/PP/DP/EP" },
  { key: "batch", label: "Batch", align: "right" },
  { key: "cards", label: "卡数", align: "right" },
  { key: "ttft", label: "TTFT p99", align: "right", format: (row) => fmtMs(row.ttft as number | null, 0) },
  { key: "tpot", label: "TPOT", align: "right", format: (row) => fmtMs(row.tpot as number | null, 2) },
  { key: "prompt", label: "输入/卡", align: "right", format: (row) => fmtTps(row.prompt as number | null) },
  { key: "output", label: "输出/卡", align: "right", format: (row) => fmtTps(row.output as number | null) },
  { key: "efficiency", label: "MFU/MBU/MCU/CBU(P)" },
  { key: "efficiencyD", label: "MFU/MBU/MCU/CBU(D)" },
  { key: "peak", label: "峰值显存", align: "right", format: (row) => fmtBytes(row.peak as number | null) },
  { key: "status", label: "状态", format: (row) => statusLabel(String(row.status)) },
  { key: "reasons", label: "拒绝/告警" },
];

const rejectedRows = computed(() =>
  run.rejected.map((item) => ({
    code: item.code,
    count: item.count,
    path: item.examplePath,
    detail: item.detail,
  })),
);

const rejectedColumns: Column[] = [
  { key: "code", label: "错误码" },
  { key: "count", label: "次数", align: "right" },
  { key: "path", label: "定位" },
  { key: "detail", label: "说明" },
];

function selectRow(row: Record<string, unknown>): void {
  const id = row.__id;
  if (typeof id === "string") run.selectCandidate(id);
}

function runScan(): void {
  run.startScan(scenario.snapshot, scanMax.value, scanGrid.value);
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>总览与帕累托</h1>
        <div class="sub">
          {{ scenario.snapshot.devices.map(shortDeviceName).join(" / ") }} · {{ scenario.snapshot.mode === "theory" ? "理论" : "预期" }} ·
          候选 {{ run.candidates.length }} · 覆盖率 {{ run.coverage?.attempted ?? 0 }}/{{ run.coverage?.considered ?? 0 }}
          <span v-if="run.coverage?.truncated">（已截断）</span>
        </div>
      </div>
      <div class="page-actions">
        <button :disabled="run.status === 'running' || run.status === 'partial'" @click="openScanFactors">
          搜索因素
        </button>
        <button class="primary" :disabled="run.status === 'running' || run.status === 'partial'" @click="runScan">
          重新搜索
        </button>
      </div>
    </div>

    <div class="card tight filter-bar">
      <div class="legend">
        <button
          v-for="device in devices"
          :key="device"
          :class="{ off: !ui.visibleDevices.includes(device) }"
          @click="ui.toggleDevice(device)"
        >
          <span class="dot" :style="{ background: deviceColor(device, devices) }"></span> <span :title="device">{{ shortDeviceName(device) }}</span>
        </button>
      </div>
      <label class="row" style="font-size: 12px; color: var(--muted)">
        <input v-model="ui.sloOnly" type="checkbox" /> 仅满足 SLO
      </label>
      <label class="row" style="font-size: 12px; color: var(--muted)">
        表格状态
        <select v-model="statusFilter">
          <option value="all">全部</option>
          <option value="OK">可行</option>
          <option value="SLO_FAIL">SLO 未达</option>
          <option value="OOM">OOM</option>
        </select>
      </label>
      <label class="row" style="font-size: 12px; color: var(--muted)">
        排序
        <select v-model="sortBy">
          <option value="default">默认</option>
          <option value="qps">QPS ↓</option>
          <option value="ttft">TTFT ↑</option>
          <option value="output">输出/卡 ↓</option>
          <option value="peak">显存 ↑</option>
        </select>
      </label>
      <span v-if="selected" class="tag" :class="statusClass(selected.status)">SLO {{ statusLabel(selected.status) }}</span>
      <span v-if="selected" class="sub">利用率 {{ selected.utilization === null ? "—" : fmtPct(selected.utilization) }}</span>
      <span class="spacer"></span>
      <span class="tag muted" :title="run.coverage?.grid ?? ''">网格 {{ run.coverage?.attempted ?? 0 }} / {{ run.coverage?.considered ?? 0 }}</span>
    </div>

    <div v-if="run.error" class="notice warn" style="margin-bottom: 16px">
      <b>{{ run.error.code }}</b> · {{ run.error.path }} · {{ run.error.message }}
    </div>
    <div v-if="run.status === 'running' || run.status === 'partial'" class="notice" style="margin-bottom: 16px">
      搜索中：已收到 {{ run.candidates.length }} 个候选；未完成的前沿会继续累积。
    </div>
    <div v-if="run.stale" class="notice warn" style="margin-bottom: 16px">
      场景已变更，旧结果标记为待重算；请重新运行。
    </div>

    <div v-if="selected && !ui.visibleDevices.includes(selected.deviceId)" class="notice warn" style="margin-bottom: 16px">
      当前候选设备 {{ selected.deviceId }} 已被图例隐藏；取消隐藏后可继续在地图上定位。
    </div>
    <div v-if="selected" class="grid stats">
      <div v-for="kpi in kpis" :key="kpi.label" class="kpi">
        <div class="kpi-label">
          <span>{{ kpi.label }}</span>
          <span v-if="kpi.tag" class="tag" :class="kpi.tone">{{ kpi.tag }}</span>
        </div>
        <div class="kpi-value">
          {{ kpi.value }}<small>{{ kpi.unit }}</small>
        </div>
        <div class="kpi-foot">{{ kpi.foot }}</div>
      </div>
    </div>
    <div v-else class="empty" style="margin-bottom: 16px">
      还没有可展示的候选。运行搜索，或检查场景配置。
    </div>

    <div v-if="selected && memoryModules.length" class="card" style="margin-bottom: 16px">
      <div class="card-head">
        <div>
          <h2>内存模块：Capacity vs Read</h2>
          <div class="sub">按模型模块对比（Attention / GDN / MoE / Embedding / MTP / KV / State 等）的峰值容量与 decode 单步 HBM 流量</div>
        </div>
        <span class="tag">单卡 · {{ selected.peakBreakdown?.peakPhase ?? "—" }} 峰值</span>
      </div>
      <MemoryModuleChart :rows="memoryModules" />
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-head">
          <div>
            <h2>瓶颈构成</h2>
            <div class="sub">按瓶颈类型汇总算子耗时；不是墙钟总时长</div>
          </div>
          <span class="tag">{{ selected?.bottleneck ?? "—" }}</span>
        </div>
        <div v-if="bounds.length">
          <div class="bar">
            <i
              v-for="item in bounds"
              :key="item.key"
              :style="{ width: `${item.percent}%`, background: item.color }"
            ></i>
          </div>
          <div class="key legend">
            <span v-for="item in bounds" :key="item.key">
              <span class="dot" :style="{ background: item.color }"></span>{{ item.label }}
              <b>{{ item.percent.toFixed(0) }}%</b>
            </span>
          </div>
        </div>
        <div v-else class="empty">选择候选后显示</div>
        <div v-if="selected" class="row" style="margin-top: 12px">
          <button class="small" @click="$router.push('/operators')">算子明细 →</button>
          <button class="small" @click="$router.push('/structure')">层序 →</button>
          <span class="sub">{{ selected.opCosts.length }} 个执行节点</span>
        </div>
      </div>
      <div class="card">
        <div class="card-head">
          <div>
            <h2>卡级拓扑</h2>
            <div class="sub">{{ selected ? `world ${selected.plan.usedCards} 卡` : "选择候选" }}</div>
          </div>
          <button class="small" @click="$router.push('/parallel')">展开 →</button>
        </div>
        <div v-if="topologyRanks.length" class="mini-domains">
          <div
            v-for="domain in [...new Set(topologyRanks.map((item) => item.domain))]"
            :key="domain"
            class="domain"
          >
            <div class="sub" style="margin-bottom: 6px">域 {{ domain }}</div>
            <div class="rank-grid">
              <button
                v-for="item in topologyRanks.filter((rank) => rank.domain === domain)"
                :key="item.rank"
                class="rank"
                :style="{
                  background: `color-mix(in srgb, ${deviceColor(selected?.deviceId ?? '', devices)} ${20 + item.tp * 10}%, var(--panel))`,
                }"
              >
                R{{ item.rank }}<br /><span class="sub">TP{{ item.tp }}</span>
              </button>
            </div>
          </div>
        </div>
        <div v-else class="empty">选择候选后显示</div>
        <div v-if="selected && selected.plan.usedCards > 64" class="sub" style="margin-top: 8px">
          仅显示前 64 个 rank。
        </div>
      </div>
    </div>

    <div class="grid charts">
      <ChartFrame
        title="Prefill 前沿"
        subtitle="x=TTFT p99（越小越好） · y=prompt tok/s/卡（越大越好）"
        filename="prefill-frontier"
      >
        <SvgPlot
          :series="pSeries"
          x-label="TTFT p99 (ms)"
          y-label="prompt tok/s/卡"
          @point="selectPoint"
        />
      </ChartFrame>
      <ChartFrame
        title="Decode 前沿"
        subtitle="x=单用户 tok/s（越大越好） · y=output tok/s/卡（越大越好）"
        filename="decode-frontier"
      >
        <SvgPlot
          :series="dSeries"
          x-label="单用户 output tok/s"
          y-label="output tok/s/卡"
          @point="selectPoint"
        />
      </ChartFrame>
    </div>

    <CostTable
      title="候选方案"
      :columns="candidateColumns"
      :rows="candidateRows"
      row-key="__id"
      clickable
      filename="candidates"
      @select="selectRow"
    />

    <div class="grid" style="margin-top: 16px">
      <CostTable
        title="拒绝与缺失"
        :columns="rejectedColumns"
        :rows="rejectedRows"
        filename="rejections"
      />
      <div class="card">
        <div class="card-head"><h2>当前候选</h2><span class="tag" :class="statusClass(selected?.status ?? '')">{{ statusLabel(selected?.status ?? "—") }}</span></div>
        <template v-if="selected">
          <dl class="kv-list">
            <dt>设备</dt><dd>{{ selected.deviceId }}</dd>
            <dt>并行</dt><dd>TP{{ selected.plan.parallel.tp }} / PP{{ selected.plan.parallel.pp }} / DP{{ selected.plan.parallel.dp }} / PCP{{ selected.plan.parallel.pcp }} / DCP{{ selected.plan.parallel.dcp }} / EP{{ selected.plan.parallel.ep }}</dd>
            <dt>Batch</dt><dd>{{ selected.plan.batchPerReplica }}</dd>
            <dt>实占卡</dt><dd>{{ selected.cards }}</dd>
            <dt>系统显存</dt><dd>{{ fmtBytes(selected.systemPeakBytes) }}（单卡峰值 {{ fmtBytes(selected.peakBytes) }} × {{ selected.cards }}）</dd>
            <dt v-if="selected.peakBreakdown && (selected.peakBreakdown.kvWindowBytes > 0 || selected.peakBreakdown.kvDraftWindowBytes > 0 || selected.peakBreakdown.kvHashStateBytes > 0)">KV 构成</dt>
            <dd v-if="selected.peakBreakdown && (selected.peakBreakdown.kvWindowBytes > 0 || selected.peakBreakdown.kvDraftWindowBytes > 0 || selected.peakBreakdown.kvHashStateBytes > 0)">
              持久 {{ fmtBytes(selected.peakBreakdown.kvPersistentBytes) }} · 窗口 {{ fmtBytes(selected.peakBreakdown.kvWindowBytes) }} · 草稿窗 {{ fmtBytes(selected.peakBreakdown.kvDraftWindowBytes) }} · Hash {{ fmtBytes(selected.peakBreakdown.kvHashStateBytes) }}
            </dd>
            <dt>利用率 P</dt><dd>MFU {{ fmtPct(selected.prefillMfu) }} · MBU {{ fmtPct(selected.prefillMbu) }} · MCU {{ fmtPct(selected.prefillMcu) }} · CBU {{ fmtPct(selected.prefillCbu) }}</dd>
            <dt>利用率 D</dt><dd>MFU {{ fmtPct(selected.decodeMfu) }} · MBU {{ fmtPct(selected.decodeMbu) }} · MCU {{ fmtPct(selected.decodeMcu) }} · CBU {{ fmtPct(selected.decodeCbu) }}</dd>
            <dt>Decode 比值</dt><dd>强度 {{ fmtNumber(selected.decodeComputeIntensity, 2) }} FLOP/B · FLOPS/容量 {{ fmtNumber(selected.decodeFlopsPerCapacity, 2) }} ({{ fmtNumber(selected.decodeFlopsPerCapacityS, 2) }}/s) · BW/容量 {{ fmtNumber(selected.decodeBandwidthPerCapacity, 3) }} ({{ fmtNumber(selected.decodeBandwidthPerCapacityS, 3) }}/s) · FLOPS/通信 {{ fmtNumber(selected.decodeFlopsPerComm, 2) }}</dd>
            <dt>FLOPs 构成</dt><dd>{{ decodeFlopsMix || "—" }}</dd>
            <dt>FP8 等效</dt><dd>{{ selected.decodeFp8EquivalentFlops === null ? "—" : `${fmtNumber(selected.decodeFp8EquivalentFlops / 1e9, 2)} GFLOP/step` }}</dd>
            <dt>INT8 等效</dt><dd>{{ selected.decodeInt8EquivalentFlops === null ? "—" : `${fmtNumber(selected.decodeInt8EquivalentFlops / 1e9, 2)} GFLOP/step` }}</dd>
            <dt>场景哈希</dt><dd class="mono">{{ selected.sceneHash.slice(0, 16) }}</dd>
            <dt>候选 ID</dt><dd class="mono">{{ selected.id }}</dd>
          </dl>
          <div v-if="selected.warnings.length" class="notice warn" style="margin-top: 12px">
            {{ selected.warnings.join("；") }}
          </div>
          <div v-if="selected.reasons.length" class="stack" style="margin-top: 10px">
            <div v-for="reason in selected.reasons" :key="`${reason.code}-${reason.path}`" class="sub">
              <b>{{ reason.code }}</b> · {{ reason.path }} · {{ reason.detail }}
            </div>
          </div>
        </template>
        <div v-else class="empty">未选择候选</div>
      </div>
    </div>
    <ScanFactorsDialog
      :open="scanOpen"
      :grid="scanGrid"
      :max-candidates="scanMax"
      :tp-options="tpOptions"
      :pp-options="ppOptions"
      :dp-options="dpOptions"
      :pcp-options="pcpOptions"
      :dcp-options="dcpOptions"
      :ep-options="epOptions"
      :batch-options="batchOptions"
      @close="scanOpen = false"
      @apply="applyScan"
    />
  </div>
</template>
