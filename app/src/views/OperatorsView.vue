<script setup lang="ts">
import { computed, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { getModel, getDevice } from "../catalog";
import { estimateCandidate } from "../core/engine";
import { fmtBytes, fmtMs, fmtNumber, fmtPct, fmtUs, formatShape } from "../ui/format";
import ChartFrame from "../components/ChartFrame.vue";
import SvgPlot, { type PlotSeries } from "../components/SvgPlot.vue";
import CostTable, { type Column } from "../components/CostTable.vue";
import type { OpCost } from "../schema/types";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const selected = computed(() => run.selectedCandidate);
const model = computed(() => getModel(scenario.snapshot.modelId));
const device = computed(() => (selected.value ? getDevice(selected.value.deviceId) : undefined));

const labels: Record<string, string> = {
  tokenizer: "Tokenizer",
  embedding: "Embedding",
  norm: "Norm",
  qkv: "QKV",
  q_proj: "Q 投影",
  kv_proj: "KV 投影",
  mla_q_down: "MLA Q down",
  mla_q_up: "MLA Q up",
  mla_kv_down: "MLA KV down",
  rope: "RoPE",
  attention: "Attention",
  attention_gqa: "GQA Attention",
  attn_gate: "Attention gate",
  engram_lookup: "Engram lookup",
  linear_qkv: "Linear QKV",
  linear_attention: "Linear Attention (proxy)",
  attention_mla: "MLA Attention",
  kv_write: "KV write",
  o_proj: "O",
  tp_allreduce_1: "TP AllReduce ①",
  residual: "Residual",
  gate_up: "Gate+Up",
  swiglu: "SwiGLU",
  down: "Down",
  tp_allreduce_2: "TP AllReduce ②",
  router: "Router",
  topk: "TopK",
  moe_dispatch: "Dispatch",
  grouped_gate_up: "Grouped GateUp",
  grouped_swiglu: "Grouped SwiGLU",
  grouped_down: "Grouped Down",
  moe_combine: "Combine",
  shared_gate_up: "Shared GateUp",
  shared_swiglu: "Shared SwiGLU",
  shared_down: "Shared Down",
  final_norm: "Final Norm",
  lm_head: "LM Head",
  sampler: "Sampler",
  pp_sendrecv: "PP Send/Recv",
  prefix_load: "Prefix load",
  dcp_merge: "DCP merge",
  pcp_exchange: "PCP exchange",
};

const allLayers = computed(() =>
  selected.value?.opCosts.filter((op) => op.phase === ui.phase) ?? [],
);
const layerOps = computed(() =>
  allLayers.value.filter((op) => op.layer === ui.selectedLayer),
);
const selectedOp = computed(
  () => allLayers.value.find((op) => op.id === ui.selectedOpId) ?? layerOps.value[0] ?? null,
);

watch(
  () => [ui.phase, ui.selectedLayer],
  () => {
    const first = layerOps.value[0];
    if (first && !layerOps.value.some((op) => op.id === ui.selectedOpId)) {
      ui.selectedOpId = first.id;
    }
  },
  { immediate: true },
);

function label(op: OpCost): string {
  return labels[op.kind] ?? op.kind;
}

function formatInput(key: string, value: number | string): string {
  if (typeof value !== "number") return value;
  if (key.endsWith("S")) return fmtUs(value, 3);
  if (key.toLowerCase().includes("bw")) return `${(value / 1e9).toFixed(1)} GB/s`;
  return fmtNumber(value, 3);
}

const boundOrder = ["compute", "hbm", "l2", "network", "fixed"] as const;
const boundColors: Record<string, string> = {
  compute: "#365ee9",
  hbm: "#06a390",
  l2: "#965ed9",
  network: "#f0a044",
  fixed: "#8494aa",
};
const bounds = computed(() => {
  const totals: Record<string, number> = {};
  for (const op of layerOps.value) totals[op.bound] = (totals[op.bound] ?? 0) + op.durationS;
  const total = Object.values(totals).reduce((sum, value) => sum + value, 0);
  return boundOrder
    .map((key) => ({
      key,
      color: boundColors[key],
      label: key,
      value: totals[key] ?? 0,
      percent: total > 0 ? ((totals[key] ?? 0) / total) * 100 : 0,
    }))
    .filter((item) => item.value > 0);
});

const batchSeries = computed<PlotSeries[]>(() => {
  if (!selected.value) return [];
  const sizes = [1, 2, 4, 8, 16, 32, 64];
  const points = sizes.map((batch) => {
    const candidate = estimateCandidate({
      scene: scenario.snapshot,
      deviceId: selected.value!.deviceId,
      parallel: selected.value!.plan.parallel,
      batchPerReplica: batch,
    });
    return {
      x: batch,
      y: candidate.decodeBatchS === null ? 0 : candidate.decodeBatchS * 1000,
      label: `batch ${batch}\n${candidate.decodeBatchS === null ? "—" : fmtMs(candidate.decodeBatchS, 2)}`,
    };
  });
  return [
    { id: "itl", label: "Decode step", color: "#365ee9", kind: "line", points },
  ];
});

const opRows = computed(() =>
  layerOps.value.map((op, index) => {
    const duration = Math.max(1e-15, op.durationS);
    const peak = device.value?.denseFlops ?? 1;
    const bandwidth = device.value?.hbmBw ?? 1;
    return {
      __id: op.id,
      __selected: selectedOp.value?.id === op.id,
      order: index + 1,
      kind: label(op),
      shape: formatShape(op.shape),
      calls: op.calls,
      flops: op.flops,
      hbm: op.hbmBytes,
      l2: op.l2Bytes,
      intensity: op.hbmBytes > 0 ? op.flops / op.hbmBytes : null,
      computeUtil: op.flops > 0 ? op.flops / (peak * duration) : null,
      bwUtil: op.hbmBytes > 0 ? op.hbmBytes / (bandwidth * duration) : null,
      bound: op.bound,
      duration: op.durationS,
      formula: op.formulaId,
    };
  }),
);

const opColumns: Column[] = [
  { key: "order", label: "#", align: "right" },
  { key: "kind", label: "算子" },
  { key: "shape", label: "Shape" },
  { key: "calls", label: "Calls", align: "right" },
  { key: "flops", label: "FLOPs", align: "right", format: (row) => fmtNumber(row.flops as number) },
  { key: "hbm", label: "HBM", align: "right", format: (row) => fmtBytes(row.hbm as number) },
  { key: "l2", label: "L2", align: "right", format: (row) => fmtBytes(row.l2 as number) },
  { key: "intensity", label: "强度", align: "right", format: (row) => fmtNumber(row.intensity as number, 1) },
  { key: "computeUtil", label: "算力利用", align: "right", format: (row) => fmtPct(row.computeUtil as number) },
  { key: "bwUtil", label: "带宽利用", align: "right", format: (row) => fmtPct(row.bwUtil as number) },
  { key: "bound", label: "瓶颈" },
  { key: "duration", label: "时间", align: "right", format: (row) => fmtUs(row.duration as number) },
  { key: "formula", label: "公式" },
];

function selectRow(row: Record<string, unknown>): void {
  const id = row.__id;
  if (typeof id === "string") ui.selectedOpId = id;
}

function jumpStructure(): void {
  if (selectedOp.value) {
    ui.selectedLayer = selectedOp.value.layer;
    ui.phase = selectedOp.value.phase;
  }
  window.location.hash = "#/structure";
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>算子分析</h1>
        <div class="sub">
          {{ selected ? `${selected.deviceId} · ${ui.selectedLayer === -1 ? "Input" : ui.selectedLayer === -2 ? "Output" : `L${String(ui.selectedLayer).padStart(2, "0")}`} · ${ui.phase === "P" ? "Prefill" : "Decode"}` : "未选择候选" }}
          · 时间、流量、公式均可下钻
        </div>
      </div>
      <div class="page-actions">
        <div class="tabs">
          <button :class="{ on: ui.phase === 'P' }" @click="ui.phase = 'P'">Prefill</button>
          <button :class="{ on: ui.phase === 'D' }" @click="ui.phase = 'D'">Decode</button>
        </div>
        <select v-model.number="ui.selectedLayer" aria-label="层号">
          <option :value="-1">Input</option>
          <option v-for="layer in model?.numLayers ?? 0" :key="layer" :value="layer - 1">L{{ String(layer - 1).padStart(2, "0") }}</option>
          <option :value="-2">Output</option>
        </select>
        <button class="small" @click="jumpStructure">返回层序 →</button>
      </div>
    </div>

    <div v-if="!selected" class="empty">先在总览选择一个候选。</div>
    <template v-else>
      <div class="grid">
        <div class="card">
          <div class="card-head">
            <div><h2>{{ selectedOp ? label(selectedOp) : "—" }}</h2><div class="sub">{{ selectedOp?.formulaId }}</div></div>
            <span class="tag" :class="selectedOp?.bound === 'network' ? 'ok' : 'muted'">{{ selectedOp?.bound }}</span>
          </div>
          <div v-if="selectedOp">
            <pre>shape   {{ formatShape(selectedOp.shape) }}
dtype   {{ selectedOp.dtype }}
calls   {{ selectedOp.calls }}
FLOPs   {{ fmtNumber(selectedOp.flops) }}
HBM     {{ fmtBytes(selectedOp.hbmBytes) }}
L2      {{ fmtBytes(selectedOp.l2Bytes) }}
wire    {{ fmtBytes(selectedOp.wireBytes) }}
time    {{ fmtUs(selectedOp.durationS) }}</pre>
            <div class="section-title">代入式</div>
            <div class="formula">
              <div v-for="(value, key) in selectedOp.inputs" :key="key">{{ key }} = {{ formatInput(key, value) }}</div>
            </div>
            <div class="section-title">假设</div>
            <ul class="sub" style="margin: 0; padding-left: 18px">
              <li v-for="assumption in selectedOp.assumptions" :key="assumption">{{ assumption }}</li>
            </ul>
            <div class="section-title">来源节点</div>
            <div class="row"><span v-for="source in selectedOp.sourceIds" :key="source" class="tag muted">{{ source }}</span></div>
          </div>
          <div v-else class="empty">该层没有该阶段算子。</div>
        </div>

        <div class="card">
          <div class="card-head">
            <div><h2>阶段构成</h2><div class="sub">当前层 {{ layerOps.length }} 个节点 · 按瓶颈类型</div></div>
            <span class="tag">{{ fmtUs(layerOps.reduce((sum, op) => sum + op.durationS, 0)) }}</span>
          </div>
          <div v-if="bounds.length">
            <div class="bar">
              <i v-for="item in bounds" :key="item.key" :style="{ width: `${item.percent}%`, background: item.color }"></i>
            </div>
            <div class="legend">
              <span v-for="item in bounds" :key="item.key">
                <span class="dot" :style="{ background: item.color }"></span>{{ item.label }}
                <b>{{ item.percent.toFixed(0) }}%</b>
              </span>
            </div>
          </div>
          <div v-else class="empty">没有节点</div>
          <div class="section-title">ITL 随 Batch 变化</div>
          <ChartFrame title="Decode step" subtitle="按 batch 重新估算，未做缓存" filename="batch-itl" :height="280">
            <SvgPlot :series="batchSeries" x-label="Batch" y-label="Decode step (ms)" :height="280" />
          </ChartFrame>
        </div>
      </div>

      <CostTable
        title="逐算子时间账"
        :columns="opColumns"
        :rows="opRows"
        row-key="__id"
        clickable
        filename="operator-ledger"
        @select="selectRow"
      />
    </template>
  </div>
</template>
