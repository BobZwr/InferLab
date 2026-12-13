<script setup lang="ts">
import { computed } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { sequenceSensitivity } from "../search/sensitivity";
import ChartFrame from "../components/ChartFrame.vue";
import SvgPlot, { type PlotSeries } from "../components/SvgPlot.vue";
import CostTable, { type Column } from "../components/CostTable.vue";
import { fmtBytes, fmtMs, fmtTps, statusLabel } from "../ui/format";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const selected = computed(() => run.selectedCandidate);

const lengths = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

const rows = computed(() => {
  if (!selected.value) return [];
  const scene = {
    ...scenario.snapshot,
    parallel: selected.value.plan.parallel,
    workload: {
      ...scenario.snapshot.workload,
      batchPerReplica: selected.value.plan.batchPerReplica,
    },
  };
  return sequenceSensitivity(scene, selected.value.deviceId, lengths);
});

const series = computed<PlotSeries[]>(() => {
  // OOM / invalid lengths stay in the table but would blow up the chart domain.
  const valid = rows.value.filter(
    (row) => row.candidate.status === "OK" || row.candidate.status === "SLO_FAIL",
  );
  const make = (id: string, label: string, color: string, pick: (row: (typeof rows.value)[number]) => number | null): PlotSeries => ({
    id,
    label,
    color,
    kind: "line",
    points: valid
      .filter((row) => pick(row) !== null)
      .map((row) => ({
        x: row.x,
        y: pick(row) ?? 0,
        label: `prompt ${row.x}\n${pick(row)?.toFixed(2)} ms\n${statusLabel(row.candidate.status)}`,
      })),
  });
  const ttft = make("ttft", "TTFT p99", "#365ee9", (row) => (row.candidate.ttftS === null ? null : row.candidate.ttftS * 1000));
  const itl = make("itl", "ITL", "#06a390", (row) => (row.candidate.itlS === null ? null : row.candidate.itlS * 1000));
  const e2e = make("e2e", "E2E p99", "#965ed9", (row) => (row.candidate.e2eS === null ? null : row.candidate.e2eS * 1000));
  const series = [ttft, itl, e2e];
  const threshold = scenario.snapshot.slo.ttftP99Ms;
  if (threshold !== null && valid.length > 0) {
    const xs = valid.map((row) => row.x);
    // A dedicated dashed reference series; merging these points into the TTFT
    // series would turn the measured curve into a zigzag through the threshold.
    series.push({
      id: "ttft-slo",
      label: "TTFT SLO",
      color: "#f0a044",
      kind: "dashed",
      points: [
        { x: Math.min(...xs), y: threshold, label: `SLO TTFT ${threshold} ms` },
        { x: Math.max(...xs), y: threshold, label: `SLO TTFT ${threshold} ms` },
      ],
    });
  }
  ttft.points.sort((a, b) => a.x - b.x);
  return series;
});

const tableRows = computed(() =>
  rows.value.map((row, index) => ({
    __index: index,
    prompt: row.x,
    status: row.candidate.status,
    ttft: row.candidate.ttftS,
    itl: row.candidate.itlS,
    e2e: row.candidate.e2eS,
    output: row.candidate.outputTps === null ? null : row.candidate.outputTps / Math.max(1, row.candidate.cards),
    peak: row.candidate.peakBytes,
  })),
);

const columns: Column[] = [
  { key: "prompt", label: "prompt tokens", align: "right" },
  { key: "status", label: "状态", format: (row) => statusLabel(String(row.status)) },
  { key: "ttft", label: "TTFT p99", align: "right", format: (row) => fmtMs(row.ttft as number | null, 1) },
  { key: "itl", label: "ITL", align: "right", format: (row) => fmtMs(row.itl as number | null, 2) },
  { key: "e2e", label: "E2E p99", align: "right", format: (row) => fmtMs(row.e2e as number | null, 1) },
  { key: "output", label: "输出/卡", align: "right", format: (row) => fmtTps(row.output as number | null) },
  { key: "peak", label: "峰值显存", align: "right", format: (row) => fmtBytes(row.peak as number | null) },
];

function explain(): void {
  ui.toast("当前曲线锁定所选配置，只重算负载；逐点重新寻优需要独立搜索空间并单独标识。");
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>端到端 SLO</h1>
        <div class="sub">
          {{ selected ? `${selected.deviceId} · ${selected.id}` : "未选择候选" }} · 复用已选配置扫描长度 ·
          首 token {{ scenario.snapshot.runtime.firstToken }}
        </div>
      </div>
      <div class="page-actions">
        <button @click="explain">逐点重新寻优？</button>
        <button class="small" @click="$router.push('/trace')">回放流量 →</button>
      </div>
    </div>

    <div v-if="!selected" class="empty">先在总览选择一个候选。</div>
    <template v-else>
      <div class="grid stats">
        <div class="kpi">
          <div class="kpi-label">当前 TTFT p99</div>
          <div class="kpi-value">{{ fmtMs(selected.ttftS, 0) }}</div>
          <div class="kpi-foot">门限 {{ scenario.snapshot.slo.ttftP99Ms ?? "未知" }} ms</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">当前 ITL</div>
          <div class="kpi-value">{{ fmtMs(selected.itlS, 2) }}</div>
          <div class="kpi-foot">门限 {{ scenario.snapshot.slo.itlP99Ms ?? "未知" }} ms</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">当前 E2E p99</div>
          <div class="kpi-value">{{ fmtMs(selected.e2eS, 0) }}</div>
          <div class="kpi-foot">门限 {{ scenario.snapshot.slo.e2eP99Ms ?? "未知" }} ms</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">利用率</div>
          <div class="kpi-value">{{ selected.utilization === null ? "—" : `${(selected.utilization * 100).toFixed(1)}%` }}</div>
          <div class="kpi-foot">{{ selected.queueStable ? "队列稳定" : "队列不稳定" }}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">状态</div>
          <div class="kpi-value" style="font-size: 19px">{{ statusLabel(selected.status) }}</div>
          <div class="kpi-foot">{{ selected.bottleneck ?? "—" }}</div>
        </div>
      </div>

      <ChartFrame title="长度曲线" subtitle="x=prompt tokens（对数） · y=ms · SLO 门限为独立虚线" filename="endtoend" :height="340">
        <SvgPlot
          :series="series"
          x-label="prompt tokens"
          y-label="ms"
          :x-log="true"
          :y-log="true"
          :height="320"
        />
      </ChartFrame>

      <div class="notice" style="margin: 16px 0">
        默认复用既选配置，只改变长度与负载；点击“逐点重新寻优？”不会偷偷改变搜索口径。
        吞吐瓶颈与 TTFT 最大贡献项分列，不能把各阶段 p99 直接相加。
      </div>

      <CostTable
        title="逐长度结果"
        :columns="columns"
        :rows="tableRows"
        filename="endtoend-lengths"
      />
    </template>
  </div>
</template>
