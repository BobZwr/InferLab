<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { parseRequests, syntheticRequests, type ParseResult } from "../replay/parser";
import type { ReplayPlan } from "../replay/simulator";
import CostTable, { type Column } from "../components/CostTable.vue";
import ChartFrame from "../components/ChartFrame.vue";
import SvgPlot, { type PlotSeries } from "../components/SvgPlot.vue";
import { fmtPct, fmtTps } from "../ui/format";
import { shortDeviceName } from "../ui/deviceNames";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();

const mode = ref<"mixed" | "split">("mixed");
const pCandidateId = ref("");
const dCandidateId = ref("");
const timeoutMs = ref(120000);
const importIssues = ref<string[]>([]);
const importFormat = ref("");
const importSynthetic = ref(false);
const chunkTokens = ref(scenario.snapshot.runtime.chunkTokens);
const blockTokens = ref(scenario.snapshot.runtime.blockTokens);

const candidates = computed(() => {
  const seen = new Set<string>();
  const list = [];
  const sorted = [...run.candidates]
    .filter((candidate) => candidate.status === "OK" || candidate.status === "SLO_FAIL")
    .sort((a, b) => (b.outputTps ?? 0) / Math.max(1, b.cards) - (a.outputTps ?? 0) / Math.max(1, a.cards));
  for (const candidate of sorted) {
    const key = `${candidate.deviceId}|${candidate.plan.parallel.tp}|${candidate.plan.parallel.pp}|${candidate.plan.parallel.dp}|${candidate.plan.parallel.ep}|${candidate.plan.batchPerReplica}`;
    if (seen.has(key)) continue;
    seen.add(key);
    list.push(candidate);
    if (list.length >= 24) break;
  }
  return list;
});
const selected = computed(() => run.selectedCandidate);
const pCandidate = computed(
  () => candidates.value.find((candidate) => candidate.id === pCandidateId.value) ?? candidates.value[0] ?? null,
);
const dCandidate = computed(
  () => candidates.value.find((candidate) => candidate.id === dCandidateId.value) ?? candidates.value[0] ?? null,
);
const requests = computed(() => run.traceRequests);
const result = computed(() => run.replayResult);

watch(
  () => candidates.value.map((candidate) => candidate.id).join(","),
  () => {
    const ids = new Set(candidates.value.map((candidate) => candidate.id));
    const fallback =
      candidates.value.find((candidate) => candidate.id === selected.value?.id)?.id ??
      candidates.value[0]?.id ??
      "";
    if (!ids.has(pCandidateId.value)) pCandidateId.value = fallback;
    if (!ids.has(dCandidateId.value)) dCandidateId.value = fallback;
  },
  { immediate: true },
);

const requestRows = computed(() =>
  requests.value.slice(0, 200).map((request) => ({
    id: request.id,
    arrivalMs: request.arrivalMs,
    input: request.inputTokens,
    output: request.outputTokens,
    prefix: request.prefixId ?? "—",
    synthetic: request.synthetic ? "是" : "—",
  })),
);

const requestColumns: Column[] = [
  { key: "id", label: "请求" },
  { key: "arrivalMs", label: "到达 ms", align: "right" },
  { key: "input", label: "输入 token", align: "right" },
  { key: "output", label: "输出 token", align: "right" },
  { key: "prefix", label: "prefixId" },
  { key: "synthetic", label: "演示" },
];

const percentileRows = computed(() => {
  if (!result.value) return [];
  return [
    { metric: "TTFT (ms)", p50: result.value.ttft.p50, p90: result.value.ttft.p90, p99: result.value.ttft.p99, n: result.value.ttft.count },
    { metric: "ITL (ms)", p50: result.value.itl.p50, p90: result.value.itl.p90, p99: result.value.itl.p99, n: result.value.itl.count },
    { metric: "E2E (ms)", p50: result.value.e2e.p50, p90: result.value.e2e.p90, p99: result.value.e2e.p99, n: result.value.e2e.count },
  ];
});

const percentileColumns: Column[] = [
  { key: "metric", label: "指标" },
  { key: "p50", label: "p50", align: "right", format: (row) => (row.p50 === null ? "—" : `${(row.p50 as number).toFixed(1)} ms`) },
  { key: "p90", label: "p90", align: "right", format: (row) => (row.p90 === null ? "—" : `${(row.p90 as number).toFixed(1)} ms`) },
  { key: "p99", label: "p99", align: "right", format: (row) => (row.p99 === null ? "—" : `${(row.p99 as number).toFixed(1)} ms`) },
  { key: "n", label: "样本", align: "right" },
];

const tailSeries = computed<PlotSeries[]>(() => {
  if (!result.value) return [];
  return [
    {
      id: "tail",
      label: "请求 E2E",
      color: "#365ee9",
      kind: "scatter",
      points: result.value.tail.map((request) => ({
        x: request.arrivalMs,
        y: request.e2eMs,
        label: `${request.id}\n到达 ${request.arrivalMs.toFixed(1)} ms\nE2E ${request.e2eMs.toFixed(1)} ms\nTTFT ${request.ttftMs.toFixed(1)} ms`,
      })),
    },
  ];
});

const tailRows = computed(() =>
  (result.value?.tail ?? []).map((request, index) => ({
    __index: index,
    id: request.id,
    arrival: request.arrivalMs,
    queue: request.queueMs,
    ttft: request.ttftMs,
    itl: request.itlMs,
    e2e: request.e2eMs,
    output: request.outputTokens,
    status: request.status,
  })),
);

const tailColumns: Column[] = [
  { key: "id", label: "请求" },
  { key: "arrival", label: "到达 ms", align: "right", format: (row) => `${(row.arrival as number).toFixed(1)}` },
  { key: "queue", label: "排队 ms", align: "right", format: (row) => `${(row.queue as number).toFixed(2)}` },
  { key: "ttft", label: "TTFT ms", align: "right", format: (row) => `${(row.ttft as number).toFixed(2)}` },
  { key: "itl", label: "ITL ms", align: "right", format: (row) => (row.itl === null ? "—" : `${(row.itl as number).toFixed(2)} ms`) },
  { key: "e2e", label: "E2E ms", align: "right", format: (row) => `${(row.e2e as number).toFixed(2)}` },
  { key: "output", label: "输出 tokens", align: "right" },
  { key: "status", label: "状态" },
];

const eventRows = computed(() =>
  (result.value?.events ?? []).slice(-120).map((event, index) => ({
    __index: index,
    time: event.timeMs,
    type: event.type,
    request: event.requestId,
    detail: event.detail,
  })),
);

const eventColumns: Column[] = [
  { key: "time", label: "时间 ms", align: "right" },
  { key: "type", label: "事件" },
  { key: "request", label: "请求" },
  { key: "detail", label: "说明" },
];

function applyParse(parsed: ParseResult, name: string): void {
  run.setTraceRequests(parsed.requests, parsed.warnings);
  importIssues.value = parsed.issues.map((issue) => `行 ${issue.line}: ${issue.message}`);
  importFormat.value = `${parsed.format} · ${name}`;
  importSynthetic.value = parsed.synthetic;
  ui.toast(`已导入 ${parsed.requests.length} 条请求`);
}

async function importFile(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    applyParse(parseRequests(text), file.name);
  } catch (error) {
    ui.toast(error instanceof Error ? error.message : String(error));
  }
}

function loadSynthetic(): void {
  const parsed = syntheticRequests({
    count: 120,
    arrivalRps: Math.max(0.1, scenario.snapshot.workload.arrivalRps),
    prompt: scenario.snapshot.workload.prompt,
    output: scenario.snapshot.workload.output,
    seed: scenario.snapshot.seed,
    pattern: "steady",
  });
  applyParse(parsed, "synthetic");
}

function runReplay(): void {
  if (!result.value && requests.value.length === 0) {
    ui.toast("先导入或生成请求");
    return;
  }
  const plan: ReplayPlan =
    mode.value === "mixed"
      ? { mode: "mixed", mixed: pCandidate.value ?? undefined }
      : { mode: "split", p: pCandidate.value ?? undefined, d: dCandidate.value ?? undefined };
  if (mode.value === "mixed" && !plan.mixed) {
    ui.toast("先选择一个混合候选");
    return;
  }
  if (mode.value === "split" && (!plan.p || !plan.d)) {
    ui.toast("分离回放需要 P 和 D 候选");
    return;
  }
  run.startReplay(scenario.snapshot, plan, requests.value, {
    timeoutMs: timeoutMs.value,
    chunkTokens: chunkTokens.value,
    blockTokens: blockTokens.value,
    prefixTokens: scenario.snapshot.runtime.prefixTokens,
  });
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>真实数据集与回放</h1>
        <div class="sub">
          {{ importFormat || "未导入" }} · {{ requests.length }} 条请求 · 原始文件仅驻留当前会话
          <span v-if="importSynthetic">· 演示流量</span>
        </div>
      </div>
      <div class="page-actions">
        <label class="row" style="font-size: 12px; color: var(--muted)">
          <input type="file" accept=".json,.jsonl,.csv" data-testid="trace-input" @change="importFile" />
        </label>
        <button @click="loadSynthetic">生成演示流量</button>
        <button class="primary" :disabled="run.status === 'running' || run.status === 'partial'" @click="runReplay">
          开始回放
        </button>
      </div>
    </div>

    <div v-if="importIssues.length" class="notice warn" style="margin-bottom: 16px">
      {{ importIssues.slice(0, 6).join("；") }}
    </div>
    <div v-if="run.traceMeta.length" class="notice" style="margin-bottom: 16px">{{ run.traceMeta.join("；") }}</div>

    <div class="card" style="margin-bottom: 16px">
      <div class="form-grid">
        <label class="field">
          回放模式
          <select v-model="mode">
            <option value="mixed">PD 混部（单副本）</option>
            <option value="split">PD 分离（P + D）</option>
          </select>
        </label>
        <label class="field">
          超时 ms
          <input v-model.number="timeoutMs" type="number" min="1" step="1000" />
        </label>
        <label class="field">
          chunk tokens
          <input v-model.number="chunkTokens" type="number" min="1" step="1" />
        </label>
        <label class="field">
          block tokens
          <input v-model.number="blockTokens" type="number" min="1" step="1" />
        </label>
        <label v-if="mode === 'mixed'" class="field">
          混合候选
          <select v-model="pCandidateId">
            <option v-for="candidate in candidates" :key="candidate.id" :value="candidate.id">
              {{ shortDeviceName(candidate.deviceId) }} · TP{{ candidate.plan.parallel.tp }}/PP{{ candidate.plan.parallel.pp }}/DP{{ candidate.plan.parallel.dp }}/EP{{ candidate.plan.parallel.ep }} · b{{ candidate.plan.batchPerReplica }} · {{ candidate.cards }}卡
            </option>
          </select>
        </label>
        <template v-else>
          <label class="field">
            P 候选
            <select v-model="pCandidateId">
              <option v-for="candidate in candidates" :key="candidate.id" :value="candidate.id">
                {{ candidate.deviceId }} · TP{{ candidate.plan.parallel.tp }}/PP{{ candidate.plan.parallel.pp }}/DP{{ candidate.plan.parallel.dp }}/EP{{ candidate.plan.parallel.ep }} · b{{ candidate.plan.batchPerReplica }} · {{ candidate.cards }}卡
              </option>
            </select>
          </label>
          <label class="field">
            D 候选
            <select v-model="dCandidateId">
              <option v-for="candidate in candidates" :key="candidate.id" :value="candidate.id">
                {{ candidate.deviceId }} · TP{{ candidate.plan.parallel.tp }}/PP{{ candidate.plan.parallel.pp }}/DP{{ candidate.plan.parallel.dp }}/EP{{ candidate.plan.parallel.ep }} · b{{ candidate.plan.batchPerReplica }} · {{ candidate.cards }}卡
              </option>
            </select>
          </label>
        </template>
      </div>
      <div class="notice" style="margin-top: 10px">
        首 token 在 {{ scenario.snapshot.runtime.firstToken }}；回放按事件时钟推进，同一时刻先完成/释放，再到达，最后统一调度。
        单副本模拟，DP 副本按独立队列线性扩展；统计不冒充原始 trace。
      </div>
    </div>

    <div v-if="run.status === 'running' || run.status === 'partial'" class="notice" style="margin-bottom: 16px">回放中…</div>
    <div v-if="run.error" class="notice warn" style="margin-bottom: 16px">{{ run.error.code }} · {{ run.error.message }}</div>

    <div v-if="result" class="grid stats">
      <div class="kpi">
        <div class="kpi-label">TTFT p99</div>
        <div class="kpi-value">{{ result.ttft.p99 === null ? "—" : `${result.ttft.p99.toFixed(0)} ms` }}</div>
        <div class="kpi-foot">{{ result.ttft.count }} 个样本 · 目标 {{ scenario.snapshot.slo.ttftP99Ms ?? "未知" }} ms</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">ITL p99</div>
        <div class="kpi-value">{{ result.itl.p99 === null ? "—" : `${result.itl.p99.toFixed(2)} ms` }}</div>
        <div class="kpi-foot">{{ result.itl.count }} 个间隔 · 目标 {{ scenario.snapshot.slo.itlP99Ms ?? "未知" }} ms</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">输出吞吐</div>
        <div class="kpi-value">{{ fmtTps(result.outputTps, 0) }}<small>tok/s</small></div>
        <div class="kpi-foot">{{ fmtTps(result.outputTpsPerCard, 1) }} tok/s/卡 · {{ result.usedCards }} 卡</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">完成 / 未完成</div>
        <div class="kpi-value">{{ result.completed }}<small>/ {{ result.requests }}</small></div>
        <div class="kpi-foot">超时 {{ result.timedOut }} · 拒绝 {{ result.rejected }} · 未完成 {{ result.unfinished }}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">显存可行率</div>
        <div class="kpi-value">{{ fmtPct(result.memoryFeasible) }}</div>
        <div class="kpi-foot">峰值并发 {{ result.peakConcurrency }} · 峰值队列 {{ result.peakQueue }}</div>
      </div>
    </div>

    <div class="grid">
      <CostTable
        title="分位数"
        :columns="percentileColumns"
        :rows="percentileRows"
        filename="replay-percentiles"
      />
      <ChartFrame title="尾请求 E2E" subtitle="按 E2E 降序取前 20；用于定位尾延迟" filename="replay-tail">
        <SvgPlot v-if="tailSeries[0]?.points.length" :series="tailSeries" x-label="到达 ms" y-label="E2E ms" />
        <div v-else class="chart-empty">未完成回放</div>
      </ChartFrame>
    </div>

    <div class="grid">
      <CostTable
        title="尾请求"
        :columns="tailColumns"
        :rows="tailRows"
        filename="replay-tail-table"
      />
      <CostTable
        title="事件时间线（末 120 条）"
        :columns="eventColumns"
        :rows="eventRows"
        filename="replay-events"
      />
    </div>

    <CostTable
      title="请求预览（前 200 条）"
      :columns="requestColumns"
      :rows="requestRows"
      filename="requests"
    />
  </div>
</template>
