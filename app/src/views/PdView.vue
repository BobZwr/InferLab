<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { getDevice, getTopology } from "../catalog";
import { pdExample, type PdExampleRow } from "../search/pd";
import type { PdCandidate } from "../schema/types";
import ChartFrame from "../components/ChartFrame.vue";
import SvgPlot, { type PlotSeries } from "../components/SvgPlot.vue";
import CostTable, { type Column } from "../components/CostTable.vue";
import { deviceMemoryLabel, fmtBytes, fmtMs, fmtTps, statusClass, statusLabel } from "../ui/format";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();

const budget = ref(scenario.snapshot.pd.budget);
const budgetMax = computed(() =>
  Math.max(topology.value?.cards ?? 1024, scenario.snapshot.pd.budget),
);
const pDevice = ref(scenario.snapshot.pd.pDeviceId);
const dDevice = ref(scenario.snapshot.pd.dDeviceId);
const linkGBs = ref(scenario.snapshot.pd.linkGBs);
const setupUs = ref(scenario.snapshot.pd.setupUs);
const step = ref(8);
const firstToken = ref<"P" | "D">(scenario.snapshot.runtime.firstToken);
const arrivalRps = ref(scenario.snapshot.workload.arrivalRps);
const maxResults = ref(40);
const deepSearch = ref(false);
const selectedIndex = ref(0);
const plans = ref<PdCandidate[]>([]);

const topology = computed(() => getTopology(scenario.snapshot.topologyId));
const selected = computed(() => run.pdResults[selectedIndex.value] ?? run.pdResults[0] ?? null);
const example = computed(() =>
  pdExample({
    budget: budget.value,
    linkGBs: linkGBs.value,
    setupS: setupUs.value / 1e6,
  }),
);

const exampleSeries = computed<PlotSeries[]>(() => {
  const rows = example.value.rows;
  const make = (id: string, label: string, color: string, pick: (row: PdExampleRow) => number): PlotSeries => ({
    id,
    label,
    color,
    kind: "line",
    points: rows.map((row) => ({
      x: row.p,
      y: pick(row),
      label: `P ${row.p} / D ${row.d}\nQ ${pick(row).toFixed(2)} req/s`,
    })),
  });
  return [
    make("qp", "Prefill", "#365ee9", (row) => row.qp),
    make("qd", "Decode", "#06a390", (row) => row.qd),
    make("qkv", "KV", "#f0a044", (row) => row.qkv),
    make("q", "系统下包络", "#cd5a87", (row) => row.q),
  ];
});

const engineSeries = computed<PlotSeries[]>(() => {
  if (run.pdResults.length === 0) return [];
  // Several layouts can share a P budget; keep the best-Q row per budget so the
  // line chart does not zigzag across unrelated candidates.
  const bestByBudget = new Map<number, PdCandidate>();
  for (const row of run.pdResults) {
    const existing = bestByBudget.get(row.pBudget);
    if (!existing || (row.q ?? -1) > (existing.q ?? -1)) bestByBudget.set(row.pBudget, row);
  }
  const sorted = [...bestByBudget.values()].sort((a, b) => a.pBudget - b.pBudget);
  const make = (id: string, label: string, color: string, pick: (row: PdCandidate) => number | null): PlotSeries => ({
    id,
    label,
    color,
    kind: "scatter",
    points: sorted
      .filter((row) => pick(row) !== null)
      .map((row) => ({
        x: row.pBudget,
        y: pick(row) ?? 0,
        label: `P ${row.pBudget} / D ${row.dBudget}\nQ ${(pick(row) ?? 0).toFixed(2)} req/s`,
      })),
  });
  return [
    make("qp", "Qp", "#365ee9", (row) => row.qp),
    make("qd", "Qd", "#06a390", (row) => row.qd),
    make("qkv", "Qkv", "#f0a044", (row) => row.qkv),
    make("q", "系统 Q", "#cd5a87", (row) => row.q),
  ];
});

const pdRows = computed(() =>
  run.pdResults.map((row, index) => ({
    __index: index,
    __selected: index === selectedIndex.value,
    pBudget: row.pBudget,
    dBudget: row.dBudget,
    pInstances: row.p.instances,
    dInstances: row.d.instances,
    pLayout: `TP${row.p.parallel.tp}/PP${row.p.parallel.pp}/DP${row.p.parallel.dp}`,
    dLayout: `TP${row.d.parallel.tp}/PP${row.d.parallel.pp}/DP${row.d.parallel.dp}`,
    qp: row.qp,
    qd: row.qd,
    qkv: row.qkv,
    q: row.q,
    bottleneck: row.bottleneck,
    ttft: row.ttftS,
    itl: row.itlS,
    remaining: row.remainingCards,
    status: row.status,
  })),
);

const pdColumns: Column[] = [
  { key: "pBudget", label: "P 卡", align: "right" },
  { key: "dBudget", label: "D 卡", align: "right" },
  { key: "pInstances", label: "P 实例", align: "right" },
  { key: "dInstances", label: "D 实例", align: "right" },
  { key: "pLayout", label: "P 布局" },
  { key: "dLayout", label: "D 布局" },
  { key: "qp", label: "Qp", align: "right", format: (row) => fmtTps(row.qp as number | null, 2) },
  { key: "qd", label: "Qd", align: "right", format: (row) => fmtTps(row.qd as number | null, 2) },
  { key: "qkv", label: "Qkv", align: "right", format: (row) => fmtTps(row.qkv as number | null, 2) },
  { key: "q", label: "Q", align: "right", format: (row) => fmtTps(row.q as number | null, 2) },
  { key: "bottleneck", label: "瓶颈" },
  { key: "ttft", label: "TTFT", align: "right", format: (row) => fmtMs(row.ttft as number | null, 0) },
  { key: "itl", label: "ITL", align: "right", format: (row) => fmtMs(row.itl as number | null, 2) },
  { key: "remaining", label: "剩余卡", align: "right" },
  { key: "status", label: "状态", format: (row) => statusLabel(String(row.status)) },
];

watch(
  () => run.pdResults,
  () => {
    selectedIndex.value = 0;
  },
);

function runPd(): void {
  const usable = (candidate: (typeof run.candidates)[number]) =>
    candidate.status === "OK" || candidate.status === "SLO_FAIL";
  const pCandidates = run.candidates
    .filter((candidate) => candidate.deviceId === pDevice.value && usable(candidate))
    .sort((a, b) => (b.qps ?? 0) - (a.qps ?? 0))
    .slice(0, 24);
  const dCandidates = run.candidates
    .filter((candidate) => candidate.deviceId === dDevice.value && usable(candidate))
    .sort((a, b) => (b.qps ?? 0) - (a.qps ?? 0))
    .slice(0, 24);
  const scene = {
    ...scenario.snapshot,
    runtime: { ...scenario.snapshot.runtime, firstToken: firstToken.value },
    pd: {
      ...scenario.snapshot.pd,
      budget: budget.value,
      pDeviceId: pDevice.value,
      dDeviceId: dDevice.value,
      linkGBs: linkGBs.value,
      setupUs: setupUs.value,
    },
  };
  run.startPd(scene, {
    pCandidates: deepSearch.value || !pCandidates.length ? undefined : pCandidates,
    dCandidates: deepSearch.value || !dCandidates.length ? undefined : dCandidates,
    deepSearch: deepSearch.value,
    budget: budget.value,
    step: step.value,
    linkGBs: linkGBs.value,
    setupUs: setupUs.value,
    arrivalRps: arrivalRps.value,
    firstToken: firstToken.value,
    maxResults: maxResults.value,
  });
}

function selectRow(row: Record<string, unknown>): void {
  const index = row.__index;
  if (typeof index === "number") selectedIndex.value = index;
}

function savePlan(): void {
  if (!selected.value) return;
  if (plans.value.length >= 5) {
    ui.toast("最多保存 5 组，请先移除一组");
    return;
  }
  plans.value = [...plans.value, selected.value];
  ui.toast("已保存至本次会话");
}

function removePlan(index: number): void {
  plans.value = plans.value.filter((_, i) => i !== index);
}

const pDeviceSpec = computed(() => getDevice(pDevice.value));
const dDeviceSpec = computed(() => getDevice(dDevice.value));
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>PD 分离</h1>
        <div class="sub">
          预算 {{ budget }} 卡 · P → D {{ pDevice }} → {{ dDevice }} · 连接器 {{ linkGBs }} GB/s · 首 token
          {{ firstToken }} · step {{ step }}
        </div>
      </div>
      <div class="page-actions">
        <button :disabled="run.status === 'running' || run.status === 'partial'" @click="runPd">独立寻优</button>
        <button class="primary" :disabled="!selected" @click="savePlan">保存方案 {{ plans.length }}/5</button>
      </div>
    </div>

    <div class="card" style="margin-bottom: 16px">
      <div class="form-grid">
        <label class="field full">
          总预算 · {{ budget }} 卡
          <input v-model.number="budget" type="range" :min="8" :max="budgetMax" step="8" />
        </label>
        <label class="field">
          P 设备
          <select v-model="pDevice">
            <option v-for="device in scenario.devices" :key="device.id" :value="device.id">{{ device.name }}</option>
          </select>
        </label>
        <label class="field">
          D 设备
          <select v-model="dDevice">
            <option v-for="device in scenario.devices" :key="device.id" :value="device.id">{{ device.name }}</option>
          </select>
        </label>
        <label class="field">
          KV 链路 GB/s
          <input v-model.number="linkGBs" type="number" min="0.1" step="1" />
        </label>
        <label class="field">
          连接启动 µs
          <input v-model.number="setupUs" type="number" min="0" step="1" />
        </label>
        <label class="field">
          预算步长
          <select v-model.number="step">
            <option :value="8">8 卡</option>
            <option :value="16">16 卡</option>
            <option :value="32">32 卡</option>
            <option :value="64">64 卡</option>
          </select>
        </label>
        <label class="field">
          首 token
          <select v-model="firstToken">
            <option value="P">P（D 服务 O−1）</option>
            <option value="D">D（交接+首步进 TTFT）</option>
          </select>
        </label>
        <label class="field full">
          <span><input v-model="deepSearch" type="checkbox" /> P/D 两侧独立重扫 TP/PP/DP/PCP/DCP/EP/Batch（较慢）</span>
        </label>
        <label class="field">
          目标到达 req/s
          <input v-model.number="arrivalRps" type="number" min="0" step="0.1" />
        </label>
        <label class="field">
          返回上限
          <input v-model.number="maxResults" type="number" min="1" max="200" step="10" />
        </label>
        <div class="field">
          P 规格
          <small>{{ pDeviceSpec ? `${deviceMemoryLabel(pDeviceSpec)} · ${(pDeviceSpec.denseFlops / 1e12).toFixed(0)} TFLOP/s` : "—" }}</small>
        </div>
        <div class="field">
          D 规格
          <small>{{ dDeviceSpec ? `${deviceMemoryLabel(dDeviceSpec)} · ${(dDeviceSpec.denseFlops / 1e12).toFixed(0)} TFLOP/s` : "—" }}</small>
        </div>
      </div>
      <div class="notice" style="margin-top: 10px">
        交互算例 C 使用文档给定常量（P 4096 prompt tok/s/卡、D 64 output tok/s/卡、每请求 4 GB、10 µs 启动），只验证单位与预算；
        引擎搜索使用所选候选的实际 shape 与显存。两者不可混作同一结论。
      </div>
      <div v-if="topology && budget > topology.cards" class="notice warn" style="margin-top: 10px">
        预算 {{ budget }} die 超过单节点 {{ topology.cards }} die；PD 按
        {{ Math.ceil(budget / topology.cards) }} 个 A3 节点枚举。
      </div>
    </div>

    <div v-if="run.status === 'running' || run.status === 'partial'" class="notice" style="margin-bottom: 16px">
      正在枚举预算与两侧布局…
    </div>
    <div v-if="run.error" class="notice warn" style="margin-bottom: 16px">{{ run.error.code }} · {{ run.error.message }}</div>

    <div v-if="selected" class="grid stats">
      <div class="kpi">
        <div class="kpi-label">系统吞吐</div>
        <div class="kpi-value">{{ fmtTps(selected.q, 2) }}<small>req/s</small></div>
        <div class="kpi-foot">瓶颈 {{ selected.bottleneck }} · 剩余 {{ selected.remainingCards }} 卡 · <span class="tag" :class="statusClass(selected.status)">{{ statusLabel(selected.status) }}</span></div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Prefill 容量</div>
        <div class="kpi-value">{{ fmtTps(selected.qp, 2) }}<small>req/s</small></div>
        <div class="kpi-foot">{{ selected.p.instances }} 实例 · {{ selected.p.usedCards }} 卡</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Decode 容量</div>
        <div class="kpi-value">{{ fmtTps(selected.qd, 2) }}<small>req/s</small></div>
        <div class="kpi-foot">{{ selected.d.instances }} 实例 · {{ selected.d.usedCards }} 卡</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">KV 连接器</div>
        <div class="kpi-value">{{ fmtTps(selected.qkv, 2) }}<small>req/s</small></div>
        <div class="kpi-foot">{{ fmtBytes(selected.kvBytesPerRequest) }} / 请求 · {{ linkGBs }} GB/s</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">TTFT / ITL</div>
        <div class="kpi-value">{{ fmtMs(selected.ttftS, 0) }}<small>p99</small></div>
        <div class="kpi-foot">ITL {{ fmtMs(selected.itlS, 2) }} · E2E {{ fmtMs(selected.e2eS, 0) }}</div>
      </div>
    </div>
    <div v-else class="empty" style="margin-bottom: 16px">
      还没有 PD 结果。点击“独立寻优”枚举预算与实例布局。
    </div>

    <div class="grid charts">
      <ChartFrame title="引擎 P:D 预算扫描" subtitle="按实际候选 shape 估算；只展示前 K 个可行解" filename="pd-engine">
        <SvgPlot v-if="engineSeries.length" :series="engineSeries" x-label="P 卡数" y-label="req/s" />
        <div v-else class="chart-empty">尚无引擎结果</div>
      </ChartFrame>
      <ChartFrame title="交互算例 C · 单位与预算校验" subtitle="4096 / 64 tok/s/卡 · 4 GB / 请求 · D 发首 token" filename="pd-example">
        <SvgPlot :series="exampleSeries" x-label="P 卡数" y-label="req/s" />
      </ChartFrame>
    </div>

    <CostTable
      title="配比明细"
      :columns="pdColumns"
      :rows="pdRows"
      row-key="__index"
      clickable
      filename="pd-plans"
      @select="selectRow"
    />

    <div class="card" style="margin-top: 16px">
      <div class="card-head"><h2>已保存方案</h2><span class="tag">{{ plans.length }}/5</span></div>
      <div v-if="plans.length === 0" class="empty">选择一行后保存；最多 5 组，第六组需替换。</div>
      <div v-else class="scroll">
        <table>
          <thead><tr><th>P → D</th><th>P:D</th><th>实例</th><th>Q</th><th>瓶颈</th><th>TTFT/ITL</th><th></th></tr></thead>
          <tbody>
            <tr v-for="(plan, index) in plans" :key="`${plan.id}-${index}`">
              <td>{{ plan.p.deviceId }} → {{ plan.d.deviceId }}</td>
              <td>{{ plan.pBudget }} : {{ plan.dBudget }}</td>
              <td>{{ plan.p.instances }} / {{ plan.d.instances }}</td>
              <td>{{ fmtTps(plan.q, 2) }}</td>
              <td>{{ plan.bottleneck }}</td>
              <td>{{ fmtMs(plan.ttftS, 0) }} / {{ fmtMs(plan.itlS, 2) }}</td>
              <td><button class="small" @click="removePlan(index)">移除</button></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>
