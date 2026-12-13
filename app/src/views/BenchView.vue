<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { getDevice } from "../catalog";
import { estimateCandidate } from "../core/engine";
import { compareMeasured, demoBenchmarkRows, parseBenchmarkText } from "../compare/measured";
import { precisionMatrix, matrixStats, PRECISIONS, type MatrixStatus } from "../compare/matrix";
import CostTable, { type Column } from "../components/CostTable.vue";
import { fmtNumber, fmtUs } from "../ui/format";
import type { BenchmarkRow, OpCost } from "../schema/types";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const issues = ref<string[]>([]);
const fileName = ref("");
const benchDeviceId = ref("");

const selected = computed(() => run.selectedCandidate);
const device = computed(() => getDevice(benchDeviceId.value));

watch(
  () => selected.value?.deviceId,
  (value) => {
    if (!benchDeviceId.value) benchDeviceId.value = value ?? scenario.snapshot.devices[0] ?? "";
  },
  { immediate: true },
);

const theoryCandidate = computed(() => {
  if (!selected.value) return null;
  try {
    return estimateCandidate({
      scene: { ...scenario.snapshot, mode: "theory", efficiencyId: null },
      deviceId: selected.value.deviceId,
      parallel: selected.value.plan.parallel,
      batchPerReplica: selected.value.plan.batchPerReplica,
    });
  } catch {
    return null;
  }
});

function findOp(ops: OpCost[], row: BenchmarkRow, deviceId: string): OpCost | null {
  if (row.deviceId !== "unknown" && row.deviceId !== deviceId) return null;
  const shapeOf = (item: OpCost) =>
    Object.entries(item.shape)
      .filter(([, value]) => Number.isFinite(value) && value !== 0)
      .map(([key, value]) => `${key}=${value}`)
      .join(" ");
  const sameOp = ops.filter((item) => item.kind === row.opId || item.id === row.opId);
  const sameShape = sameOp.filter((item) => shapeOf(item) === row.shape);
  const dtype = row.dtype.toUpperCase();
  const exact = sameShape.find(
    (item) => dtype === "UNKNOWN" || item.dtype.toUpperCase().includes(dtype),
  );
  return exact ?? sameShape[0] ?? sameOp[0] ?? null;
}

const comparisons = computed(() =>
  run.measuredRows.map((row) => {
    const deviceId = selected.value?.deviceId ?? "";
    const op = findOp(selected.value?.opCosts ?? [], row, deviceId);
    const theory = findOp(theoryCandidate.value?.opCosts ?? [], row, deviceId);
    return compareMeasured(
      row,
      op ? op.durationS * 1e6 : null,
      theory ? theory.durationS * 1e6 : null,
    );
  }),
);

const rows = computed(() =>
  comparisons.value.map((item, index) => ({
    __index: index,
    opId: item.row.opId,
    shape: item.row.shape,
    dtype: item.row.dtype,
    deviceUs: item.row.deviceUs,
    eagerUs: item.row.eagerUs,
    predictedUs: item.predictedUs,
    theoryUs: item.theoryUs,
    error: item.errorRatio,
    attainment: item.attainment,
    audit: item.audit,
    source: item.row.source,
  })),
);

const columns: Column[] = [
  { key: "opId", label: "算子" },
  { key: "shape", label: "Shape" },
  { key: "dtype", label: "dtype" },
  { key: "deviceUs", label: "device µs", align: "right", format: (row) => fmtNumber(row.deviceUs as number, 2) },
  { key: "eagerUs", label: "eager µs", align: "right", format: (row) => fmtNumber(row.eagerUs as number, 2) },
  { key: "predictedUs", label: "预测 µs", align: "right", format: (row) => fmtNumber(row.predictedUs as number, 2) },
  { key: "theoryUs", label: "理论 µs", align: "right", format: (row) => fmtNumber(row.theoryUs as number, 2) },
  { key: "error", label: "有符号误差", align: "right", format: (row) => (row.error === null ? "—" : `${((row.error as number) * 100).toFixed(1)}%`) },
  { key: "attainment", label: "达成率", align: "right", format: (row) => (row.attainment === null ? "—" : `${((row.attainment as number) * 100).toFixed(0)}%`) },
  { key: "audit", label: "审计", format: (row) => (row.audit ? "是" : "—") },
  { key: "source", label: "来源" },
];

const matrixRows = computed(() => (device.value ? precisionMatrix(device.value) : []));
const matrixStatsValue = computed(() => matrixStats(matrixRows.value));
const measuredCounts = computed(() => {
  const counts = new Map<string, number>();
  for (const row of run.measuredRows) {
    counts.set(row.opId, (counts.get(row.opId) ?? 0) + 1);
  }
  return counts;
});
function measuredCount(name: string): number {
  return measuredCounts.value.get(name) ?? 0;
}
const matrixTableRows = computed(() =>
  matrixRows.value.map((row) => {
    const record: Record<string, string> = {
      operator: `${row.operator.family} / ${row.operator.name}`,
      samples: String(measuredCount(row.operator.name)),
    };
    for (const cell of row.cells) record[cell.precision] = cell.status;
    return record;
  }),
);

function cellClass(status: string): string {
  const map: Record<MatrixStatus, string> = {
    native: "tag ok",
    fallback: "tag warn",
    proxy: "tag muted",
    unsupported: "tag bad",
    na: "tag muted",
  };
  return map[status as MatrixStatus] ?? "tag muted";
}

async function importFile(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const parsed = parseBenchmarkText(text);
    run.setMeasuredRows(parsed.rows);
    issues.value = parsed.issues.map((issue) => `行 ${issue.line}: ${issue.message}`);
    fileName.value = file.name;
    ui.toast(`已导入 ${parsed.rows.length} 条实测；估算摘要不变`);
  } catch (error) {
    ui.toast(error instanceof Error ? error.message : String(error));
  }
}

function loadDemo(): void {
  if (!selected.value) {
    ui.toast("先选择一个候选");
    return;
  }
  const items = selected.value.opCosts.slice(0, 16).map((op) => ({
    opId: op.kind,
    shape: Object.entries(op.shape).map(([key, value]) => `${key}=${value}`).join(" "),
    predictedUs: op.durationS * 1e6,
  }));
  run.setMeasuredRows(demoBenchmarkRows(selected.value.deviceId, items));
  fileName.value = "demo-synthetic";
  issues.value = [];
  ui.toast("已加载演示实测；不会进入预测，也不会改变估算摘要");
}

function clearRows(): void {
  run.setMeasuredRows([]);
  fileName.value = "";
  issues.value = [];
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>实测对比</h1>
        <div class="sub">
          实测只进入 compare 模块 · 当前估算 {{ selected ? selected.id : "未选择" }} · 文件切换不改变估算摘要
        </div>
      </div>
      <div class="page-actions">
        <select v-model="benchDeviceId" aria-label="矩阵设备">
          <option v-for="item in scenario.devices" :key="item.id" :value="item.id">{{ item.name }}</option>
        </select>
        <label class="row" style="font-size: 12px; color: var(--muted)">
          实测文件
          <input type="file" accept=".json,.csv" data-testid="measured-input" @change="importFile" />
        </label>
        <button @click="loadDemo">加载演示实测</button>
        <button :disabled="run.measuredRows.length === 0" @click="clearRows">清空</button>
      </div>
    </div>

    <div class="notice" style="margin-bottom: 16px">
      联合键 = 设备修订 + 驱动 + 框架 + kernel + shape + dtype + layout + 并行组 + 计时边界。
      误差 =(预测−device)/device；达成率 = 理论/device。device≤0 拒绝，超过 100% 保留并标记审计。
      <span v-if="fileName">当前：{{ fileName }}</span>
    </div>
    <div v-if="issues.length" class="notice warn" style="margin-bottom: 16px">
      {{ issues.join("；") }}
    </div>

    <div class="grid stats" style="grid-template-columns: repeat(4, minmax(0, 1fr))">
      <div class="kpi">
        <div class="kpi-label">实测行</div>
        <div class="kpi-value">{{ run.measuredRows.length }}<small>条</small></div>
        <div class="kpi-foot">缺失单元显示“未采集”</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">有符号误差中位数</div>
        <div class="kpi-value">
          {{ comparisons.filter((item) => item.errorRatio !== null).length
            ? `${(comparisons.filter((item) => item.errorRatio !== null).map((item) => item.errorRatio!).sort((a, b) => a - b)[Math.floor(comparisons.filter((item) => item.errorRatio !== null).length / 2)] * 100).toFixed(1)}%`
            : "—" }}
        </div>
        <div class="kpi-foot">负值表示低估时延</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">审计项</div>
        <div class="kpi-value">{{ comparisons.filter((item) => item.audit).length }}<small>条</small></div>
        <div class="kpi-foot">达成率 >100% 保留原值</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">矩阵设备</div>
        <div class="kpi-value" style="font-size: 18px">{{ device?.id ?? "—" }}</div>
        <div class="kpi-foot">{{ device?.revision ?? "—" }} · {{ device?.support ?? "—" }}</div>
      </div>
    </div>

    <CostTable
      title="同形状对照"
      :columns="columns"
      :rows="rows"
      row-key="__index"
      filename="measured"
    />

    <div class="card" style="margin-top: 16px">
      <div class="card-head">
        <div>
          <h2>67 × 7 精度矩阵</h2>
          <div class="sub">状态为原生 / 回退 / 代理 / 不支持 / 不适用；实测缺失独立记录</div>
        </div>
        <div class="legend">
          <span class="tag ok">原生 {{ matrixStatsValue.native }}</span>
          <span class="tag warn">回退 {{ matrixStatsValue.fallback }}</span>
          <span class="tag muted">代理 {{ matrixStatsValue.proxy }}</span>
          <span class="tag bad">不支持 {{ matrixStatsValue.unsupported }}</span>
          <span class="tag muted">N/A {{ matrixStatsValue.na }}</span>
        </div>
      </div>
      <div class="scroll" style="max-height: 520px">
        <table>
          <thead>
            <tr>
              <th>算子</th>
              <th>实测样本</th>
              <th v-for="precision in PRECISIONS" :key="precision">{{ precision }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, index) in matrixTableRows" :key="index">
              <td>{{ row.operator }}</td>
              <td>{{ row.samples }}</td>
              <td v-for="precision in PRECISIONS" :key="precision">
                <span :class="cellClass(row[precision])">{{ row[precision] }}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="sub" style="margin-top: 10px">
        矩阵只声明支持程度；实测样本列按导入文件的 opId 计数，不把非实测状态伪装成 measured。950PR/950DT 独立实测列仍需按设备日志接入。
      </div>
    </div>

    <div class="card" style="margin-top: 16px">
      <div class="card-head"><h2>同形状切片</h2><span class="tag">{{ comparisons.length }} 条</span></div>
      <div v-if="comparisons.length === 0" class="empty">导入实测或加载演示数据后显示误差与达成率。</div>
      <div v-else class="stack">
        <div v-for="item in comparisons.slice(0, 8)" :key="`${item.row.opId}-${item.row.shape}`" class="notice">
          <b>{{ item.row.opId }}</b> · {{ item.row.shape }} · device {{ fmtUs(item.row.deviceUs / 1e6) }}
          <template v-if="item.predictedUs !== null">
            · 预测 {{ fmtUs(item.predictedUs / 1e6) }} · 误差 {{ item.errorRatio === null ? "—" : `${(item.errorRatio * 100).toFixed(1)}%` }}
          </template>
          <template v-else> · 未找到同形状预测</template>
        </div>
      </div>
    </div>
  </div>
</template>
