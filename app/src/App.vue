<script setup lang="ts">
import { computed, onMounted } from "vue";
import { useRoute, useRouter } from "vue-router";
import { useScenarioStore } from "./stores/scenario";
import { useRunStore } from "./stores/run";
import { useUiStore } from "./stores/ui";
import ScenarioDrawer from "./components/ScenarioDrawer.vue";
import WorkspaceBar from "./components/WorkspaceBar.vue";
import { SCENARIO_PRESETS, buildPreset, createRealScene } from "./catalog";
import { buildReport, downloadJson } from "./export/report";
import { downloadWorkbook } from "./export/workbook";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const route = useRoute();
const router = useRouter();

const nav = [
  { path: "/overview", label: "总览与帕累托" },
  { path: "/structure", label: "模型结构" },
  { path: "/operators", label: "算子分析" },
  { path: "/parallel", label: "并行策略" },
  { path: "/pd", label: "PD 分离" },
  { path: "/sensitivity", label: "敏感性扫描" },
  { path: "/endtoend", label: "端到端 SLO" },
  { path: "/bench", label: "实测对比" },
  { path: "/trace", label: "真实数据集" },
  { path: "/assets", label: "资产管理" },
];

const title = computed(() => String(route.meta.title ?? "总览与帕累托"));
const running = computed(() => run.status === "running" || run.status === "partial");
const statusText = computed(() => {
  if (run.stale) return "待重算";
  switch (run.status) {
    case "running":
      return "搜索中";
    case "partial":
      return "部分结果";
    case "done":
      return "已完成";
    case "error":
      return "错误";
    case "cancelled":
      return "已取消";
    default:
      return "未运行";
  }
});

onMounted(() => {
  ui.initDevices(scenario.snapshot.devices);
  if (run.status === "idle") run.startScan(scenario.snapshot);
});

function setMode(mode: "theory" | "expected"): void {
  if (scenario.draft.mode === mode) return;
  const ok = scenario.apply({ ...scenario.draft, mode });
  if (ok) {
    run.markStale();
    run.startScan(scenario.snapshot);
  } else {
    ui.toast(scenario.lastError ?? "场景校验失败");
  }
}

function applyPreset(id: (typeof SCENARIO_PRESETS)[number]["id"]): void {
  const next = buildPreset(id, createRealScene());
  if (!scenario.apply(next)) {
    ui.toast(scenario.lastError ?? "预置场景校验失败");
    return;
  }
  ui.initDevices(scenario.snapshot.devices);
  run.startScan(scenario.snapshot);
  ui.toast(`已应用 ${SCENARIO_PRESETS.find((item) => item.id === id)?.name ?? id}`);
  ui.configOpen = false;
}

function onApplied(): void {
  ui.initDevices(scenario.snapshot.devices);
  run.startScan(scenario.snapshot);
}

function closeMenu(event: Event): void {
  const target = event.currentTarget as HTMLElement | null;
  target?.closest("details")?.removeAttribute("open");
}

function onNavChange(event: Event): void {
  const value = (event.target as HTMLSelectElement).value;
  if (value) void router.push(value);
}

function runScan(): void {
  run.startScan(scenario.snapshot);
}

function exportReport(): void {
  const report = buildReport({
    runId: run.runId,
    scene: scenario.snapshot,
    sceneHash: scenario.sceneHash,
    candidates: run.candidates,
    selected: run.selectedCandidate,
    rejected: run.rejected,
    coverage: run.coverage,
    searchSpace: run.coverage?.grid ?? "manual",
    traceSummary: run.traceRequests.length
      ? {
          requests: run.traceRequests.length,
          synthetic: run.traceRequests.some((request) => request.synthetic),
          firstArrivalMs: Math.min(...run.traceRequests.map((request) => request.arrivalMs)),
          lastArrivalMs: Math.max(...run.traceRequests.map((request) => request.arrivalMs)),
        }
      : null,
    measuredSummary: run.measuredRows.length
      ? {
          rows: run.measuredRows.length,
          sources: [...new Set(run.measuredRows.map((row) => row.source))],
          devices: [...new Set(run.measuredRows.map((row) => row.deviceId))],
        }
      : null,
    generatedAt: new Date().toISOString(),
  });
  downloadJson("inference-report.json", report);
  ui.toast("已导出 JSON 报告");
}

async function exportOps(): Promise<void> {
  const selected = run.selectedCandidate;
  if (!selected) {
    ui.toast("先选择一个候选");
    return;
  }
  const rows = selected.opCosts.map((op) => ({
    id: op.id,
    layer: op.layer,
    phase: op.phase,
    kind: op.kind,
    bound: op.bound,
    flops: op.flops,
    hbmBytes: op.hbmBytes,
    wireBytes: op.wireBytes,
    durationUs: op.durationS * 1e6,
    formula: op.formulaId,
    assumptions: op.assumptions.join(" | "),
  }));
  await downloadWorkbook(
    [
      {
        name: "operators",
        columns: [
          { header: "ID", key: "id", width: 38 },
          { header: "Layer", key: "layer", width: 8 },
          { header: "Phase", key: "phase", width: 8 },
          { header: "Kind", key: "kind", width: 20 },
          { header: "Bound", key: "bound", width: 10 },
          { header: "FLOPs", key: "flops", width: 16 },
          { header: "HBM bytes", key: "hbmBytes", width: 16 },
          { header: "Wire bytes", key: "wireBytes", width: 14 },
          { header: "Duration µs", key: "durationUs", width: 14 },
          { header: "Formula", key: "formula", width: 24 },
          { header: "Assumptions", key: "assumptions", width: 60 },
        ],
        rows,
      },
    ],
    "operators.xlsx",
  );
  ui.toast("已导出算子账 XLSX");
}
</script>

<template>
  <div class="layout">
    <aside class="sidebar">
      <div class="brand"><span class="brand-mark"></span>Inference Lab</div>
      <div class="sidecap">推理部署估算</div>
      <nav class="nav">
        <router-link v-for="item in nav" :key="item.path" :to="item.path">
          <span class="nav-dot"></span>{{ item.label }}
        </router-link>
      </nav>
      <div class="sidebar-foot">
        <b>离线单页估算器</b><br />
        真实资产仍为 partial，未上机验证。<br />
        版本 1.0 · engine-1.0
      </div>
    </aside>
    <div class="main">
      <header class="topbar">
        <div class="topbar-left">
          <select
            class="mobile-nav"
            :value="route.path"
            aria-label="页面导航"
            @change="onNavChange"
          >
            <option v-for="item in nav" :key="item.path" :value="item.path">{{ item.label }}</option>
          </select>
          <span class="crumb">工作空间 / <b>{{ title }}</b></span>
          <span class="tag" :class="scenario.snapshot.mode === 'theory' ? '' : 'warn'">
            {{ scenario.snapshot.mode === "theory" ? "理论" : "预期" }}
          </span>
          <span v-if="run.stale" class="tag warn">待重算</span>
        </div>
        <div class="topbar-right">
          <span class="status-pill" :class="run.status">
            <span v-if="running" class="dot pulse" style="background: currentColor"></span>
            {{ statusText }}
          </span>
          <div class="tabs">
            <button :class="{ on: scenario.snapshot.mode === 'expected' }" @click="setMode('expected')">预期</button>
            <button :class="{ on: scenario.snapshot.mode === 'theory' }" @click="setMode('theory')">理论</button>
          </div>
          <button class="primary" :disabled="running" @click="runScan">运行</button>
          <button :disabled="!running" @click="run.cancel()">取消</button>
          <button class="ghost" @click="ui.configOpen = true">场景配置</button>
          <details class="menu">
            <summary>更多</summary>
            <div class="menu-body">
              <button @click="ui.toggleTheme(); closeMenu($event)">{{ ui.theme === "light" ? "切换暗色" : "切换亮色" }}</button>
              <button @click="exportReport(); closeMenu($event)">报告 JSON</button>
              <button @click="exportOps(); closeMenu($event)">算子 XLSX</button>
              <button @click="applyPreset('deepseek-v4.1-flash-native'); closeMenu($event)">V4.1-Flash · 原生 BF16</button>
              <button @click="applyPreset('deepseek-v4.1-flash-w8a8'); closeMenu($event)">V4.1-Flash · W8A8</button>
              <button @click="applyPreset('deepseek-v4.1-flash-fp4'); closeMenu($event)">V4.1-Flash · FP4</button>
            </div>
          </details>
        </div>
      </header>
      <WorkspaceBar v-if="route.path !== '/assets'" />
      <div class="content">
        <router-view />
        <footer class="sub" style="margin-top: 26px">
          Inference Lab / 离线估算器 · 未校准结果必须与实测隔离 · 每个数字都可沿 candidate → rank → layer → op → formula 追溯
        </footer>
      </div>
    </div>
    <ScenarioDrawer @close="ui.configOpen = false" @applied="onApplied" />
    <div v-if="ui.toastText" class="toast">{{ ui.toastText }}</div>
  </div>
</template>
