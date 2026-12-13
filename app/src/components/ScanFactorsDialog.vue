<script setup lang="ts">
import { ref, watch } from "vue";
import type { ScanGrid } from "../core/engine";

const props = defineProps<{
  open: boolean;
  grid: ScanGrid;
  maxCandidates: number;
  tpOptions: number[];
  ppOptions: number[];
  dpOptions: number[];
  pcpOptions: number[];
  dcpOptions: number[];
  epOptions: number[];
  batchOptions: number[];
}>();

const emit = defineEmits<{
  (event: "close"): void;
  (event: "apply", grid: ScanGrid, maxCandidates: number): void;
}>();

const local = ref<ScanGrid>(clone(props.grid));
const maxCandidates = ref(props.maxCandidates);

function clone(value: ScanGrid): ScanGrid {
  return JSON.parse(JSON.stringify(value)) as ScanGrid;
}

watch(
  () => props.open,
  (open) => {
    if (open) {
      local.value = clone(props.grid);
      maxCandidates.value = props.maxCandidates;
    }
  },
);

type Axis = "tp" | "pp" | "dp" | "pcp" | "dcp" | "ep" | "batch";

const rows: Array<{ key: Axis; label: string; hint: string }> = [
  { key: "tp", label: "TP", hint: "张量并行 / Q 头切分" },
  { key: "pp", label: "PP", hint: "流水 stage 数" },
  { key: "dp", label: "DP", hint: "数据并行副本" },
  { key: "pcp", label: "PCP", hint: "Prefill 序列并行" },
  { key: "dcp", label: "DCP", hint: "Decode KV 历史分片" },
  { key: "ep", label: "EP", hint: "专家并行组大小" },
  { key: "batch", label: "Batch", hint: "每副本批大小" },
];

function optionsFor(key: Axis): number[] {
  switch (key) {
    case "tp":
      return props.tpOptions;
    case "pp":
      return props.ppOptions;
    case "dp":
      return props.dpOptions;
    case "pcp":
      return props.pcpOptions;
    case "dcp":
      return props.dcpOptions;
    case "ep":
      return props.epOptions;
    case "batch":
      return props.batchOptions;
  }
}

function selected(key: Axis): number[] {
  return local.value[key] ?? [];
}

function toggle(key: Axis, value: number): void {
  const current = new Set(selected(key));
  if (current.has(value)) {
    if (current.size === 1) return;
    current.delete(value);
  } else {
    current.add(value);
  }
  local.value = { ...local.value, [key]: [...current].sort((a, b) => a - b) };
}

function selectAll(key: Axis): void {
  local.value = { ...local.value, [key]: [...optionsFor(key)] };
}

function clearAll(key: Axis): void {
  local.value = { ...local.value, [key]: [optionsFor(key)[0] ?? 1] };
}

function apply(): void {
  emit("apply", clone(local.value), Math.max(1, Math.min(2000, maxCandidates.value)));
}
</script>

<template>
  <template v-if="open">
    <div class="drawer-backdrop" style="z-index: 60" @click="emit('close')"></div>
    <div class="modal-card" role="dialog" aria-label="搜索因素">
      <div class="row between" style="margin-bottom: 6px">
        <div>
          <h2>搜索因素</h2>
          <div class="sub">只改变候选网格，不改冻结场景；非法组合由引擎返回路径与拒绝原因。</div>
        </div>
        <button class="ghost" @click="emit('close')">关闭</button>
      </div>

      <div class="modal-body">
        <div class="factor-list" style="margin: 16px 0">
          <div v-for="row in rows" :key="row.key" class="factor-row">
            <div class="factor-label">
              <b>{{ row.label }}</b>
              <span class="sub">{{ row.hint }}</span>
            </div>
            <div class="chips">
              <button
                v-for="value in optionsFor(row.key)"
                :key="`${row.key}-${value}`"
                class="chip"
                :class="{ on: selected(row.key).includes(value) }"
                @click="toggle(row.key, value)"
              >
                {{ value }}
              </button>
            </div>
            <div class="factor-actions">
              <button class="small ghost" @click="selectAll(row.key)">全选</button>
              <button class="small ghost" @click="clearAll(row.key)">最少</button>
            </div>
          </div>
        </div>

        <div class="form-grid">
          <label class="field">
            最大候选数
            <input v-model.number="maxCandidates" type="number" min="1" max="2000" step="20" />
          </label>
          <div class="field">
            说明
            <small>候选越多搜索越慢；Worker 会分批回传。截断会在覆盖率中标记。</small>
          </div>
        </div>
      </div>

      <div class="row end" style="margin-top: 20px">
        <button @click="emit('close')">取消</button>
        <button class="primary" @click="apply">应用并搜索</button>
      </div>
    </div>
  </template>
</template>
