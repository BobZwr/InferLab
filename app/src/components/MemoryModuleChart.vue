<script setup lang="ts">
import { computed, ref } from "vue";
import type { MemoryModuleRow } from "../core/memoryModules";
import { fmtBytes } from "../ui/format";

const props = defineProps<{ rows: MemoryModuleRow[] }>();
const logScale = ref(true);

const maxLinear = computed(() =>
  Math.max(
    1,
    ...props.rows.flatMap((row) => [row.capacityBytes, row.readBytes]),
  ),
);
const maxLog = computed(() => Math.log10(maxLinear.value + 1));

function barWidth(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return "0%";
  if (logScale.value) {
    return `${Math.max(1.5, (Math.log10(value + 1) / maxLog.value) * 100)}%`;
  }
  return `${Math.max(0.6, (value / maxLinear.value) * 100)}%`;
}

function ratioLabel(row: MemoryModuleRow): string {
  if (row.capacityBytes <= 0) return "—";
  return `${((row.readBytes / row.capacityBytes) * 100).toFixed(1)}%`;
}
</script>

<template>
  <div class="mem-module-chart">
    <div class="mem-chart-head">
      <div class="legend">
        <span><i class="swatch cap"></i>Capacity（峰值容量）</span>
        <span><i class="swatch read"></i>Read / step（decode 单步 HBM 流量）</span>
      </div>
      <label class="row" style="font-size: 12px; color: var(--muted)">
        <input v-model="logScale" type="checkbox" /> 对数刻度
      </label>
    </div>
    <div class="mem-rows">
      <div
        v-for="row in rows"
        :key="row.id"
        class="mem-row"
        :title="`${row.label}\nCapacity: ${fmtBytes(row.capacityBytes)}\nRead/step: ${fmtBytes(row.readBytes)}\nRead/Capacity: ${ratioLabel(row)}\n${row.detail}`"
      >
        <div class="mem-label">
          <b>{{ row.label }}</b>
          <span class="sub">{{ ratioLabel(row) }}</span>
        </div>
        <div class="mem-bars">
          <div class="mem-bar-line">
            <div class="mem-bar-track">
              <i class="mem-bar cap" :style="{ width: barWidth(row.capacityBytes) }"></i>
            </div>
            <span class="mem-value">{{ fmtBytes(row.capacityBytes) }}</span>
          </div>
          <div class="mem-bar-line">
            <div class="mem-bar-track">
              <i class="mem-bar read" :style="{ width: barWidth(row.readBytes) }"></i>
            </div>
            <span class="mem-value">{{ fmtBytes(row.readBytes) }}</span>
          </div>
        </div>
      </div>
    </div>
    <div class="sub mem-note">
      Capacity = 模型模块权重容量 + KV / 线性状态 / Host 表容量；Read = decode 单步算子账 HBM 流量按同一模块归属（Attention KV 读取单独归入 KV Cache，MTP 草稿层含自身 KV 读取）。悬停查看模块说明；Read/Capacity 可判断该模块每步被读取的倍数。运行缓冲 / workspace / 预留见上方显存 KPI。
    </div>
  </div>
</template>

<style scoped>
.mem-module-chart {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.mem-chart-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.mem-chart-head .legend {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--muted);
}
.swatch {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-right: 4px;
  vertical-align: -1px;
}
.swatch.cap {
  background: #365ee9;
}
.swatch.read {
  background: #f0a044;
}
.mem-rows {
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.mem-row {
  display: grid;
  grid-template-columns: 136px 1fr;
  gap: 10px;
  align-items: center;
}
.mem-label {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}
.mem-label b {
  font-size: 13px;
  font-weight: 600;
}
.mem-label .sub {
  font-size: 11px;
}
.mem-bars {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.mem-bar-line {
  display: grid;
  grid-template-columns: 1fr 78px;
  gap: 8px;
  align-items: center;
}
.mem-bar-track {
  height: 12px;
  border-radius: 3px;
  background: color-mix(in srgb, var(--line) 45%, transparent);
  overflow: hidden;
}
.mem-bar {
  display: block;
  height: 100%;
  border-radius: 3px;
  min-width: 1px;
}
.mem-bar.cap {
  background: #365ee9;
}
.mem-bar.read {
  background: #f0a044;
}
.mem-value {
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  color: var(--muted);
  white-space: nowrap;
  text-align: right;
}
.mem-note {
  line-height: 1.45;
}
@media (max-width: 640px) {
  .mem-row {
    grid-template-columns: 104px 1fr;
  }
  .mem-bar-line {
    grid-template-columns: 1fr 66px;
  }
}
</style>
