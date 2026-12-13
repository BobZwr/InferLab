<script setup lang="ts">
import { provide, reactive, ref } from "vue";
import { useUiStore } from "../stores/ui";
import { downloadSvgPng } from "../export/png";
import { CHART_CONTROLS, type ChartControls } from "./chartControls";

const props = withDefaults(
  defineProps<{
    title?: string;
    subtitle?: string;
    width?: number;
    height?: number;
    filename?: string;
  }>(),
  { width: 800, height: 360, filename: "chart" },
);

const ui = useUiStore();
const container = ref<HTMLDivElement | null>(null);
const svg = ref<SVGSVGElement | null>(null);
const controls = reactive<ChartControls>({
  zoomBy: () => {},
  reset: () => {},
  zoomed: false,
  panning: false,
});
provide(CHART_CONTROLS, controls);

function reset(): void {
  controls.reset();
}

function zoomBy(factor: number): void {
  controls.zoomBy(factor);
}

async function exportPng(): Promise<void> {
  if (!svg.value) return;
  await downloadSvgPng(svg.value, `${props.filename}.png`, {
    dark: ui.theme === "dark",
    scale: 2,
  });
}

async function fullscreen(): Promise<void> {
  if (!container.value) return;
  if (document.fullscreenElement) await document.exitFullscreen();
  else await container.value.requestFullscreen?.();
}

defineExpose({ reset, exportPng });
</script>

<template>
  <div ref="container" class="chart-frame">
    <div class="chart-toolbar">
      <div>
        <b v-if="title" style="color: var(--text)">{{ title }}</b>
        <span v-if="subtitle"> · {{ subtitle }}</span>
      </div>
      <div class="actions">
        <span class="chart-hint">滚轮缩放 · 左键框选 · 放大后右键平移</span>
        <button title="缩小" :disabled="!controls.zoomed" @click="zoomBy(1 / 1.2)">−</button>
        <button title="放大" @click="zoomBy(1.2)">＋</button>
        <button title="复位" @click="reset">复位</button>
        <button title="全屏" @click="fullscreen">全屏</button>
        <button title="导出 2× PNG" @click="exportPng">PNG</button>
      </div>
    </div>
    <div
      class="chart-canvas"
      :class="{ panning: controls.panning }"
      @dblclick="reset"
      @contextmenu.prevent
    >
      <svg ref="svg" :viewBox="`0 0 ${width} ${height}`" role="img" :aria-label="title || 'chart'">
        <slot />
      </svg>
    </div>
  </div>
</template>
