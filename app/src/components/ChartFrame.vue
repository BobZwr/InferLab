<script setup lang="ts">
import { computed, ref } from "vue";
import { useUiStore } from "../stores/ui";
import { downloadSvgPng } from "../export/png";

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

const emit = defineEmits<{
  (event: "boxselect", rect: { x: number; y: number; width: number; height: number }): void;
}>();

const ui = useUiStore();
const container = ref<HTMLDivElement | null>(null);
const svg = ref<SVGSVGElement | null>(null);
const scale = ref(1);
const tx = ref(0);
const ty = ref(0);
const dragging = ref(false);
const panStart = ref<{ x: number; y: number; tx: number; ty: number } | null>(null);
const boxStart = ref<{ x: number; y: number } | null>(null);
const box = ref<{ x: number; y: number; width: number; height: number } | null>(null);
const tooltip = ref("");
const tooltipPos = ref({ x: 0, y: 0 });

const transform = computed(() => `translate(${tx.value} ${ty.value}) scale(${scale.value})`);

const MIN_SCALE = 1;
const MAX_SCALE = 8;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Keep the scaled chart covering the viewBox so panning never reveals blank space. */
function clampPan(x: number, y: number, zoom: number): { x: number; y: number } {
  if (zoom <= 1) return { x: 0, y: 0 };
  // SvgPlot leaves a 20px bottom margin; clamp against the actual content box.
  const contentHeight = Math.max(1, props.height - 20);
  return {
    x: clamp(x, props.width * (1 - zoom), 0),
    y: clamp(y, props.height - contentHeight * zoom, 0),
  };
}

function setView(zoom: number, x: number, y: number): void {
  const next = clamp(zoom, MIN_SCALE, MAX_SCALE);
  const pan = clampPan(x, y, next);
  scale.value = next;
  tx.value = pan.x;
  ty.value = pan.y;
}

function reset(): void {
  scale.value = 1;
  tx.value = 0;
  ty.value = 0;
  box.value = null;
}

function zoomBy(factor: number): void {
  const next = clamp(scale.value * factor, MIN_SCALE, MAX_SCALE);
  const cx = props.width / 2;
  const cy = props.height / 2;
  setView(
    next,
    cx - ((cx - tx.value) * next) / scale.value,
    cy - ((cy - ty.value) * next) / scale.value,
  );
}

function onWheel(event: WheelEvent): void {
  event.preventDefault();
  const rect = svg.value?.getBoundingClientRect();
  if (!rect) return;
  const px = ((event.clientX - rect.left) / rect.width) * props.width;
  const py = ((event.clientY - rect.top) / rect.height) * props.height;
  const factor = event.deltaY < 0 ? 1.16 : 1 / 1.16;
  const next = clamp(scale.value * factor, MIN_SCALE, MAX_SCALE);
  setView(
    next,
    px - ((px - tx.value) * next) / scale.value,
    py - ((py - ty.value) * next) / scale.value,
  );
}

function localPoint(event: PointerEvent): { x: number; y: number } {
  const rect = svg.value?.getBoundingClientRect();
  if (!rect) return { x: 0, y: 0 };
  return {
    x: ((event.clientX - rect.left) / rect.width) * props.width,
    y: ((event.clientY - rect.top) / rect.height) * props.height,
  };
}

function onPointerDown(event: PointerEvent): void {
  if (event.button !== 0 && event.button !== 2) return;
  const point = localPoint(event);
  if (event.button === 0) {
    boxStart.value = point;
    box.value = { x: point.x, y: point.y, width: 0, height: 0 };
  } else if (scale.value > MIN_SCALE) {
    dragging.value = true;
    panStart.value = { x: event.clientX, y: event.clientY, tx: tx.value, ty: ty.value };
    (event.target as Element).setPointerCapture?.(event.pointerId);
  }
}

function onPointerMove(event: PointerEvent): void {
  if (boxStart.value) {
    const point = localPoint(event);
    box.value = {
      x: Math.min(boxStart.value.x, point.x),
      y: Math.min(boxStart.value.y, point.y),
      width: Math.abs(point.x - boxStart.value.x),
      height: Math.abs(point.y - boxStart.value.y),
    };
  } else if (dragging.value && panStart.value) {
    const pan = clampPan(
      panStart.value.tx + (event.clientX - panStart.value.x),
      panStart.value.ty + (event.clientY - panStart.value.y),
      scale.value,
    );
    tx.value = pan.x;
    ty.value = pan.y;
  }
  const target = event.target as Element | null;
  const tip = target?.closest?.("[data-tip]")?.getAttribute("data-tip");
  if (tip) {
    tooltip.value = tip;
    tooltipPos.value = { x: event.clientX + 12, y: event.clientY - 12 };
  } else {
    tooltip.value = "";
  }
}

function onPointerUp(event: PointerEvent): void {
  if (boxStart.value && box.value) {
    if (box.value.width > 8 && box.value.height > 8) {
      const b = { ...box.value };
      emit("boxselect", b);
      // The box is drawn in viewBox coordinates on top of the current view, so
      // scale it relative to the existing zoom/pan rather than the raw viewBox.
      const nextScale = clamp(
        scale.value * Math.min(props.width / b.width, props.height / b.height),
        MIN_SCALE,
        MAX_SCALE,
      );
      const contentCx = (b.x + b.width / 2 - tx.value) / scale.value;
      const contentCy = (b.y + b.height / 2 - ty.value) / scale.value;
      setView(
        nextScale,
        props.width / 2 - contentCx * nextScale,
        props.height / 2 - contentCy * nextScale,
      );
    }
    box.value = null;
    boxStart.value = null;
  }
  dragging.value = false;
  panStart.value = null;
  try {
    (event.target as Element).releasePointerCapture?.(event.pointerId);
  } catch {
    // ignore
  }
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
        <button title="缩小" :disabled="scale <= 1" @click="zoomBy(1 / 1.2)">−</button>
        <button title="放大" @click="zoomBy(1.2)">＋</button>
        <button title="复位" @click="reset">复位</button>
        <button title="全屏" @click="fullscreen">全屏</button>
        <button title="导出 2× PNG" @click="exportPng">PNG</button>
      </div>
    </div>
    <div
      class="chart-canvas"
      :class="{ panning: dragging }"
      @wheel="onWheel"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointerleave="tooltip = ''"
      @pointercancel="onPointerUp"
      @contextmenu.prevent
      @dblclick="reset"
    >
      <svg ref="svg" :viewBox="`0 0 ${width} ${height}`" role="img" :aria-label="title || 'chart'">
        <g :transform="transform">
          <slot />
        </g>
        <rect
          v-if="box"
          :x="box.x"
          :y="box.y"
          :width="box.width"
          :height="box.height"
          fill="rgba(54,94,233,.12)"
          stroke="var(--blue)"
          stroke-dasharray="4 3"
        />
      </svg>
    </div>
    <div v-if="tooltip" class="tooltip" :style="{ left: `${tooltipPos.x}px`, top: `${tooltipPos.y}px` }">
      {{ tooltip }}
    </div>
  </div>
</template>
