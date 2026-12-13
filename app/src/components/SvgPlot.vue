<script setup lang="ts">
import { computed, ref, watch } from "vue";

export interface PlotPoint {
  x: number;
  y: number;
  label: string;
  selected?: boolean;
  opacity?: number;
  id?: string;
}

export interface PlotSeries {
  id: string;
  label: string;
  color: string;
  kind: "scatter" | "line" | "dashed";
  points: PlotPoint[];
}

const props = withDefaults(
  defineProps<{
    series: PlotSeries[];
    xLabel: string;
    yLabel: string;
    width?: number;
    height?: number;
    xLog?: boolean;
    yLog?: boolean;
    xFormat?: (value: number) => string;
    yFormat?: (value: number) => string;
  }>(),
  { width: 800, height: 340 },
);

const emit = defineEmits<{ (event: "point", point: PlotPoint): void }>();

const margin = { left: 62, right: 18, top: 34, bottom: 40 };
const hidden = ref<Set<string>>(new Set());
const plotRect = ref<SVGRectElement | null>(null);

interface HoverLine {
  label: string;
  color: string;
  value: string;
}

interface HoverState {
  px: number;
  header: string;
  lines: HoverLine[];
  hits: Array<{ x: number; y: number; color: string }>;
  tooltipX: number;
  tooltipY: number;
  tooltipWidth: number;
  tooltipHeight: number;
}

const hovered = ref<HoverState | null>(null);

function nice(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e9) return `${(value / 1e9).toFixed(1)}G`;
  if (abs >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 1) return value.toFixed(1);
  return value.toFixed(2);
}

const xFmt = computed(() => props.xFormat ?? nice);
const yFmt = computed(() => props.yFormat ?? nice);

watch(
  () => props.series.map((series) => series.id).join("|"),
  () => {
    const ids = new Set(props.series.map((series) => series.id));
    hidden.value = new Set([...hidden.value].filter((id) => ids.has(id)));
    hovered.value = null;
  },
);

const visibleSeries = computed(() =>
  props.series.filter((series) => !hidden.value.has(series.id)),
);
const points = computed(() => visibleSeries.value.flatMap((series) => series.points));
const hasData = computed(() => points.value.length > 0);

function tx(value: number): number {
  return props.xLog ? Math.log10(Math.max(1e-12, value)) : value;
}

function ty(value: number): number {
  return props.yLog ? Math.log10(Math.max(1e-12, value)) : value;
}

const domain = computed(() => {
  const xs = points.value.map((point) => tx(point.x)).filter(Number.isFinite);
  const ys = points.value.map((point) => ty(point.y)).filter(Number.isFinite);
  let xMin = xs.length ? Math.min(...xs) : 0;
  let xMax = xs.length ? Math.max(...xs) : 1;
  let yMin = ys.length ? Math.min(...ys) : 0;
  let yMax = ys.length ? Math.max(...ys) : 1;
  if (xMin === xMax) {
    xMin -= 0.5;
    xMax += 0.5;
  }
  if (yMin === yMax) {
    yMin -= 0.5;
    yMax += 0.5;
  }
  const xPad = (xMax - xMin) * 0.08;
  const yPad = (yMax - yMin) * 0.1;
  const rawXMin = xs.length ? Math.min(...xs) : 0;
  const rawYMin = ys.length ? Math.min(...ys) : 0;
  return {
    xMin: !props.xLog && rawXMin >= 0 ? Math.max(0, xMin - xPad) : xMin - xPad,
    xMax: xMax + xPad,
    yMin: !props.yLog && rawYMin >= 0 ? Math.max(0, yMin - yPad) : yMin - yPad,
    yMax: yMax + yPad,
  };
});

const plotWidth = computed(() => props.width - margin.left - margin.right);
const plotHeight = computed(() => props.height - margin.top - margin.bottom);

function sx(value: number): number {
  const d = domain.value;
  return margin.left + ((tx(value) - d.xMin) / (d.xMax - d.xMin)) * plotWidth.value;
}

function sy(value: number): number {
  const d = domain.value;
  return (
    margin.top + plotHeight.value - ((ty(value) - d.yMin) / (d.yMax - d.yMin)) * plotHeight.value
  );
}

function tickValues(min: number, max: number, count = 5): number[] {
  return Array.from({ length: count }, (_, index) => min + ((max - min) * index) / (count - 1));
}

const xTicks = computed(() =>
  tickValues(domain.value.xMin, domain.value.xMax).map((value) => ({
    pos: margin.left + ((value - domain.value.xMin) / (domain.value.xMax - domain.value.xMin)) * plotWidth.value,
    label: xFmt.value(props.xLog ? 10 ** value : value),
  })),
);

const yTicks = computed(() =>
  tickValues(domain.value.yMin, domain.value.yMax).map((value) => ({
    pos:
      margin.top +
      plotHeight.value -
      ((value - domain.value.yMin) / (domain.value.yMax - domain.value.yMin)) * plotHeight.value,
    label: yFmt.value(props.yLog ? 10 ** value : value),
  })),
);

const legend = computed(() => props.series.filter((series) => series.points.length > 0));

function linePoints(series: PlotSeries): string {
  return series.points.map((point) => `${sx(point.x)},${sy(point.y)}`).join(" ");
}

function isHidden(id: string): boolean {
  return hidden.value.has(id);
}

function toggleSeries(id: string): void {
  const next = new Set(hidden.value);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  hidden.value = next;
  hovered.value = null;
}

function clearHover(): void {
  hovered.value = null;
}

function onHover(event: PointerEvent): void {
  if (event.buttons !== 0) {
    clearHover();
    return;
  }
  const rect = plotRect.value?.getBoundingClientRect();
  if (!rect) return;
  if (
    event.clientX < rect.left ||
    event.clientX > rect.right ||
    event.clientY < rect.top ||
    event.clientY > rect.bottom
  ) {
    clearHover();
    return;
  }
  const px = margin.left + ((event.clientX - rect.left) / Math.max(1, rect.width)) * plotWidth.value;
  let best: { series: PlotSeries; point: PlotPoint; distance: number } | null = null;
  for (const series of visibleSeries.value) {
    for (const point of series.points) {
      const distance = Math.abs(sx(point.x) - px);
      if (!best || distance < best.distance) best = { series, point, distance };
    }
  }
  // 36 viewBox units ≈ a comfortable 20–30 CSS px at typical widths.
  if (!best || best.distance > 36) {
    clearHover();
    return;
  }
  const x = best.point.x;
  const lines: HoverLine[] = [];
  const hits: HoverState["hits"] = [];
  for (const series of visibleSeries.value) {
    const point = series.points.find((item) => item.x === x);
    if (!point) continue;
    lines.push({ label: series.label, color: series.color, value: yFmt.value(point.y) });
    hits.push({ x: point.x, y: point.y, color: series.color });
  }
  if (lines.length === 0) {
    lines.push({
      label: best.series.label,
      color: best.series.color,
      value: yFmt.value(best.point.y),
    });
    hits.push({ x: best.point.x, y: best.point.y, color: best.series.color });
  }
  const header = `${props.xLabel}: ${xFmt.value(x)}`;
  const lineHeight = 13;
  const pad = 9;
  const titleHeight = 15;
  const visualLength = (value: string) =>
    Array.from(value).reduce((sum, char) => sum + (char.charCodeAt(0) > 255 ? 2 : 1), 0);
  const maxChars = Math.max(
    visualLength(header),
    ...lines.map((line) => visualLength(`${line.label}: ${line.value}`)),
  );
  const tooltipWidth = Math.min(320, Math.max(120, maxChars * 5.8 + 22));
  const tooltipHeight = pad * 2 + titleHeight + lines.length * lineHeight;
  const plotRight = margin.left + plotWidth.value;
  const plotBottom = margin.top + plotHeight.value;
  let tooltipX = px + 12;
  if (tooltipX + tooltipWidth > plotRight) tooltipX = px - 12 - tooltipWidth;
  tooltipX = Math.max(margin.left + 2, Math.min(tooltipX, plotRight - tooltipWidth - 2));
  const anchorY = sy(best.point.y);
  let tooltipY = anchorY - tooltipHeight - 12;
  if (tooltipY < margin.top + 2) tooltipY = anchorY + 12;
  tooltipY = Math.min(tooltipY, plotBottom - tooltipHeight - 2);
  hovered.value = { px, header, lines, hits, tooltipX, tooltipY, tooltipWidth, tooltipHeight };
}
</script>

<template>
  <g @pointermove="onHover" @pointerleave="clearHover">
    <rect
      ref="plotRect"
      :x="margin.left"
      :y="margin.top"
      :width="plotWidth"
      :height="plotHeight"
      fill="transparent"
    />
    <g v-for="tick in xTicks" :key="`xg-${tick.pos}`">
      <line
        class="grid-line"
        :x1="tick.pos"
        :x2="tick.pos"
        :y1="margin.top"
        :y2="margin.top + plotHeight"
      />
      <text :x="tick.pos" :y="height - 18" text-anchor="middle">{{ tick.label }}</text>
    </g>
    <g v-for="tick in yTicks" :key="`yg-${tick.pos}`">
      <line
        class="grid-line"
        :x1="margin.left"
        :x2="margin.left + plotWidth"
        :y1="tick.pos"
        :y2="tick.pos"
      />
      <text :x="margin.left - 8" :y="tick.pos + 3" text-anchor="end">{{ tick.label }}</text>
    </g>
    <line
      class="axis-line"
      :x1="margin.left"
      :x2="margin.left + plotWidth"
      :y1="margin.top + plotHeight"
      :y2="margin.top + plotHeight"
    />
    <line
      class="axis-line"
      :x1="margin.left"
      :x2="margin.left"
      :y1="margin.top"
      :y2="margin.top + plotHeight"
    />
    <text :x="margin.left" :y="14" text-anchor="start">{{ yLabel }}</text>
    <text :x="margin.left + plotWidth / 2" :y="height - 2" text-anchor="middle">{{ xLabel }}</text>
    <g
      v-for="(item, index) in legend"
      :key="item.id"
      class="chart-legend-item"
      :class="{ off: isHidden(item.id) }"
      :transform="`translate(${margin.left + index * 108} 26)`"
      @click.stop="toggleSeries(item.id)"
      @pointerdown.stop
    >
      <title>点击显示/隐藏 {{ item.label }}</title>
      <line x1="0" x2="14" y1="-3" y2="-3" :stroke="item.color" stroke-width="2" :stroke-dasharray="item.kind === 'dashed' ? '4 3' : undefined" />
      <text x="19" y="0">{{ item.label }}</text>
    </g>
    <polyline
      v-for="series in visibleSeries.filter((item) => item.kind !== 'scatter')"
      :key="`line-${series.id}`"
      :points="linePoints(series)"
      fill="none"
      :stroke="series.color"
      :stroke-width="series.kind === 'dashed' ? 1.4 : 2"
      :stroke-dasharray="series.kind === 'dashed' ? '5 4' : undefined"
      stroke-linejoin="round"
    />
    <g v-for="series in visibleSeries.filter((item) => item.kind === 'scatter')" :key="`scatter-${series.id}`">
      <g v-for="(point, index) in series.points" :key="`${series.id}-${point.id ?? index}`">
        <circle
          v-if="point.selected"
          class="point"
          :cx="sx(point.x)"
          :cy="sy(point.y)"
          r="9"
          fill="none"
          :stroke="series.color"
          stroke-width="2"
          pointer-events="none"
        />
        <circle
          :cx="sx(point.x)"
          :cy="sy(point.y)"
          r="10"
          fill="transparent"
          class="point-hit"
          @click="emit('point', point)"
        />
        <circle
          class="point"
          :cx="sx(point.x)"
          :cy="sy(point.y)"
          :r="point.selected ? 5.5 : 4"
          :fill="series.color"
          stroke="var(--panel)"
          stroke-width="1.5"
          :opacity="point.opacity ?? 1"
          pointer-events="none"
        />
      </g>
    </g>
    <g v-if="hovered" pointer-events="none">
      <line
        class="chart-crosshair"
        :x1="hovered.px"
        :x2="hovered.px"
        :y1="margin.top"
        :y2="margin.top + plotHeight"
      />
      <circle
        v-for="(hit, index) in hovered.hits"
        :key="`hit-${hit.x}-${index}`"
        :cx="sx(hit.x)"
        :cy="sy(hit.y)"
        r="3.5"
        :fill="hit.color"
        stroke="var(--panel)"
        stroke-width="1.5"
      />
      <g :transform="`translate(${hovered.tooltipX} ${hovered.tooltipY})`">
        <rect
          class="chart-tip-bg"
          x="0"
          y="0"
          :width="hovered.tooltipWidth"
          :height="hovered.tooltipHeight"
          rx="6"
        />
        <text class="chart-tip-title" x="10" y="17">{{ hovered.header }}</text>
        <g
          v-for="(line, index) in hovered.lines"
          :key="`tip-${line.label}-${index}`"
          :transform="`translate(10 ${34 + index * 13})`"
        >
          <circle cx="3" cy="-3" r="3" :fill="line.color" />
          <text class="chart-tip-row" x="10" y="0">{{ line.label }}: {{ line.value }}</text>
        </g>
      </g>
    </g>
    <text v-if="!hasData" :x="width / 2" :y="height / 2" text-anchor="middle" style="font-size: 13px">
      暂无数据
    </text>
  </g>
</template>
