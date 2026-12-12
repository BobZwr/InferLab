<script setup lang="ts">
import { computed } from "vue";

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

const points = computed(() => props.series.flatMap((series) => series.points));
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
</script>

<template>
  <g>
    <rect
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
    <g v-for="(item, index) in legend" :key="item.id" :transform="`translate(${margin.left + index * 108} 26)`">
      <line x1="0" x2="14" y1="-3" y2="-3" :stroke="item.color" stroke-width="2" :stroke-dasharray="item.kind === 'dashed' ? '4 3' : undefined" />
      <text x="19" y="0">{{ item.label }}</text>
    </g>
    <polyline
      v-for="series in series.filter((item) => item.kind !== 'scatter')"
      :key="`line-${series.id}`"
      :points="linePoints(series)"
      fill="none"
      :stroke="series.color"
      :stroke-width="series.kind === 'dashed' ? 1.4 : 2"
      :stroke-dasharray="series.kind === 'dashed' ? '5 4' : undefined"
      stroke-linejoin="round"
    />
    <g v-for="series in series.filter((item) => item.kind === 'scatter')" :key="`scatter-${series.id}`">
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
          :data-tip="point.label"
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
    <text v-if="!hasData" :x="width / 2" :y="height / 2" text-anchor="middle" style="font-size: 13px">
      暂无数据
    </text>
  </g>
</template>
