import type { InjectionKey } from "vue";

export interface ChartControls {
  zoomBy(factor: number): void;
  reset(): void;
  zoomed: boolean;
  panning: boolean;
}

export const CHART_CONTROLS: InjectionKey<ChartControls> = Symbol("inferlab-chart-controls");
