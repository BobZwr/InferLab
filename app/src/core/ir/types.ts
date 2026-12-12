import type { ModelSpec } from "../../schema/types";

export type LayerKind = "dense" | "moe";

export interface CompiledLayer {
  index: number;
  kind: LayerKind;
  attention: ModelSpec["attention"];
  window: number | null;
  kvSource: number[];
}

export interface CompiledModel {
  model: ModelSpec;
  layers: CompiledLayer[];
  warnings: string[];
}
