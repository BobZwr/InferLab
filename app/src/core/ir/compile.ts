import type { CompiledLayer, CompiledModel, LayerKind } from "./types";
import type { ModelSpec } from "../../schema/types";
import { EstimatorError, ErrorCodes } from "../../schema/errors";

function kindAt<T extends string>(values: T[] | undefined, index: number, fallback: T): T {
  if (!values?.length) return fallback;
  return values[index] ?? values.at(-1) ?? fallback;
}

/** Normalized FFN kind for a global layer index; shared by ops, memory and views. */
export function layerKindAt(model: ModelSpec, index: number): LayerKind {
  return kindAt(model.layerTypes, index, "dense");
}

/** Normalized attention kind; absent config means full attention on every layer. */
export function attentionKindAt(model: ModelSpec, index: number): "full" | "linear" {
  return kindAt(model.attentionLayerTypes, index, "full");
}

export function compileModel(model: ModelSpec): CompiledModel {
  const warnings: string[] = [];
  const kinds: LayerKind[] = Array.from({ length: model.numLayers }, (_, index) =>
    layerKindAt(model, index),
  );
  if (model.layerTypes.length !== model.numLayers) {
    warnings.push(
      `layerTypes 长度为 ${model.layerTypes.length}，层数为 ${model.numLayers}；已按末尾类型补齐。`,
    );
  }
  if (model.attentionLayerTypes && model.attentionLayerTypes.length !== model.numLayers) {
    warnings.push(
      `attentionLayerTypes 长度为 ${model.attentionLayerTypes.length}，层数为 ${model.numLayers}；已按末尾类型补齐。`,
    );
  }
  if (model.qHeads * model.headDim !== model.hidden && model.attention !== "MLA") {
    warnings.push("qHeads×headDim 不等于 hidden；按显式 headDim 计算，不自动推断。");
  }
  if (model.attention === "MLA" && !model.mla) {
    throw new EstimatorError(ErrorCodes.unknownSpec, "model.mla", "MLA 模型缺少 kvLoraRank/qLoraRank/ropeDim");
  }
  const layers: CompiledLayer[] = kinds.map((kind, index) => ({
    index,
    kind,
    attention: model.attention,
    window: model.window,
    kvSource: [index],
  }));
  return { model, layers, warnings };
}
