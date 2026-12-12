import type { CompiledLayer, CompiledModel, LayerKind } from "./types";
import type { ModelSpec } from "../../schema/types";
import { EstimatorError, ErrorCodes } from "../../schema/errors";

export function compileModel(model: ModelSpec): CompiledModel {
  const warnings: string[] = [];
  const kinds: LayerKind[] =
    model.layerTypes.length === model.numLayers
      ? model.layerTypes
      : model.layerTypes.length === 1
        ? Array.from({ length: model.numLayers }, () => model.layerTypes[0])
        : Array.from({ length: model.numLayers }, (_, index) => model.layerTypes[index] ?? model.layerTypes.at(-1) ?? "dense");
  if (model.layerTypes.length !== model.numLayers) {
    warnings.push(
      `layerTypes 长度为 ${model.layerTypes.length}，层数为 ${model.numLayers}；已按末尾类型补齐。`,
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
