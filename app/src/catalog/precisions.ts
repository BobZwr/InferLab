import type { ModelPrecisionOption, ModelSpec, PrecisionConfig } from "../schema/types";

export const BF16_PRECISION: PrecisionConfig = {
  w: "BF16",
  a: "BF16",
  q: "BF16",
  kv: "BF16",
  linear: "BF16",
  expert: "BF16",
};

export function precisionOptionsFor(model: ModelSpec | undefined): ModelPrecisionOption[] {
  if (!model) return [];
  if (model.precisionOptions?.length) return model.precisionOptions;
  return [
    {
      id: "default-bf16",
      label: "BF16（默认）",
      description: "该模型未声明精度 config，按 BF16 权重/激活计。",
      precision: BF16_PRECISION,
    },
  ];
}

/** The precision the model declares first; used whenever a UI entry point switches models. */
export function declaredPrecisionFor(
  model: ModelSpec | undefined,
  fallback: PrecisionConfig,
): PrecisionConfig {
  const option = precisionOptionsFor(model)[0];
  return option ? { ...option.precision } : { ...fallback };
}
