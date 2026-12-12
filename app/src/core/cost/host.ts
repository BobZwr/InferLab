import type { OpCost } from "../../schema/types";
import { type CostContext, effectiveRates, finishOp } from "./common";

export interface HostParams {
  id: string;
  bytes: number;
  elements?: number;
  kind?: string;
  sourceIds?: string[];
  assumptions?: string[];
}

/** Host DDR / PCIe lookup cost. This is a bandwidth proxy, not a kernel measurement. */
export function hostCost(ctx: CostContext, params: HostParams): OpCost {
  const { device } = ctx;
  const rates = effectiveRates(ctx);
  const bandwidth = Math.max(1, device.hostBw ?? 64e9);
  const bytes = Math.max(0, params.bytes);
  const hostS = bytes / (bandwidth * rates.host);
  const fixedS = bytes > 0 ? device.launchS : 0;
  const durationS = fixedS + hostS;
  return finishOp(ctx, {
    id: params.id,
    kind: params.kind ?? "host_lookup",
    opClass: "host",
    shape: { bytes, elements: params.elements ?? 0 },
    dtype: "host",
    unit: "byte",
    fixedS,
    durationS,
    bound: "host",
    formulaId: "host.lookup.v1",
    inputs: { bytes, bandwidth, hostEfficiency: rates.host },
    assumptions: params.assumptions ?? ["Host DDR/PCIe 读取按单向带宽代理；未计排队与缓存命中"],
    sourceIds: params.sourceIds ?? [params.id],
  });
}
