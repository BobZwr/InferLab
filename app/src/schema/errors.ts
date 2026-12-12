import type { Reason } from "./types";

export const ErrorCodes = {
  schemaInvalid: "E_SCHEMA_INVALID",
  schemaFuture: "E_SCHEMA_FUTURE",
  epDivisibility: "E_EP_DIVISIBILITY",
  dcpDivisibility: "E_DCP_DIVISIBILITY",
  headDivisibility: "E_HEAD_DIVISIBILITY",
  worldOverflow: "E_WORLD_OVERFLOW",
  unknownModel: "E_UNKNOWN_MODEL",
  unknownDevice: "E_UNKNOWN_DEVICE",
  unknownTopology: "E_UNKNOWN_TOPOLOGY",
  unknownSpec: "E_UNKNOWN_SPEC",
  unsupportedDtype: "E_UNSUPPORTED_DTYPE",
  unsupportedCrossDomain: "E_UNSUPPORTED_CROSS_DOMAIN",
  unsupportedTopology: "E_UNSUPPORTED_TOPOLOGY",
  prefixExceedsPrompt: "E_PREFIX_EXCEEDS_PROMPT",
  traceParse: "E_TRACE_PARSE",
  traceInvalidRow: "E_TRACE_INVALID_ROW",
  traceEmpty: "E_TRACE_EMPTY",
  oom: "E_OOM",
  queueUnstable: "E_QUEUE_UNSTABLE",
  sloTtft: "E_SLO_TTFT",
  sloItl: "E_SLO_ITL",
  sloE2e: "E_SLO_E2E",
  timeout: "E_TIMEOUT",
  cancelled: "E_CANCELLED",
  storage: "E_STORAGE",
} as const;

export type ErrorCode = (typeof ErrorCodes)[keyof typeof ErrorCodes];

export class EstimatorError extends Error {
  code: string;
  path: string;

  constructor(code: string, path: string, detail: string) {
    super(detail);
    this.name = "EstimatorError";
    this.code = code;
    this.path = path;
  }

  toReason(): Reason {
    return { code: this.code, path: this.path, detail: this.message };
  }
}

export function asReason(error: unknown, fallbackPath = "engine"): Reason {
  if (error instanceof EstimatorError) return error.toReason();
  if (error instanceof Error) {
    return { code: ErrorCodes.schemaInvalid, path: fallbackPath, detail: error.message };
  }
  return { code: ErrorCodes.schemaInvalid, path: fallbackPath, detail: String(error) };
}
