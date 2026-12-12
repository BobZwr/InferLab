import type { Percentiles } from "../schema/types";

export function nearestRank(values: number[], percentile: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.ceil((percentile / 100) * sorted.length);
  return sorted[Math.min(sorted.length - 1, Math.max(0, rank - 1))] ?? null;
}

export function percentiles(values: number[]): Percentiles {
  return {
    p50: nearestRank(values, 50),
    p90: nearestRank(values, 90),
    p99: nearestRank(values, 99),
    count: values.length,
  };
}

/** Inter-token intervals from emitted token timestamps. */
export function intervalsFromEmissions(times: number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < times.length; i++) out.push(times[i] - times[i - 1]);
  return out;
}

export function ttft(arrivalMs: number, firstTokenMs: number): number {
  return Math.max(0, firstTokenMs - arrivalMs);
}

export function tpot(firstTokenMs: number, lastTokenMs: number, outputTokens: number): number | null {
  if (outputTokens <= 1) return null;
  return (lastTokenMs - firstTokenMs) / (outputTokens - 1);
}

export function e2e(arrivalMs: number, finishMs: number): number {
  return Math.max(0, finishMs - arrivalMs);
}
