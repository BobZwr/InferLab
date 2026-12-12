/** Pipeline total for equal-shaped micro-batches: Σ stage + (mb−1) × max stage. */
export function pipelineTime(stageTimes: number[], microBatches: number): number {
  if (stageTimes.length === 0) return 0;
  const total = stageTimes.reduce((sum, value) => sum + value, 0);
  const slowest = Math.max(...stageTimes);
  return total + Math.max(0, microBatches - 1) * slowest;
}

export function pipelineLatency(stageTimes: number[]): number {
  return stageTimes.reduce((sum, value) => sum + value, 0);
}
