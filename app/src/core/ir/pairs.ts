/** Number of causal attention pairs for L queries with a prefix and optional sliding window. */
export function effectivePairs(L: number, prefix: number, window: number | null): number {
  if (L <= 0) return 0;
  if (window === null) return L * prefix + (L * (L + 1)) / 2;
  const before = Math.max(0, Math.min(L, window - prefix));
  const sumBefore = before * prefix + (before * (before + 1)) / 2;
  return sumBefore + (L - before) * window;
}
