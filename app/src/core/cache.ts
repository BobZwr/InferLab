export function prefixHitTokens(prefixTokens: number, blockTokens: number): number {
  if (prefixTokens <= 0 || blockTokens <= 0) return 0;
  return Math.floor(prefixTokens / blockTokens) * blockTokens;
}

export function kvBlocks(tokens: number, blockTokens: number): number {
  if (tokens <= 0 || blockTokens <= 0) return 0;
  return Math.ceil(tokens / blockTokens);
}
