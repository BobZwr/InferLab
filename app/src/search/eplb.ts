export interface EplbOptions {
  tokens: number;
  experts: number;
  topK: number;
  capacityFactors: number[];
  skews: number[];
  expertWeightBytes: number;
}

export interface EplbRow {
  skew: number;
  capacityFactor: number;
  assignments: number;
  capacity: number;
  dropRatio: number;
  imbalance: number;
  maxLoad: number;
  meanLoad: number;
  extraReplicaBytes: number;
}

export function expertLoadsFor(
  tokens: number,
  experts: number,
  topK: number,
  skew: number,
): number[] {
  const assignments = tokens * topK;
  const raw = Array.from({ length: experts }, (_, index) => {
    const normalized = experts <= 1 ? 0 : (index / (experts - 1)) * 2 - 1;
    return Math.max(0.05, 1 + skew * normalized);
  });
  const total = raw.reduce((sum, value) => sum + value, 0);
  return raw.map((value) => (assignments * value) / total);
}

function loadsFor(tokens: number, experts: number, topK: number, skew: number): number[] {
  return expertLoadsFor(tokens, experts, topK, skew);
}

export function eplbScan(options: EplbOptions): EplbRow[] {
  const assignments = options.tokens * options.topK;
  const rows: EplbRow[] = [];
  for (const skew of options.skews) {
    const loads = loadsFor(options.tokens, options.experts, options.topK, skew);
    const meanLoad = loads.reduce((sum, value) => sum + value, 0) / options.experts;
    for (const capacityFactor of options.capacityFactors) {
      const capacity = Math.ceil((capacityFactor * assignments) / options.experts);
      const dropped = loads.reduce((sum, load) => sum + Math.max(0, load - capacity), 0);
      const extraReplicas = loads.reduce(
        (sum, load) => sum + Math.max(0, Math.ceil(load / Math.max(1, capacity)) - 1),
        0,
      );
      rows.push({
        skew,
        capacityFactor,
        assignments,
        capacity,
        dropRatio: assignments > 0 ? dropped / assignments : 0,
        imbalance: meanLoad > 0 ? Math.max(...loads) / meanLoad : 1,
        maxLoad: Math.max(...loads),
        meanLoad,
        extraReplicaBytes: extraReplicas * options.expertWeightBytes,
      });
    }
  }
  return rows;
}
