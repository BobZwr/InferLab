import type { Candidate, OpCost, Phase } from "../schema/types";

export interface OpGraphNode {
  id: string;
  layer: number;
  phase: Phase;
  kind: string;
  opClass: string;
  shape: Record<string, number>;
  dtype: string;
  formulaId: string;
  flops: number;
  hbmBytes: number;
  l2Bytes: number;
  wireBytes: number;
  durationS: number;
  assumptions: string[];
  sourceIds: string[];
}

export interface OpGraphEdge {
  from: string;
  to: string;
  kind: "order";
  phase: Phase;
}

export interface OpGraphPhase {
  nodes: OpGraphNode[];
  edges: OpGraphEdge[];
}

export interface OpGraphIr {
  irVersion: "1.0";
  graphKind: "linear-op-ledger";
  note: string;
  candidateId: string;
  deviceId: string;
  phases: Record<Phase, OpGraphPhase>;
}

function nodeOf(op: OpCost): OpGraphNode {
  return {
    id: op.id,
    layer: op.layer,
    phase: op.phase,
    kind: op.kind,
    opClass: op.opClass,
    shape: op.shape,
    dtype: op.dtype,
    formulaId: op.formulaId,
    flops: op.flops,
    hbmBytes: op.hbmBytes,
    l2Bytes: op.l2Bytes,
    wireBytes: op.wireBytes,
    durationS: op.durationS,
    assumptions: op.assumptions,
    sourceIds: op.sourceIds,
  };
}

function phaseGraph(ops: OpCost[], phase: Phase): OpGraphPhase {
  const phaseOps = ops.filter((op) => op.phase === phase);
  const nodes = phaseOps.map(nodeOf);
  const edges: OpGraphEdge[] = [];
  for (let index = 1; index < phaseOps.length; index++) {
    edges.push({
      from: phaseOps[index - 1].id,
      to: phaseOps[index].id,
      kind: "order",
      phase,
    });
  }
  return { nodes, edges };
}

/**
 * Export the operator ledger as a deterministic IR.
 * This is a phase-ordered ledger, not an inferred architecture DAG.
 */
export function buildOpGraphIr(candidate: Candidate): OpGraphIr {
  return {
    irVersion: "1.0",
    graphKind: "linear-op-ledger",
    note: "节点按算子账执行顺序串联；只表示账本顺序，不声称是真实数据依赖 DAG 或官方执行图。",
    candidateId: candidate.id,
    deviceId: candidate.deviceId,
    phases: {
      P: phaseGraph(candidate.opCosts, "P"),
      D: phaseGraph(candidate.opCosts, "D"),
    },
  };
}
