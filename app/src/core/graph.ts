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
  kind: "data" | "comm" | "control";
  phase: Phase;
}

export interface OpGraphPhase {
  nodes: OpGraphNode[];
  edges: OpGraphEdge[];
}

export interface OpGraphIr {
  irVersion: "2.0";
  graphKind: "dependency-dag";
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

const ATTN_PROJECTION_KINDS = new Set([
  "q_proj",
  "kv_proj",
  "rope",
  "qk_norm",
  "mla_q_down",
  "mla_q_up",
  "mla_kv_down",
  "linear_qkv",
  "linear_z",
  "linear_a",
  "linear_b",
  "linear_conv",
  "linear_gating",
  "linear_norm",
  "linear_attention",
  "wq_a",
  "wq_b",
  "wkv",
  "wkv_draft",
  "compressor_wkv",
  "compressor_wgate",
  "compressor_wkv_r1",
  "indexer_wq_b",
  "indexer_weights_proj",
  "indexer_attn",
  "indexer_wk",
  "indexer_qk_proj",
  "indexer_norm",
  "indexer_score",
  "indexer_topk",
  "dspark_main_wkv",
]);
const ATTENTION_CORE_KINDS = new Set([
  "attention",
  "attention_gqa",
  "attention_mla",
  "attention_csa_window",
  "attention_csa_comp",
  "dspark_attention",
]);
const MLP_KINDS = new Set([
  "router",
  "topk",
  "moe_dispatch",
  "dispatch",
  "grouped_gate_up",
  "grouped_swiglu",
  "grouped_down",
  "moe_combine",
  "combine",
  "shared_gate_up",
  "shared_swiglu",
  "shared_down",
  "gate_up",
  "swiglu",
  "down",
  "dspark_grouped_gate_up",
  "dspark_grouped_down",
]);
const PRE_ATTN_PREFIXES = ["ple_", "engram_", "hc_"];

function isAttentionProjection(kind: string): boolean {
  return ATTN_PROJECTION_KINDS.has(kind);
}

function isAttentionCore(kind: string): boolean {
  return ATTENTION_CORE_KINDS.has(kind);
}

function isMlpKind(kind: string): boolean {
  return MLP_KINDS.has(kind);
}

function phaseGraph(ops: OpCost[], phase: Phase): OpGraphPhase {
  const phaseOps = ops.filter((op) => op.phase === phase);
  const nodes = phaseOps.map(nodeOf);
  const edges: OpGraphEdge[] = [];
  const edgeKeys = new Set<string>();
  const emitted = new Set<string>();
  const addEdge = (from: string | null | undefined, to: string, kind: OpGraphEdge["kind"]) => {
    if (!from || from === to || !emitted.has(from)) return;
    const key = `${from}->${to}:${kind}`;
    if (edgeKeys.has(key)) return;
    edgeKeys.add(key);
    edges.push({ from, to, kind, phase });
  };

  const groups: Array<{ layer: number; ops: OpCost[] }> = [];
  for (const op of phaseOps) {
    const last = groups.at(-1);
    if (last && last.layer === op.layer) last.ops.push(op);
    else groups.push({ layer: op.layer, ops: [op] });
  }

  let globalLast: string | null = null;
  let layerState: string | null = null;

  for (const group of groups) {
    const byKind = new Map<string, string[]>();
    const pushKind = (kind: string, id: string) => {
      const list = byKind.get(kind) ?? [];
      list.push(id);
      byKind.set(kind, list);
    };
    const latest = (kind: string): string | null => {
      const list = byKind.get(kind);
      return list && list.length > 0 ? list[list.length - 1] : null;
    };

    let last: string | null = layerState ?? globalLast;
    let attnBase: string | null = layerState ?? globalLast;
    let attnProjIds: string[] = [];
    let attnCore: string | null = null;
    let attnOut: string | null = null;
    let mlpBase: string | null = null;
    let mlpOut: string | null = null;

    for (const op of group.ops) {
      const kind = op.kind;
      const id = op.id;
      let deps: Array<string | null> = [];

      if (kind === "tokenizer") {
        deps = [];
      } else if (kind === "embedding") {
        deps = [latest("tokenizer")];
      } else if (
        PRE_ATTN_PREFIXES.some((prefix) => kind.startsWith(prefix)) &&
        !id.includes("hc_mlp") &&
        !id.includes("hc_mixer")
      ) {
        deps = [last ?? layerState];
        if (kind === "hc_attn_combine" || kind === "ple_add") attnBase = id;
      } else if (kind === "norm1" || kind === "norm") {
        deps = [last ?? layerState];
        attnBase = id;
      } else if (kind === "norm2") {
        deps = [last ?? layerState ?? attnOut];
        mlpBase = id;
      } else if (kind === "final_norm") {
        deps = [last ?? layerState];
        layerState = id;
      } else if (kind === "q_proj" || kind === "kv_proj" || kind === "wq_a" || kind === "wkv") {
        deps = [attnBase ?? last];
      } else if (kind === "rope" || kind === "qk_norm") {
        deps = [
          latest("q_proj") ?? latest("wq_b") ?? attnBase,
          latest("kv_proj") ?? latest("wkv") ?? attnBase,
          latest("rope") ?? null,
        ];
      } else if (kind === "wq_b") {
        deps = [latest("wq_a") ?? attnBase];
      } else if (kind === "mla_q_down" || kind === "mla_kv_down") {
        deps = [attnBase ?? last];
      } else if (kind === "mla_q_up") {
        deps = [latest("mla_q_down") ?? attnBase];
      } else if (kind === "linear_qkv" || kind === "linear_z" || kind === "linear_a" || kind === "linear_b") {
        deps = [attnBase ?? last];
      } else if (kind === "linear_conv") {
        deps = [latest("linear_qkv") ?? attnBase];
      } else if (kind === "linear_gating") {
        deps = [latest("linear_a") ?? attnBase, latest("linear_b") ?? attnBase];
      } else if (kind === "linear_norm") {
        deps = [latest("linear_z") ?? attnBase, latest("linear_attention") ?? attnBase];
      } else if (kind === "linear_attention" && op.formulaId === "vector.linear_recurrent.v1") {
        deps = [
          latest("linear_qkv") ?? attnBase,
          latest("linear_conv") ?? attnBase,
          latest("linear_gating") ?? attnBase,
        ];
      } else if (kind.startsWith("compressor_")) {
        deps = [latest("wkv") ?? attnBase];
      } else if (kind.startsWith("indexer_")) {
        deps = [
          attnBase ?? last,
          latest("indexer_qk_proj") ?? null,
          latest("indexer_norm") ?? null,
          latest("wq_b") ?? null,
        ];
      } else if (isAttentionProjection(kind)) {
        deps = [attnBase ?? last];
      } else if (isAttentionCore(kind)) {
        deps = [...attnProjIds, attnBase];
      } else if (kind === "attn_gate") {
        deps = [attnCore ?? attnOut, latest("q_proj")];
      } else if (kind === "kv_write") {
        deps = [attnCore ?? attnOut ?? attnBase];
      } else if (kind === "o_proj" || kind === "wo_a") {
        deps = [attnOut ?? attnCore ?? attnBase];
      } else if (kind === "wo_b") {
        deps = [latest("wo_a") ?? attnOut ?? attnCore];
      } else if (kind === "tp_allreduce_1") {
        deps = [attnOut ?? attnBase];
      } else if (kind === "residual_1") {
        deps = [attnOut ?? last ?? attnBase];
      } else if (
        PRE_ATTN_PREFIXES.some((prefix) => kind.startsWith(prefix)) &&
        (id.includes("hc_mlp") || id.includes("hc_mixer"))
      ) {
        deps = [last ?? attnOut ?? layerState];
        if (kind === "hc_combine" || id.includes("hc_mixer_combine")) mlpBase = id;
      } else if (kind === "router") {
        deps = [mlpBase ?? last ?? attnOut];
      } else if (kind === "topk") {
        deps = [latest("router") ?? mlpBase];
      } else if (kind === "dispatch" || kind === "moe_dispatch") {
        deps = [latest("topk") ?? latest("router") ?? mlpBase];
      } else if (kind === "grouped_gate_up" || kind === "dspark_grouped_gate_up") {
        deps = [latest("dispatch") ?? latest("router") ?? mlpBase];
      } else if (kind === "grouped_swiglu") {
        deps = [latest("grouped_gate_up") ?? mlpBase];
      } else if (kind === "grouped_down" || kind === "dspark_grouped_down") {
        deps = [latest("grouped_swiglu") ?? latest("dspark_grouped_gate_up") ?? mlpBase];
      } else if (kind === "combine" || kind === "moe_combine") {
        deps = [latest("grouped_down") ?? latest("dspark_grouped_down") ?? mlpBase];
      } else if (kind === "shared_gate_up" || kind === "gate_up") {
        deps = [mlpBase ?? last ?? attnOut];
      } else if (kind === "shared_swiglu" || kind === "swiglu") {
        deps = [latest("shared_gate_up") ?? latest("gate_up") ?? mlpBase];
      } else if (kind === "shared_down" || kind === "down") {
        deps = [latest("shared_swiglu") ?? latest("swiglu") ?? mlpBase];
      } else if (kind === "tp_allreduce_2") {
        deps = [latest("shared_down") ?? latest("down") ?? latest("combine") ?? mlpBase];
      } else if (kind === "residual_2" || kind === "residual") {
        deps = [mlpOut ?? latest("tp_allreduce_2") ?? latest("combine") ?? attnOut ?? last];
      } else if (kind === "dspark_head" || kind === "dspark_markov" || kind === "dspark_confidence") {
        deps = [last ?? mlpOut ?? attnOut ?? layerState];
      } else if (kind === "lm_head") {
        deps = [latest("final_norm") ?? layerState ?? last];
      } else if (kind === "lm_head_allgather") {
        deps = [latest("lm_head") ?? last];
      } else if (kind === "sampler") {
        deps = [latest("lm_head_allgather") ?? latest("lm_head") ?? last];
      } else if (kind === "prefix_load" || kind === "dcp_merge" || kind === "pcp_exchange") {
        deps = [attnBase ?? layerState ?? last];
      } else if (kind === "pp_sendrecv") {
        deps = [layerState ?? last ?? globalLast];
      } else {
        deps = [last ?? layerState ?? globalLast];
      }

      const depKind: OpGraphEdge["kind"] = op.opClass === "comm" ? "comm" : "data";
      for (const dep of deps) addEdge(dep, id, depKind);
      emitted.add(id);
      last = id;
      globalLast = id;
      if (!layerState) layerState = id;

      if (isAttentionProjection(kind)) attnProjIds.push(id);
      if (isAttentionCore(kind)) {
        attnCore = id;
        attnOut = id;
      }
      if (kind === "linear_attention" && op.formulaId === "vector.linear_recurrent.v1") {
        attnOut = id;
      }
      if (kind === "attn_gate") attnOut = id;
      if (kind === "o_proj" || kind === "wo_a" || kind === "wo_b" || kind === "tp_allreduce_1") {
        attnOut = id;
      }
      if (kind === "residual_1" || kind === "residual") {
        layerState = id;
        if (!mlpBase) mlpBase = id;
      }
      if (isMlpKind(kind)) {
        if (
          kind === "grouped_down" ||
          kind === "dspark_grouped_down" ||
          kind === "shared_down" ||
          kind === "down" ||
          kind === "combine" ||
          kind === "moe_combine"
        ) {
          mlpOut = id;
        }
      }
      if (kind === "tp_allreduce_2") mlpOut = id;
      if (kind === "residual_2") {
        mlpOut = id;
        layerState = id;
      }
      if (kind === "hc_combine" || kind === "ple_add" || kind === "final_norm") {
        layerState = id;
      }
      pushKind(kind, id);
    }

    if (last) layerState = last;
  }

  return { nodes, edges };
}

/**
 * Export the operator ledger as a dependency DAG. Edges are derived from the
 * emitted op kinds/layers (projection -> attention core -> O projection ->
 * residual -> norm -> MLP -> residual, plus indexer/hyper/PLE/MTP/DSpark and
 * head stages). It is a deterministic ledger-derived DAG, not an official
 * runtime trace.
 */
export function buildOpGraphIr(candidate: Candidate): OpGraphIr {
  return {
    irVersion: "2.0",
    graphKind: "dependency-dag",
    note: "节点按算子账生成；边表示数据依赖（投影→注意力→O→残差→MLP→残差、通信/头/草稿层）；不等同官方运行时 trace。",
    candidateId: candidate.id,
    deviceId: candidate.deviceId,
    phases: {
      P: phaseGraph(candidate.opCosts, "P"),
      D: phaseGraph(candidate.opCosts, "D"),
    },
  };
}
