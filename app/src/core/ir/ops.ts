import type {
  EfficiencyProfile,
  FusionSaving,
  OpCost,
  Phase,
} from "../../schema/types";
import type { CompiledModel, LayerKind } from "./types";
import { attentionKindAt } from "./compile";
import type { Placement } from "../placement/ranks";
import { groupMembers, rankOf } from "../placement/ranks";
import { averageBytesPerElement, storageBytes } from "./shapes";
import { gemmCost } from "../cost/gemm";
import { attentionCost } from "../cost/attention";
import { hostCost } from "../cost/host";
import { vectorCost } from "../cost/vector";
import { commCost } from "../cost/comm";
import { type CostContext, effectiveRates, finishOp } from "../cost/common";
import { effectivePairs } from "./pairs";

export interface StageOpsInput {
  placement: Placement;
  compiled: CompiledModel;
  efficiency: EfficiencyProfile;
  phase: Phase;
  stage: number;
  stageLayers: number[];
  opBatch: number;
  opTokens: number;
  prompt: number;
  prefix: number;
  kvLen: number;
  firstToken: "P" | "D";
  microBatched: boolean;
  maxStage: number;
}

export interface StageOpsResult {
  ops: OpCost[];
  savings: FusionSaving[];
  boundary: OpCost | null;
  maxWire: number;
  stageS: number;
}

function pad2(value: number): string {
  return String(value).padStart(2, "0");
}

export function buildStageOps(input: StageOpsInput): StageOpsResult {
  const { placement, compiled, efficiency, phase, stage } = input;
  const model = compiled.model;
  const p = placement.scene.parallel;
  const pcp = phase === "P" ? p.pcp : 1;
  const dcp = p.dcp;
  const opBatch = Math.max(1, input.opBatch);
  const tokens = Math.max(1, input.opTokens);
  const localQueries = Math.max(1, Math.ceil(input.prompt / pcp));
  const cpIndex = pcp > 1 ? pcp - 1 : 0;
  const window = model.window;
  const dq = model.headDim;
  const dv = model.headDim;
  const localQ = model.qHeads / p.tp;
  const localKv = placement.localKvHeads;
  const localI = Math.ceil(model.intermediate / p.tp);
  const sharedI = Math.ceil((model.sharedIntermediate ?? model.moeIntermediate) / p.tp);
  const localVocab = Math.ceil(model.vocab / p.tp);
  const linearCfg = model.linearAttention;
  const localLinearKeyHeads = linearCfg ? Math.ceil(linearCfg.numKeyHeads / p.tp) : 0;
  const localLinearValueHeads = linearCfg ? Math.ceil(linearCfg.numValueHeads / p.tp) : 0;
  const linearQkvWidth = linearCfg
    ? 2 * localLinearKeyHeads * linearCfg.keyHeadDim +
      localLinearValueHeads * linearCfg.valueHeadDim
    : 0;
  const linearOutDim = localLinearValueHeads * (linearCfg?.valueHeadDim ?? 0);
  const hasHyper = Boolean(model.hyperConnection);
  const isSparseQwen = model.sparseAttention?.indexerKvHeads !== undefined;
  const acts = averageBytesPerElement(placement.precision.activation.storage);
  const rates = effectiveRates({
    device: placement.device,
    topology: placement.topology,
    precision: placement.precision,
    efficiency,
    mode: placement.scene.mode,
    phase,
    rank: 0,
    layer: 0,
  });
  const ops: OpCost[] = [];
  const savings: FusionSaving[] = [];
  let maxWire = 0;
  const occurrence = new Map<string, number>();
  const coord = { tp: 0, pp: stage, dp: 0, cp: 0 };
  const tpGroup = groupMembers(p, "tp", coord);
  const epGroup = groupMembers(p, "ep", coord);
  const dcpGroup = groupMembers(p, "dcp", coord);
  const pcpGroup = groupMembers(p, "pcp", coord);

  const makeCtx = (layer: number): CostContext => ({
    device: placement.device,
    topology: placement.topology,
    precision: placement.precision,
    efficiency,
    mode: placement.scene.mode,
    phase,
    rank: 0,
    layer,
  });
  const nextId = (layer: number, kind: string): string => {
    const key = `${layer}:${kind}`;
    const n = occurrence.get(key) ?? 0;
    occurrence.set(key, n + 1);
    const layerPart = layer < 0 ? (layer === -1 ? "input" : "output") : `L${pad2(layer)}`;
    return `${phase}/S${stage}/${layerPart}/${kind}/${n}/r0`;
  };
  const add = (op: OpCost) => {
    ops.push(op);
    maxWire = Math.max(maxWire, op.wireBytes);
  };

  const sparseBudgetContext = (kvLen: number): number => {
    const sparse = model.sparseAttention;
    if (!isSparseQwen || !sparse) return kvLen;
    const ratio = Math.max(1, sparse.indexerCompressRatio ?? 1);
    return Math.min(kvLen, Math.max(1, sparse.topK + ratio - 1));
  };

  const emitIndexer = (layerIndex: number, seqLen: number) => {
    const sparse = model.sparseAttention;
    if (!sparse || sparse.indexerKvHeads === undefined) return;
    const ctx = makeCtx(layerIndex);
    const heads = Math.max(1, sparse.indexerHeads);
    const kvHeads = Math.max(1, sparse.indexerKvHeads);
    const dim = Math.max(1, sparse.indexerHeadDim);
    const ratio = Math.max(1, sparse.indexerCompressRatio ?? 1);
    const qkWidth = (heads + kvHeads) * dim;
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "indexer_qk_proj"),
        M: tokens,
        N: qkWidth,
        K: model.hidden,
        kind: "indexer_qk_proj",
        weight: placement.precision.linear,
        sourceIds: ["indexer"],
        assumptions: [
          `Qwen4 QSA indexer Q/K 投影：(${heads} Q + ${kvHeads} KV) × ${dim}`,
        ],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "indexer_norm"),
        elements: tokens * qkWidth,
        instructions: 2,
        readBytes: tokens * qkWidth * acts * 2,
        writeBytes: tokens * qkWidth * acts,
        kind: "indexer_norm",
        formulaId: "vector.qk_norm.v1",
        sourceIds: ["indexer"],
        assumptions: ["Indexer Q/K RMSNorm；每个元素约 2 FLOPs"],
      }),
    );
    const groups = Math.max(1, Math.ceil(seqLen / ratio));
    const scoreElements = tokens * heads * groups;
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "indexer_score"),
        elements: scoreElements,
        instructions: 2 * dim + 4,
        readBytes: scoreElements * (dim + 1) * acts,
        writeBytes: tokens * groups * acts,
        kind: "indexer_score",
        formulaId: "vector.indexer_score.v1",
        sourceIds: ["indexer"],
        assumptions: [
          `QSA indexer 打分：${heads} 个 query head × 1 个共享 key head × ${ratio}-token 压缩组；ReLU/求和/缩放按每头每组合计 4 FLOPs`,
        ],
      }),
    );
    const budgetBlocks = Math.max(1, Math.floor(sparse.topK / ratio));
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "indexer_topk"),
        elements: tokens * groups,
        instructions: Math.ceil(Math.log2(Math.max(2, budgetBlocks))) + 2,
        readBytes: tokens * groups * 4,
        writeBytes: tokens * budgetBlocks * 4,
        kind: "indexer_topk",
        formulaId: "vector.topk.v1",
        sourceIds: ["indexer"],
        assumptions: [
          `QSA top-k 选择：token budget=${sparse.topK}，压缩比=${ratio}，block budget=${budgetBlocks}`,
        ],
      }),
    );
  };

  const emitHyperConnection = (
    layerIndex: number,
    label: "attn" | "mlp" | "mixer",
    useCombine: boolean,
  ) => {
    const hc = model.hyperConnection;
    if (!hc || hc.count <= 0) return;
    const ctx = makeCtx(layerIndex);
    const hcHidden = hc.count * model.hidden;
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, `hc_${label}_norm`),
        elements: tokens * hcHidden,
        instructions: 4,
        readBytes: tokens * hcHidden * acts,
        writeBytes: tokens * hcHidden * acts,
        kind: "hc_norm",
        formulaId: "vector.rmsnorm.v1",
        sourceIds: ["hc"],
        assumptions: [`Gated residual ${label}: RMSNorm over hc_count × hidden`],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, `hc_${label}_down`),
        M: tokens,
        N: hc.lowrank,
        K: hcHidden,
        kind: "hc_mix_down",
        sourceIds: ["hc"],
        assumptions: [`Gated residual ${label}: input_mix_weight_down (${hcHidden}→${hc.lowrank})`],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, `hc_${label}_act`),
        elements: tokens * hc.lowrank,
        instructions: 4,
        readBytes: tokens * hc.lowrank * acts * 2,
        writeBytes: tokens * hc.lowrank * acts,
        kind: "hc_mix_act",
        formulaId: "vector.hc_mix_act.v1",
        sourceIds: ["hc"],
        assumptions: ["input_mix_weight_down 后做 SiLU/scale 与 sigmoid"],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, `hc_${label}_up`),
        M: tokens,
        N: hcHidden,
        K: hc.lowrank,
        kind: "hc_mix_up",
        sourceIds: ["hc"],
        assumptions: [`Gated residual ${label}: input_mix_weight_up (${hc.lowrank}→${hcHidden})`],
      }),
    );
    if (useCombine) {
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, `hc_${label}_inject`),
          M: tokens,
          N: hc.count,
          K: hcHidden,
          kind: "hc_inject",
          sourceIds: ["hc"],
          assumptions: [`Gated residual ${label}: block_inject_weight (${hcHidden}→${hc.count})`],
        }),
      );
    }
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, `hc_${label}_combine`),
        elements: tokens * hcHidden,
        instructions: useCombine ? 4 : 2,
        readBytes: tokens * hcHidden * acts * 2,
        writeBytes: tokens * hcHidden * acts,
        kind: "hc_combine",
        formulaId: "vector.hc_combine.v1",
        sourceIds: ["hc"],
        assumptions: [
          useCombine
            ? "按 mix 权重加权合并残差流，并按 inject 权重注入子层输出"
            : "最终 hyper_connection_mixer：按 mix 权重合并残差流",
        ],
      }),
    );
  };

  const emitPle = (layerIndex: number) => {
    const ple = model.ple;
    if (!ple || !ple.layerIds.includes(layerIndex)) return;
    const ctx = makeCtx(layerIndex);
    const embedDim = Math.max(1, ple.ngramHeads * ple.ngramDim);
    const ngramElements = tokens * embedDim;
    if (ple.hostOffload) {
      add(
        hostCost(ctx, {
          id: nextId(layerIndex, "ple_ngram_lookup"),
          bytes: ngramElements * 2,
          elements: ngramElements,
          kind: "ple_ngram_lookup",
          sourceIds: ["ple"],
          assumptions: [
            `PLE n-gram 查表：${ple.ngramHeads} 头 × ${ple.ngramDim} 维，Host/CPU 表按 BF16 行读取`,
          ],
        }),
      );
    } else {
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "ple_ngram_lookup"),
          elements: ngramElements,
          instructions: 1,
          readBytes: ngramElements * acts,
          writeBytes: ngramElements * acts,
          kind: "ple_ngram_lookup",
          formulaId: "vector.ple_lookup.v1",
          sourceIds: ["ple"],
          assumptions: ["PLE n-gram 表驻留设备内存，按 gather 读取"],
        }),
      );
    }
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "ple_key_proj"),
        M: tokens,
        N: ple.keyWidth,
        K: embedDim,
        kind: "ple_key_proj",
        sourceIds: ["ple"],
        assumptions: ["PLE key_proj：拼接 n-gram 特征 → hc_count × hidden"],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "ple_value_proj"),
        M: tokens,
        N: ple.valueWidth,
        K: embedDim,
        kind: "ple_value_proj",
        sourceIds: ["ple"],
        assumptions: ["PLE value_proj：拼接 n-gram 特征 → hidden"],
      }),
    );
    for (const part of ["key", "query", "conv"]) {
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, `ple_norm_${part}`),
          elements: tokens * ple.keyWidth,
          instructions: 4,
          readBytes: tokens * ple.keyWidth * acts,
          writeBytes: tokens * ple.keyWidth * acts,
          kind: "ple_norm",
          formulaId: "vector.rmsnorm.v1",
          sourceIds: ["ple"],
          assumptions: [`PLE ${part} RMSNorm`],
        }),
      );
    }
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "ple_gate"),
        elements: tokens * ple.keyWidth,
        instructions: 2,
        readBytes: tokens * ple.keyWidth * acts * 2,
        writeBytes: tokens * (model.hyperConnection?.count ?? 1) * model.hidden * acts,
        kind: "ple_gate",
        formulaId: "vector.ple_gate.v1",
        sourceIds: ["ple"],
        assumptions: ["key/query 点积、缩放、abs/sqrt/sign 与 sigmoid 门控"],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "ple_conv"),
        elements: tokens * ple.keyWidth,
        instructions: 2 * Math.max(1, ple.convKernel),
        readBytes: tokens * ple.keyWidth * acts * 2,
        writeBytes: tokens * ple.keyWidth * acts,
        kind: "ple_conv",
        formulaId: "vector.ple_conv.v1",
        sourceIds: ["ple"],
        assumptions: [`PLE depthwise conv1d：kernel=${ple.convKernel}, dilation=${ple.ngramSize ?? 1}`],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "ple_add"),
        elements: tokens * ple.keyWidth,
        instructions: 1,
        readBytes: tokens * ple.keyWidth * acts * 2,
        writeBytes: tokens * ple.keyWidth * acts,
        kind: "ple_add",
        formulaId: "vector.residual.v1",
        sourceIds: ["ple"],
        assumptions: ["PLE 输出加回 hyper-connection 残差流"],
      }),
    );
  };

  if (phase === "P" && stage === 0) {
    add(
      vectorCost(makeCtx(-1), {
        id: nextId(-1, "tokenizer"),
        elements: tokens,
        instructions: 1,
        readBytes: tokens * 2,
        writeBytes: tokens * 4,
        kind: "tokenizer",
        formulaId: "vector.tokenizer.v1",
        sourceIds: ["tokenizer"],
        assumptions: ["tokenizer 只计 token id 写出；不计文本预处理"],
      }),
    );
    const id = nextId(-1, "embedding");
    add(
      vectorCost(makeCtx(-1), {
        id,
        elements: tokens * model.hidden,
        instructions: 1,
        readBytes:
          storageBytes(tokens * model.hidden, placement.precision.weight.storage) +
          tokens * model.hidden * acts,
        writeBytes: tokens * model.hidden * acts,
        kind: "embedding",
        formulaId: "vector.embedding.v1",
        sourceIds: [id],
        assumptions: ["Embedding 以 gather 计；权重常驻不重复计入 HBM"],
      }),
    );
  }

  const emitMlp = (layerIndex: number, layerKind: LayerKind) => {
    const ctx = makeCtx(layerIndex);
    if (layerKind === "moe" && model.ffn === "moe") {
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "router"),
          M: tokens,
          N: model.experts,
          K: model.hidden,
          kind: "router",
          sourceIds: ["router"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "topk"),
          elements: tokens * model.experts,
          instructions: Math.ceil(Math.log2(Math.max(2, model.experts))) + 2,
          readBytes: tokens * model.experts * acts,
          writeBytes: tokens * Math.min(model.topK, model.experts) * 8,
          kind: "topk",
          formulaId: "vector.topk.v1",
          sourceIds: ["topk"],
        }),
      );
      const routedTopK = Math.min(model.topK, model.experts);
      const dispatchBytes = tokens * routedTopK * model.hidden * acts;
      add(
        commCost(ctx, {
          id: nextId(layerIndex, "dispatch"),
          algorithm: "alltoall",
          members: epGroup.members,
          bytes: dispatchBytes,
          remoteBytes: dispatchBytes * ((p.ep - 1) / Math.max(1, p.ep)),
          kind: "moe_dispatch",
          sourceIds: ["dispatch"],
        }),
      );
      const localAssignments = Math.max(
        1,
        Math.ceil((tokens * routedTopK) / Math.max(1, p.ep)),
      );
      const localExperts = Math.max(1, placement.maxLocalExperts);
      const activeLocalExperts = Math.max(1, Math.min(localExperts, localAssignments));
      const perExpert = Math.max(1, Math.ceil(localAssignments / activeLocalExperts));
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "grouped_gate_up"),
          M: perExpert,
          N: 2 * model.moeIntermediate,
          K: model.hidden,
          G: activeLocalExperts,
          kind: "grouped_gate_up",
          sourceIds: ["gate", "up"],
          weight: placement.precision.expert,
          activation: placement.precision.expert,
          assumptions: [
            "Grouped GEMM 按 EP rank 的预计非空专家累计；权重只对活跃组读取",
            "活跃专家按 min(experts, tokens×topK) 饱和；本地活跃 = min(localExperts, tokens×topK/EP)",
            "perExpert 按本地 assignments / 本地活跃专家均分，未使用路由倾斜分布",
          ],
        }),
      );
      const expertElements = perExpert * activeLocalExperts * model.moeIntermediate;
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "grouped_swiglu"),
          elements: expertElements,
          instructions: 5,
          readBytes: 2 * expertElements * acts,
          writeBytes: expertElements * acts,
          kind: "swiglu",
          formulaId: "vector.swiglu.v1",
          sourceIds: ["swiglu"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "grouped_down"),
          M: perExpert,
          N: model.hidden,
          K: model.moeIntermediate,
          G: activeLocalExperts,
          kind: "grouped_down",
          sourceIds: ["down"],
          weight: placement.precision.expert,
          activation: placement.precision.expert,
        }),
      );
      add(
        commCost(ctx, {
          id: nextId(layerIndex, "combine"),
          algorithm: "alltoall",
          members: epGroup.members,
          bytes: dispatchBytes,
          remoteBytes: dispatchBytes * ((p.ep - 1) / Math.max(1, p.ep)),
          kind: "moe_combine",
          sourceIds: ["combine"],
        }),
      );
      if (model.sharedExperts > 0) {
        const sharedWidth = sharedI * model.sharedExperts;
        add(
          gemmCost(ctx, {
            id: nextId(layerIndex, "shared_gate_up"),
            M: tokens,
            N: 2 * sharedWidth,
            K: model.hidden,
            kind: "shared_gate_up",
            sourceIds: ["shared_gate", "shared_up"],
          }),
        );
        add(
          vectorCost(ctx, {
            id: nextId(layerIndex, "shared_swiglu"),
            elements: tokens * sharedWidth,
            instructions: 5,
            readBytes: 2 * tokens * sharedWidth * acts,
            writeBytes: tokens * sharedWidth * acts,
            kind: "swiglu",
            formulaId: "vector.swiglu.v1",
            sourceIds: ["shared_swiglu"],
          }),
        );
        add(
          gemmCost(ctx, {
            id: nextId(layerIndex, "shared_down"),
            M: tokens,
            N: model.hidden,
            K: sharedWidth,
            kind: "shared_down",
            sourceIds: ["shared_down"],
          }),
        );
        add(
          commCost(ctx, {
            id: nextId(layerIndex, "tp_allreduce_2"),
            algorithm: "allreduce",
            members: tpGroup.members,
            bytes: tokens * model.hidden * acts,
            kind: "tp_allreduce_2",
            sourceIds: ["shared_down"],
          }),
        );
      }
    } else {
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "gate_up"),
          M: tokens,
          N: 2 * localI,
          K: model.hidden,
          kind: "gate_up",
          sourceIds: ["gate", "up"],
          assumptions: ["Gate+Up 编译期融合为一次 GEMM"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "swiglu"),
          elements: tokens * localI,
          instructions: 5,
          readBytes: 2 * tokens * localI * acts,
          writeBytes: tokens * localI * acts,
          kind: "swiglu",
          formulaId: "vector.swiglu.v1",
          sourceIds: ["swiglu"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "down"),
          M: tokens,
          N: model.hidden,
          K: localI,
          kind: "down",
          sourceIds: ["down"],
        }),
      );
      add(
        commCost(ctx, {
          id: nextId(layerIndex, "tp_allreduce_2"),
          algorithm: "allreduce",
          members: tpGroup.members,
          bytes: tokens * model.hidden * acts,
          kind: "tp_allreduce_2",
          sourceIds: ["down"],
        }),
      );
    }
  };

  const emitMtpLayer = (mtpIndex: number) => {
    const ctx = makeCtx(mtpIndex);
    const hc = model.hyperConnection;
    const mtpKind: LayerKind = model.ffn === "moe" ? "moe" : "dense";
    if (hc) {
      add(
        gemmCost(ctx, {
          id: nextId(mtpIndex, "mtp_fc_embedding"),
          M: tokens,
          N: model.hidden,
          K: model.hidden,
          kind: "mtp_fc",
          sourceIds: ["mtp"],
          assumptions: ["Qwen4 MTP fc_embedding"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(mtpIndex, "mtp_fc_hidden"),
          M: tokens,
          N: model.hidden,
          K: model.hidden,
          kind: "mtp_fc",
          sourceIds: ["mtp"],
          assumptions: ["Qwen4 MTP fc_hidden"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "mtp_norm_embedding"),
          elements: tokens * model.hidden,
          instructions: 4,
          readBytes: tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "mtp_norm",
          formulaId: "vector.rmsnorm.v1",
          sourceIds: ["mtp"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "mtp_norm_hidden"),
          elements: tokens * hc.count * model.hidden,
          instructions: 4,
          readBytes: tokens * hc.count * model.hidden * acts,
          writeBytes: tokens * hc.count * model.hidden * acts,
          kind: "mtp_norm",
          formulaId: "vector.rmsnorm.v1",
          sourceIds: ["mtp"],
        }),
      );
      emitHyperConnection(mtpIndex, "mixer", false);
      emitHyperConnection(mtpIndex, "attn", true);
    } else {
      add(
        gemmCost(ctx, {
          id: nextId(mtpIndex, "mtp_fc"),
          M: tokens,
          N: model.hidden,
          K: 2 * model.hidden,
          kind: "mtp_fc",
          sourceIds: ["mtp"],
          assumptions: ["MTP fc：concat[embed; hidden] → hidden"],
        }),
      );
      for (const part of ["embedding", "hidden", "out"]) {
        add(
          vectorCost(ctx, {
            id: nextId(mtpIndex, `mtp_norm_${part}`),
            elements: tokens * model.hidden,
            instructions: 4,
            readBytes: tokens * model.hidden * acts,
            writeBytes: tokens * model.hidden * acts,
            kind: "mtp_norm",
            formulaId: "vector.rmsnorm.v1",
            sourceIds: ["mtp"],
          }),
        );
      }
    }
    const qWidth = localQ * dq * (model.qGate ? 2 : 1);
    add(
      gemmCost(ctx, {
        id: nextId(mtpIndex, "q_proj"),
        M: tokens,
        N: qWidth,
        K: model.hidden,
        kind: "q_proj",
        sourceIds: ["q"],
        weight: placement.precision.q,
        assumptions: ["MTP full attention Q 投影"],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(mtpIndex, "kv_proj"),
        M: tokens,
        N: 2 * localKv * dq,
        K: model.hidden,
        kind: "kv_proj",
        sourceIds: ["k", "v"],
        assumptions: ["MTP full attention KV 投影"],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(mtpIndex, "rope"),
        elements: tokens * localQ * dq,
        instructions: 4,
        readBytes: tokens * localQ * dq * acts,
        writeBytes: tokens * localQ * dq * acts,
        kind: "rope",
        formulaId: "vector.rope.v1",
        sourceIds: ["rope"],
      }),
    );
    if (model.qkNorm) {
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "qk_norm"),
          elements: tokens * (localQ + localKv) * dq,
          instructions: 2,
          readBytes: tokens * (localQ + localKv) * dq * acts,
          writeBytes: tokens * (localQ + localKv) * dq * acts,
          kind: "qk_norm",
          formulaId: "vector.qk_norm.v1",
          sourceIds: ["q_norm", "k_norm"],
        }),
      );
    }
    emitIndexer(mtpIndex, input.kvLen);
    const context = sparseBudgetContext(input.kvLen);
    add(
      attentionCost(ctx, {
        id: nextId(mtpIndex, "attention"),
        A: (opBatch * context) / Math.max(1, dcp),
        Lq: tokens,
        Lkv: (opBatch * context) / Math.max(1, dcp),
        Hq: localQ,
        Hkv: localKv,
        dq,
        dv,
        batch: opBatch,
        sourceIds: ["attention"],
      }),
    );
    if (model.qGate) {
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "attn_gate"),
          elements: tokens * localQ * dv,
          instructions: 3,
          readBytes: 2 * tokens * localQ * dv * acts,
          writeBytes: tokens * localQ * dv * acts,
          kind: "attn_gate",
          formulaId: "vector.attn_gate.v1",
          sourceIds: ["attn_gate"],
        }),
      );
    }
    const kvWriteElements = (opBatch * localKv * (dq + dv)) / Math.max(1, dcp);
    add(
      vectorCost(ctx, {
        id: nextId(mtpIndex, "kv_write"),
        elements: kvWriteElements,
        instructions: 1,
        readBytes: 0,
        writeBytes: storageBytes(kvWriteElements, placement.precision.kv.storage),
        kind: "kv_write",
        formulaId: "vector.kvwrite.v1",
        sourceIds: ["kv_write"],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(mtpIndex, "o_proj"),
        M: tokens,
        N: model.hidden,
        K: localQ * dq,
        kind: "o_proj",
        sourceIds: ["o_proj"],
      }),
    );
    add(
      commCost(ctx, {
        id: nextId(mtpIndex, "tp_allreduce_1"),
        algorithm: "allreduce",
        members: tpGroup.members,
        bytes: tokens * model.hidden * acts,
        kind: "tp_allreduce_1",
        sourceIds: ["o_proj"],
      }),
    );
    if (hc) {
      emitHyperConnection(mtpIndex, "mlp", true);
    } else {
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "residual_1"),
          elements: tokens * model.hidden,
          instructions: 1,
          readBytes: 2 * tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "residual",
          formulaId: "vector.residual.v1",
          sourceIds: ["residual_1"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "norm2"),
          elements: tokens * model.hidden,
          instructions: 4,
          readBytes: tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "norm",
          formulaId: "vector.rmsnorm.v1",
          sourceIds: ["norm2"],
        }),
      );
    }
    emitMlp(mtpIndex, mtpKind);
    if (!hc) {
      add(
        vectorCost(ctx, {
          id: nextId(mtpIndex, "residual_2"),
          elements: tokens * model.hidden,
          instructions: 1,
          readBytes: 2 * tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "residual",
          formulaId: "vector.residual.v1",
          sourceIds: ["residual_2"],
        }),
      );
    }
  };

  const v41LayerMode = (layerId: number): "swa" | "full" | "reindex" | "reuse" => {
    const indexSources = model.indexSourceLayers ?? [];
    const kvSources = model.kvSourceLayers ?? [];
    if (indexSources.includes(layerId)) {
      return kvSources.includes(layerId) ? "full" : "reindex";
    }
    const ratios = model.sparseAttention?.compressRatios ?? [];
    if (layerId < ratios.length && ratios[layerId] > 0) return "reuse";
    return "swa";
  };

  const v41GroupRatio = (layerId: number): number => {
    const kvSources = model.kvSourceLayers ?? [];
    const ratios = model.sparseAttention?.compressRatios ?? [];
    const sources = kvSources.filter((src) => src <= layerId);
    if (sources.length === 0) return 0;
    const src = Math.max(...sources);
    return ratios[src] ?? 0;
  };

  const emitV41Engram = (layerIndex: number) => {
    const engram = model.engram;
    if (!engram || !engram.layerIds.includes(layerIndex)) return;
    const ctx = makeCtx(layerIndex);
    const isW8A8 = placement.precision.weight.storage === "INT8";
    const quantWeight = placement.precision.weight;
    const quantActivation = placement.precision.activation;
    const bf16Role = placement.precision.linear;
    const hcMult = model.hcMult ?? 4;
    const nHeads = engram.numHeads ?? 8;
    const nCols = Math.max(1, engram.maxNgram - 1) * nHeads;
    const headDim = engram.headDim;
    const rowBytes = isW8A8
      ? headDim + Math.ceil(headDim / 32) * 4
      : placement.precision.weight.storage === "FP8"
        ? headDim + Math.ceil(headDim / 32)
        : storageBytes(headDim, placement.precision.weight.storage);
    const elements = tokens * nCols * headDim;
    add(
      hostCost(ctx, {
        id: nextId(layerIndex, "engram_lookup"),
        bytes: tokens * nCols * rowBytes,
        elements,
        kind: "engram_lookup",
        sourceIds: ["engram"],
        assumptions: [
          `Engram 查表：${nCols} 行 × ${headDim} 维；行宽 ${rowBytes} B（${isW8A8 ? "INT8+F32 scale/32" : "FP8+UE8M0/32"}）`,
        ],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "engram_wkv"),
        M: tokens,
        N: model.hidden * (hcMult + 1),
        K: nCols * headDim,
        kind: "engram_wkv",
        weight: isW8A8 ? bf16Role : quantWeight,
        activation: isW8A8 ? bf16Role : quantActivation,
        sourceIds: ["engram"],
        assumptions: [
          `Engram wkv 投影：${nCols}×${headDim} → hidden×(${hcMult}+1)`,
        ],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "engram_gate"),
        elements: tokens * hcMult * model.hidden,
        instructions: 2,
        readBytes: tokens * hcMult * model.hidden * acts * 2,
        writeBytes: tokens * hcMult * model.hidden * acts,
        kind: "engram_gate",
        formulaId: "vector.engram_gate.v1",
        sourceIds: ["engram"],
        assumptions: ["Engram gate 为 hc_mult 份残差流上的 q·k 加权点积"],
      }),
    );
    if (isW8A8) {
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "engram_gate_unrotate"),
          elements: tokens * hcMult * model.hidden,
          instructions: 64,
          readBytes: tokens * hcMult * model.hidden * 4 * 2,
          writeBytes: tokens * hcMult * model.hidden * 4,
          kind: "engram_gate_unrotate",
          formulaId: "vector.engram_unrotate.v1",
          sourceIds: ["engram"],
          assumptions: ["W8A8 QuaRot gate 输入反旋转：32×32 块对角 FP32 batched matmul"],
        }),
      );
    }
  };

  const emitV41Layer = (layerIndex: number, layerKind: LayerKind) => {
    const ctx = makeCtx(layerIndex);
    const isW8A8 = placement.precision.weight.storage === "INT8";
    const quantWeight = placement.precision.weight;
    const quantActivation = placement.precision.activation;
    const bf16Role = placement.precision.linear;
    const hcMult = model.hcMult ?? 4;
    const hcDim = hcMult * model.hidden;
    const mixHc = (2 + hcMult) * hcMult;
    const S = phase === "P" ? input.prefix + input.prompt : input.kvLen;
    const kvSources = model.kvSourceLayers ?? [];
    const indexSources = model.indexSourceLayers ?? [];
    const ratio = v41GroupRatio(layerIndex);
    const mode = v41LayerMode(layerIndex);
    const qLora = model.mla?.qLoraRank ?? 1280;
    const oGroups = model.oGroups ?? 8;
    const oLoRA = model.oLoRA ?? 1024;
    const woBRole = isW8A8 ? bf16Role : quantWeight;
    const woBAct = isW8A8 ? bf16Role : quantActivation;

    // HC pre-linear: two projections per block (attn + ffn).
    for (let block = 0; block < 2; block++) {
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, `hc_pre_${block}`),
          M: tokens,
          N: mixHc,
          K: hcDim,
          kind: "hc_pre",
          weight: bf16Role,
          activation: bf16Role,
          sourceIds: ["hc"],
          assumptions: ["V4.1 HC pre-linear：hc_dim → (2+hc_mult)×hc_mult（attn/ffn 各一次）"],
        }),
      );
    }

    emitV41Engram(layerIndex);

    // CSA2 attention projections + window/compressed cores.
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "wq_a"),
        M: tokens,
        N: qLora,
        K: model.hidden,
        kind: "wq_a",
        weight: quantWeight,
        activation: quantActivation,
        sourceIds: ["v41_attn"],
        assumptions: ["CSA2 wq_a：hidden → q_lora_rank"],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "wq_b"),
        M: tokens,
        N: localQ * dq,
        K: qLora,
        kind: "wq_b",
        weight: quantWeight,
        activation: quantActivation,
        sourceIds: ["v41_attn"],
        assumptions: ["CSA2 wq_b：q_lora_rank → heads×head_dim"],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "wkv"),
        M: tokens,
        N: dq,
        K: model.hidden,
        kind: "wkv",
        weight: quantWeight,
        activation: quantActivation,
        sourceIds: ["v41_attn"],
        assumptions: ["CSA2 wkv：hidden → head_dim"],
      }),
    );
    const nWin = Math.min(model.window ?? 128, Math.max(1, S));
    add(
      attentionCost(ctx, {
        id: nextId(layerIndex, "attention_window"),
        A: tokens * nWin,
        Lq: tokens,
        Lkv: tokens * nWin,
        Hq: localQ,
        Hkv: 1,
        dq,
        dv: dq,
        batch: opBatch,
        kind: "attention_csa_window",
        sourceIds: ["v41_attn"],
      }),
    );
    if (ratio > 0) {
      const nComp = Math.min(
        model.sparseAttention?.topK ?? 512,
        Math.floor(Math.max(1, S) / ratio),
      );
      if (nComp > 0) {
        add(
          attentionCost(ctx, {
            id: nextId(layerIndex, "attention_comp"),
            A: tokens * nComp,
            Lq: tokens,
            Lkv: tokens * nComp,
            Hq: localQ,
            Hkv: 1,
            dq,
            dv: dq,
            batch: opBatch,
            kind: "attention_csa_comp",
            sourceIds: ["v41_attn"],
          }),
        );
      }
    }
    if (kvSources.includes(layerIndex)) {
      if (ratio > 1) {
        add(
          gemmCost(ctx, {
            id: nextId(layerIndex, "compressor_wkv"),
            M: tokens,
            N: dq,
            K: model.hidden,
            kind: "compressor_wkv",
            weight: bf16Role,
            activation: bf16Role,
            sourceIds: ["v41_compressor"],
            assumptions: ["ratio>1 compressor wkv（FP32 proxy）"],
          }),
        );
        add(
          gemmCost(ctx, {
            id: nextId(layerIndex, "compressor_wgate"),
            M: tokens,
            N: dq,
            K: model.hidden,
            kind: "compressor_wgate",
            weight: bf16Role,
            activation: bf16Role,
            sourceIds: ["v41_compressor"],
            assumptions: ["ratio>1 compressor wgate（FP32 proxy）"],
          }),
        );
      } else {
        add(
          gemmCost(ctx, {
            id: nextId(layerIndex, "compressor_wkv_r1"),
            M: tokens,
            N: dq,
            K: model.hidden,
            kind: "compressor_wkv_r1",
            weight: bf16Role,
            activation: bf16Role,
            sourceIds: ["v41_compressor"],
            assumptions: ["ratio=1 compressor wkv"],
          }),
        );
      }
    }
    if (indexSources.includes(layerIndex)) {
      const sparse = model.sparseAttention;
      const idxHeads = sparse?.indexerHeads ?? 32;
      const idxDim = sparse?.indexerHeadDim ?? 128;
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "indexer_wq_b"),
          M: tokens,
          N: idxHeads * idxDim,
          K: qLora,
          kind: "indexer_wq_b",
          weight: quantWeight,
          activation: quantActivation,
          sourceIds: ["v41_indexer"],
          assumptions: ["CSA2 indexer wq_b：q_lora_rank → index_heads×index_dim"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "indexer_weights_proj"),
          M: tokens,
          N: idxHeads,
          K: model.hidden,
          kind: "indexer_weights_proj",
          weight: bf16Role,
          activation: bf16Role,
          sourceIds: ["v41_indexer"],
          assumptions: ["CSA2 indexer weights_proj：hidden → index_heads"],
        }),
      );
      const pool =
        (model.candidateTopkBlocks ?? 2048) * (model.candidateBlockSize ?? 8);
      const nScored =
        ratio > 0
          ? mode === "full"
            ? Math.floor(S / ratio)
            : Math.min(pool, Math.floor(S / ratio))
          : 0;
      if (nScored > 0) {
        add(
          vectorCost(ctx, {
            id: nextId(layerIndex, "indexer_attn"),
            elements: tokens * idxHeads * nScored,
            instructions: 2 * idxDim,
            readBytes: tokens * idxHeads * nScored * (idxDim / 2) * acts,
            writeBytes: tokens * nScored * acts,
            kind: "indexer_attn",
            formulaId: "vector.v41_indexer_attn.v1",
            sourceIds: ["v41_indexer"],
            assumptions: [
              `CSA2 indexer 打分：${idxHeads} heads × ${idxDim} dim × ${nScored} 压缩位置（mode=${mode}）`,
            ],
          }),
        );
      }
      if (kvSources.includes(layerIndex) && ratio > 0) {
        add(
          vectorCost(ctx, {
            id: nextId(layerIndex, "indexer_wk"),
            elements: tokens,
            instructions: (2 * dq * idxDim) / ratio,
            readBytes: tokens * dq * acts,
            writeBytes: tokens * idxDim * acts,
            kind: "indexer_wk",
            formulaId: "vector.v41_indexer_wk.v1",
            sourceIds: ["v41_indexer"],
            assumptions: [`indexer wk 投影摊销到每个压缩组（ratio=${ratio}）`],
          }),
        );
      }
    }
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "wo_a"),
        M: tokens,
        N: oGroups * oLoRA,
        K: Math.max(1, Math.ceil((localQ * dq) / oGroups)),
        kind: "wo_a",
        weight: bf16Role,
        activation: bf16Role,
        sourceIds: ["v41_attn"],
        assumptions: [`CSA2 grouped O-LoRA wo_a：${oGroups} groups × rank ${oLoRA}`],
      }),
    );
    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "wo_b"),
        M: tokens,
        N: model.hidden,
        K: Math.max(1, Math.ceil((oGroups * oLoRA) / Math.max(1, p.tp))),
        kind: "wo_b",
        weight: woBRole,
        activation: woBAct,
        sourceIds: ["v41_attn"],
        assumptions: [`CSA2 O-LoRA wo_b：rank ${oLoRA}×${oGroups} → hidden`],
      }),
    );
    add(
      commCost(ctx, {
        id: nextId(layerIndex, "tp_allreduce_1"),
        algorithm: "allreduce",
        members: tpGroup.members,
        bytes: tokens * model.hidden * acts,
        kind: "tp_allreduce_1",
        sourceIds: ["wo_b"],
      }),
    );
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "residual_1"),
        elements: tokens * model.hidden,
        instructions: 1,
        readBytes: 2 * tokens * model.hidden * acts,
        writeBytes: tokens * model.hidden * acts,
        kind: "residual",
        formulaId: "vector.residual.v1",
        sourceIds: ["residual_1"],
      }),
    );
    emitMlp(layerIndex, layerKind);
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "residual_2"),
        elements: tokens * model.hidden,
        instructions: 1,
        readBytes: 2 * tokens * model.hidden * acts,
        writeBytes: tokens * model.hidden * acts,
        kind: "residual",
        formulaId: "vector.residual.v1",
        sourceIds: ["residual_2"],
      }),
    );
  };

  const emitV41DSpark = () => {
    const dspark = model.dspark;
    if (!dspark) return;
    const isW8A8 = placement.precision.weight.storage === "INT8";
    const quantWeight = placement.precision.weight;
    const quantActivation = placement.precision.activation;
    const bf16Role = placement.precision.linear;
    const baseLayer = model.numLayers;
    const B = Math.max(1, dspark.blockSize);
    const nStages = Math.max(0, model.mtpLayers ?? 0);
    if (nStages <= 0) return;
    const qLora = model.mla?.qLoraRank ?? 1280;
    const oGroups = model.oGroups ?? 8;
    const oLoRA = model.oLoRA ?? 1024;
    const hcMult = model.hcMult ?? 4;
    const hcDim = hcMult * model.hidden;
    const mixHc = (2 + hcMult) * hcMult;
    const draftTokens = tokens * B;
    const nWin = Math.min(model.window ?? 128, Math.max(1, input.kvLen));
    const attended = nWin + B;
    const moeInter = model.moeIntermediate;
    const nTargets = Math.max(1, dspark.targetLayerCount);

    add(
      gemmCost(makeCtx(baseLayer), {
        id: nextId(baseLayer, "dspark_main_proj"),
        M: tokens,
        N: model.hidden,
        K: nTargets * model.hidden,
        kind: "dspark_main_proj",
        weight: isW8A8 ? bf16Role : quantWeight,
        activation: isW8A8 ? bf16Role : quantActivation,
        sourceIds: ["dspark"],
        assumptions: [
          `DSpark main_proj：${nTargets} 个目标层 hidden 拼接 → hidden`,
        ],
      }),
    );
    for (let stage = 0; stage < nStages; stage++) {
      const layer = baseLayer + stage;
      const ctx = makeCtx(layer);
      add(
        gemmCost(ctx, {
          id: nextId(layer, "wq_a"),
          M: draftTokens,
          N: qLora,
          K: model.hidden,
          kind: "wq_a",
          weight: quantWeight,
          activation: quantActivation,
          sourceIds: ["dspark"],
          assumptions: ["DSpark 每草稿位置 wq_a"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "wq_b"),
          M: draftTokens,
          N: localQ * dq,
          K: qLora,
          kind: "wq_b",
          weight: quantWeight,
          activation: quantActivation,
          sourceIds: ["dspark"],
          assumptions: ["DSpark 每草稿位置 wq_b"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "wkv_draft"),
          M: draftTokens,
          N: dq,
          K: model.hidden,
          kind: "wkv",
          weight: quantWeight,
          activation: quantActivation,
          sourceIds: ["dspark"],
          assumptions: ["DSpark 每草稿位置 wkv"],
        }),
      );
      add(
        attentionCost(ctx, {
          id: nextId(layer, "dspark_attention"),
          A: draftTokens * attended,
          Lq: draftTokens,
          Lkv: draftTokens * attended,
          Hq: localQ,
          Hkv: 1,
          dq,
          dv: dq,
          batch: draftTokens,
          kind: "dspark_attention",
          sourceIds: ["dspark"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "wo_a"),
          M: draftTokens,
          N: oGroups * oLoRA,
          K: Math.max(1, Math.ceil((localQ * dq) / oGroups)),
          kind: "wo_a",
          weight: bf16Role,
          activation: bf16Role,
          sourceIds: ["dspark"],
          assumptions: ["DSpark wo_a"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "wo_b"),
          M: draftTokens,
          N: model.hidden,
          K: Math.max(1, Math.ceil((oGroups * oLoRA) / Math.max(1, p.tp))),
          kind: "wo_b",
          weight: isW8A8 ? bf16Role : quantWeight,
          activation: isW8A8 ? bf16Role : quantActivation,
          sourceIds: ["dspark"],
          assumptions: ["DSpark wo_b"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "dspark_main_wkv"),
          M: tokens,
          N: dq,
          K: model.hidden,
          kind: "dspark_main_wkv",
          weight: quantWeight,
          activation: quantActivation,
          sourceIds: ["dspark"],
          assumptions: ["DSpark 每阶段主 token wkv（window seed）"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "router"),
          M: draftTokens,
          N: dspark.experts,
          K: model.hidden,
          kind: "router",
          weight: bf16Role,
          activation: bf16Role,
          sourceIds: ["dspark"],
          assumptions: [`DSpark MoE gate：${dspark.experts} 专家`],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "dspark_grouped_gate_up"),
          M: draftTokens,
          N: 2 * moeInter,
          K: model.hidden,
          G: dspark.topK,
          kind: "dspark_grouped_gate_up",
          weight: placement.precision.expert,
          activation: placement.precision.expert,
          sourceIds: ["dspark"],
          assumptions: [
            `DSpark routed experts：${dspark.topK}/${dspark.experts}，每草稿位置独立路由`,
          ],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "dspark_grouped_down"),
          M: draftTokens,
          N: model.hidden,
          K: moeInter,
          G: dspark.topK,
          kind: "dspark_grouped_down",
          weight: placement.precision.expert,
          activation: placement.precision.expert,
          sourceIds: ["dspark"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "shared_gate_up"),
          M: draftTokens,
          N: 2 * moeInter,
          K: model.hidden,
          kind: "shared_gate_up",
          weight: placement.precision.expert,
          activation: placement.precision.expert,
          sourceIds: ["dspark"],
          assumptions: ["DSpark shared expert gate/up"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layer, "shared_down"),
          M: draftTokens,
          N: model.hidden,
          K: moeInter,
          kind: "shared_down",
          weight: placement.precision.expert,
          activation: placement.precision.expert,
          sourceIds: ["dspark"],
        }),
      );
      for (let block = 0; block < 2; block++) {
        add(
          gemmCost(ctx, {
            id: nextId(layer, `hc_pre_${block}`),
            M: draftTokens,
            N: mixHc,
            K: hcDim,
            kind: "hc_pre",
            weight: bf16Role,
            activation: bf16Role,
            sourceIds: ["dspark"],
          }),
        );
      }
      if (stage === nStages - 1) {
        add(
          gemmCost(ctx, {
            id: nextId(layer, "dspark_head"),
            M: draftTokens,
            N: localVocab,
            K: model.hidden,
            kind: "dspark_head",
            sourceIds: ["dspark"],
            assumptions: ["DSpark 末阶段每草稿位置输出全词表 logits"],
          }),
        );
        add(
          gemmCost(ctx, {
            id: nextId(layer, "dspark_markov"),
            M: draftTokens,
            N: localVocab,
            K: Math.max(1, dspark.markovRank),
            kind: "dspark_markov",
            sourceIds: ["dspark"],
            assumptions: [`DSpark Markov head：rank=${dspark.markovRank} → vocab`],
          }),
        );
        add(
          gemmCost(ctx, {
            id: nextId(layer, "dspark_confidence"),
            M: draftTokens,
            N: 1,
            K: model.hidden + Math.max(1, dspark.markovRank),
            kind: "dspark_confidence",
            sourceIds: ["dspark"],
            assumptions: ["DSpark confidence head：每个草稿位置 1 个置信分"],
          }),
        );
      }
    }
  };

  for (const layerIndex of input.stageLayers) {
    const layerKind = compiled.layers[layerIndex]?.kind ?? "dense";
    const ctx = makeCtx(layerIndex);
    if (model.architecture === "deepseek-v41") {
      emitV41Layer(layerIndex, layerKind);
      continue;
    }
    if (model.ple?.layerIds.includes(layerIndex)) emitPle(layerIndex);
    if (model.engram?.layerIds.includes(layerIndex)) {
      const ngram = Math.max(1, model.engram.maxNgram);
      const dim = Math.max(1, model.engram.headDim);
      const elements = tokens * ngram * dim;
      add(
        hostCost(ctx, {
          id: nextId(layerIndex, "engram_lookup"),
          bytes: elements * 2,
          elements,
          kind: "engram_lookup",
          sourceIds: ["engram"],
          assumptions: ["Engram Host DDR 查表按 ngram × head_dim × 2B 读取代理；未计缓存命中"],
        }),
      );
    }
    let norm1: OpCost | null = null;
    if (hasHyper) {
      emitHyperConnection(layerIndex, "attn", true);
    } else {
      norm1 = vectorCost(ctx, {
        id: nextId(layerIndex, "norm1"),
        elements: tokens * model.hidden,
        instructions: 4,
        readBytes: tokens * model.hidden * acts,
        writeBytes: tokens * model.hidden * acts,
        kind: "norm",
        formulaId: "vector.rmsnorm.v1",
        sourceIds: ["norm1"],
        assumptions: ["RMSNorm 4 指令/元素"],
      });
      add(norm1);
    }

    const isLinear = attentionKindAt(model, layerIndex) === "linear" && linearCfg !== undefined;
    const attentionOutDim = isLinear ? linearOutDim : localQ * dq;

    const firstGemmOps: OpCost[] = [];
    if (isLinear && linearCfg) {
      const localValueDim = localLinearValueHeads * linearCfg.valueHeadDim;
      const convKernel = Math.max(1, linearCfg.convKernel);
      const linearQkv = gemmCost(ctx, {
        id: nextId(layerIndex, "linear_qkv"),
        M: tokens,
        N: linearQkvWidth,
        K: model.hidden,
        kind: "linear_qkv",
        sourceIds: ["q", "k", "v"],
        weight: placement.precision.linear,
        assumptions: ["Qwen GDN in_proj_qkv；heads split by TP"],
      });
      add(linearQkv);
      firstGemmOps.push(linearQkv);
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "linear_z"),
          M: tokens,
          N: localValueDim,
          K: model.hidden,
          kind: "linear_z",
          sourceIds: ["qwen_gdn"],
          weight: placement.precision.linear,
          assumptions: ["GDN in_proj_z：输出门控 z"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "linear_a"),
          M: tokens,
          N: localLinearValueHeads,
          K: model.hidden,
          kind: "linear_a",
          sourceIds: ["qwen_gdn"],
          weight: placement.precision.linear,
          assumptions: ["GDN in_proj_a：decay 投影（每 value head 1 维）"],
        }),
      );
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "linear_b"),
          M: tokens,
          N: localLinearValueHeads,
          K: model.hidden,
          kind: "linear_b",
          sourceIds: ["qwen_gdn"],
          weight: placement.precision.linear,
          assumptions: ["GDN in_proj_b：beta 投影（每 value head 1 维）"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "linear_conv"),
          elements: tokens * linearQkvWidth,
          instructions: 2 * convKernel,
          readBytes: tokens * linearQkvWidth * acts * 2,
          writeBytes: tokens * linearQkvWidth * acts,
          kind: "linear_conv",
          formulaId: "vector.conv1d.v1",
          sourceIds: ["conv1d"],
          assumptions: [
            `GDN causal depthwise conv1d：channels=${linearQkvWidth}, kernel=${convKernel}`,
          ],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "linear_gating"),
          elements: tokens * localLinearValueHeads,
          instructions: 5,
          readBytes: tokens * localLinearValueHeads * 4 * 2,
          writeBytes: tokens * localLinearValueHeads * 4,
          kind: "linear_gating",
          formulaId: "vector.linear_gating.v1",
          sourceIds: ["gate"],
          assumptions: ["beta=sigmoid(b); g=-exp(A_log)*softplus(a+dt_bias)"],
        }),
      );
      const recurrentElements =
        tokens * localLinearValueHeads * linearCfg.keyHeadDim * linearCfg.valueHeadDim;
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "linear_attention"),
          elements: tokens * localLinearValueHeads,
          instructions: 7 * linearCfg.keyHeadDim * linearCfg.valueHeadDim + 2 * linearCfg.valueHeadDim,
          readBytes: recurrentElements * 4,
          writeBytes: recurrentElements * 4,
          workingSetBytes: recurrentElements * 4,
          kind: "linear_attention",
          formulaId: "vector.linear_recurrent.v1",
          sourceIds: ["linear_attention"],
          assumptions: [
            "GDN recurrent update：每 head/token 7×dk×dv + 2×dv FLOPs",
            "循环状态 FP32 常驻；每 token 读+写 4B/元素",
          ],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "linear_norm"),
          elements: tokens * localLinearValueHeads * linearCfg.valueHeadDim,
          instructions: 2,
          readBytes: tokens * localLinearValueHeads * linearCfg.valueHeadDim * acts * 2,
          writeBytes: tokens * localLinearValueHeads * linearCfg.valueHeadDim * acts,
          kind: "linear_norm",
          formulaId: "vector.linear_norm.v1",
          sourceIds: ["linear_attn.norm"],
          assumptions: ["RMSNormGated 按 head 作用于 head_v_dim，并乘 SiLU(z) 门控"],
        }),
      );
    } else if (model.attention === "MLA" && model.mla) {
      const qDown = gemmCost(ctx, {
        id: nextId(layerIndex, "mla_q_down"),
        M: tokens,
        N: model.mla.qLoraRank,
        K: model.hidden,
        kind: "mla_q_down",
        sourceIds: ["q_lora_down"],
        weight: placement.precision.q,
        assumptions: ["MLA 低秩 Q 投影"],
      });
      const qUp = gemmCost(ctx, {
        id: nextId(layerIndex, "mla_q_up"),
        M: tokens,
        N: localQ * dq,
        K: model.mla.qLoraRank,
        kind: "mla_q_up",
        sourceIds: ["q_lora_up"],
        weight: placement.precision.q,
      });
      const kvDown = gemmCost(ctx, {
        id: nextId(layerIndex, "mla_kv_down"),
        M: tokens,
        N: model.mla.kvLoraRank + model.mla.ropeDim,
        K: model.hidden,
        kind: "mla_kv_down",
        sourceIds: ["kv_lora_down"],
        assumptions: ["KV 压缩缓存只存 latent + RoPE"],
      });
      add(qDown);
      add(qUp);
      add(kvDown);
      firstGemmOps.push(qDown);
    } else {
      const qWidth = localQ * dq * (model.qGate ? 2 : 1);
      const qProj = gemmCost(ctx, {
        id: nextId(layerIndex, "q_proj"),
        M: tokens,
        N: qWidth,
        K: model.hidden,
        kind: "q_proj",
        sourceIds: ["q"],
        weight: placement.precision.q,
        assumptions: [
          "Q 投影独立成 GEMM，便于单独配置 Q 精度",
          ...(model.qGate ? ["Q 投影同时输出 sigmoid gate 分支"] : []),
        ],
      });
      add(qProj);
      firstGemmOps.push(qProj);
      add(
        gemmCost(ctx, {
          id: nextId(layerIndex, "kv_proj"),
          M: tokens,
          N: 2 * localKv * dq,
          K: model.hidden,
          kind: "kv_proj",
          sourceIds: ["k", "v"],
          assumptions: ["KV 合并为一次 GEMM；KV 头不足时复制"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "rope"),
          elements: tokens * localQ * dq,
          instructions: 4,
          readBytes: tokens * localQ * dq * acts,
          writeBytes: tokens * localQ * dq * acts,
          kind: "rope",
          formulaId: "vector.rope.v1",
          sourceIds: ["rope"],
        }),
      );
      if (model.qkNorm) {
        add(
          vectorCost(ctx, {
            id: nextId(layerIndex, "qk_norm"),
            elements: tokens * (localQ + localKv) * dq,
            instructions: 2,
            readBytes: tokens * (localQ + localKv) * dq * acts,
            writeBytes: tokens * (localQ + localKv) * dq * acts,
            kind: "qk_norm",
            formulaId: "vector.qk_norm.v1",
            sourceIds: ["q_norm", "k_norm"],
            assumptions: ["Q/K RMSNorm 按 head_dim 归一化；每元素约 2 FLOPs"],
          }),
        );
      }
      emitIndexer(layerIndex, phase === "P" ? input.prefix + input.prompt : input.kvLen);
    }

    if (!isLinear) {
    if (phase === "P" && input.prefix > 0) {
      const kvDim = model.attention === "MLA" && model.mla ? model.mla.kvLoraRank + model.mla.ropeDim : localKv * (dq + dv);
      const bytes = storageBytes(opBatch * input.prefix * kvDim / Math.max(1, dcp), placement.precision.kv.storage);
      add(
        finishOp(ctx, {
          id: nextId(layerIndex, "prefix_load"),
          kind: "prefix_load",
          opClass: "memory",
          shape: { tokens: input.prefix, kvDim },
          dtype: placement.precision.kv.storage,
          unit: "byte",
          hbmBytes: bytes,
          hbmS: bytes / Math.max(1, placement.device.hbmBw * rates.hbm),
          fixedS: placement.device.launchS,
          formulaId: "memory.prefix.v1",
          inputs: { prefixTokens: input.prefix, bytes, dcp },
          assumptions: ["Prefix 命中按块对齐；远端加载按 HBM 读取近似"],
          sourceIds: ["prefix"],
        }),
      );
    }

    const decodeContext = sparseBudgetContext(input.kvLen);
    const prefillContext = sparseBudgetContext(input.prefix + input.prompt);
    const pPerReq = effectivePairs(
      localQueries,
      input.prefix + cpIndex * localQueries,
      window,
    );
    const aTotal =
      phase === "P"
        ? (opBatch * pPerReq) / Math.max(1, dcp)
        : (opBatch * Math.min(decodeContext, window ?? decodeContext)) / Math.max(1, dcp);
    const lkv =
      phase === "P"
        ? (opBatch * Math.min(input.prefix + input.prompt, prefillContext)) / Math.max(1, dcp)
        : (opBatch * Math.min(input.kvLen, decodeContext)) / Math.max(1, dcp);
    const attention = attentionCost(ctx, {
      id: nextId(layerIndex, "attention"),
      A: aTotal,
      Lq: tokens,
      Lkv: lkv,
      Hq: localQ,
      Hkv: localKv,
      dq,
      dv,
      batch: opBatch,
      ...(model.attention === "MLA" && model.mla
        ? { mlaDkv: model.mla.kvLoraRank + model.mla.ropeDim }
        : {}),
      sourceIds: ["attention"],
    });
    add(attention);

    if (model.qGate && !isLinear) {
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "attn_gate"),
          elements: tokens * localQ * dv,
          instructions: 3,
          readBytes: 2 * tokens * localQ * dv * acts,
          writeBytes: tokens * localQ * dv * acts,
          kind: "attn_gate",
          formulaId: "vector.attn_gate.v1",
          sourceIds: ["attn_gate"],
          assumptions: ["attention 输出乘 sigmoid(Q gate)；gate 分支随 Q 投影一起产生"],
        }),
      );
    }

    const kvWriteElements =
      model.attention === "MLA" && model.mla
        ? (opBatch * (phase === "P" ? localQueries : 1) * (model.mla.kvLoraRank + model.mla.ropeDim)) /
          Math.max(1, dcp)
        : (opBatch *
            (phase === "P" ? localQueries : 1) *
            localKv *
            (dq + dv)) /
          Math.max(1, dcp);
    add(
      vectorCost(ctx, {
        id: nextId(layerIndex, "kv_write"),
        elements: kvWriteElements,
        instructions: 1,
        readBytes: 0,
        writeBytes: storageBytes(kvWriteElements, placement.precision.kv.storage),
        kind: "kv_write",
        formulaId: "vector.kvwrite.v1",
        sourceIds: ["kv_write"],
        assumptions: ["KV 写入按实际分片长度；共享前缀按物理块引用计数在聚合层处理"],
      }),
    );

    if (dcp > 1) {
      const bytes = tokens * localQ * dv * acts;
      const op = commCost(ctx, {
        id: nextId(layerIndex, "dcp_merge"),
        algorithm: "allreduce",
        members: dcpGroup.members,
        bytes,
        kind: "dcp_merge",
        sourceIds: ["attention"],
      });
      add(op);
    }
    if (phase === "P" && pcp > 1) {
      const pcpDim =
        model.attention === "MLA" && model.mla
          ? model.mla.kvLoraRank + model.mla.ropeDim
          : localKv * (dq + dv);
      // Ring allgather formula expects the total gathered buffer, not the local
      // shard: every rank contributes localQueries and receives pcp×localQueries.
      const bytes = storageBytes(
        (opBatch * localQueries * pcp * pcpDim) / Math.max(1, dcp),
        placement.precision.kv.storage,
      );
      add(
        commCost(ctx, {
          id: nextId(layerIndex, "pcp_exchange"),
          algorithm: "allgather",
          members: pcpGroup.members,
          bytes,
          kind: "pcp_exchange",
          sourceIds: ["attention"],
        }),
      );
    }

    }

    add(
      gemmCost(ctx, {
        id: nextId(layerIndex, "o_proj"),
        M: tokens,
        N: model.hidden,
        K: attentionOutDim,
        kind: "o_proj",
        sourceIds: ["o_proj"],
        ...(isLinear ? { weight: placement.precision.linear } : {}),
      }),
    );
    add(
      commCost(ctx, {
        id: nextId(layerIndex, "tp_allreduce_1"),
        algorithm: "allreduce",
        members: tpGroup.members,
        bytes: tokens * model.hidden * acts,
        kind: "tp_allreduce_1",
        sourceIds: ["o_proj"],
      }),
    );
    if (hasHyper) {
      emitHyperConnection(layerIndex, "mlp", true);
    } else {
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "residual_1"),
          elements: tokens * model.hidden,
          instructions: 1,
          readBytes: 2 * tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "residual",
          formulaId: "vector.residual.v1",
          sourceIds: ["residual_1"],
        }),
      );
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "norm2"),
          elements: tokens * model.hidden,
          instructions: 4,
          readBytes: tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "norm",
          formulaId: "vector.rmsnorm.v1",
          sourceIds: ["norm2"],
        }),
      );
    }

    emitMlp(layerIndex, layerKind);

    if (!hasHyper) {
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "residual_2"),
          elements: tokens * model.hidden,
          instructions: 1,
          readBytes: 2 * tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "residual",
          formulaId: "vector.residual.v1",
          sourceIds: ["residual_2"],
        }),
      );
    }

    const qkvOp = firstGemmOps[0];
    if (qkvOp && norm1) {
      const elements = tokens * model.hidden;
      const savedHbmBytes = 2 * elements * acts;
      const savedL2Bytes = 2 * elements * acts;
      const savedHbmS = savedHbmBytes / Math.max(1, placement.device.hbmBw * rates.hbm);
      const savedL2S = savedL2Bytes / Math.max(1, placement.device.l2Bw * rates.l2);
      const upper = (norm1.durationS + qkvOp.durationS) * 0.8;
      const savedS = Math.min(placement.device.launchS + savedHbmS + savedL2S, upper);
      savings.push({
        id: `${phase}/S${stage}/L${pad2(layerIndex)}/fuse_norm_qkv`,
        sourceIds: [norm1.id, qkvOp.id],
        savedLaunchS: placement.device.launchS,
        savedHbmBytes,
        savedL2Bytes,
        savedS,
        note: "norm1+首个 QKV/投影 GEMM 融合：仅省一次启动与激活往返；FLOPs 不变",
      });
    }
  }

  if (stage === input.maxStage) {
    if (hasHyper) emitHyperConnection(model.numLayers, "mixer", false);
    const includeMtp = placement.scene.runtime.includeMtp !== false;
    if (
      phase === "D" &&
      includeMtp &&
      model.architecture === "deepseek-v41" &&
      model.dspark
    ) {
      emitV41DSpark();
    }
    if (
      phase === "D" &&
      includeMtp &&
      model.architecture !== "deepseek-v41" &&
      model.attention !== "MLA" &&
      (model.mtpLayers ?? 0) > 0
    ) {
      for (let mtp = 0; mtp < (model.mtpLayers ?? 0); mtp++) {
        emitMtpLayer(model.numLayers + mtp);
      }
    }
    if (!hasHyper) {
      add(
        vectorCost(makeCtx(-2), {
          id: nextId(-2, "final_norm"),
          elements: tokens * model.hidden,
          instructions: 4,
          readBytes: tokens * model.hidden * acts,
          writeBytes: tokens * model.hidden * acts,
          kind: "norm",
          formulaId: "vector.rmsnorm.v1",
          sourceIds: ["final_norm"],
        }),
      );
    }
    add(
      gemmCost(makeCtx(-2), {
        id: nextId(-2, "lm_head"),
        M: tokens,
        N: localVocab,
        K: model.hidden,
        kind: "lm_head",
        sourceIds: ["lm_head"],
        assumptions: [model.tieEmbedding ? "输入输出权重共享，容量只计一次" : "LM Head 独立权重"],
      }),
    );
    if (p.tp > 1) {
      add(
        commCost(makeCtx(-2), {
          id: nextId(-2, "lm_head_allgather"),
          algorithm: "allgather",
          members: tpGroup.members,
          bytes: opBatch * localVocab * acts,
          kind: "lm_head_allgather",
          sourceIds: ["lm_head"],
        }),
      );
    }
    add(
      vectorCost(makeCtx(-2), {
        id: nextId(-2, "sampler"),
        elements: opBatch * model.vocab,
        instructions: 5,
        readBytes: opBatch * model.vocab * acts,
        writeBytes: opBatch * 8,
        kind: "sampler",
        formulaId: "vector.sampler.v1",
        sourceIds: ["sampler"],
      }),
    );
  }

  let boundary: OpCost | null = null;
  if (stage < input.maxStage) {
    const members = [
      rankOf(p, { tp: 0, pp: stage, dp: 0, cp: 0 }),
      rankOf(p, { tp: 0, pp: stage + 1, dp: 0, cp: 0 }),
    ];
    boundary = commCost(makeCtx(-1), {
      id: `${phase}/S${stage}/pp_sendrecv/0/r0`,
      algorithm: "sendrecv",
      members,
      bytes: tokens * model.hidden * acts,
      kind: "pp_sendrecv",
      sourceIds: ["pp_boundary"],
    });
    maxWire = Math.max(maxWire, boundary.wireBytes);
  }

  const savingsTotal = savings.reduce((sum, item) => sum + item.savedS, 0);
  const stageS =
    ops.reduce((sum, op) => sum + op.durationS, 0) +
    (boundary?.durationS ?? 0) -
    savingsTotal;
  return { ops, savings, boundary, maxWire, stageS: Math.max(0, stageS) };
}
