import type {
  EfficiencyProfile,
  FusionSaving,
  OpCost,
  Phase,
} from "../../schema/types";
import type { CompiledModel } from "./types";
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

  for (const layerIndex of input.stageLayers) {
    const layerKind = compiled.layers[layerIndex]?.kind ?? "dense";
    const ctx = makeCtx(layerIndex);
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
    const norm1 = vectorCost(ctx, {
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

    const linearCfg = model.linearAttention;
    const isLinear = attentionKindAt(model, layerIndex) === "linear" && linearCfg !== undefined;
    const localLinearKeyHeads = linearCfg ? Math.ceil(linearCfg.numKeyHeads / p.tp) : 0;
    const localLinearValueHeads = linearCfg ? Math.ceil(linearCfg.numValueHeads / p.tp) : 0;
    const linearQkvWidth = linearCfg
      ? 2 * localLinearKeyHeads * linearCfg.keyHeadDim +
        localLinearValueHeads * linearCfg.valueHeadDim
      : 0;
    const attentionOutDim = isLinear
      ? localLinearValueHeads * (linearCfg?.valueHeadDim ?? 0)
      : localQ * dq;

    const firstGemmOps: OpCost[] = [];
    if (isLinear && linearCfg) {
      const linearQkv = gemmCost(ctx, {
        id: nextId(layerIndex, "linear_qkv"),
        M: tokens,
        N: linearQkvWidth,
        K: model.hidden,
        kind: "linear_qkv",
        sourceIds: ["q", "k", "v"],
        weight: placement.precision.linear,
        assumptions: ["Qwen4 linear attention QKV projection; heads split by TP"],
      });
      add(linearQkv);
      firstGemmOps.push(linearQkv);
      add(
        vectorCost(ctx, {
          id: nextId(layerIndex, "linear_attention"),
          elements: tokens * linearQkvWidth,
          instructions: 6,
          readBytes: tokens * linearQkvWidth * acts,
          writeBytes: tokens * linearQkvWidth * acts,
          kind: "linear_attention",
          formulaId: "vector.linear_attention.v1",
          sourceIds: ["linear_attention"],
          assumptions: [
            "linear attention conv/gate/scan/state-update 代理",
            "线性状态常驻，未按每 token 往返 HBM 计费",
          ],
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

    const pPerReq = effectivePairs(
      localQueries,
      input.prefix + cpIndex * localQueries,
      window,
    );
    const aTotal =
      phase === "P"
        ? (opBatch * pPerReq) / Math.max(1, dcp)
        : (opBatch * Math.min(input.kvLen, window ?? input.kvLen)) / Math.max(1, dcp);
    const lkv =
      phase === "P"
        ? (opBatch * (input.prefix + input.prompt)) / Math.max(1, dcp)
        : (opBatch * input.kvLen) / Math.max(1, dcp);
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

    const qkvOp = firstGemmOps[0];
    if (qkvOp) {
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
