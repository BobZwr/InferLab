import { createRouter, createWebHashHistory } from "vue-router";
import OverviewView from "./views/OverviewView.vue";
import StructureView from "./views/StructureView.vue";
import OperatorsView from "./views/OperatorsView.vue";
import ParallelView from "./views/ParallelView.vue";
import PdView from "./views/PdView.vue";
import BenchView from "./views/BenchView.vue";
import TraceView from "./views/TraceView.vue";
import SensitivityView from "./views/SensitivityView.vue";
import EndToEndView from "./views/EndToEndView.vue";
import AssetsView from "./views/AssetsView.vue";

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: "/", redirect: "/overview" },
    { path: "/overview", component: OverviewView, meta: { title: "总览与帕累托" } },
    { path: "/structure", component: StructureView, meta: { title: "模型结构" } },
    { path: "/operators", component: OperatorsView, meta: { title: "算子分析" } },
    { path: "/parallel", component: ParallelView, meta: { title: "并行策略" } },
    { path: "/pd", component: PdView, meta: { title: "PD 分离" } },
    { path: "/bench", component: BenchView, meta: { title: "实测对比" } },
    { path: "/trace", component: TraceView, meta: { title: "真实数据集" } },
    { path: "/sensitivity", component: SensitivityView, meta: { title: "敏感性扫描" } },
    { path: "/endtoend", component: EndToEndView, meta: { title: "端到端 SLO" } },
    { path: "/assets", component: AssetsView, meta: { title: "资产管理" } },
  ],
});

export default router;
