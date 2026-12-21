<script setup lang="ts">
// 盒子管理（只在总控上出现）：12 个盒子的地址、所在层、在线状态；把某个盒子上训练好的模型部署到一层。
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { get, post, put } from "../api";
import { S, jobDone, refreshFleet, refreshFleetStatus } from "../store";
import { confirm, run, toast } from "../ui";

const LAYERS = [
  { key: "upper", label: "上层" },
  { key: "lower", label: "下层" },
  { key: "none", label: "未用" },
];
const LAYER_TEXT: Record<string, string> = { upper: "上层", lower: "下层", none: "未用" };
const RUN_TEXT: Record<string, string> = { running: "运行中", paused: "已暂停", stopped: "已停止", sampling: "采样中", fault: "故障" };

const boxes = computed<any[]>(() => S.fleet?.boxes ?? []);
const statusOf = computed(() => {
  const m: Record<number, any> = {};
  for (const s of S.fleetStatus) m[s.id] = s;
  return m;
});

// ---- 名单：地址、所在层 ----
const saving = ref(0);
async function saveBox(box: any, patch: Record<string, any>, okText: string) {
  saving.value = box.id;
  const r = await run(() => put(`/fleet/boxes/${box.id}`, patch), okText);
  saving.value = 0;
  // 失败时也重新读一遍，把输入框里没存上的内容换回实际值
  await refreshFleet().catch(() => {});
  if (r) refreshFleetStatus(true).catch(() => {});
}
function onHost(box: any, ev: Event) {
  const input = ev.target as HTMLInputElement;
  const host = input.value.trim();
  if (host === box.host) return;
  saveBox(box, host ? { host } : { host: "", layer: "none" }, host ? `${box.id} 号盒子地址已保存` : `${box.id} 号盒子已清空`);
}
function setLayer(box: any, layer: string) {
  if (box.layer === layer) return;
  saveBox(box, { layer }, `${box.id} 号盒子设为${LAYER_TEXT[layer]}`);
}
function chip(box: any) {
  const s = statusOf.value[box.id];
  if (!box.host) return { cls: "idle", text: "未填地址" };
  if (!s) return { cls: "idle", text: "查询中" };
  if (!s.online) return { cls: "bad", text: "离线" };
  if (s.faults?.length || s.run_state === "fault") return { cls: "bad", text: "在线 · 故障" };
  return { cls: s.run_state === "running" ? "ok" : "info", text: "在线 · " + (RUN_TEXT[s.run_state] ?? s.run_state ?? "") };
}
const modelText = (box: any) => {
  const m = statusOf.value[box.id]?.model;
  return m ? m.name || `模型 ${m.id}` : "—";
};
const openBox = (box: any) => window.open(box.url, "_blank", "noopener");

// ---- 按层部署 ----
const usable = computed(() => boxes.value.filter((b) => b.host));
const sourceId = ref<number | null>(null);
const sourceModels = ref<any[]>([]);
const modelId = ref<number | null>(null);
const layer = ref<"upper" | "lower">("upper");
const loadingModels = ref(false);
const layerCount = (key: string) => usable.value.filter((b) => b.layer === key).length;

watch(sourceId, async (id) => {
  sourceModels.value = [];
  modelId.value = null;
  if (id == null) return;
  loadingModels.value = true;
  const list = await run(() => get(`/fleet/boxes/${id}/models`));
  loadingModels.value = false;
  if (sourceId.value !== id || !list) return;
  sourceModels.value = list;
  modelId.value = list.find((m: any) => m.deployed && m.trained_at)?.id ?? list.find((m: any) => m.trained_at)?.id ?? null;
});

const jobId = ref("");
const job = computed(() => (jobId.value ? S.jobs[jobId.value] : null));
const progress = ref<any | null>(null);
let pollTimer: number | undefined;
async function pollProgress() {
  progress.value = await get("/fleet/deploy").catch(() => progress.value);
}
pollProgress();
watch(job, (j) => {
  if (!j) return;
  if (jobDone(j)) {
    clearInterval(pollTimer);
    pollProgress();
    refreshFleetStatus(true).catch(() => {});
    if (j.status === "succeeded") {
      const failed = j.result?.failed ?? 0;
      toast(failed ? `部署结束：${j.result?.ok ?? 0} 个成功，${failed} 个失败` : "全部部署成功", failed ? "warn" : "ok", 6000);
    } else {
      toast("部署失败：" + (j.message || j.status), "bad", 8000);
    }
    jobId.value = "";
  }
});
onBeforeUnmount(() => clearInterval(pollTimer));

const pickedModel = computed(() => sourceModels.value.find((m) => m.id === modelId.value) ?? null);
const canDeploy = computed(() => !jobId.value && sourceId.value != null && !!pickedModel.value?.trained_at && layerCount(layer.value) > 0);
const deployHint = computed(() => {
  if (!usable.value.length) return "先在左边填上盒子的地址。";
  if (sourceId.value == null) return "选模型在哪个盒子上。";
  if (loadingModels.value) return "正在读取这个盒子上的模型…";
  if (!sourceModels.value.some((m) => m.trained_at)) return "这个盒子上还没有训练好的模型。";
  if (!layerCount(layer.value)) return `${LAYER_TEXT[layer.value]}还没有盒子，先在左边设置所在层。`;
  return `会部署到${LAYER_TEXT[layer.value]}的 ${layerCount(layer.value)} 个盒子。各盒子同编号的训练结果会被换掉，样本保留。`;
});
async function deploy() {
  const m = pickedModel.value;
  if (!m || !canDeploy.value) return;
  const n = layerCount(layer.value);
  const text = `把 ${sourceId.value} 号盒子上的“${m.name}”部署到${LAYER_TEXT[layer.value]}的 ${n} 个盒子吗？\n各盒子上 ${m.id} 号模型的训练结果会被换掉，并立即改用它；样本保留。`;
  if (!(await confirm("按层部署", text, { okText: "部署" }))) return;
  const r = await run(() => post("/fleet/deploy", { source_box: sourceId.value, model_id: m.id, layer: layer.value }));
  if (!r) return;
  jobId.value = r.job_id;
  clearInterval(pollTimer);
  pollTimer = window.setInterval(pollProgress, 1000);
  pollProgress();
}
const stageChip = (b: any) => (b.ok === true ? "ok" : b.ok === false ? "bad" : "info");
</script>

<template>
  <main class="main" style="display: grid; grid-template-columns: minmax(0, 1fr) 280px; gap: 14px">
    <section class="panel" style="display: flex; flex-direction: column; min-height: 0; padding-top: 12px; padding-bottom: 6px">
      <h2 class="ptitle">盒子管理 <span class="hint">填上每个盒子在交换机上的地址，再选它在上层还是下层</span></h2>
      <table class="tbl fleet-tbl">
        <thead>
          <tr>
            <th style="width: 50px">盒子</th>
            <th style="width: 146px">IP 地址</th>
            <th style="width: 160px">所在层</th>
            <th style="width: 66px">正面相机</th>
            <th style="width: 104px">背面相机</th>
            <th style="width: 124px">状态</th>
            <th>当前模型</th>
            <th style="width: 58px"></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="b in boxes" :key="b.id">
            <td style="font-weight: 700">{{ b.id }} 号</td>
            <td>
              <input class="textin fleet-ip" :value="b.host" :aria-label="`${b.id} 号盒子 IP 地址`" placeholder="未填" inputmode="decimal" autocomplete="off" spellcheck="false" :disabled="saving === b.id" @change="onHost(b, $event)" @keyup.enter="($event.target as HTMLInputElement).blur()" />
            </td>
            <td>
              <div style="display: flex; gap: 4px">
                <button v-for="l in LAYERS" :key="l.key" class="btn sm fleet-layer" :class="{ ghost: b.layer !== l.key }" :aria-pressed="b.layer === l.key" :disabled="!b.host || saving === b.id" @click="setLayer(b, l.key)">{{ l.label }}</button>
              </div>
            </td>
            <td>相机 {{ b.front_camera }}</td>
            <td style="color: #6b7280; font-size: 13px; white-space: nowrap" title="一个盒子带正反两台相机的功能还没有开放">相机 {{ b.back_camera }} 未启用</td>
            <td><span class="chip" :class="chip(b).cls" :title="statusOf[b.id]?.error ?? ''">{{ chip(b).text }}</span></td>
            <td style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap" :title="modelText(b)">{{ modelText(b) }}</td>
            <td><button class="btn sm ghost fleet-layer" :disabled="!statusOf[b.id]?.online" @click="openBox(b)">打开</button></td>
          </tr>
        </tbody>
      </table>
      <p class="hint" style="margin: auto 0 0; font-size: 12px">这里填的是“到哪里找这个盒子”，不会改盒子自己的地址。喷阀标定、吹气延时点“打开”到那个盒子自己的界面里设。</p>
    </section>

    <section class="panel" style="display: flex; flex-direction: column; gap: 12px; min-height: 0">
      <h2 class="ptitle">按层部署模型</h2>
      <label class="fleet-f">
        模型在哪个盒子上
        <select v-model="sourceId" class="sel" :disabled="!!jobId">
          <option :value="null" disabled>请选择</option>
          <option v-for="b in usable" :key="b.id" :value="b.id">{{ b.id }} 号盒子（{{ LAYER_TEXT[b.layer] }}）</option>
        </select>
      </label>
      <label class="fleet-f">
        模型
        <select v-model="modelId" class="sel" :disabled="!!jobId || !sourceModels.length">
          <option :value="null" disabled>{{ sourceModels.length ? "请选择" : "—" }}</option>
          <option v-for="m in sourceModels" :key="m.id" :value="m.id" :disabled="!m.trained_at">{{ m.id }}　{{ m.name }}{{ m.trained_at ? (m.deployed ? "（使用中）" : "") : "（未训练）" }}</option>
        </select>
      </label>
      <div class="fleet-f">
        部署到
        <div style="display: flex; gap: 8px">
          <button class="btn" style="flex: 1" :class="{ ghost: layer !== 'upper' }" :aria-pressed="layer === 'upper'" :disabled="!!jobId" @click="layer = 'upper'">上层（{{ layerCount("upper") }}）</button>
          <button class="btn" style="flex: 1" :class="{ ghost: layer !== 'lower' }" :aria-pressed="layer === 'lower'" :disabled="!!jobId" @click="layer = 'lower'">下层（{{ layerCount("lower") }}）</button>
        </div>
      </div>
      <p class="hint" style="margin: 0; font-size: 13px">{{ deployHint }}</p>
      <button class="btn" :disabled="!canDeploy" @click="deploy">{{ jobId ? "正在部署…" : "部署" }}</button>

      <div v-if="job" style="display: flex; flex-direction: column; gap: 6px">
        <div style="display: flex; justify-content: space-between; font-size: 13px"><span>{{ job.stage }}</span><span>{{ Math.round((job.progress ?? 0) * 100) }}%</span></div>
        <div class="bar"><i :style="{ width: Math.round((job.progress ?? 0) * 100) + '%' }"></i></div>
      </div>
      <div v-if="progress" style="display: flex; flex-direction: column; gap: 4px; min-height: 0; overflow: auto; border-top: 1px solid #e1e4e8; padding-top: 8px">
        <div class="hint" style="font-size: 13px">{{ progress.finished_at ? "上一次部署" : "本次部署" }}：{{ progress.source_box }} 号盒子的 {{ progress.model_id }} 号模型</div>
        <div v-for="b in progress.boxes" :key="b.id" style="font-size: 13px">
          <div style="display: flex; justify-content: space-between; gap: 8px">
            <span>{{ b.id }} 号盒子</span><span class="chip" :class="stageChip(b)" style="font-size: 13px">{{ b.message }}</span>
          </div>
          <div v-for="(w, i) in b.warnings" :key="i" style="color: #6b4200">{{ w }}</div>
        </div>
      </div>
    </section>
  </main>
</template>

<style scoped>
.fleet-tbl {
  table-layout: fixed;
}
.fleet-tbl td {
  height: 41px;
  padding: 0 6px;
  font-size: 14px;
}
.fleet-tbl th {
  padding: 4px 6px;
  white-space: nowrap;
}
.fleet-ip {
  width: 134px;
  height: 34px;
  padding: 0 8px;
  font-size: 15px;
}
.fleet-layer {
  min-width: 0;
  height: 34px;
  min-height: 34px;
  padding: 0 9px;
  font-size: 14px;
}
.fleet-f {
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 13px;
  color: #394150;
}
</style>
