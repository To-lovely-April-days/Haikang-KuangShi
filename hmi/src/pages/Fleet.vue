<script setup lang="ts">
// 盒子管理（只在总控上出现）：12 个盒子的地址、所在层、在线状态；把某个盒子上训练好的模型部署到一层。
import { computed, onBeforeUnmount, reactive, ref, watch } from "vue";
import { useRouter } from "vue-router";
import { REASON_TEXT, get, post, put } from "../api";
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
// 地址输入框用自己的草稿：状态每 3 秒刷新一次会重画表格，直接绑名单里的值的话，正在输入的内容会被刷掉。
// 正在输入的那一格不跟着名单变，其它格子跟着名单走。
const hostDraft = reactive<Record<number, string>>({});
const editing = ref(0);
watch(
  boxes,
  (list) => {
    for (const b of list) if (b.id !== editing.value) hostDraft[b.id] = b.host ?? "";
  },
  { immediate: true },
);
function onHostBlur(box: any) {
  editing.value = 0;
  onHost(box);
}
function onHost(box: any) {
  const host = (hostDraft[box.id] ?? "").trim();
  hostDraft[box.id] = host;
  if (host === (box.host ?? "") || saving.value === box.id) return;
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
const router = useRouter();
const openBox = (box: any) => router.push(`/box/${box.id}`);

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

// ---- 右侧三个分页：运行 / 模型 / 设置 ----
const tab = ref<"run" | "model" | "copy">("run");
const TABS = [
  { key: "run", label: "运行" },
  { key: "model", label: "模型" },
  { key: "copy", label: "设置" },
] as const;
type Scope = "all" | "upper" | "lower";
const SCOPE_TEXT: Record<Scope, string> = { all: "全部", upper: "上层", lower: "下层" };
const scopeCount = (s: Scope) => (s === "all" ? usable.value.filter((b) => b.layer !== "none").length : layerCount(s));
/** 盒子返回的"不能运行的原因"换成操作员看得懂的话。 */
const resultText = (b: any) => {
  const known = (b.reasons ?? []).map((r: string) => REASON_TEXT[r]).filter(Boolean);
  return known.length ? known.join("；") : b.message;
};

// ---- 一键启停 + 计数汇总 ----
const runScope = ref<Scope>("all");
const runBusy = ref("");
const runResult = ref<any | null>(null);
const ACTION_TEXT: Record<string, string> = { start: "运行", pause: "暂停", stop: "停止" };
async function runAll(action: "start" | "pause" | "stop") {
  if (runBusy.value || !scopeCount(runScope.value)) return;
  const who = `${SCOPE_TEXT[runScope.value]} ${scopeCount(runScope.value)} 个盒子`;
  if (action !== "pause" && !(await confirm(`一起${ACTION_TEXT[action]}`, `让${who}一起${ACTION_TEXT[action]}吗？`, { okText: ACTION_TEXT[action] }))) return;
  runBusy.value = action;
  const r = await run(() => post("/fleet/run", { action, layer: runScope.value }));
  runBusy.value = "";
  if (!r) return;
  runResult.value = r;
  toast(r.failed ? `${ACTION_TEXT[action]}：${r.ok} 个成功，${r.failed} 个没成功` : `${who}已${ACTION_TEXT[action]}`, r.failed ? "warn" : "ok", 5000);
  refreshFleetStatus(true).catch(() => {});
}
const layerStats = computed(() =>
  (["upper", "lower"] as const).map((key) => {
    const ids = new Set(usable.value.filter((b) => b.layer === key).map((b) => b.id));
    const rows = S.fleetStatus.filter((s) => ids.has(s.id) && s.online);
    const sum = (k: string) => rows.reduce((a, s) => a + (s.stats?.[k] ?? 0), 0);
    return {
      key,
      label: LAYER_TEXT[key],
      boxes: ids.size,
      running: rows.filter((s) => s.run_state === "running").length,
      particles: sum("particles_per_min"),
      blown: sum("blown_per_min"),
      total: sum("particles_total"),
      blownTotal: sum("blown_total"),
    };
  }),
);

// ---- 按层复制设置 ----
const copySource = ref<number | null>(null);
const copyBlow = ref(true);
const copyCamera = ref(false);
const copyLayer = ref<"upper" | "lower">("upper");
const copyBusy = ref(false);
const copyResult = ref<any | null>(null);
watch(copySource, (id) => {
  const b = boxes.value.find((x) => x.id === id);
  if (b && (b.layer === "upper" || b.layer === "lower")) copyLayer.value = b.layer;
});
const copyTargets = computed(() => usable.value.filter((b) => b.layer === copyLayer.value && b.id !== copySource.value).length);
const canCopy = computed(() => !copyBusy.value && copySource.value != null && (copyBlow.value || copyCamera.value) && copyTargets.value > 0);
const copyHint = computed(() => {
  if (copySource.value == null) return "选一个已经调好的盒子，把它的设置复制给同一层的其它盒子。";
  if (!copyBlow.value && !copyCamera.value) return "至少勾一项。";
  if (!copyTargets.value) return `${LAYER_TEXT[copyLayer.value]}除了它没有别的盒子。`;
  return `会改${LAYER_TEXT[copyLayer.value]}的另外 ${copyTargets.value} 个盒子。喷阀标定、吹气延时、白平衡不会动。`;
});
async function copySettings() {
  if (!canCopy.value) return;
  const items = [copyBlow.value && "blow", copyCamera.value && "camera"].filter(Boolean) as string[];
  const names = [copyBlow.value && "吹气设置", copyCamera.value && "相机曝光、行频和增益"].filter(Boolean).join("、");
  const text = `把 ${copySource.value} 号盒子的${names}复制到${LAYER_TEXT[copyLayer.value]}的另外 ${copyTargets.value} 个盒子吗？\n这些盒子上原来的这几项设置会被覆盖。`;
  if (!(await confirm("复制设置", text, { okText: "复制" }))) return;
  copyBusy.value = true;
  const r = await run(() => post("/fleet/copy", { source_box: copySource.value, items, layer: copyLayer.value }));
  copyBusy.value = false;
  if (!r) return;
  copyResult.value = r;
  toast(r.failed ? `复制结束：${r.ok} 个成功，${r.failed} 个失败` : "已复制到全部盒子", r.failed ? "warn" : "ok", 5000);
}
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
              <input class="textin fleet-ip" v-model="hostDraft[b.id]" :aria-label="`${b.id} 号盒子 IP 地址`" placeholder="未填" inputmode="decimal" autocomplete="off" spellcheck="false" :disabled="saving === b.id" @focus="editing = b.id" @blur="onHostBlur(b)" @keyup.enter="($event.target as HTMLInputElement).blur()" />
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
      <p class="hint" style="margin: auto 0 0; font-size: 12px">这里填的是“到哪里找这个盒子”，不会改盒子自己的地址。喷阀标定、吹气延时点“打开”进那个盒子自己的界面里设。</p>
    </section>

    <section class="panel" style="display: flex; flex-direction: column; gap: 12px; min-height: 0">
      <div class="tabs" role="tablist" style="flex-wrap: nowrap">
        <button v-for="t in TABS" :key="t.key" class="tab fleet-tab" :class="{ on: tab === t.key }" role="tab" :aria-selected="tab === t.key" @click="tab = t.key">{{ t.label }}</button>
      </div>

      <template v-if="tab === 'run'">
        <div class="fleet-f">
          对哪些盒子
          <div style="display: flex; gap: 6px">
            <button v-for="s in (['all', 'upper', 'lower'] as const)" :key="s" class="btn fleet-scope" :class="{ ghost: runScope !== s }" :aria-pressed="runScope === s" :disabled="!!runBusy" @click="runScope = s">{{ SCOPE_TEXT[s] }}（{{ scopeCount(s) }}）</button>
          </div>
        </div>
        <div style="display: flex; gap: 6px">
          <button class="btn" style="flex: 1" :disabled="!!runBusy || !scopeCount(runScope)" @click="runAll('start')">运行</button>
          <button class="btn ghost" style="flex: 1" :disabled="!!runBusy || !scopeCount(runScope)" @click="runAll('pause')">暂停</button>
          <button class="btn ghost" style="flex: 1" :disabled="!!runBusy || !scopeCount(runScope)" @click="runAll('stop')">停止</button>
        </div>
        <table class="tbl fleet-stat">
          <thead><tr><th></th><th>运行中</th><th>颗粒/分</th><th>吹出/分</th></tr></thead>
          <tbody>
            <tr v-for="l in layerStats" :key="l.key" :title="`累计颗粒 ${l.total}，累计吹出 ${l.blownTotal}`">
              <td style="font-weight: 700">{{ l.label }}</td><td>{{ l.running }} / {{ l.boxes }}</td><td>{{ l.particles }}</td><td>{{ l.blown }}</td>
            </tr>
          </tbody>
        </table>
        <div v-if="runResult" class="fleet-res">
          <div class="hint" style="font-size: 13px">上一次“{{ ACTION_TEXT[runResult.action] }}”的结果</div>
          <div v-for="b in runResult.boxes" :key="b.id" class="fleet-res-row">
            <span>{{ b.id }} 号</span><span :class="b.ok ? 'fleet-ok' : 'fleet-bad'">{{ b.ok ? "完成" : resultText(b) }}</span>
          </div>
        </div>
        <p v-else class="hint" style="margin: 0; font-size: 13px">各盒子各自判断能不能运行；不能运行的会在这里说明原因。</p>
      </template>

      <template v-else-if="tab === 'model'">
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
      </template>

      <template v-else>
        <label class="fleet-f">
          以哪个盒子为准
          <select v-model="copySource" class="sel" :disabled="copyBusy">
            <option :value="null" disabled>请选择</option>
            <option v-for="b in usable" :key="b.id" :value="b.id">{{ b.id }} 号盒子（{{ LAYER_TEXT[b.layer] }}）</option>
          </select>
        </label>
        <div class="fleet-f">
          复制哪些设置
          <label class="fleet-ck"><input v-model="copyBlow" type="checkbox" class="check" :disabled="copyBusy" /> 吹气设置（吹哪几类、置信度、粒度）</label>
          <label class="fleet-ck"><input v-model="copyCamera" type="checkbox" class="check" :disabled="copyBusy" /> 相机曝光、行频和增益</label>
        </div>
        <div class="fleet-f">
          复制到
          <div style="display: flex; gap: 8px">
            <button class="btn" style="flex: 1" :class="{ ghost: copyLayer !== 'upper' }" :aria-pressed="copyLayer === 'upper'" :disabled="copyBusy" @click="copyLayer = 'upper'">上层</button>
            <button class="btn" style="flex: 1" :class="{ ghost: copyLayer !== 'lower' }" :aria-pressed="copyLayer === 'lower'" :disabled="copyBusy" @click="copyLayer = 'lower'">下层</button>
          </div>
        </div>
        <p class="hint" style="margin: 0; font-size: 13px">{{ copyHint }}</p>
        <button class="btn" :disabled="!canCopy" @click="copySettings">{{ copyBusy ? "正在复制…" : "复制" }}</button>
        <div v-if="copyResult" class="fleet-res">
          <div class="hint" style="font-size: 13px">上一次复制：以 {{ copyResult.source_box }} 号盒子为准</div>
          <div v-for="b in copyResult.boxes" :key="b.id">
            <div class="fleet-res-row"><span>{{ b.id }} 号</span><span :class="b.ok ? 'fleet-ok' : 'fleet-bad'">{{ b.message }}</span></div>
            <div v-for="(w, i) in b.warnings" :key="i" style="font-size: 13px; color: #6b4200">{{ w }}</div>
          </div>
        </div>
      </template>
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
.fleet-tab {
  flex: 1;
  min-width: 0;
}
.fleet-scope {
  flex: 1;
  min-width: 0;
  padding: 0 4px;
  font-size: 14px;
}
.fleet-stat td,
.fleet-stat th {
  height: 34px;
  padding: 0 6px;
  font-size: 14px;
}
.fleet-res {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-height: 0;
  overflow: auto;
  border-top: 1px solid #e1e4e8;
  padding-top: 8px;
}
.fleet-res-row {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  font-size: 13px;
}
.fleet-res-row > span:first-child {
  white-space: nowrap;
}
.fleet-res-row > span:last-child {
  text-align: right;
}
.fleet-ok {
  color: #14532d;
  font-weight: 600;
}
.fleet-bad {
  color: #8c1d14;
  font-weight: 600;
}
.fleet-ck {
  display: flex;
  align-items: center;
  gap: 8px;
  min-height: 36px;
  font-size: 14px;
  color: #1f2329;
}
.fleet-f {
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 13px;
  color: #394150;
}
</style>
