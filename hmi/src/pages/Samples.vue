<script setup lang="ts">
// 图像页：选方案 → 选类别 → 连续采集 → 看图挑图 → 训练。方案管理（新建 / 备份 / 删除）也在这里。
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { del, get, post, sid } from "../api";
import { S, captureJob, checkJob, deployedId, jobDone, onEvent, refreshModels, runState, trainJob } from "../store";
import { confirm, run, toast } from "../ui";
import CaptureSettingsDialog from "../components/CaptureSettingsDialog.vue";
import CheckDialog from "../components/CheckDialog.vue";
import TrainDialog from "../components/TrainDialog.vue";

const PAGE = 24;

const modelId = ref<number>(deployedId.value ?? S.models.find((m) => m.created_at)?.id ?? 1);
const model = computed(() => S.models.find((m) => m.id === modelId.value) ?? null);
const created = computed(() => !!model.value?.created_at);
const cls = ref<string>("");
const cameraId = ref<number>(S.cameras[0]?.id ?? 1);

function pickDefaultClass() {
  const withSamples = model.value?.classes?.find((c: any) => c.sample_count > 0)?.name;
  if (!cls.value || !S.classNames.includes(cls.value)) cls.value = withSamples ?? S.classNames[0] ?? "";
}
pickDefaultClass();
const clsInfo = computed(() => model.value?.classes?.find((c: any) => c.name === cls.value) ?? null);

function modelTag(m: any) {
  if (!m.created_at) return "";
  if (m.id === deployedId.value) return "使用中";
  return m.trained_at ? "已训练" : "未训练";
}

// ---- 样本列表 ----
const items = ref<any[]>([]);
const total = ref(0);
const page = ref(0);
const selected = ref<any | null>(null);
const pages = computed(() => Math.max(1, Math.ceil(total.value / PAGE)));
let loadSeq = 0;

async function load(keepSelection = false) {
  if (!created.value || !cls.value) {
    items.value = [];
    total.value = 0;
    selected.value = null;
    return;
  }
  const seq = ++loadSeq;
  try {
    const r = await get(`/models/${modelId.value}/classes/${encodeURIComponent(cls.value)}/samples?offset=${page.value * PAGE}&limit=${PAGE}`);
    if (seq !== loadSeq) return;
    items.value = r.items;
    total.value = r.total;
    if (page.value > 0 && !r.items.length) {
      page.value = Math.max(0, Math.ceil(r.total / PAGE) - 1);
      return load(keepSelection);
    }
    const keep = keepSelection && selected.value ? r.items.find((s: any) => s.sample_id === selected.value.sample_id) : null;
    selected.value = keep ?? r.items[0] ?? null;
  } catch {
    if (seq === loadSeq) items.value = [];
  }
}
watch([modelId, cls], () => {
  page.value = 0;
  load();
});
watch(
  () => S.models,
  () => pickDefaultClass(),
);
load();
const cells = computed(() => Array.from({ length: PAGE }, (_, i) => items.value[i] ?? null));
function turn(d: number) {
  const p = Math.min(pages.value - 1, Math.max(0, page.value + d));
  if (p !== page.value) {
    page.value = p;
    load();
  }
}

// ---- 采集 ----
const myCapture = computed(() => (captureJob.value && captureJob.value.model_id === modelId.value && captureJob.value.meta?.class === cls.value ? captureJob.value : null));
const canCapture = computed(() => created.value && !captureJob.value && ["stopped", "paused"].includes(runState.value));
const captureBlock = computed(() => {
  if (!created.value) return "先新建这个方案";
  if (captureJob.value) return "正在采集";
  if (runState.value === "running") return "运行中不能采集，请先暂停或停止";
  if (runState.value === "fault") return "设备故障，不能采集";
  return "";
});

// 连续采集只由操作员点“停止采集”结束：张数、时长都填后端允许的最大值，帧数不限
//（后端默认 50 帧只有约 3 秒）。磁盘不足时后端仍会自己停下并报“保存出错”。
const CAPTURE_MAX = 100000;
const CAPTURE_TIMEOUT_S = 86400;

async function startCapture() {
  if (!canCapture.value) return;
  if (!(await confirm("连续采集", `确定开始采集吗？\n请确认皮带上只有“${cls.value}”这一类矿石。\n采到的图会存入 ${model.value?.name} › ${cls.value}。\n采集不会自动结束，采够了请点“停止采集”。`, { okText: "开始采集" }))) return;
  const r = await run(() => post(`/models/${modelId.value}/classes/${encodeURIComponent(cls.value)}/capture`, { camera_id: cameraId.value, max_samples: CAPTURE_MAX, max_frames: null, timeout_s: CAPTURE_TIMEOUT_S }));
  if (r) toast("开始采集");
}
async function stopCapture() {
  const j = captureJob.value;
  if (j) await run(() => post(`/jobs/${j.job_id}/cancel`), "已停止采集");
}

let followTimer: number | undefined;
const offSample = onEvent("capture_sample", (d) => {
  if (d.model_id !== modelId.value || d.class !== cls.value) return;
  total.value = Math.max(total.value, d.count);
  // 跟着最新的一页走，半秒最多刷新一次
  if (followTimer) return;
  followTimer = window.setTimeout(() => {
    followTimer = undefined;
    page.value = Math.max(0, Math.ceil(total.value / PAGE) - 1);
    load(true);
  }, 500);
});
const offJob = onEvent("job_done", (j) => {
  if (j.type === "capture") {
    const r = j.result ?? {};
    const why: Record<string, string> = { max_samples: "已达张数上限", max_frames: "已达帧数上限", timeout: "已连续采集 24 小时，自动停止", cancelled: "已手动停止", store_error: "保存出错", pipeline_stopped: "采集中断" };
    const n = r.count ?? 0;
    const reason = why[r.stop_reason] ?? r.stop_reason ?? j.status;
    if (n === 0 && j.status !== "failed" && r.stop_reason !== "store_error")
      toast(`采集结束：一张也没采到（${reason}）。请确认皮带上有矿石，并到“采集设置”点“预览效果”看能不能检出。`, "bad", 8000);
    else toast(`采集结束：共 ${n} 张（${reason}）`, j.status === "failed" ? "bad" : "ok", 5000);
    load(true);
  } else if (j.type === "backup") {
    toast(j.status === "succeeded" ? "备份完成" : "备份失败：" + (j.message || ""), j.status === "succeeded" ? "ok" : "bad");
  }
});
onBeforeUnmount(() => {
  offSample();
  offJob();
  clearTimeout(followTimer);
});

// ---- 删除 / 撤销 / 清空 ----
async function afterChange() {
  await load(true);
  await run(refreshModels);
  loadWrong();
}
async function removeSelected() {
  const s = selected.value;
  if (!s || !(await confirm("删除样本", "确定删除这张样本吗？可以用“撤销删除”恢复。", { okText: "删除", danger: true }))) return;
  if (await run(() => del(`/samples/${sid(s.sample_id)}`))) await afterChange();
}
async function undoDelete() {
  const r = await run(() => post(`/models/${modelId.value}/classes/${encodeURIComponent(cls.value)}/undo-delete`));
  if (r) {
    toast(`已恢复 ${r.restored} 张`);
    await afterChange();
  }
}
async function clearClass() {
  if (!(await confirm("清空本类样本", `确定清空 ${model.value?.name} › ${cls.value} 的全部 ${total.value} 张样本吗？\n可以用“撤销删除”恢复一次。`, { okText: "清空", danger: true }))) return;
  const r = await run(() => del(`/models/${modelId.value}/classes/${encodeURIComponent(cls.value)}/samples`));
  if (r) {
    toast(`已清空 ${r.deleted} 张`);
    await afterChange();
  }
}

// ---- 方案管理 ----
async function createModel() {
  if (!(await confirm("新建方案", `确定新建“模型 ${modelId.value}”吗？`, { okText: "新建" }))) return;
  if (await run(() => post(`/models/${modelId.value}`, {}), "方案已新建")) await run(refreshModels);
}
async function deleteModel() {
  const m = model.value;
  if (!m) return;
  if (!(await confirm("删除方案", `确定删除“${m.name}”吗？\n它的全部样本图片和训练结果都会删除，不能恢复。`, { okText: "删除方案", danger: true }))) return;
  if (await run(() => del(`/models/${m.id}`), "方案已删除")) {
    await run(refreshModels);
    load();
  }
}
const showBackup = ref(false);
async function backupTo(target: any) {
  const m = model.value;
  if (!m) return;
  const exists = !!target.created_at;
  if (!(await confirm("备份方案", exists ? `“${target.name}”已有内容，备份会把它整个覆盖，确定吗？` : `把“${m.name}”连同图片复制到 模型 ${target.id}？`, { okText: exists ? "覆盖" : "备份", danger: exists }))) return;
  showBackup.value = false;
  await run(() => post(`/models/${m.id}/backup`, { target_id: target.id, overwrite: exists }), "正在备份…");
}

const showSettings = ref(false);
const showTrain = ref(false);
const showCheck = ref(false);
const checking = computed(() => checkJob.value?.model_id === modelId.value);

// ---- 详细检查里判错的样本：小图左上角打上同样的编号 ----
const wrongNo = ref<Record<string, number>>({});
let wrongSeq = 0;
async function loadWrong() {
  const seq = ++wrongSeq;
  let map: Record<string, number> = {};
  if (created.value) {
    try {
      const d = await get(`/models/${modelId.value}/check`);
      // 编号跟着那一次检查的结果走：之后删了几张、又采了几张，剩下的编号不变，照样标
      if (d.available) map = Object.fromEntries(d.misjudged.filter((m: any) => m.exists).map((m: any) => [m.sample_id, m.n]));
    } catch {
      /* 没有结果就不标 */
    }
  }
  if (seq === wrongSeq) wrongNo.value = map;
}
watch(modelId, loadWrong, { immediate: true });
const training = computed(() => trainJob.value?.model_id === modelId.value);
const changedText = computed(() => {
  const m = model.value;
  if (!m?.needs_retrain) return "";
  const names = m.classes.filter((c: any) => c.changed).map((c: any) => c.name);
  return `${names.join("、")} 类样本有改动，需重新训练`;
});
const pct = (v?: number | null) => (v == null ? "—" : Math.round(v * 100) + "%");
const fmtTime = (iso?: string | null) => (iso ? iso.slice(5, 16).replace("T", " ") : "—");
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 10px; padding-top: 14px; padding-bottom: 14px">
    <div style="display: flex; align-items: center; gap: 10px">
      <span style="width: 44px; font-size: 14px; color: #394150">方案</span>
      <div class="tabs" style="flex: 1">
        <button v-for="m in S.models" :key="m.id" class="tab" :class="{ on: m.id === modelId, dim: !m.created_at && m.id !== modelId }" @click="modelId = m.id">
          {{ m.created_at ? m.name : "模型 " + m.id }} <em v-if="modelTag(m)">{{ modelTag(m) }}</em>
        </button>
      </div>
      <button v-if="!created" class="btn" @click="createModel">新建方案</button>
    </div>

    <div style="display: flex; align-items: center; gap: 10px">
      <span style="width: 44px; font-size: 14px; color: #394150">类别</span>
      <div class="tabs" style="flex: 1">
        <button v-for="c in model?.classes ?? []" :key="c.name" class="tab" :class="{ on: c.name === cls, dim: !c.sample_count && c.name !== cls }" :disabled="!created" @click="cls = c.name">
          {{ c.name }} <em>{{ c.sample_count }}</em><em v-if="c.changed" title="训练后有改动">●</em>
        </button>
      </div>
      <label style="display: flex; align-items: center; gap: 6px; font-size: 14px">
        相机
        <select v-model.number="cameraId" class="sel">
          <option v-for="c in S.cameras" :key="c.id" :value="c.id">{{ c.name || "相机 " + c.id }}</option>
        </select>
      </label>
      <button class="btn ghost" @click="showSettings = true">采集设置</button>
    </div>

    <div v-if="captureJob" style="display: flex; align-items: center; gap: 14px; background: #ffefcc; border-radius: 4px; padding: 6px 12px">
      <span style="font-size: 15px; color: #4a2e00; white-space: nowrap">正在采集 模型 {{ captureJob.model_id }} › {{ captureJob.meta?.class }}：已采 <b>{{ S.captureCount }}</b> 张</span>
      <span style="flex: 1; font-size: 14px; color: #4a2e00">采够了点右边“停止采集”</span>
      <button class="btn danger" @click="stopCapture">停止采集</button>
    </div>

    <div style="display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 14px; flex: 1; min-height: 0">
      <div v-if="created" style="background: #0b0d12; border-radius: 4px; padding: 6px; display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); grid-template-rows: repeat(3, minmax(0, 1fr)); min-height: 0">
        <template v-for="(s, i) in cells" :key="i">
          <button v-if="s" class="thumb" :class="{ sel: selected?.sample_id === s.sample_id }" style="position: relative" :aria-label="'样本 ' + (page * PAGE + i + 1)" @click="selected = s">
            <img :src="s.thumb_url" alt="" loading="lazy" draggable="false" />
            <span v-if="wrongNo[s.sample_id]" title="详细检查里判错的样本" style="position: absolute; left: 0; top: 0; background: #b3261e; color: #fff; font-size: 13px; font-weight: 600; padding: 1px 6px; border-radius: 0 0 4px 0">#{{ wrongNo[s.sample_id] }}</span>
          </button>
          <span v-else class="thumb empty" style="background: #0b0d12; border-color: #23262d"></span>
        </template>
      </div>
      <div v-else class="panel" style="display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 14px; font-size: 16px; color: #394150">
        这个方案编号还是空的。
        <button class="btn" @click="createModel">新建方案</button>
      </div>

      <div style="display: flex; flex-direction: column; gap: 8px; min-height: 0">
        <div class="belt" style="flex: 1; min-height: 0">
          <img v-if="selected" :src="selected.image_url" alt="选中的样本" draggable="false" />
        </div>
        <div class="hint" style="font-size: 13px; min-height: 18px">
          <template v-if="selected">第 {{ page * PAGE + items.indexOf(selected) + 1 }} / {{ total }} 张　·　{{ selected.bbox?.[2] }} × {{ selected.bbox?.[3] }} 像素　·　{{ fmtTime(selected.created_at) }}<b v-if="wrongNo[selected.sample_id]" style="color: #8c1d14">　·　详细检查判错 #{{ wrongNo[selected.sample_id] }}</b></template>
          <template v-else-if="created">{{ cls }} 类还没有样本</template>
        </div>
        <div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px">
          <button class="btn danger" :disabled="!selected" @click="removeSelected">删除</button>
          <button class="btn ghost" :disabled="!created" @click="undoDelete">撤销删除</button>
          <button class="btn ghost" style="grid-column: 1 / 3" :disabled="!total" @click="clearClass">清空本类样本</button>
        </div>
        <div style="display: flex; align-items: center; gap: 8px">
          <button class="btn ghost" style="flex: 1" :disabled="page <= 0" @click="turn(-1)">▲ 上一页</button>
          <span style="font-size: 13px; color: #394150; white-space: nowrap">{{ page + 1 }} / {{ pages }}</span>
          <button class="btn ghost" style="flex: 1" :disabled="page >= pages - 1" @click="turn(1)">▼ 下一页</button>
        </div>
      </div>
    </div>

    <div class="panel" style="display: flex; align-items: center; gap: 12px; padding: 10px 14px">
      <span style="flex: 1; font-size: 14px; min-width: 0">
        <template v-if="created && model">
          <b>{{ model.name }}</b>　{{ modelTag(model) }}
          <template v-if="model.trained_at">　·　上次训练 {{ fmtTime(model.trained_at) }}，准确率 {{ pct(model.metrics_summary?.val_accuracy) }}</template>
          <span v-if="training" style="color: #6b4200">　·　正在训练 {{ Math.round((trainJob?.progress ?? 0) * 100) }}%</span>
          <span v-else-if="checking" style="color: #6b4200">　·　正在详细检查 {{ Math.round((checkJob?.progress ?? 0) * 100) }}%</span>
          <span v-else-if="changedText" style="color: #6b4200">　·　{{ changedText }}</span>
        </template>
        <template v-else>选一个方案编号，新建后才能采样。</template>
      </span>
      <span v-if="captureBlock && created && !captureJob" class="hint" style="font-size: 13px">{{ captureBlock }}</span>
      <button class="btn" :disabled="!canCapture" @click="startCapture">连续采集</button>
      <button class="btn" :disabled="!created" @click="showTrain = true">{{ training ? "查看训练" : "开始训练" }}</button>
      <button class="btn ghost" :disabled="!created" title="每一张样本都考一遍，列出判错的" @click="showCheck = true">{{ checking ? "查看检查" : "详细检查" }}</button>
      <button class="btn ghost" :disabled="!created" @click="showBackup = true">备份至…</button>
      <button class="btn ghost" style="color: #8c1d14; border-color: #8c1d14" :disabled="!created || model?.id === deployedId" @click="deleteModel">删除方案</button>
    </div>

    <CaptureSettingsDialog v-if="showSettings" :camera-id="cameraId" @close="showSettings = false" />
    <TrainDialog v-if="showTrain && model" :model="model" @close="showTrain = false" />
    <CheckDialog v-if="showCheck && model" :model="model" @close="showCheck = false" @changed="afterChange" />

    <Teleport to="#screen">
    <template v-if="showBackup && model">
      <div class="mask" style="z-index: 20"></div>
      <div class="dlg" role="dialog" aria-label="备份至" style="z-index: 21; left: 340px; top: 200px; width: 600px">
        <div class="dlg-h">把“{{ model.name }}”备份至</div>
        <div class="dlg-b">
          <div class="tabs">
            <button v-for="m in S.models.filter((x) => x.id !== model!.id)" :key="m.id" class="tab" style="min-width: 150px; height: 56px" :disabled="m.id === deployedId" @click="backupTo(m)">
              模型 {{ m.id }} <em>{{ m.id === deployedId ? "使用中，不能覆盖" : m.created_at ? "已有内容" : "空" }}</em>
            </button>
          </div>
          <p class="hint" style="font-size: 13px; margin: 12px 0 0">连同样本图片和训练结果一起复制过去。目标已有内容时会整个覆盖。</p>
        </div>
        <div class="dlg-f" style="justify-content: flex-end"><button class="btn ghost" @click="showBackup = false">取消</button></div>
      </div>
    </template>
    </Teleport>
  </main>
</template>
