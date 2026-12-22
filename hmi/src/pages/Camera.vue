<script setup lang="ts">
// 功能页：相机参数（查询 / 下发）、白平衡、起止像素、两段式实时预览与单次采集。
import { computed, onBeforeUnmount, reactive, ref, watch } from "vue";
import { get, post, put, wsUrl } from "../api";
import { S } from "../store";
import { confirm, run, toast, toastError, toastWarnings } from "../ui";
import NumField from "../components/NumField.vue";
import Stepper from "../components/Stepper.vue";

const cameraId = ref<number>(S.cameras[0]?.id ?? 1);
const camState = computed(() => (S.state?.cameras ?? []).find((c: any) => c.id === cameraId.value));
const camInfo = computed(() => S.cameras.find((c) => c.id === cameraId.value));
const online = computed(() => !!camState.value?.connected);

const P = ref<any>(null); // 相机当前值（查询 / 下发后的实际值）
const draft = reactive<any>({});
const EDITABLE = ["awb_mode", "exposure_us", "preamp_gain", "line_rate_hz", "trigger", "width", "height"];

function fill(p: any) {
  P.value = p;
  for (const k of EDITABLE) draft[k] = p[k];
}
async function query(silent = false) {
  try {
    fill(await get(`/cameras/${cameraId.value}/params`));
    if (!silent) toast("已从相机读回当前参数");
  } catch (e) {
    if (!silent) toastError(e);
  }
}
watch(cameraId, () => {
  stopPreview();
  P.value = null;
  query(true);
});
query(true);

const lim = (k: string, d: [number, number]): [number, number] => P.value?.limits?.[k] ?? d;
const changed = computed(() => (P.value ? EDITABLE.filter((k) => draft[k] !== P.value[k]) : []));

async function apply(patch: Record<string, any>, okText = "已下发") {
  const r = await run(() => put(`/cameras/${cameraId.value}/params`, patch));
  if (!r) return;
  fill({ ...P.value, ...r.applied });
  toastWarnings(r.warnings);
  if (!r.warnings?.length) toast(okText);
  refreshActualRate();
}
// 实际行频：设定值和相机真正跑出来的可能不同（曝光太长时相机会自己降行频）
async function refreshActualRate() {
  try {
    const p = await get(`/cameras/${cameraId.value}/params`);
    if (P.value) P.value.actual_line_rate_hz = p.actual_line_rate_hz;
  } catch {
    /* 读不到就不显示 */
  }
}
const actualRate = computed<number | null>(() => P.value?.actual_line_rate_hz ?? null);
const rateLow = computed(() => actualRate.value != null && !!P.value && actualRate.value < P.value.line_rate_hz * 0.98);
async function send() {
  if (!changed.value.length) return;
  const gain = changed.value.includes("preamp_gain")
    ? "\n\n改增益会让画面整体变亮或变暗：改完请重新学习背景，并用新画面检查识别准不准，不准就重新采样训练。"
    : "";
  if (!(await confirm("下发相机参数", "确定把修改下发到相机吗？" + gain, { okText: "下发" }))) return;
  const patch: Record<string, any> = {};
  for (const k of changed.value) patch[k] = draft[k];
  await apply(patch);
}
async function awbOnce() {
  if (!(await confirm("执行一次白平衡", "请先在相机下方放一张白纸，再执行。\n完成后白平衡模式会锁定为“关”。", { okText: "执行" }))) return;
  if (await run(() => post(`/cameras/${cameraId.value}/awb-once`), "白平衡已完成")) await query(true);
}

// 白平衡系数：做一次白平衡后盒子会记住，相机断电重连自动写回
const wbText = computed(() => {
  const saved = P.value?.wb_ratio_saved;
  const now = P.value?.wb_ratio;
  const fmt = (v: number[]) => `红 ${v[0]} 绿 ${v[1]} 蓝 ${v[2]}`;
  if (saved?.length === 3) {
    const lost = now?.length === 3 && saved.some((x: number, i: number) => x !== now[i]);
    return lost ? `已保存 ${fmt(saved)}，相机当前 ${fmt(now)}` : `已保存 ${fmt(saved)}`;
  }
  if (now?.length === 3) return `当前 ${fmt(now)}，还没保存，对着白纸做一次`;
  return "对着白纸做一次";
});

const nozzle = computed(() => {
  if (!P.value) return "";
  const n = P.value.nozzles || 64;
  const valid = P.value.end_px - P.value.start_px;
  return `有效 ${valid} 像素 · ${n} 孔 · 每孔 ${Math.floor(valid / n)} 像素，余 ${valid % n}`;
});
// 喷阀顺序：画面从左到右对应 1→N 号喷阀还是 N→1 号（吹的位置左右反了就切过来）
async function setReverse(v: boolean) {
  if (!P.value || !!P.value.nozzle_reverse === v) return;
  const n = P.value.nozzles || 64;
  await apply({ nozzle_reverse: v }, v ? `喷阀顺序已改为 ${n} → 1` : `喷阀顺序已改为 1 → ${n}`);
}

// ---- 预览 ----
const imgUrl = ref("");
const live = ref(false);
const mode = ref<"edges" | "single" | "">("");
let ws: WebSocket | null = null;
let lastBlobUrl = "";

function stopPreview() {
  live.value = false;
  if (ws) {
    ws.onclose = null;
    ws.close();
    ws = null;
  }
}
function startPreview() {
  stopPreview();
  const edge = Math.min(500, Math.floor((P.value?.width ?? 4096) / 2));
  ws = new WebSocket(wsUrl(`/ws/preview/${cameraId.value}?mode=edges&fps=5&quality=70&edge_px=${edge}`));
  ws.binaryType = "blob";
  live.value = true;
  mode.value = "edges";
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const msg = JSON.parse(ev.data);
      if (msg.type === "error") {
        toast("预览失败：" + msg.message, "bad", 6000);
        stopPreview();
      }
      return;
    }
    const url = URL.createObjectURL(ev.data);
    imgUrl.value = url;
    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = url;
  };
  ws.onclose = () => {
    live.value = false;
    ws = null;
  };
}
async function single() {
  stopPreview();
  const r = await run(() => post(`/cameras/${cameraId.value}/snapshot`, { height: Math.min(1024, P.value?.height ?? 1024), max_width: 2000 }));
  if (!r) return;
  imgUrl.value = r.image_url + "?t=" + Date.now();
  mode.value = "single";
  toastWarnings(r.warnings);
}
onBeforeUnmount(() => {
  stopPreview();
  if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
});

const edgePx = computed(() => Math.min(500, Math.floor((P.value?.width ?? 4096) / 2)));
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 10px; padding-top: 14px; padding-bottom: 14px">
    <div style="display: flex; align-items: center; gap: 12px">
      <label style="display: flex; align-items: center; gap: 8px; font-size: 20px">
        相机号
        <select v-model.number="cameraId" class="sel" style="width: 110px">
          <option v-for="c in S.cameras" :key="c.id" :value="c.id">{{ c.id }}</option>
        </select>
      </label>
      <button class="btn" @click="query()">查询</button>
      <span class="chip" :class="online ? 'ok' : 'bad'">{{ online ? "在线" : "不在线" }}　{{ camInfo?.model ?? "" }}</span>
      <span class="hint" style="font-size: 13px; margin-left: auto">“查询”从相机读回当前值；改完点“下发”才生效，下发后显示相机实际采用的值。</span>
    </div>

    <div v-if="P" class="panel" style="display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); column-gap: 20px; row-gap: 4px; padding: 10px 16px">
      <label class="field" style="font-size: 15px">
        <span>白平衡</span>
        <select v-model="draft.awb_mode" class="sel" style="width: 120px">
          <option value="off">关</option>
          <option value="once">一次</option>
          <option value="continuous">连续</option>
        </select>
      </label>
      <div class="field" style="font-size: 15px"><span>曝光时间 <small>µs</small></span><NumField title="曝光时间（微秒）" decimal :value="draft.exposure_us" :min="lim('exposure_us', [3, 10000])[0]" :max="lim('exposure_us', [3, 10000])[1]" @commit="(v) => (draft.exposure_us = v)" /></div>
      <label v-if="P.preamp_gain_options?.length" class="field" style="font-size: 15px">
        <span>前置增益</span>
        <select v-model.number="draft.preamp_gain" class="sel" style="width: 120px">
          <option v-for="g in P.preamp_gain_options" :key="g" :value="g">{{ g.toFixed(1) }} 倍</option>
        </select>
      </label>
      <div class="field" style="font-size: 15px"><span>行频 <small>Hz</small><small v-if="actualRate != null" :style="rateLow ? 'color:#8c1d14;font-weight:700' : 'color:#4a5260'">　实际 {{ Math.round(actualRate) }}</small></span><NumField title="行频（Hz）" :value="draft.line_rate_hz" :min="lim('line_rate_hz', [100, 9000])[0]" :max="lim('line_rate_hz', [100, 9000])[1]" @commit="(v) => (draft.line_rate_hz = v)" /></div>
      <label class="field" style="font-size: 15px">
        <span>触发</span>
        <select v-model="draft.trigger" class="sel" style="width: 120px">
          <option value="internal">内触发</option>
          <option value="encoder">编码器</option>
        </select>
      </label>
      <div class="field" style="font-size: 15px"><span class="hint" style="font-size: 13px">{{ wbText }}</span><button class="btn ghost sm" :disabled="!online" @click="awbOnce">执行一次白平衡</button></div>
      <div class="field" style="font-size: 15px"><span>图像宽度</span><NumField title="图像宽度" :value="draft.width" :min="lim('width', [64, 4096])[0]" :max="lim('width', [64, 4096])[1]" @commit="(v) => (draft.width = v)" /></div>
      <div class="field" style="font-size: 15px"><span>图像高度</span><NumField title="图像高度" :value="draft.height" :min="lim('height', [64, 4096])[0]" :max="lim('height', [64, 4096])[1]" @commit="(v) => (draft.height = v)" /></div>
      <div class="field" style="justify-content: flex-end"><button class="btn" style="width: 100%" :disabled="!changed.length" @click="send">{{ changed.length ? `下发（${changed.length} 项有修改）` : "下发" }}</button></div>
    </div>
    <div v-else class="panel" style="font-size: 15px; color: #394150">相机不在线，读不到参数。到“高级设置 › 设备检测”查看原因，恢复后点“查询”。</div>

    <div v-if="P" style="display: flex; align-items: center; gap: 14px; flex-wrap: wrap">
      <span style="font-size: 16px">起始像素</span>
      <Stepper title="起始像素" :value="P.start_px" :min="lim('px', [0, 4096])[0]" :max="P.end_px - (P.nozzles || 64)" @commit="(v) => apply({ start_px: v }, '起始像素已保存')" />
      <span style="font-size: 16px">结束像素</span>
      <Stepper title="结束像素" :value="P.end_px" :min="P.start_px + (P.nozzles || 64)" :max="lim('px', [0, 4096])[1]" @commit="(v) => apply({ end_px: v }, '结束像素已保存')" />
      <span class="chip info plain">{{ nozzle }}</span>
      <span style="font-size: 16px">喷阀顺序</span>
      <div style="display: flex; gap: 6px" role="group" aria-label="喷阀顺序">
        <button class="btn sm" :class="{ ghost: !!P.nozzle_reverse }" :aria-pressed="!P.nozzle_reverse" @click="setReverse(false)">1 → {{ P.nozzles || 64 }}</button>
        <button class="btn sm" :class="{ ghost: !P.nozzle_reverse }" :aria-pressed="!!P.nozzle_reverse" @click="setReverse(true)">{{ P.nozzles || 64 }} → 1</button>
      </div>
      <div style="margin-left: auto; display: flex; gap: 10px">
        <button class="btn" :class="{ danger: live }" :disabled="!online" @click="live ? stopPreview() : startPreview()">{{ live ? "停止采集" : "连续采集" }}</button>
        <button class="btn ghost" :disabled="!online" @click="single">单次采集</button>
      </div>
    </div>

    <div style="flex: 1; min-height: 0; background: #0b0d12; border-radius: 4px; padding: 8px; display: flex; flex-direction: column; gap: 4px">
      <div v-if="mode === 'edges'" style="display: flex; justify-content: space-between; color: #fff; font-size: 13px">
        <span>前段　像素 1 ~ {{ edgePx }}</span><span>后段　像素 {{ (P?.width ?? 4096) - edgePx + 1 }} ~ {{ P?.width ?? 4096 }}</span>
      </div>
      <div v-else-if="mode === 'single'" style="color: #fff; font-size: 13px">单次采集　整幅画面</div>
      <div class="belt" style="flex: 1; min-height: 0; background: #0b0d12">
        <img v-if="imgUrl" :src="imgUrl" alt="相机画面" draggable="false" :style="mode === 'edges' ? 'object-fit: fill' : ''" />
        <div v-else style="position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #fff; font-size: 16px">点“连续采集”看实时画面，或“单次采集”拍一张</div>
        <span v-if="mode === 'edges' && imgUrl" aria-hidden="true" style="position: absolute; left: calc(50% - 4px); top: 0; bottom: 0; width: 8px; background: #0b0d12"></span>
      </div>
    </div>
    <span class="hint" style="font-size: 13px">连续采集显示画面最左和最右两段，白线是起始 / 结束像素的位置，改起止像素后白线跟着移动。吹的位置左右反了，把“喷阀顺序”切到另一边，立即生效。运行中改宽度、高度需要停止后重新运行才生效。</span>
  </main>
</template>
