<script setup lang="ts">
// 总控运行控制页：喷阀参数和延时按层发给各盒子；清灰、等待时间、流量、喷阀和给料开关是整台设备的（走主控板）。
import { computed, ref, watch } from "vue";
import { errorText, get, post, put } from "../api";
import { LAYER_TEXT, S, layerBoxes, layersInUse, saveParams } from "../store";
import { confirm, run, toast, toastWarnings } from "../ui";
import NumField from "../components/NumField.vue";
import Stepper from "../components/Stepper.vue";

const M = computed(() => S.machine ?? {});
const P = computed(() => S.params);
const L = computed(() => S.params?.limits ?? {});
const idle = computed(() => M.value.state === "idle");
const boardOn = computed(() => !!M.value.mainboard?.connected);
const steady = computed(() => ["idle", "running"].includes(M.value.state));

// ---- 按层：喷阀参数、延时 ----
const layer = ref<string>(layersInUse.value[0] ?? "upper");
const LP = ref<any | null>(null);
const lpError = ref("");
async function loadLayer() {
  try {
    LP.value = await get(`/fleet/layers/${layer.value}/params`);
    lpError.value = "";
  } catch (e) {
    LP.value = null;
    lpError.value = errorText(e);
  }
}
watch(layer, loadLayer, { immediate: true });
watch(layersInUse, (ls) => {
  if (!ls.includes(layer.value) && ls.length) layer.value = ls[0];
});
const VL = computed(() => LP.value?.limits?.valve ?? {});
const lim = (k: string): [number, number] => VL.value[k] ?? [0, 0];
function reportBoxes(r: any) {
  const bad = (r.boxes ?? []).filter((b: any) => !b.ok);
  if (bad.length) toast(bad.map((b: any) => `${b.id} 号`).join("、") + "盒子没改上：" + bad[0].message, "warn", 8000);
  for (const b of r.boxes ?? []) toastWarnings((b.warnings ?? []).map((w: string) => `${b.id} 号盒子：${w}`));
}
async function saveValve(patch: Record<string, number>) {
  const r = await run(() => put(`/fleet/layers/${layer.value}/params/valve`, patch));
  if (!r) return loadLayer();
  if (LP.value && r.applied) LP.value.valve = r.applied;
  reportBoxes(r);
}
const differs = computed<number[]>(() => LP.value?.differs?.valve ?? []);

// ---- 喷阀检测：先选盒子再选孔 ----
const boxIds = computed<number[]>(() => (S.fleet?.boxes ?? []).filter((b: any) => b.host && b.layer !== "none").map((b: any) => b.id));
const boxId = ref<number>(boxIds.value[0] ?? 1);
const holeRange = computed<[number, number]>(() => L.value.valve_test?.hole ?? [1, 64]);
const hole = ref(1);
const from = ref(1);
const to = ref(holeRange.value[1]);
const interval = ref(200);
const testing = ref<number | null>(null);
const valve = (action: string, body?: any) => post(`/fleet/boxes/${boxId.value}/valve/${action}`, body);
const single = () => run(() => valve("single", { hole: hole.value }), `${boxId.value} 号盒子已吹 ${hole.value} 号孔`);
async function cycle() {
  if (await run(() => valve("cycle", { from: from.value, to: to.value, interval_ms: interval.value }), "循环检测已开始")) testing.value = boxId.value;
}
async function stopTest() {
  const id = testing.value ?? boxId.value;
  if (await run(() => post(`/fleet/boxes/${id}/valve/stop`), "检测已停止")) testing.value = null;
}
async function reset() {
  if (!(await confirm("喷阀复位", `确定要复位 ${boxId.value} 号盒子的喷阀吗？`))) return;
  await run(() => valve("reset"), "喷阀已复位");
}
watch(idle, (v) => {
  if (!v) testing.value = null; // 点运行时各盒子会自己结束循环检测
});

// ---- 整台设备：清灰、等待、流量、手动输出 ----
async function save(section: string, patch: Record<string, any>) {
  const r = await run(() => saveParams(section, patch));
  if (r) toastWarnings(r.warnings);
}
async function cleanNow() {
  const text = M.value.state === "running" ? "设备正在运行：会先停料、停分选，清完自动恢复。确定要清灰吗？" : "确定要清灰一次吗？";
  if (!(await confirm("手动清灰", text, { okText: "清灰" }))) return;
  await run(() => post("/machine/clean"));
}
const speeds = computed<number[]>(() => P.value?.feed?.speeds ?? []);
const speedLim = computed<[number, number]>(() => L.value.feed?.speed ?? [0, 100]);
function setSpeed(i: number, v: number) {
  const next = speeds.value.slice();
  next[i] = v;
  save("feed", { speeds: next });
}
const OUTPUTS = [
  { key: "valve", label: "喷阀" },
  { key: "feeder", label: "给料" },
];
async function toggle(key: string, label: string) {
  const on = !M.value.outputs?.[key];
  if (!(await confirm(on ? `打开${label}` : `关闭${label}`, `确定要${on ? "打开" : "关闭"}${label}吗？`))) return;
  const r = await run(() => post("/machine/outputs", { [key]: on }));
  if (r) {
    if (S.machine) S.machine.outputs = r.outputs;
    if (!r.mcu_ack) toast("主控板没有应答，连上后自动补发", "warn", 6000);
  }
}
const sync = computed(() => {
  if (!M.value.mainboard?.connected) return { cls: "bad", text: "主控板不在线，参数已保存，连上后自动下发" };
  if (lpError.value) return { cls: "warn", text: lpError.value };
  return { cls: "ok", text: "盒子和主控板都已确认" };
});
</script>

<template>
  <main v-if="P" class="main" style="display: flex; flex-direction: column; gap: 12px">
    <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px">
      <span class="hint" style="font-size: 14px">本页参数改完即保存。点数字弹出键盘，超出范围不能确认。</span>
      <span class="chip" :class="sync.cls" style="white-space: normal; text-align: right">{{ sync.text }}</span>
    </div>

    <div style="display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.12fr) 290px; gap: 16px; flex: 1; min-height: 0">
      <div style="display: flex; flex-direction: column; gap: 16px">
        <section class="panel">
          <h2 class="ptitle">喷阀控制 <span class="hint">按层设置，发给这一层的全部盒子</span></h2>
          <div v-if="layersInUse.length > 1" class="tabs" style="margin-bottom: 8px">
            <button v-for="l in layersInUse" :key="l" class="tab" :class="{ on: layer === l }" style="flex: 1; font-size: 17px" @click="layer = l">{{ LAYER_TEXT[l] }}<em>{{ layerBoxes(l).length }} 个盒子</em></button>
          </div>
          <template v-if="LP">
            <div class="field t"><span>开阀时间 <small>{{ lim("open_time")[0] }}~{{ lim("open_time")[1] }}</small></span><NumField title="开阀时间" :value="LP.valve.open_time" :min="lim('open_time')[0]" :max="lim('open_time')[1]" @commit="(v) => saveValve({ open_time: v })" /></div>
            <div class="field t"><span>阀门维持 <small>{{ lim("hold")[0] }}~{{ lim("hold")[1] }}</small></span><NumField title="阀门维持" :value="LP.valve.hold" :min="lim('hold')[0]" :max="lim('hold')[1]" @commit="(v) => saveValve({ hold: v })" /></div>
            <div class="field t"><span>阀门重吹 <small>{{ lim("reblow")[0] }}~{{ lim("reblow")[1] }}</small></span><NumField title="阀门重吹" :value="LP.valve.reblow" :min="lim('reblow')[0]" :max="lim('reblow')[1]" @commit="(v) => saveValve({ reblow: v })" /></div>
          </template>
          <p v-else class="hint" style="font-size: 14px; margin: 8px 0">{{ lpError || "正在读取这一层的设置…" }}</p>
        </section>
        <section class="panel" style="flex: 1; display: flex; flex-direction: column; gap: 10px">
          <h2 class="ptitle">{{ LAYER_TEXT[layer] }}延时 <span class="hint">相机到喷嘴的时间，毫秒<template v-if="LP">，{{ lim("delay")[0] }}~{{ lim("delay")[1] }}</template></span></h2>
          <div v-if="LP" style="display: flex; justify-content: center; margin-top: 6px">
            <Stepper big title="延时" :value="LP.valve.delay" :min="lim('delay')[0]" :max="lim('delay')[1]" @commit="(v) => saveValve({ delay: v })" />
          </div>
          <p v-if="differs.length" class="hint" style="margin: 0; font-size: 13px; color: #6b4200">{{ differs.map((i) => i + " 号").join("、") }}盒子的喷阀参数和这里不一样（被单独改过）。在这里改一次就统一了。</p>
          <p class="hint" style="margin: auto 0 0; font-size: 13px">吹早了调大，吹晚了调小。运行中修改立即生效。某个盒子要单独微调，到“工程师”里进入那个盒子改。</p>
        </section>
      </div>

      <div style="display: flex; flex-direction: column; gap: 16px">
        <section class="panel">
          <h2 class="ptitle">
            喷阀检测
            <span v-if="testing" class="chip warn">{{ testing }} 号盒子循环检测中</span>
            <span v-else-if="!idle" class="chip idle">停止后才能检测</span>
            <span v-else class="chip idle">未在检测</span>
          </h2>
          <div style="display: flex; align-items: center; gap: 10px">
            <span style="font-size: 17px">盒子</span>
            <select v-model.number="boxId" class="sel" aria-label="盒子" :disabled="!idle || !!testing" style="width: 84px">
              <option v-for="i in boxIds" :key="i" :value="i">{{ i }} 号</option>
            </select>
            <span style="font-size: 17px; margin-left: 6px">孔位</span><NumField title="孔位" :width="64" :value="hole" :min="holeRange[0]" :max="holeRange[1]" :disabled="!idle" @commit="(v) => (hole = v)" />
            <button class="btn" style="margin-left: auto" :disabled="!idle || !boxIds.length" @click="single">单阀检测</button>
          </div>
          <div style="display: flex; align-items: center; gap: 8px; margin-top: 10px">
            <span>从</span><NumField title="起始孔位" :width="64" :value="from" :min="holeRange[0]" :max="holeRange[1]" :disabled="!idle" @commit="(v) => (from = v)" />
            <span>到</span><NumField title="结束孔位" :width="64" :value="to" :min="holeRange[0]" :max="holeRange[1]" :disabled="!idle" @commit="(v) => (to = v)" />
            <span>间隔</span><NumField title="间隔（毫秒）" :width="76" :value="interval" :min="1" :max="65535" :disabled="!idle" @commit="(v) => (interval = v)" /><span>ms</span>
          </div>
          <div style="display: flex; gap: 10px; margin-top: 10px">
            <button class="btn" style="flex: 1" :disabled="!idle || !!testing || from > to || !boxIds.length" @click="cycle">循环检测</button>
            <button class="btn ghost" style="flex: 1" :disabled="!idle || !boxIds.length" @click="stopTest">停止检测</button>
            <button class="btn ghost" style="flex: 1" :disabled="!idle || !boxIds.length" @click="reset">复位</button>
          </div>
        </section>
        <section class="panel" style="flex: 1">
          <h2 class="ptitle">
            清灰控制
            <span style="display: flex; align-items: center; gap: 14px">
              <label style="display: flex; align-items: center; gap: 8px; font-weight: 400; font-size: 15px; min-height: 44px"><input type="checkbox" class="check" :checked="P.clean.enabled" @change="(e) => save('clean', { enabled: (e.target as HTMLInputElement).checked })" /> 自动清灰</label>
              <button class="btn sm" :disabled="!steady || !boardOn" @click="cleanNow">手动清灰</button>
            </span>
          </h2>
          <div class="field t"><span>清灰周期 <small>分钟，{{ L.clean.period[0] }}~{{ L.clean.period[1] }}</small></span><NumField title="清灰周期（分钟）" :value="P.clean.period" :min="L.clean.period[0]" :max="L.clean.period[1]" @commit="(v) => save('clean', { period: v })" /></div>
          <div class="field t"><span>清灰时间 <small>秒，{{ L.clean.time[0] }}~{{ L.clean.time[1] }}</small></span><NumField title="清灰时间（秒）" :value="P.clean.time" :min="L.clean.time[0]" :max="L.clean.time[1]" @commit="(v) => save('clean', { time: v })" /></div>
          <div class="field t"><span>清灰次数 <small>{{ L.clean.count[0] }}~{{ L.clean.count[1] }}</small></span><NumField title="清灰次数" :value="P.clean.count" :min="L.clean.count[0]" :max="L.clean.count[1]" @commit="(v) => save('clean', { count: v })" /></div>
          <div style="border-top: 1px solid #c5c9d0; margin: 6px 0 2px"></div>
          <div class="field t"><span>开料前等待 <small>秒，{{ L.machine.feed_on_wait_s[0] }}~{{ L.machine.feed_on_wait_s[1] }}</small></span><NumField title="开料前等待（秒）" decimal :value="P.machine.feed_on_wait_s" :min="L.machine.feed_on_wait_s[0]" :max="L.machine.feed_on_wait_s[1]" @commit="(v) => save('machine', { feed_on_wait_s: v })" /></div>
          <div class="field t"><span>停料后等待 <small>秒，{{ L.machine.feed_off_wait_s[0] }}~{{ L.machine.feed_off_wait_s[1] }}</small></span><NumField title="停料后等待（秒）" decimal :value="P.machine.feed_off_wait_s" :min="L.machine.feed_off_wait_s[0]" :max="L.machine.feed_off_wait_s[1]" @commit="(v) => save('machine', { feed_off_wait_s: v })" /></div>
        </section>
      </div>

      <div style="display: flex; flex-direction: column; gap: 16px">
        <section class="panel">
          <h2 class="ptitle">流量控制 <span class="hint">{{ speedLim[0] }}~{{ speedLim[1] }}</span></h2>
          <div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px 8px">
            <div v-for="(v, i) in speeds" :key="i" style="display: flex; align-items: center; gap: 6px; font-size: 16px">
              <span style="width: 14px">{{ i + 1 }}</span><NumField :title="'给料 ' + (i + 1)" :width="66" :value="v" :min="speedLim[0]" :max="speedLim[1]" @commit="(n) => setSpeed(i, n)" />
            </div>
          </div>
        </section>
        <section class="panel" style="flex: 1; display: flex; flex-direction: column; gap: 14px">
          <h2 class="ptitle" style="margin: 0">手动输出</h2>
          <button v-for="o in OUTPUTS" :key="o.key" class="toggle" :class="boardOn && M.outputs?.[o.key] ? 'on' : 'offs'" :aria-pressed="boardOn && !!M.outputs?.[o.key]" :disabled="!steady || !boardOn" @click="toggle(o.key, o.label)">
            {{ o.label }}<span>{{ !boardOn ? "主控板不在线" : M.outputs?.[o.key] ? "已开" : "已关" }}</span>
          </button>
          <p class="hint" style="margin: auto 0 0; font-size: 13px">喷阀开机默认开。给料默认关：点“运行”自动打开，点“停止”自动关闭，也可以在这里手动开关。</p>
        </section>
      </div>
    </div>
  </main>
</template>
