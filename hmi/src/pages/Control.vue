<script setup lang="ts">
// 运行控制页：喷阀参数、延时、喷阀检测、清灰、手动输出。范围取自后端 limits，改完即保存并下发下位机。
import { computed, ref } from "vue";
import { post } from "../api";
import { S, activeJobs, busy, saveParams } from "../store";
import { confirm, run, toast, toastWarnings } from "../ui";
import NumField from "../components/NumField.vue";
import Stepper from "../components/Stepper.vue";

const P = computed(() => S.params);
const L = computed(() => S.params?.limits ?? {});

async function save(section: string, patch: Record<string, any>) {
  const r = await run(() => saveParams(section, patch));
  if (!r) return;
  toastWarnings(r.warnings);
}

const SECTIONS = ["valve", "clean", "outputs"];
const sync = computed(() => {
  const bad = SECTIONS.find((s) => S.paramSync[s] && S.paramSync[s].mcu_ack === false);
  if (!S.state?.mcu?.connected) return { cls: "bad", text: "下位机不在线，参数已保存，连上后自动下发" };
  if (bad) return { cls: "warn", text: "等待下位机确认" };
  return { cls: "ok", text: "下位机已确认" };
});

// ---- 喷阀检测 ----
const holeRange = computed<[number, number]>(() => L.value.valve_test?.hole ?? [1, 64]);
const hole = ref<number>(S.params?.valve_test?.hole ?? 1);
const from = ref(holeRange.value[0]);
const to = ref(holeRange.value[1]);
const interval = ref(200);
const testJob = computed(() => activeJobs.value.find((j) => j.type === "valve_test") ?? null);

const single = () => run(() => post("/valve/test/single", { hole: hole.value }), `已吹 ${hole.value} 号孔`);
const cycle = () => run(() => post("/valve/test/cycle", { from: from.value, to: to.value, interval_ms: interval.value }), "循环检测已开始");
const stopTest = () => run(() => post("/valve/test/stop"), "检测已停止");
async function reset() {
  if (!(await confirm("喷阀复位", "确定要复位喷阀吗？"))) return;
  const r = await run(() => post("/valve/reset"));
  if (r) toast(r.mcu_ack === false ? "已发送，但下位机没有确认" : "喷阀已复位", r.mcu_ack === false ? "warn" : "ok");
}

const OUTPUTS = [
  { key: "conveyor", label: "输送" },
  { key: "valve", label: "喷阀" },
  { key: "feeder", label: "给料" },
];
async function toggle(key: string, label: string) {
  const on = !P.value.outputs[key];
  if (!(await confirm(on ? `打开${label}` : `关闭${label}`, `确定要${on ? "打开" : "关闭"}${label}吗？`))) return;
  await save("outputs", { [key]: on });
}
</script>

<template>
  <main v-if="P" class="main" style="display: flex; flex-direction: column; gap: 12px">
    <div style="display: flex; align-items: center; justify-content: space-between">
      <span class="hint" style="font-size: 14px">本页参数改完即保存并下发下位机。点数字弹出键盘，超出范围不能确认。</span>
      <span class="chip" :class="sync.cls">{{ sync.text }}</span>
    </div>

    <div style="display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr) 250px; gap: 16px; flex: 1; min-height: 0">
      <div style="display: flex; flex-direction: column; gap: 16px">
        <section class="panel">
          <h2 class="ptitle">喷阀控制</h2>
          <div class="field"><span>开阀时间 <small>{{ L.valve.open_time[0] }}~{{ L.valve.open_time[1] }}</small></span><NumField title="开阀时间" :value="P.valve.open_time" :min="L.valve.open_time[0]" :max="L.valve.open_time[1]" @commit="(v) => save('valve', { open_time: v })" /></div>
          <div class="field"><span>阀门维持 <small>{{ L.valve.hold[0] }}~{{ L.valve.hold[1] }}</small></span><NumField title="阀门维持" :value="P.valve.hold" :min="L.valve.hold[0]" :max="L.valve.hold[1]" @commit="(v) => save('valve', { hold: v })" /></div>
          <div class="field"><span>阀门重吹 <small>{{ L.valve.reblow[0] }}~{{ L.valve.reblow[1] }}</small></span><NumField title="阀门重吹" :value="P.valve.reblow" :min="L.valve.reblow[0]" :max="L.valve.reblow[1]" @commit="(v) => save('valve', { reblow: v })" /></div>
        </section>
        <section class="panel" style="flex: 1; display: flex; flex-direction: column; gap: 10px">
          <h2 class="ptitle">延时 <span class="hint">相机到喷嘴的时间，毫秒，{{ L.valve.delay[0] }}~{{ L.valve.delay[1] }}</span></h2>
          <div style="display: flex; justify-content: center; margin-top: 8px">
            <Stepper big title="延时" :value="P.valve.delay" :min="L.valve.delay[0]" :max="L.valve.delay[1]" @commit="(v) => save('valve', { delay: v })" />
          </div>
          <p class="hint" style="margin: auto 0 0; font-size: 13px">吹早了调大，吹晚了调小。运行中修改立即生效。</p>
        </section>
      </div>

      <div style="display: flex; flex-direction: column; gap: 16px">
        <section class="panel">
          <h2 class="ptitle">
            喷阀检测
            <span v-if="testJob" class="chip warn">循环检测中</span>
            <span v-else-if="busy" class="chip idle">运行 / 采样中不可用</span>
            <span v-else class="chip idle">未在检测</span>
          </h2>
          <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap">
            <span style="font-size: 17px">孔位 <small class="hint">{{ holeRange[0] }}~{{ holeRange[1] }}</small></span>
            <Stepper title="孔位" :value="hole" :min="holeRange[0]" :max="holeRange[1]" :disabled="busy" @change="(v) => (hole = v)" />
            <button class="btn" :disabled="busy" @click="single">单阀检测</button>
          </div>
          <div style="display: flex; align-items: center; gap: 8px; margin-top: 12px; flex-wrap: wrap">
            <span>从</span><NumField title="起始孔位" :width="64" :value="from" :min="holeRange[0]" :max="holeRange[1]" :disabled="busy" @commit="(v) => (from = v)" />
            <span>到</span><NumField title="结束孔位" :width="64" :value="to" :min="holeRange[0]" :max="holeRange[1]" :disabled="busy" @commit="(v) => (to = v)" />
            <span>间隔</span><NumField title="间隔（毫秒）" :width="76" :value="interval" :min="1" :max="65535" :disabled="busy" @commit="(v) => (interval = v)" /><span>ms</span>
          </div>
          <div style="display: flex; gap: 10px; margin-top: 12px">
            <button class="btn" style="flex: 1" :disabled="busy || !!testJob || from > to" @click="cycle">循环检测</button>
            <button class="btn ghost" style="flex: 1" :disabled="!testJob" @click="stopTest">停止检测</button>
            <button class="btn ghost" style="flex: 1" :disabled="busy" @click="reset">复位</button>
          </div>
          <p class="hint" style="margin: 10px 0 0; font-size: 13px">只能在已停止时检测。点“运行”会自动结束循环检测。</p>
        </section>
        <section class="panel" style="flex: 1">
          <h2 class="ptitle">
            清灰控制
            <label style="display: flex; align-items: center; gap: 8px; font-weight: 400; font-size: 15px; min-height: 44px"><input type="checkbox" class="check" :checked="P.clean.enabled" @change="(e) => save('clean', { enabled: (e.target as HTMLInputElement).checked })" /> 启用清灰</label>
          </h2>
          <div class="field"><span>清灰时间 <small>{{ L.clean.time[0] }}~{{ L.clean.time[1] }}</small></span><NumField title="清灰时间" :value="P.clean.time" :min="L.clean.time[0]" :max="L.clean.time[1]" @commit="(v) => save('clean', { time: v })" /></div>
          <div class="field"><span>清灰周期 <small>{{ L.clean.period[0] }}~{{ L.clean.period[1] }}</small></span><NumField title="清灰周期" :value="P.clean.period" :min="L.clean.period[0]" :max="L.clean.period[1]" @commit="(v) => save('clean', { period: v })" /></div>
          <div class="field"><span>清灰次数 <small>{{ L.clean.count[0] }}~{{ L.clean.count[1] }}</small></span><NumField title="清灰次数" :value="P.clean.count" :min="L.clean.count[0]" :max="L.clean.count[1]" @commit="(v) => save('clean', { count: v })" /></div>
        </section>
      </div>

      <section class="panel" style="display: flex; flex-direction: column; gap: 14px">
        <h2 class="ptitle">手动输出</h2>
        <button v-for="o in OUTPUTS" :key="o.key" class="toggle" :class="P.outputs[o.key] ? 'on' : 'offs'" :aria-pressed="!!P.outputs[o.key]" @click="toggle(o.key, o.label)">
          {{ o.label }}<span>{{ P.outputs[o.key] ? "已开" : "已关" }}</span>
        </button>
        <p class="hint" style="margin: auto 0 0; font-size: 13px">点一下切换开 / 关。紫色 = 开，灰色 = 关。</p>
      </section>
    </div>
  </main>
</template>
