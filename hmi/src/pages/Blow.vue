<script setup lang="ts">
// 吹气调试页：不开分选、不用相机，直接看下位机链路（串口、对时、计数、收发的帧）并手动吹气。
// 数据来自 GET /mcu/debug（每 0.5 s 轮询）；时序参数改完即保存（PUT /params/valve）。
import { computed, onBeforeUnmount, ref } from "vue";
import { get, post } from "../api";
import { S, activeJobs, busy, saveParams } from "../store";
import { confirm, run, toast, toastWarnings } from "../ui";
import NumField from "../components/NumField.vue";

const D = ref<any>(null); // /mcu/debug 的最新快照
const sentSnap = ref<any>(null); // 主机这边的发送计数：停机后接口不再给，留着最后一次的，方便停下来再看
const paused = ref(false); // 暂停刷新帧记录（方便对着看）
const frames = ref<any[]>([]);

async function poll() {
  try {
    const d = await get("/mcu/debug");
    D.value = d;
    if (d.pipeline?.eject_sent != null) sentSnap.value = d.pipeline;
    if (!paused.value) frames.value = (d.link?.frames ?? []).slice(-80).reverse();
  } catch {
    D.value = null; // 后端不在线：顶栏已有提示，这里只清空
  }
}
poll();
const timer = window.setInterval(poll, 500);
onBeforeUnmount(() => clearInterval(timer));

const st = computed(() => D.value?.status ?? null);
const link = computed(() => D.value?.link ?? null);
const online = computed(() => !!st.value?.connected);
const synced = computed(() => !!st.value?.synced);
const counters = computed(() => st.value?.counters ?? {});

const STATE_TEXT: Record<string, string> = {
  stopped: "已停止",
  running: "运行中",
  paused: "已暂停",
  fault: "故障",
  valve_test: "喷阀检测中",
  cleaning: "清灰中",
  unknown: "未知",
};
const num = (v: any, digits = 1) => (v == null ? "—" : Number(v).toFixed(digits));
const onTime = computed(() => {
  const rx = counters.value.eject_rx ?? 0;
  return rx > 0 ? Math.round(((counters.value.eject_done ?? 0) / rx) * 100) + "%" : "—";
});
const INFO = computed(() => [
  ["串口", link.value?.port ?? "—"],
  ["波特率", link.value?.baudrate ?? "—"],
  ["下位机状态", online.value ? STATE_TEXT[st.value.state] ?? st.value.state : "—"],
  ["应答延迟", online.value ? num(st.value.rtt_ms) + " ms" : "—"],
  ["对时波动", synced.value ? num(st.value.sync_jitter_ms, 2) + " ms" : "—"],
  ["气压", st.value?.pressure == null ? "无传感器" : num(st.value.pressure / 10) + " kPa"],
  ["排队条数", st.value?.queue_len ?? "—"],
  ["重连 / 应答超时", `${st.value?.reconnects ?? 0} / ${st.value?.ack_timeouts ?? 0}`],
  ["校验错误", link.value?.link?.crc_errors ?? 0],
  ["固件指令", link.value?.profile === "basic" ? "仅心跳 / 喷阀 / 单阀" : "全部"],
  ["状态帧长度", online.value ? `${link.value?.status_len ?? "—"} / ${link.value?.status_expect_len ?? "—"} 字节` : "—"],
]);
const shortStatus = computed(() => online.value && (link.value?.status_len ?? 0) < (link.value?.status_expect_len ?? 0));
// 主机这边：发出的条数，和其中来不及的
const SENT = computed(() => {
  const p = sentSnap.value ?? {};
  return [
    ["主机已发", p.eject_sent ?? 0, false],
    ["来不及、晚开了阀", p.eject_shifted ?? 0, true],
    ["太晚、没发", p.eject_too_late ?? 0, true],
    ...(V.value?.neighbor ? [["看邻居补发", p.neighbor_extended ?? 0, false]] : []),
  ] as [string, number, boolean][];
});
const COUNTERS = [
  ["eject_rx", "收到"],
  ["eject_done", "按时完成"],
  ["eject_partial", "只吹到后半段"],
  ["eject_late", "迟到作废"],
  ["eject_dropped", "其它作废"],
];

// ---- 手动吹气 ----
const L = computed(() => S.params?.limits ?? {});
const holeRange = computed<[number, number]>(() => L.value.valve_test?.hole ?? [1, 64]);
const first = ref(holeRange.value[0]);
const last = ref(holeRange.value[0]);
const duration = ref<number>(S.params?.valve?.test_blow ?? 20);
const interval = ref(200);
const maxBlow = computed<number>(() => S.params?.valve?.max_blow ?? 200);
const testJob = computed(() => activeJobs.value.find((j) => j.type === "valve_test") ?? null);
const canBlow = computed(() => online.value && !busy.value && !testJob.value && first.value <= last.value);

const blow = () =>
  run(
    () => post("/mcu/debug/blow", { first: first.value, last: last.value, duration_ms: duration.value }),
    first.value === last.value ? `已吹 ${first.value} 号` : `已吹 ${first.value}~${last.value} 号`,
  );
const cycle = () =>
  run(
    () => post("/valve/test/cycle", { from: first.value, to: last.value, interval_ms: interval.value, duration_ms: duration.value }),
    "逐个轮吹已开始",
  );
const stopCycle = () => run(() => post("/valve/test/stop"), "已停止");
async function reset() {
  if (!(await confirm("喷阀复位", "确定要复位喷阀驱动吗？"))) return;
  if (await run(() => post("/valve/reset"))) toast("喷阀已复位");
}

// ---- 时序参数 ----
const V = computed(() => S.params?.valve ?? null);
const TIMING = [
  { key: "delay", label: "延时", hint: "相机到喷嘴", decimal: false },
  { key: "lead", label: "提前量", hint: "提前开阀", decimal: true },
  { key: "lag", label: "滞后量", hint: "尾部过后多吹", decimal: true },
  { key: "min_blow", label: "最短吹气", hint: "小石头至少吹这么久", decimal: true },
  { key: "fixed_blow", label: "维持吹气时长", hint: "0=按石头长度", decimal: true },
  { key: "early_ms", label: "抢先吹", hint: "露出这么久先判断，0=关", decimal: true },
  { key: "send_margin", label: "最小余量", hint: "来不及时晚这么久开阀", decimal: true },
  { key: "max_blow", label: "时长上限", hint: "单次最长，下发下位机", decimal: true },
];
// 每颗吹固定时长时，按石头长度算关阀时刻的两项用不上
const unused = (key: string) => V.value?.fixed_blow > 0 && (key === "lag" || key === "min_blow");
// 看邻居定宽窄：要同时开着按形状吹、维持吹气时长为 0 才起作用。起作用时提前量、滞后量各变成"挨着好料 ~ 空着"两个数
const nbOn = computed(() => !!V.value?.neighbor && !!V.value?.by_shape && !(V.value?.fixed_blow > 0));
type Row = { key: string; label: string; hint: string; decimal: boolean; key2?: string };
const NEIGHBOR_ROWS: Row[] = [
  { key: "delay", label: "延时", hint: "相机到喷嘴", decimal: false },
  { key: "neighbor_lead_min", key2: "neighbor_lead_max", label: "提前量", hint: "挨着好料 ~ 前面空着", decimal: true },
  { key: "neighbor_lag_min", key2: "neighbor_lag_max", label: "滞后量", hint: "挨着好料 ~ 后面空着", decimal: true },
  { key: "neighbor_guard", label: "离好料留空", hint: "吹气离好料至少这么久", decimal: true },
  { key: "neighbor_min_blow", label: "最短吹气", hint: "小石头至少吹这么久", decimal: true },
  { key: "early_ms", label: "抢先吹", hint: "露出这么久先判断，0=关", decimal: true },
  { key: "send_margin", label: "最小余量", hint: "来不及时晚这么久开阀", decimal: true },
  { key: "max_blow", label: "时长上限", hint: "单次最长，下发下位机", decimal: true },
];
const rows = computed<Row[]>(() => (nbOn.value ? NEIGHBOR_ROWS : TIMING));
async function setNeighbor(on: boolean) {
  if (!V.value || !!V.value.neighbor === on) return;
  if (!(await run(() => saveParams("valve", { neighbor: on })))) return;
  if (!on) toast("已改回固定的提前量、滞后量");
  else if (V.value?.fixed_blow > 0) toast("已打开；维持吹气时长要改成 0 才起作用");
  else toast("已改为看邻居定宽窄");
}
async function setShape(on: boolean) {
  if (!V.value || !!V.value.by_shape === on) return;
  if (await run(() => saveParams("valve", { by_shape: on }))) toast(on ? "已改为按形状吹" : "已改回整颗一起吹");
}
async function saveValve(key: string, value: number) {
  const r = await run(() => saveParams("valve", { [key]: value }));
  if (r) toastWarnings(r.warnings);
}
const fmtTime = (t: number) => {
  const d = new Date(t * 1000);
  const p = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${p(d.getMinutes())}:${p(d.getSeconds())}.${p(d.getMilliseconds(), 3)}`;
};
</script>

<template>
  <main class="main" style="display: grid; grid-template-columns: 300px minmax(0, 1fr) minmax(0, 1.15fr); gap: 14px">
    <!-- 左：链路状态与计数 -->
    <div style="display: flex; flex-direction: column; gap: 14px; min-height: 0">
      <section class="panel">
        <h2 class="ptitle">
          下位机
          <span class="chip" :class="online ? 'ok' : 'bad'">{{ online ? "在线" : "不在线" }}</span>
        </h2>
        <div style="display: flex; align-items: center; justify-content: space-between; min-height: 30px; font-size: 14px">
          <span>时钟同步</span>
          <span class="chip" :class="synced ? 'ok' : 'warn'">{{ synced ? "已同步" : "未同步" }}</span>
        </div>
        <div v-for="[k, v] in INFO" :key="k" style="display: flex; justify-content: space-between; gap: 10px; min-height: 26px; font-size: 14px; color: #30343b">
          <span style="color: #4a5260">{{ k }}</span>
          <span style="font-variant-numeric: tabular-nums; overflow: hidden; text-overflow: ellipsis; white-space: nowrap">{{ v }}</span>
        </div>
        <p v-if="!online" class="hint" style="margin: 8px 0 0; font-size: 13px; color: #8c1d14">收不到下位机的应答。检查板子是否上电、串口线是否接好（收发要交叉）、波特率是否一致。</p>
        <p v-else-if="st.faults?.length" class="hint" style="margin: 8px 0 0; font-size: 13px; color: #8c1d14">{{ st.faults.join("；") }}</p>
        <p v-if="shortStatus" class="hint" style="margin: 8px 0 0; font-size: 13px; color: #6b4200">下位机的状态帧比协议规定的短：能对时、能吹气，但缺的字段（气压、计数等）显示为 0。</p>
      </section>

      <section class="panel" style="flex: 1; min-height: 0">
        <h2 class="ptitle">喷阀指令计数 <span class="hint">自本次运行开始</span></h2>
        <template v-if="sentSnap">
          <div v-for="[label, v, warn] in SENT" :key="label" style="display: flex; justify-content: space-between; min-height: 28px; font-size: 15px">
            <span>{{ label }}</span>
            <b style="font-variant-numeric: tabular-nums" :style="{ color: warn && v > 0 ? '#8c1d14' : undefined }">{{ v }}</b>
          </div>
          <p class="hint" style="margin: 2px 0 8px; padding-bottom: 8px; font-size: 13px; border-bottom: 1px solid #c9cdd3">以上是主机发出的条数{{ D?.pipeline ? "" : "（上一次运行）" }}；以下是阀板回报的，固件不上报时都是 0。</p>
        </template>
        <div v-for="[k, label] in COUNTERS" :key="k" style="display: flex; justify-content: space-between; min-height: 28px; font-size: 15px">
          <span>{{ label }}</span>
          <b style="font-variant-numeric: tabular-nums">{{ counters[k] ?? 0 }}</b>
        </div>
        <div style="display: flex; justify-content: space-between; min-height: 32px; font-size: 16px; border-top: 1px solid #c9cdd3; margin-top: 6px; padding-top: 6px">
          <span>及时率</span>
          <b>{{ onTime }}</b>
        </div>
        <p class="hint" style="margin: 8px 0 0; font-size: 13px">“只吹到后半段”和“迟到作废”多，说明石头从相机到喷嘴的时间不够，指令来不及送到。</p>
        <p v-if="D?.pipeline?.line_rate_est" class="hint" style="margin: 6px 0 0; font-size: 13px">实测行频 {{ D.pipeline.line_rate_est }} 行/秒</p>
      </section>
    </div>

    <!-- 中：手动吹气与时序参数 -->
    <div style="display: flex; flex-direction: column; gap: 14px; min-height: 0">
      <section class="panel">
        <h2 class="ptitle">
          手动吹气
          <span v-if="testJob" class="chip warn">逐个轮吹中</span>
          <span v-else-if="busy" class="chip idle">运行中不能手动吹</span>
        </h2>
        <div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 14px">
          <div class="field" style="font-size: 15px"><span>从 <small>号</small></span><NumField title="起始喷嘴" :width="72" :value="first" :min="holeRange[0]" :max="holeRange[1]" @commit="(v) => (first = v)" /></div>
          <div class="field" style="font-size: 15px"><span>到 <small>号</small></span><NumField title="结束喷嘴" :width="72" :value="last" :min="holeRange[0]" :max="holeRange[1]" @commit="(v) => (last = v)" /></div>
          <div class="field" style="font-size: 15px"><span>时长 <small>ms</small></span><NumField title="吹气时长（毫秒）" decimal :width="72" :value="duration" :min="0.1" :max="maxBlow" @commit="(v) => (duration = v)" /></div>
        </div>
        <div style="display: flex; gap: 10px; margin-top: 8px">
          <button class="btn" style="flex: 1.4; height: 56px; font-size: 18px" :disabled="!canBlow" @click="blow">吹一次</button>
          <button class="btn ghost" style="flex: 1" :disabled="!online || busy" @click="reset">喷阀复位</button>
        </div>
        <div style="display: flex; align-items: center; gap: 10px; margin-top: 10px">
          <span style="font-size: 15px">间隔 <small class="hint">ms</small></span>
          <NumField title="轮吹间隔（毫秒）" :width="72" :value="interval" :min="1" :max="65535" @commit="(v) => (interval = v)" />
          <button class="btn" style="flex: 1" :disabled="!canBlow" @click="cycle">逐个轮吹</button>
          <button class="btn ghost" style="flex: 1" :disabled="!testJob" @click="stopCycle">停止</button>
        </div>
        <p v-if="first > last" class="hint" style="margin: 8px 0 0; font-size: 13px; color: #8c1d14">起始号不能大于结束号。</p>
        <p v-else class="hint" style="margin: 8px 0 0; font-size: 13px">“吹一次”把这一段喷嘴各吹一次。“逐个轮吹”从起始到结束一个一个吹，循环进行，用来查哪个阀不动。只能在已停止时使用。</p>
      </section>

      <section v-if="V" class="panel" style="flex: 1; min-height: 0; overflow-y: auto">
        <h2 class="ptitle">
          吹气时序 <span class="hint">毫秒，改完即生效</span>
          <span style="display: flex; align-items: center; gap: 6px; margin-left: auto; font-size: 14px; font-weight: 400">
            按形状吹
            <button class="btn sm shape" :class="{ ghost: !V.by_shape }" :aria-pressed="!!V.by_shape" @click="setShape(true)">开</button>
            <button class="btn sm shape" :class="{ ghost: !!V.by_shape }" :aria-pressed="!V.by_shape" @click="setShape(false)">关</button>
          </span>
        </h2>
        <div class="field timing" :style="{ opacity: V.by_shape ? 1 : 0.5 }">
          <span>看邻居定宽窄 <small>{{ V.by_shape ? "空着多吹，挨着好料少吹" : "要先打开按形状吹" }}</small></span>
          <span style="display: flex; gap: 6px">
            <button class="btn sm shape" :class="{ ghost: !V.neighbor }" :aria-pressed="!!V.neighbor" :disabled="!V.by_shape" title="看邻居定宽窄：开" @click="setNeighbor(true)">开</button>
            <button class="btn sm shape" :class="{ ghost: !!V.neighbor }" :aria-pressed="!V.neighbor" :disabled="!V.by_shape" title="看邻居定宽窄：关" @click="setNeighbor(false)">关</button>
          </span>
        </div>
        <div v-for="t in rows" :key="t.key" class="field timing" :style="{ opacity: unused(t.key) ? 0.5 : 1 }">
          <span>{{ t.label }} <small>{{ unused(t.key) ? "固定时长时不起作用" : t.hint }}<template v-if="!t.key2">，{{ L.valve?.[t.key]?.[0] }}~{{ L.valve?.[t.key]?.[1] }}</template></small></span>
          <span style="display: flex; align-items: center; gap: 4px">
            <NumField :title="t.label + (t.key2 ? '：挨着好料时' : '') + '（毫秒）'" :decimal="t.decimal" :width="t.key2 ? 64 : 84" :value="V[t.key]" :min="L.valve?.[t.key]?.[0] ?? 0" :max="L.valve?.[t.key]?.[1] ?? 800" @commit="(v) => saveValve(t.key, v)" />
            <template v-if="t.key2">
              ~
              <NumField :title="t.label + '：空着时（毫秒）'" :decimal="t.decimal" :width="64" :value="V[t.key2]" :min="L.valve?.[t.key2]?.[0] ?? 0" :max="L.valve?.[t.key2]?.[1] ?? 800" @commit="(v) => saveValve(t.key2!, v)" />
            </template>
          </span>
        </div>
        <p v-if="nbOn" class="hint" style="margin: 6px 0 0; font-size: 13px">后面那一段等看清了再补发，指令条数会多一些。</p>
        <p v-else-if="V.neighbor && V.by_shape" class="hint" style="margin: 6px 0 0; font-size: 13px; color: #8c1d14">看邻居已打开，但维持吹气时长不是 0，没有起作用。</p>
        <p v-else-if="V.by_shape" class="hint" style="margin: 6px 0 0; font-size: 13px">每个喷嘴只在石头经过它时打开，沾一点边的不开。最短吹气建议 5~8。</p>
        <p v-else class="hint" style="margin: 6px 0 0; font-size: 13px">开阀时刻 = 石头头部过相机 + 延时 − 提前量；{{ V.fixed_blow > 0 ? "关阀时刻 = 开阀时刻 + 维持吹气时长" : "关阀时刻 = 尾部过相机 + 延时 + 滞后量" }}。</p>
      </section>
    </div>

    <!-- 右：最近收发的帧 -->
    <section class="panel" style="display: flex; flex-direction: column; min-height: 0">
      <h2 class="ptitle">
        最近收发 <span class="hint">不含心跳；数据为十六进制</span>
        <button class="btn ghost sm" style="margin-left: auto" @click="paused = !paused">{{ paused ? "继续刷新" : "暂停刷新" }}</button>
      </h2>
      <div style="flex: 1; min-height: 0; overflow: auto; background: #fff; border-radius: 4px">
        <table class="tbl" style="font-size: 13px">
          <thead>
            <tr style="position: sticky; top: 0; background: #e4e7eb; text-align: left">
              <th style="padding: 6px 8px; width: 86px">时间</th>
              <th style="width: 52px; white-space: nowrap">方向</th>
              <th style="width: 150px">指令</th>
              <th>数据</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(f, i) in frames" :key="i" style="border-top: 1px solid #e4e7eb; vertical-align: top">
              <td style="padding: 5px 8px; font-variant-numeric: tabular-nums">{{ fmtTime(f.t) }}</td>
              <td :style="{ color: f.dir === 'tx' ? '#1a438f' : '#14602b', fontWeight: 600 }">{{ f.dir === "tx" ? "发" : "收" }}</td>
              <td style="word-break: break-all">{{ f.cmd }} <span class="hint">#{{ f.seq }}</span></td>
              <td style="font-family: ui-monospace, Menlo, Consolas, monospace; word-break: break-all; padding-right: 8px">{{ f.hex || "—" }}</td>
            </tr>
            <tr v-if="!frames.length">
              <td colspan="4" style="padding: 24px 8px; text-align: center; color: #4a5260">还没有收发记录。点“吹一次”试试。</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>
</template>

<style scoped>
/* 九行参数要在 800 高的屏幕上放得下；万一放不下，这一栏自己能滚动 */
.timing {
  font-size: 15px;
  min-height: 32px;
  padding: 0;
}
.shape {
  height: 26px;
  min-width: 44px;
  padding: 0 10px;
}
.timing :deep(input),
.timing :deep(button) {
  height: 30px;
  min-height: 0;
}
</style>
