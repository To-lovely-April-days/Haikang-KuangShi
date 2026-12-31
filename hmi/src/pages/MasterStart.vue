<script setup lang="ts">
// 总控开始页：运行 / 停止、各盒子状态（按层）、整台设备的统计。运行和停止的先后顺序由后端按流程走。
import { computed, ref, watch } from "vue";
import { ApiError, REASON_TEXT, post } from "../api";
import { LAYER_TEXT, S, layerBoxes, layerSum, layersInUse, refreshMachine } from "../store";
import { confirm, run, toast, toastError } from "../ui";

const M = computed(() => S.machine ?? {});
const state = computed<string>(() => M.value.state ?? "idle");
const pending = ref(false);

async function start() {
  if (pending.value || !M.value.can_start) return;
  pending.value = true;
  try {
    let force = false;
    if (M.value.need_confirm) {
      if (!(await askForce(M.value.faults ?? []))) return;
      force = true;
    }
    try {
      await post("/machine/start", { force });
    } catch (e) {
      // 点下去的一瞬间刚好出了通讯故障：照样先问一句
      if (e instanceof ApiError && e.detail?.reasons?.[0] === "NEED_CONFIRM" && !force) {
        if (await askForce(e.detail.faults ?? [])) await post("/machine/start", { force: true });
      } else throw e;
    }
    await refreshMachine();
  } catch (e) {
    toastError(e);
  } finally {
    pending.value = false;
  }
}
function askForce(faults: any[]) {
  const lines = faults.map((f) => `${f.source}：${f.text}`).join("\n");
  const board = faults.some((f) => f.key === "mainboard:OFFLINE") ? "\n主控板不在线时，总控不能开关供料，也不知道气压够不够。" : "";
  return confirm("有通讯故障", `${lines}\n${board}\n通讯故障可能导致分选效果差，如仍要分选请点“确定”。`);
}
async function stop() {
  if (pending.value) return;
  if (state.value === "running" && !(await confirm("停止运行", "确定要停止分选吗？", { okText: "停止" }))) return;
  pending.value = true;
  await run(() => post("/machine/stop"));
  await refreshMachine().catch(() => {});
  pending.value = false;
}

// 运行、清灰等流程结束后，有盒子没跟上就提示一次
watch(
  () => M.value.last?.time,
  (t, old) => {
    const last = M.value.last;
    if (!t || !old || !last) return;
    const boxes: any[] = last.failed_boxes ?? [];
    const why = (b: any) => (b.reasons ?? []).map((r: string) => REASON_TEXT[r]).filter(Boolean).join("；") || b.message || "";
    if (last.action === "start" && !last.ok) toast("没有运行：" + (last.message || "") + (boxes.length ? "（" + boxes.map((b) => `${b.id} 号 ${why(b)}`).join("；") + "）" : ""), "bad", 9000);
    else if (last.action === "start" && boxes.length) toast("已运行，但 " + boxes.map((b) => `${b.id} 号`).join("、") + "盒子没有运行", "warn", 8000);
    else if (last.action === "stop" && last.auto) toast(`${last.message}，已自动停止`, "bad", 9000);
    else if (last.action === "clean" && !last.ok) toast(last.message, "bad", 9000);
    if (last.action === "start" && last.ok && last.message) toast(last.message, "warn", 8000);
  },
);

const hint = computed(() => {
  const p = M.value.phase;
  const rem = p?.remaining_s != null && p.remaining_s > 0 ? `${Math.ceil(p.remaining_s)} 秒后` : "";
  switch (state.value) {
    case "starting":
      return p?.index === 1 ? `正在启动：各盒子已开始分选，${rem}自动打开供料。` : "正在启动：各盒子开始分选…";
    case "stopping":
      return p?.index === 1 ? `正在停止：供料已关，${rem}各盒子停止分选。` : "正在停止…";
    case "running":
      return "正在分选。点“停止”：先停供料，等皮带上的料走完再停分选。";
    case "cleaning":
      return "正在清灰，结束后自动恢复。";
    case "selftest":
      return "正在开机自检。";
    case "shutdown":
      return "正在关机。";
    default:
      if (M.value.locked) return "设备使用期限已到，输入授权码后才能运行。";
      if (M.value.blocked_by) return `${M.value.blocked_by}，“运行”不能点。恢复后自动可以运行。`;
      if (M.value.need_confirm) return "有通讯故障。仍可以点“运行”，会先问一句。";
      return "已停止，可以点“运行”开始分选。";
  }
});
const dur = (s: number) => (s >= 60 ? `${Math.floor(s / 60)} 分 ${String(s % 60).padStart(2, "0")} 秒` : `${s} 秒`);
const cleanText = computed(() => {
  const c = M.value.clean ?? {};
  if (c.next_in_s != null) return { label: "下次清灰", value: dur(c.next_in_s) + " 后" };
  return c.enabled ? { label: "自动清灰", value: `每 ${c.period_min} 分钟一次` } : { label: "自动清灰", value: "未启用" };
});

const statusOf = computed(() => {
  const m: Record<number, any> = {};
  for (const s of S.fleetStatus) m[s.id] = s;
  return m;
});
const RUN_TEXT: Record<string, { cls: string; text: string }> = {
  running: { cls: "ok", text: "运行中" },
  paused: { cls: "warn", text: "已暂停" },
  stopped: { cls: "idle", text: "已停止" },
  sampling: { cls: "warn", text: "采样中" },
  fault: { cls: "bad", text: "故障" },
};
function chip(b: any) {
  const st = statusOf.value[b.id];
  if (!st) return { cls: "idle", text: "查询中" };
  if (!st.online) return { cls: "bad", text: "掉线" };
  if (st.faults?.length) return { cls: "bad", text: "故障" };
  return RUN_TEXT[st.run_state] ?? { cls: "idle", text: st.run_state ?? "" };
}
const layers = computed(() =>
  layersInUse.value.map((key) => {
    const boxes = layerBoxes(key);
    const names = [...new Set(boxes.map((b) => statusOf.value[b.id]?.model?.name).filter(Boolean))];
    return { key, label: LAYER_TEXT[key], boxes, plan: names.length ? names.join("、") : "未调用", particles: layerSum(key, "particles_per_min"), blown: layerSum(key, "blown_per_min") };
  }),
);
const sum = (k: string) => layers.value.reduce((a, l) => a + layerSum(l.key, k), 0);
const running = computed(() => state.value === "running");
const runStyle = computed(() => (["running", "starting", "cleaning"].includes(state.value) ? "background:#1b4fa8;box-shadow:inset 0 0 0 4px #9cc0ff;color:#fff" : ""));
const alert = computed(() => (state.value === "idle" && M.value.blocked_by ? `${M.value.blocked_by}，不能分选。抓图训练、调参数可以照常进行。` : ""));
// 主控板不在线时，开关的实际状态无从得知，不能照着上次的设置显示
function outChip(key: string) {
  if (!M.value.mainboard?.connected) return { cls: "idle", text: "不知道" };
  return M.value.outputs?.[key] ? { cls: "ok", text: "已开" } : { cls: "idle", text: "已关" };
}
const stopOff = computed(() => pending.value || ["stopping", "selftest", "shutdown"].includes(state.value));
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 14px">
    <div v-if="alert" role="alert" style="margin: -18px -22px 0; background: #a3231b; color: #fff; font-size: 16px; padding: 10px 22px">{{ alert }}</div>
    <div style="display: flex; gap: 20px">
      <button class="btn big" :class="{ off: !M.can_start }" :style="(alert ? 'height:120px;' : '') + runStyle" :disabled="!M.can_start || pending" @click="start">运行</button>
      <button class="btn big" :class="{ off: stopOff }" :style="alert ? 'height:120px' : ''" :disabled="stopOff" @click="stop">停止</button>
    </div>
    <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px">
      <span class="hint" style="font-size: 14px">{{ hint }}</span>
      <span style="font-size: 14px; color: #30343b">{{ cleanText.label }} <b>{{ cleanText.value }}</b></span>
    </div>

    <div style="display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 16px; flex: 1; min-height: 0">
      <section class="panel" style="display: flex; flex-direction: column; gap: 8px; min-height: 0">
        <div v-if="!layers.length" style="margin: auto; font-size: 17px; color: #4a5260">还没有添加盒子。到“工程师 › 盒子管理”里填上各盒子的地址。</div>
        <template v-for="(l, i) in layers" :key="l.key">
          <h2 class="ptitle" :style="{ margin: i ? '6px 0 0' : '0' }">
            {{ l.label }}
            <span class="hint" style="font-size: 13px">方案：{{ l.plan }}<template v-if="running">　颗粒 {{ l.particles }}/分　吹出 {{ l.blown }}/分</template></span>
          </h2>
          <div style="display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 8px; flex: 1; min-height: 0">
            <div v-for="b in l.boxes" :key="b.id" class="tile" :class="{ off: chip(b).cls === 'bad' }">
              <b>{{ b.id }}<small>号</small></b>
              <span class="chip" :class="chip(b).cls">{{ chip(b).text }}</span>
              <span class="l">颗粒 {{ statusOf[b.id]?.run_state === "running" ? statusOf[b.id]?.stats?.particles_per_min ?? 0 : "—" }}/分</span>
              <span class="l">吹出 {{ statusOf[b.id]?.run_state === "running" ? statusOf[b.id]?.stats?.blown_per_min ?? 0 : "—" }}/分</span>
            </div>
          </div>
        </template>
      </section>

      <section class="panel" style="display: flex; flex-direction: column; gap: 10px">
        <h2 class="ptitle">本次运行统计 <span class="hint">{{ running ? "每几秒刷新" : "上次运行的结果" }}</span></h2>
        <div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px">
          <div><div class="hint">颗粒 / 分钟</div><div class="num">{{ running ? sum("particles_per_min") : 0 }}</div></div>
          <div><div class="hint">吹出 / 分钟</div><div class="num" style="color: #7a1586">{{ running ? sum("blown_per_min") : 0 }}</div></div>
        </div>
        <table class="tbl" style="margin-top: 4px">
          <tbody>
            <tr><td>主控板</td><td style="text-align: right"><span class="chip" :class="M.mainboard?.connected ? 'ok' : 'bad'">{{ M.mainboard?.connected ? "通讯正常" : "不在线" }}</span></td></tr>
            <tr><td>供料</td><td style="text-align: right"><span class="chip" :class="outChip('feeder').cls">{{ outChip("feeder").text }}</span></td></tr>
            <tr><td>喷阀气源</td><td style="text-align: right"><span class="chip" :class="outChip('valve').cls">{{ outChip("valve").text }}</span></td></tr>
            <tr>
              <td>气压</td>
              <td style="text-align: right">
                <span v-if="!M.mainboard?.connected" class="chip idle">不知道</span>
                <span v-else class="chip" :class="M.mainboard.pressure_low ? 'bad' : 'ok'">{{ M.mainboard.pressure_low ? "不足" : "正常" }}<template v-if="M.mainboard.pressure_kpa != null">　{{ M.mainboard.pressure_kpa }} kPa</template></span>
              </td>
            </tr>
            <tr v-if="M.run?.elapsed_s != null"><td>已运行</td><td style="text-align: right">{{ dur(M.run.elapsed_s) }}</td></tr>
          </tbody>
        </table>
        <div style="margin-top: auto; display: flex; justify-content: space-between; font-size: 13px; color: #394150">
          <span>累计颗粒 {{ sum("particles_total") }}</span><span>累计吹出 {{ sum("blown_total") }}</span>
        </div>
      </section>
    </div>
  </main>
</template>
