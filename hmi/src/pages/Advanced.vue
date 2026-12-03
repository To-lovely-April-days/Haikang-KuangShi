<script setup lang="ts">
// 高级设置页：给料速度、设备检测、类别名称、系统信息、保存与电源。
import { computed, onBeforeUnmount, ref } from "vue";
import { get, post, put } from "../api";
import { S, kioskSettingsUrl, mcuOk, refreshClasses, refreshModels, refreshParams, runState, saveParams } from "../store";
import { confirm, run, toast, toastWarnings } from "../ui";
import NumField from "../components/NumField.vue";

// ---- 给料 ----
const speeds = computed<number[]>(() => S.params?.feed?.speeds ?? []);
const speedLim = computed<[number, number]>(() => S.params?.limits?.feed?.speed ?? [0, 100]);
async function setSpeed(i: number, v: number) {
  const next = speeds.value.slice();
  next[i] = v;
  const r = await run(() => saveParams("feed", { speeds: next }));
  if (r) toastWarnings(r.warnings);
}
const feedSync = computed(() => {
  if (!mcuOk.value) return { cls: "bad", text: "下位机不在线" };
  if (S.paramSync.feed?.mcu_ack === false) return { cls: "warn", text: "等待下位机确认" };
  return { cls: "ok", text: "下位机已确认" };
});

// ---- 设备检测 ----
const diag = ref<any>(null);
const checking = ref(false);
async function loadDiag(recheck = false) {
  checking.value = true;
  try {
    diag.value = recheck ? await post("/diagnostics/camera/recheck") : await get("/diagnostics/camera");
  } catch {
    /* 保留上次结果 */
  }
  checking.value = false;
}
loadDiag();
const STEP_CHIP: Record<string, { cls: string; text: string }> = { ok: { cls: "ok", text: "通过" }, fail: { cls: "bad", text: "未通过" }, wait: { cls: "idle", text: "等待" } };

// ---- 系统信息 ----
const info = ref<any>(null);
async function loadInfo() {
  try {
    info.value = await get("/system/info");
  } catch {
    /* 忽略 */
  }
}
loadInfo();
const timer = window.setInterval(() => {
  loadInfo();
  if (!checking.value) loadDiag();
}, 5000);
onBeforeUnmount(() => clearInterval(timer));

const gb = (mb?: number) => (mb == null ? "—" : (mb / 1024).toFixed(0) + " GB");
const diskLow = computed(() => info.value && info.value.disk_free_mb < 2048);
const maxTemp = computed(() => {
  const t = Object.values(info.value?.temperatures_c ?? {}) as number[];
  return t.length ? Math.round(Math.max(...t)) + " ℃" : "—";
});
const ips = computed(() =>
  Object.values(info.value?.ips ?? {})
    .flat()
    .filter((ip: any) => !String(ip).startsWith("127.") && !String(ip).startsWith("172.17."))
    .join("　"),
);

// ---- 类别名称 ----
const editNames = ref<string[] | null>(null);
const anyTrained = computed(() => S.models.some((m) => m.trained_at));
const namesLock = computed(() => (runState.value !== "stopped" ? "需要先停止运行" : anyTrained.value ? "已有训练过的方案，不能再改类别名称" : ""));
async function saveNames() {
  const names = (editNames.value ?? []).map((n) => n.trim());
  if (names.some((n) => !n)) return toast("类别名称不能为空", "bad");
  if (new Set(names).size !== names.length) return toast("类别名称不能重复", "bad");
  if (!(await confirm("修改类别名称", `确定把类别名称改成：${names.join("、")}？`))) return;
  if (await run(() => put("/config/classes", { class_names: names }), "类别名称已保存")) {
    editNames.value = null;
    await run(async () => {
      await refreshClasses();
      await refreshModels();
      await refreshParams();
    });
  }
}

// ---- 更换后端地址（只在显示盒子的全屏界面里有）----
async function changeBackend() {
  if (!(await confirm("更换后端地址", "要去修改这台屏幕连接的后端地址吗？\n只影响这台屏幕，不会改后端盒子自己的地址。", { okText: "去修改" }))) return;
  location.href = kioskSettingsUrl;
}

// ---- 保存与电源 ----
const save = () => run(() => post("/system/save"), "已保存并备份");
async function power(action: "shutdown" | "reboot") {
  const name = action === "shutdown" ? "关机" : "重启";
  if (!(await confirm(name, `确定要${name}算力盒吗？\n后端会先停止运行，约 2 秒后${name}。`, { okText: name, danger: true }))) return;
  await run(() => post(`/system/${action}`), `正在${name}…`);
}
</script>

<template>
  <main class="main" style="display: grid; grid-template-columns: 330px minmax(0, 1fr) minmax(0, 1fr); gap: 16px">
    <section class="panel" style="display: flex; flex-direction: column; min-height: 0">
      <h2 class="ptitle">流量控制 <span class="chip" :class="feedSync.cls">{{ feedSync.text }}</span></h2>
      <div style="overflow: auto; flex: 1">
        <div v-for="(v, i) in speeds" :key="i" class="field" style="min-height: 52px">
          <span>给料 {{ i + 1 }} <small v-if="i === 0">{{ speedLim[0] }}~{{ speedLim[1] }}</small></span>
          <NumField :title="'给料 ' + (i + 1) + ' 速度'" :value="v" :min="speedLim[0]" :max="speedLim[1]" @commit="(n) => setSpeed(i, n)" />
        </div>
      </div>
    </section>

    <div style="display: flex; flex-direction: column; gap: 16px; min-height: 0">
      <section class="panel">
        <h2 class="ptitle">设备检测 <button class="btn ghost sm" :disabled="checking" @click="loadDiag(true)">{{ checking ? "检测中…" : "重新检测" }}</button></h2>
        <table class="tbl">
          <tbody>
            <tr v-for="s in diag?.steps ?? []" :key="s.key">
              <td>
                {{ s.title }}
                <div v-if="s.status !== 'ok' && s.detail" style="font-size: 12px; color: #8c1d14; padding-bottom: 6px">{{ s.detail }}</div>
                <span v-else-if="s.detail" style="font-size: 12px; color: #4a5260">　{{ s.detail }}</span>
              </td>
              <td style="text-align: right; width: 96px"><span class="chip" :class="(STEP_CHIP[s.status] ?? STEP_CHIP.wait).cls">{{ (STEP_CHIP[s.status] ?? STEP_CHIP.wait).text }}</span></td>
            </tr>
            <tr>
              <td>下位机</td>
              <td style="text-align: right"><span class="chip" :class="mcuOk ? 'ok' : 'bad'">{{ mcuOk ? "已连接" : "未连接" }}</span></td>
            </tr>
          </tbody>
        </table>
        <p v-if="diag && !diag.online" class="hint" style="margin: 8px 0 0; font-size: 13px">详细处理步骤：用电脑浏览器打开算力盒地址（不带 /hmi）查看检测页。</p>
      </section>
      <section class="panel" style="flex: 1; display: flex; flex-direction: column; gap: 8px">
        <h2 class="ptitle">
          类别名称
          <button v-if="!editNames" class="btn ghost sm" :disabled="!!namesLock" @click="editNames = S.classNames.slice()">修改</button>
        </h2>
        <div v-if="!editNames" class="tabs">
          <span v-for="c in S.classNames" :key="c" class="chip idle plain" style="height: 36px; font-size: 16px">{{ c }}</span>
        </div>
        <template v-else>
          <div class="tabs">
            <input v-for="(_, i) in editNames" :key="i" v-model="editNames[i]" class="textin" :aria-label="'类别 ' + (i + 1) + ' 名称'" maxlength="12" style="width: 88px; text-align: center" />
          </div>
          <div style="display: flex; gap: 10px">
            <button class="btn" @click="saveNames">保存</button>
            <button class="btn ghost" @click="editNames = null">取消</button>
          </div>
        </template>
        <p class="hint" style="margin: 0; font-size: 13px">{{ namesLock ? "现在不能修改：" + namesLock + "。" : "可以改成矿石的实际叫法。有方案训练过以后就不能再改。" }}</p>
      </section>
    </div>

    <div style="display: flex; flex-direction: column; gap: 16px; min-height: 0">
      <section class="panel" style="flex: 1">
        <h2 class="ptitle">系统信息</h2>
        <table class="tbl">
          <tbody>
            <tr><td>程序版本</td><td style="text-align: right">{{ info?.version ?? "—" }}</td></tr>
            <tr><td>算力盒地址</td><td style="text-align: right; font-size: 13px">{{ ips || "—" }}</td></tr>
            <tr>
              <td>磁盘剩余</td>
              <td style="text-align: right" :style="diskLow ? 'color:#8c1d14;font-weight:600' : ''">{{ gb(info?.disk_free_mb) }} / {{ gb(info?.disk_total_mb) }}</td>
            </tr>
            <tr><td>处理器 / 内存</td><td style="text-align: right">{{ Math.round(info?.cpu_percent ?? 0) }}% / {{ Math.round(info?.mem_percent ?? 0) }}%</td></tr>
            <tr><td>温度</td><td style="text-align: right">{{ maxTemp }}</td></tr>
            <tr>
              <td>开机自启动</td>
              <td style="text-align: right"><span class="chip" :class="diag?.autostart ? 'ok' : 'warn'">{{ diag?.autostart ? "已开启" : "未开启" }}</span></td>
            </tr>
          </tbody>
        </table>
        <p v-if="diskLow" class="hint" style="margin: 8px 0 0; font-size: 13px; color: #8c1d14">磁盘空间快满了，空间不足时不能再采样。请删除不用的方案。</p>
      </section>
      <section class="panel">
        <h2 class="ptitle">保存与电源</h2>
        <div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px">
          <button class="btn" @click="save">保存备份</button>
          <button class="btn ghost" @click="power('reboot')">重启</button>
          <button class="btn danger" @click="power('shutdown')">关机</button>
        </div>
        <p class="hint" style="margin: 8px 0 0; font-size: 13px">参数每次修改都已自动保存；“保存备份”另存一份。</p>
        <button v-if="kioskSettingsUrl" class="btn ghost" style="width: 100%; margin-top: 10px" @click="changeBackend">更换后端地址</button>
      </section>
    </div>
  </main>
</template>
