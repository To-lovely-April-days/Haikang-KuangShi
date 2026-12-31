<script setup lang="ts">
// 工程师页（只在总控上）：先输密码。里面是进入各盒子自己的界面、盒子管理和部署、故障信息、设备加密、系统信息。
import { computed, onBeforeUnmount, ref } from "vue";
import { useRouter } from "vue-router";
import { errorText, get, post, put } from "../api";
import { S, dialogs, eng, engTab, kioskSettingsUrl, refreshLicense } from "../store";
import { confirm, run, toast } from "../ui";
import NumField from "../components/NumField.vue";
import PinDialog from "../components/PinDialog.vue";
import Boxes from "./Boxes.vue";
import Faults from "./Faults.vue";
import Fleet from "./Fleet.vue";

const router = useRouter();
const TABS = [
  { key: "boxes", label: "进入盒子" },
  { key: "fleet", label: "盒子与部署" },
  { key: "faults", label: "故障信息" },
  { key: "lock", label: "设备加密" },
  { key: "system", label: "系统信息" },
];

// ---- 登录 ----
const pinError = ref("");
const pinBusy = ref(false);
async function login(pwd: string) {
  pinBusy.value = true;
  try {
    await post("/engineer/login", { password: pwd });
    eng.unlocked = true;
    eng.last = Date.now();
    pinError.value = "";
  } catch (e) {
    // 连着输错两次时文字一样：末尾轮流加个空格，让输入框知道又错了一次、清空重输
    const text = errorText(e);
    pinError.value = pinError.value === text ? text + " " : text;
  }
  pinBusy.value = false;
}

// ---- 设备加密 ----
const L = computed(() => S.license ?? {});
const group = (s: string) => (s || "").replace(/(\d{4})(?=\d)/g, "$1 ");
const LICENSE_STATE: Record<string, { cls: string; text: string }> = {
  off: { cls: "idle", text: "未加密" },
  active: { cls: "warn", text: "分期中" },
  expired: { cls: "bad", text: "已到期" },
  permanent: { cls: "ok", text: "永久" },
};
const licState = computed(() => LICENSE_STATE[L.value.state] ?? LICENSE_STATE.off);
async function setRemind(v: number) {
  const r = await run(() => put("/license", { remind_days: v }));
  if (r) S.license = r;
}
// 改密码：原密码 → 新密码 → 再输一遍
const pwdStep = ref<"" | "old" | "new" | "again">("");
const pwdOld = ref("");
const pwdNew = ref("");
const pwdError = ref("");
const PWD_TITLE = { old: "输入原来的密码", new: "输入新密码", again: "再输一遍新密码" };
async function pwdSubmit(v: string) {
  pwdError.value = "";
  if (pwdStep.value === "old") {
    try {
      await post("/engineer/login", { password: v });
      pwdOld.value = v;
      pwdStep.value = "new";
    } catch (e) {
      pwdError.value = errorText(e);
    }
  } else if (pwdStep.value === "new") {
    pwdNew.value = v;
    pwdStep.value = "again";
  } else {
    if (v !== pwdNew.value) {
      pwdError.value = "两次输入的不一样，请重新输入新密码";
      pwdStep.value = "new";
      return;
    }
    if (await run(() => post("/engineer/password", { old: pwdOld.value, new: v }), "工程师密码已修改")) pwdStep.value = "";
  }
}

// ---- 系统信息 ----
const info = ref<any | null>(null);
async function loadInfo() {
  try {
    info.value = await get("/system/info");
  } catch {
    /* 保留上次的 */
  }
}
loadInfo();
refreshLicense().catch(() => {});
const timer = window.setInterval(loadInfo, 5000);
onBeforeUnmount(() => clearInterval(timer));
const M = computed(() => S.machine ?? {});
const ips = computed(() => Object.entries(info.value?.ips ?? {}).map(([k, v]) => `${k} ${(v as string[]).join("、")}`).join("　") || "—");
const temps = computed(() => Object.values(info.value?.temperatures_c ?? {}).map(Number));
async function toggleLight() {
  const on = !M.value.outputs?.light;
  if (!(await confirm(on ? "开灯" : "关灯", on ? "确定要开灯吗？" : "关灯后相机拍不到石头，不能分选和抓图。检修完记得再打开。确定要关灯吗？"))) return;
  const r = await run(() => post("/machine/outputs", { light: on }));
  if (r && S.machine) S.machine.outputs = r.outputs;
  if (r && !r.mcu_ack) toast("主控板没有应答，连上后自动补发", "warn", 6000);
}
</script>

<template>
  <div class="eng">
    <template v-if="eng.unlocked">
      <div class="subtabs">
        <button v-for="t in TABS" :key="t.key" class="tab" :class="{ on: engTab === t.key }" @click="engTab = t.key">{{ t.label }}</button>
      </div>
      <Boxes v-if="engTab === 'boxes'" />
      <Fleet v-else-if="engTab === 'fleet'" />
      <Faults v-else-if="engTab === 'faults'" embedded />

      <main v-else-if="engTab === 'lock'" class="main" style="display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 16px">
        <section class="panel" style="display: flex; flex-direction: column; gap: 6px">
          <h2 class="ptitle">授权状态 <span class="chip" :class="licState.cls">{{ licState.text }}</span></h2>
          <div class="field"><span>本机机器码</span><span class="mono">{{ group(L.machine_code) }}</span></div>
          <div class="field"><span>到期日期</span><b style="font-size: 20px">{{ L.expires_on ?? (L.state === "permanent" ? "永久" : "—") }}</b></div>
          <div class="field"><span>还剩</span><b style="font-size: 20px">{{ L.days_left != null ? L.days_left + " 天" : "—" }}</b></div>
          <div class="field"><span>提前提醒 <small>天，1~30</small></span><NumField title="提前几天提醒" :value="L.remind_days" :min="1" :max="30" @commit="setRemind" /></div>
          <div class="field"><span>设备上的日期 <small>到期按它算</small></span><span>{{ L.today ?? "—" }}</span></div>
          <div style="margin-top: auto; display: flex; gap: 10px"><button class="btn" style="flex: 1" @click="dialogs.code = true">输入授权码</button></div>
          <p class="hint" style="margin: 6px 0 0; font-size: 13px">加密、续期、永久解锁都在这里输入授权码。授权码由发码工具根据机器码生成，只对这一台设备有效。</p>
        </section>
        <section class="panel" style="display: flex; flex-direction: column; gap: 10px">
          <h2 class="ptitle">授权码怎么用</h2>
          <table class="tbl" style="font-size: 14px">
            <tbody>
              <tr><td style="width: 96px; font-weight: 600">出厂加密</td><td>用工具生成一个“用到某一天”的码，在这里输入。之后设备到那一天就锁</td></tr>
              <tr><td style="font-weight: 600">续期</td><td>客户付一期款后，再生成一个到下一期日期的码发给他，他在锁机窗口里输入</td></tr>
              <tr><td style="font-weight: 600">永久解锁</td><td>付清后生成“永久”的码。输入后不再锁机</td></tr>
            </tbody>
          </table>
          <p class="hint" style="margin: 0; font-size: 13px">到期那一刻如果正在分选，不会中途停下；等这次停止以后才锁。锁机时各盒子自己的界面也一起锁。</p>
          <div style="margin-top: auto; display: flex; gap: 10px"><button class="btn ghost" style="flex: 1" @click="(pwdError = ''), (pwdStep = 'old')">修改工程师密码</button></div>
        </section>
      </main>

      <main v-else class="main" style="display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px">
        <section class="panel">
          <h2 class="ptitle">总控</h2>
          <table class="tbl" style="font-size: 15px">
            <tbody>
              <tr><td style="width: 120px">程序版本</td><td>{{ info?.version ?? S.state?.version ?? "—" }}</td></tr>
              <tr><td>主机名</td><td>{{ info?.hostname ?? "—" }}</td></tr>
              <tr><td>地址</td><td style="font-size: 13px">{{ ips }}</td></tr>
              <tr><td>硬盘剩余</td><td>{{ info ? Math.round(info.disk_free_mb / 1024) + " GB" : "—" }}</td></tr>
              <tr><td>温度</td><td>{{ temps.length ? Math.round(Math.max(...temps)) + " ℃" : "—" }}</td></tr>
            </tbody>
          </table>
          <div v-if="kioskSettingsUrl" style="margin-top: 14px"><a class="btn ghost" :href="kioskSettingsUrl">更换后端地址</a></div>
        </section>
        <section class="panel" style="display: flex; flex-direction: column; gap: 12px">
          <h2 class="ptitle">主控板 <span class="chip" :class="M.mainboard?.connected ? 'ok' : 'bad'">{{ M.mainboard?.connected ? "通讯正常" : "不在线" }}</span></h2>
          <table class="tbl" style="font-size: 15px">
            <tbody>
              <tr><td style="width: 120px">接口</td><td>{{ S.state?.mcu?.port || "—" }}</td></tr>
              <tr><td>气压</td><td>{{ !M.mainboard?.connected ? "—" : M.mainboard.pressure_low ? "不足" : "正常" }}<template v-if="M.mainboard?.pressure_kpa != null">　{{ M.mainboard.pressure_kpa }} kPa</template></td></tr>
            </tbody>
          </table>
          <button class="toggle" :class="M.mainboard?.connected && M.outputs?.light ? 'on' : 'offs'" :aria-pressed="!!M.mainboard?.connected && !!M.outputs?.light" :disabled="!M.mainboard?.connected" style="margin-top: 6px" @click="toggleLight">灯光<span>{{ !M.mainboard?.connected ? "主控板不在线" : M.outputs?.light ? "已开" : "已关" }}</span></button>
          <p class="hint" style="margin: 0; font-size: 13px">灯光开机就亮，平时不用关。只在检修时关，关了以后不能分选和抓图；下次开机自动恢复亮。</p>
        </section>
      </main>
      <PinDialog v-if="pwdStep" :title="PWD_TITLE[pwdStep]" hint="4~12 位数字" :error="pwdError" @submit="pwdSubmit" @cancel="pwdStep = ''" />
    </template>

    <template v-else>
      <main class="main"></main>
      <PinDialog title="工程师密码" :error="pinError" :busy="pinBusy" @submit="login" @cancel="router.replace('/m')" />
    </template>
  </div>
</template>
