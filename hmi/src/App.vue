<script setup lang="ts">
// 外框：顶栏（状态色块 + 设备图标 + 方案）、侧栏导航、底栏。整屏按 1280×800 设计，等比缩放铺满窗口。
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { post } from "./api";
import { ENG_IDLE_MS, LAYER_TEXT, S, boxChip, cameraOk, captureJob, currentModel, deployedId, eng, faultText, faults, isMaster, kioskSettingsUrl, mcuOk, refreshFleetStatus, refreshLicense, refreshMachine, runChecks, runState, touchEng } from "./store";
import { confirm, run } from "./ui";
import Overlays from "./components/Overlays.vue";
import MasterOverlays from "./components/MasterOverlays.vue";

const scale = ref(1);
const offset = ref({ x: 0, y: 0 });
function fit() {
  const s = Math.min(window.innerWidth / 1280, window.innerHeight / 800);
  scale.value = s;
  offset.value = { x: (window.innerWidth - 1280 * s) / 2, y: (window.innerHeight - 800 * s) / 2 };
}
const now = ref(new Date());
let clock: number | undefined;
let fleetTimer: number | undefined;
let machineTimer: number | undefined;
let licenseTimer: number | undefined;
let engTimer: number | undefined;
onMounted(() => {
  fit();
  window.addEventListener("resize", fit);
  window.addEventListener("pointerdown", touchEng, true);
  clock = window.setInterval(() => (now.value = new Date()), 1000);
  // 工程师页 10 分钟没人碰就退出；正在某个盒子的界面里干活时不算（那里面的操作这边看不到）
  engTimer = window.setInterval(() => {
    if (eng.unlocked && !/^\/box\//.test(route.path) && Date.now() - eng.last > ENG_IDLE_MS) eng.unlocked = false;
  }, 5000);
});
onBeforeUnmount(() => {
  window.removeEventListener("resize", fit);
  window.removeEventListener("pointerdown", touchEng, true);
  for (const t of [clock, fleetTimer, machineTimer, licenseTimer, engTimer]) clearInterval(t);
});

// ---- 总控：首页选盒子、盒子管理、进入某个盒子（整屏内嵌它自己的界面）；每 3 秒刷新各盒子状态 ----
const route = useRoute();
const router = useRouter();
const MASTER_PATH = /^\/(m|m\/control|m\/adjust|m\/faults|eng|box\/\d+)$/;
watch(
  [isMaster, () => route.path, () => eng.unlocked],
  ([master, path, unlocked]) => {
    if (master && !MASTER_PATH.test(path)) router.replace("/m");
    // 各盒子自己的界面只给工程师用：没输过密码（或已自动退出）就回工程师页输密码
    else if (master && /^\/box\//.test(path) && !unlocked) router.replace("/eng");
    if (!master && MASTER_PATH.test(path) && S.fleet) router.replace("/");
  },
  { immediate: true },
);
const usedBoxes = computed<any[]>(() => (S.fleet?.boxes ?? []).filter((b: any) => b.host));
/** 正在看的那个盒子（路由 /box/N）；不是总控、没这个盒子或没填地址时为 null。 */
const embed = computed(() => {
  const m = /^\/box\/(\d+)$/.exec(route.path);
  if (!m || !isMaster.value) return null;
  const box = usedBoxes.value.find((b) => b.id === Number(m[1]));
  if (!box?.url) return null;
  const st = S.fleetStatus.find((s) => s.id === box.id);
  return { box, chip: boxChip(box, st), src: String(box.url) };
});
watch(
  () => [route.path, isMaster.value, S.fleet] as const,
  ([path, master, fleet]) => {
    // 地址被清掉或盒子号不存在：回到选择页
    if (master && fleet && /^\/box\//.test(path) && !embed.value) router.replace("/eng");
  },
);
watch(
  isMaster,
  (master) => {
    for (const t of [fleetTimer, machineTimer, licenseTimer]) clearInterval(t);
    if (!master) return;
    const tick = () => S.connected && refreshFleetStatus().catch(() => {});
    const tickMachine = () => S.connected && refreshMachine().catch(() => {});
    const tickLicense = () => S.connected && refreshLicense().catch(() => {});
    tick();
    tickMachine();
    tickLicense();
    fleetTimer = window.setInterval(tick, 3000);
    machineTimer = window.setInterval(tickMachine, 1000);
    licenseTimer = window.setInterval(tickLicense, 10000);
  },
  { immediate: true },
);
const fleetCount = computed(() => {
  const boxes: any[] = S.fleet?.boxes ?? [];
  const used = boxes.filter((b) => b.host);
  const online = S.fleetStatus.filter((s) => s.online).length;
  return { used: used.length, online, upper: used.filter((b) => b.layer === "upper").length, lower: used.filter((b) => b.layer === "lower").length };
});

function dur(sec: number): string {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h} 小时 ${String(m).padStart(2, "0")} 分` : `${m} 分 ${String(s % 60).padStart(2, "0")} 秒`;
}

const stateBlock = computed(() => {
  if (isMaster.value && runState.value !== "offline") {
    const m = S.machine;
    const c = fleetCount.value;
    if (!m?.enabled) return { cls: "stop", title: "总控", sub: "正在读取设备状态…" };
    const p = m.phase;
    const rem = p?.remaining_s != null && p.remaining_s > 0 ? `${Math.ceil(p.remaining_s)} 秒后` : "";
    switch (m.state) {
      case "running":
        return { cls: "run", title: "运行中", sub: "已运行 " + dur(m.run?.elapsed_s ?? 0) };
      case "starting":
        return { cls: "sample", title: "正在启动", sub: p?.index === 1 ? `盒子已开始分选，${rem}开始供料` : "各盒子开始分选" };
      case "stopping":
        return { cls: "sample", title: "正在停止", sub: p?.index === 1 ? `供料已关，${rem}停止分选` : "正在停下" };
      case "cleaning":
        return { cls: "sample", title: "清灰中", sub: "清灰结束后自动恢复" };
      case "selftest":
        return { cls: "sample", title: "开机自检", sub: "自检完成后才能分选" };
      case "shutdown":
        return { cls: "stop", title: "正在关机", sub: "请不要断电" };
    }
    if (m.locked) return { cls: "fault", title: "已到期", sub: "输入授权码后继续使用" };
    if (m.blocked_by) return { cls: "fault", title: m.blocked_by, sub: "不能分选，其它操作可以进行" };
    if (m.faults?.length) return { cls: "fault", title: "有故障", sub: `${m.faults[0].source}：${m.faults[0].text}` };
    if (!c.used) return { cls: "stop", title: "已停止", sub: "还没有添加盒子" };
    return { cls: "stop", title: "已停止", sub: "可以运行" };
  }
  switch (runState.value) {
    case "offline":
      return { cls: "fault", title: "未连接", sub: "连不上后端，正在重试…" };
    case "running":
      return { cls: "run", title: "运行中", sub: "已运行 " + dur(S.state?.stats?.elapsed_s) };
    case "paused":
      return { cls: "sample", title: "已暂停", sub: "继续识别，不吹气" };
    case "sampling": {
      const j = captureJob.value;
      return { cls: "sample", title: "采样中", sub: j ? `模型 ${j.model_id} › ${j.meta?.class ?? ""}，已采 ${S.captureCount} 张` : "正在采集样本" };
    }
    case "fault": {
      const f = faults.value[0];
      return { cls: "fault", title: "故障停机", sub: f ? faultText(f.code) + "，恢复后需重新点运行" : "设备故障" };
    }
    default: {
      const miss = runChecks.value.find((c) => !c.ok);
      return { cls: "stop", title: "已停止", sub: miss ? "不能运行：" + miss.label.replace("已", "未").replace("在线", "不在线") : "可以运行" };
    }
  }
});

const planName = computed(() => (deployedId.value == null ? "未调用方案" : currentModel.value?.name || `模型 ${deployedId.value}`));
const camLabel = computed(() => (cameraOk.value ? "相机" : "掉线"));
const mcuLabel = computed(() => (mcuOk.value ? "下位机" : "断线"));

const timeText = computed(() => {
  const d = S.state?.time ? new Date(S.state.time) : now.value;
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}/${p(d.getMonth() + 1)}/${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
});
const uptimeText = computed(() => {
  const s = Math.floor(S.state?.uptime_total_s ?? 0);
  return `${Math.floor(s / 86400)} 天 ${Math.floor((s % 86400) / 3600)} 时 ${Math.floor((s % 3600) / 60)} 分`;
});

const gotoBackendSettings = () => (location.href = kioskSettingsUrl);

async function save() {
  await run(() => post("/system/save"), "已保存并备份");
}
async function power() {
  if (isMaster.value) {
    if (await confirm("关机", "确定要关机吗？\n各盒子会先正常关机，然后整机断电，大约需要 1~2 分钟。", { okText: "关机", danger: true })) {
      await run(() => post("/machine/shutdown"));
      refreshMachine().catch(() => {});
    }
    return;
  }
  if (await confirm("关机", "确定要关机吗？\n后端会先停止运行，约 2 秒后关闭算力盒。", { okText: "关机", danger: true })) {
    await run(() => post("/system/shutdown"), "正在关机…");
  }
}

const NAV = [
  { to: "/", label: "开始", icon: "M7 4l13 8-13 8z", fill: true },
  { to: "/control", label: "运行控制", icon: "M4 7h10M18 7h2M4 17h2M10 17h10M16 5a2 2 0 100 4 2 2 0 000-4zM8 15a2 2 0 100 4 2 2 0 000-4z" },
  { to: "/samples", label: "图像", icon: "M3 5h18v14H3zM3 16l5-5 4 4 3-3 6 5" },
  { to: "/adjust", label: "调整", icon: "M6 4v16M12 4v16M18 4v16M4 9h4M10 15h4M16 8h4" },
  { to: "/camera", label: "功能", icon: "M3 7h13v10H3zM16 10l5-3v10l-5-3" },
  { to: "/blow", label: "吹气调试", icon: "M3 8h10a3 3 0 10-3-3M3 12h15a3 3 0 11-3 3M3 16h6" },
  { to: "/advanced", label: "高级设置", icon: "M12 9a3 3 0 100 6 3 3 0 000-6zM12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" },
];
const MASTER_NAV = [
  { to: "/m", label: "开始", icon: "M7 4l13 8-13 8z", fill: true },
  { to: "/m/control", label: "运行控制", icon: "M4 7h10M18 7h2M4 17h2M10 17h10M16 5a2 2 0 100 4 2 2 0 000-4zM8 15a2 2 0 100 4 2 2 0 000-4z", fill: false },
  { to: "/m/adjust", label: "调整", icon: "M6 4v16M12 4v16M18 4v16M4 9h4M10 15h4M16 8h4", fill: false },
  { to: "/eng", label: "工程师", icon: "M12 9a3 3 0 100 6 3 3 0 000-6zM12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1", fill: false },
];
const nav = computed(() => (isMaster.value ? MASTER_NAV : NAV));
</script>

<template>
  <div class="stage">
    <div id="screen" class="screen" :style="{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }">
      <header class="top" style="padding-left: 0">
        <div style="display: flex; align-items: stretch; height: 72px">
          <div class="brand" style="padding: 0 24px">
            <div class="brand-mark" aria-hidden="true">K</div>
            <div>
              <div class="brand-name">矿源科技</div>
              <div class="brand-sub">KUANGYUANKEJI</div>
            </div>
          </div>
          <div class="state" :class="stateBlock.cls">
            <b>{{ stateBlock.title }}</b><span>{{ stateBlock.sub }}</span>
          </div>
        </div>
        <div v-if="isMaster" class="top-mid" style="gap: 22px">
          <span class="plan">上层 {{ fleetCount.upper }} 个盒子　下层 {{ fleetCount.lower }} 个盒子</span>
        </div>
        <div v-else class="top-mid" style="gap: 22px">
          <span class="dev" :class="{ bad: !cameraOk }">
            <svg aria-hidden="true" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><rect x="3" y="7" width="13" height="10" rx="1" /><path d="M16 10l5-3v10l-5-3" /></svg>
            {{ camLabel }}<i aria-hidden="true"></i>
          </span>
          <span class="dev" :class="{ bad: !mcuOk }">
            <svg aria-hidden="true" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="1" /><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" /></svg>
            {{ mcuLabel }}<i aria-hidden="true"></i>
          </span>
          <span class="plan">{{ planName }}</span>
        </div>
        <div class="top-act">
          <button class="icon-btn" aria-label="保存" @click="save">
            <svg aria-hidden="true" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M4 4h13l3 3v13H4z" /><path d="M8 4v6h8V4M8 20v-6h8v6" /></svg>
          </button>
          <button class="icon-btn power" aria-label="关机" @click="power">
            <svg aria-hidden="true" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3v9" /><path d="M6.3 6.8a8 8 0 1 0 11.4 0" /></svg>
          </button>
        </div>
      </header>

      <nav class="side" aria-label="页面">
        <router-link v-for="n in nav" :key="n.to" class="nav" :to="n.to" active-class="" exact-active-class="on">
          <svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" :fill="n.fill ? 'currentColor' : 'none'" :stroke="n.fill ? 'none' : 'currentColor'" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path :d="n.icon" /></svg>
          <span>{{ n.label }}</span>
        </router-link>
        <span v-if="!isMaster" class="nav remote" aria-disabled="true" title="暂未开放">
          <svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20V5M6 11l6-6 6 6" /></svg>
          <span>远程协助</span>
        </span>
      </nav>

      <router-view v-if="S.ready" />
      <main v-else class="main" style="display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 18px; font-size: 20px; color: #4a5260">
        {{ S.connected ? "正在读取设备状态…" : "正在连接后端…" }}
        <button v-if="!S.connected && kioskSettingsUrl" class="btn ghost" @click="gotoBackendSettings">更换后端地址</button>
      </main>
      <div v-if="S.ready && !S.connected" class="offline-bar" role="alert">
        <span>和后端的连接断开了，正在自动重连。检查算力盒是否开机、网线是否插好。</span>
        <button v-if="kioskSettingsUrl" class="btn ghost sm" @click="gotoBackendSettings">更换后端地址</button>
      </div>

      <footer class="foot">
        <span>{{ S.connected ? "后端已连接" : "后端未连接，正在重试" }}　v{{ S.state?.version ?? "—" }}</span>
        <span :style="isMaster && S.machine?.faults?.length && route.path !== '/m/faults' ? 'margin-right: 200px' : ''">当前时间<b>{{ timeText }}</b>　　总运行时长<b>{{ uptimeText }}</b></span>
      </footer>

      <MasterOverlays v-if="isMaster && S.ready && S.connected" />
      <!-- 分选盒子：总控到期锁机时这里跟着锁，整屏挡住 -->
      <template v-if="!isMaster && S.ready && S.state?.locked">
        <div class="mask" style="z-index: 70"></div>
        <div class="dlg" role="alertdialog" aria-label="设备已锁定" style="z-index: 71; left: 390px; top: 270px; width: 500px">
          <div class="dlg-h">设备使用期限已到</div>
          <div class="dlg-b" style="font-size: 17px; line-height: 1.7">这台设备已经锁定，不能运行。<br />请在总控的屏幕上输入授权码，输入后这里自动解锁。</div>
        </div>
      </template>
      <Overlays />
    </div>

    <!-- 总控里进入某个盒子：整屏显示那个盒子自己的界面，顶上留一条返回和切换 -->
    <div v-if="embed" class="embed">
      <div class="embed-bar">
        <button class="embed-back" @click="router.push('/eng')">
          <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M15 5l-7 7 7 7" /></svg>
          返回工程师页
        </button>
        <b class="embed-title">{{ embed.box.id }} 号盒子</b>
        <span class="embed-sub">{{ LAYER_TEXT[embed.box.layer] }}　{{ embed.box.host }}</span>
        <span class="embed-state" :class="embed.chip.cls">{{ embed.chip.text }}</span>
        <span style="flex: 1"></span>
        <span class="embed-sub">切换</span>
        <button v-for="b in usedBoxes" :key="b.id" class="embed-no" :class="{ on: b.id === embed.box.id }" :aria-label="`切换到 ${b.id} 号盒子`" :aria-pressed="b.id === embed.box.id" @click="router.replace(`/box/${b.id}`)">{{ b.id }}</button>
      </div>
      <iframe :key="embed.box.id" class="embed-frame" :src="embed.src" :title="`${embed.box.id} 号盒子的控制界面`"></iframe>
    </div>
  </div>
</template>
