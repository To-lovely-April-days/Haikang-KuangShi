// 全局状态：后端状态快照 + 事件流。页面只读这里的数据，写操作走 api.ts 后再刷新。
import { computed, reactive, ref } from "vue";
import { get, put, wsUrl } from "./api";

export interface Job {
  job_id: string;
  type: string;
  model_id?: number | null;
  status: string;
  progress: number;
  stage?: string | null;
  message?: string | null;
  result?: any;
  meta?: any;
}

export const S = reactive({
  ready: false,
  connected: false, // 事件流是否连着（= 后端是否在线）
  state: null as any,
  params: null as any,
  classNames: [] as string[],
  maxModels: 7,
  models: [] as any[],
  cameras: [] as any[],
  backgrounds: {} as Record<number, any>,
  jobs: {} as Record<string, Job>,
  paramSync: {} as Record<string, { mcu_ack: boolean; error: string | null }>,
  captureCount: 0, // 当前采样任务已采张数（capture_sample 事件）
  fleet: null as any, // GET /fleet：本机角色 + 盒子名单（总控才有名单）
  fleetStatus: [] as any[], // GET /fleet/status：各盒子在线状态（总控定时刷新）
  machine: null as any, // GET /machine：整机流程状态（总控每秒刷新）
  license: null as any, // GET /license：授权状态（总控定时刷新）
});

/** 工程师页面的登录状态：只在这次打开界面期间有效，10 分钟不操作自动退出。 */
export const eng = reactive({ unlocked: false, last: 0 });
export const ENG_IDLE_MS = 10 * 60 * 1000;
/** 总控的几个全局弹窗开关：code = 输入授权码；remindSeen = 这次打开界面已经提醒过到期了。 */
/** 工程师页上次停在哪个标签（从盒子界面返回时回到原处）。 */
export const engTab = ref("boxes");
export const dialogs = reactive({ code: false, remindSeen: false });
export function touchEng() {
  if (eng.unlocked) eng.last = Date.now();
}

// 显示盒子的全屏启动页会带上 ?kiosk=<本地设置服务端口>；记在会话里，供"更换后端地址"入口使用
function readKioskPort(): string {
  try {
    const q = new URLSearchParams(location.search).get("kiosk");
    if (q && /^\d{1,5}$/.test(q)) sessionStorage.setItem("kiosk", q);
    return sessionStorage.getItem("kiosk") ?? "";
  } catch {
    return "";
  }
}
/** 本机"后端地址设置页"的地址；不是从显示盒子的全屏启动页进来的（比如电脑浏览器）则为空。 */
export const kioskSettingsUrl = (() => {
  const port = readKioskPort();
  return port ? `http://127.0.0.1:${port}/?edit=1` : "";
})();

type Listener = (data: any) => void;
const listeners: Record<string, Set<Listener>> = {};
/** 订阅事件流里的某类事件；返回取消订阅函数。 */
export function onEvent(type: string, fn: Listener): () => void {
  (listeners[type] ??= new Set()).add(fn);
  return () => listeners[type].delete(fn);
}
function emit(type: string, data: any) {
  listeners[type]?.forEach((fn) => {
    try {
      fn(data);
    } catch (e) {
      console.error(e);
    }
  });
}

const FINISHED = new Set(["succeeded", "failed", "cancelled"]);
export const jobDone = (j?: Job | null) => !!j && FINISHED.has(j.status);

// ---------------------------------------------------------------- 派生状态
export const runState = computed<string>(() => (S.connected ? S.state?.run_state ?? "stopped" : "offline"));
export const faults = computed<any[]>(() => S.state?.faults ?? []);
export const deployedId = computed<number | null>(() => S.state?.deployed_model_id ?? null);
export const currentModel = computed<any | null>(
  () => S.models.find((m) => m.id === deployedId.value && m.created_at) ?? null,
);
export const cameraOk = computed(() => (S.state?.cameras ?? []).length > 0 && S.state.cameras.every((c: any) => c.connected));
export const mcuOk = computed(() => !!S.state?.mcu?.connected);
export const backgroundOk = computed(() => {
  const ids = S.cameras.map((c) => c.id);
  return ids.length > 0 && ids.every((id) => S.backgrounds[id]?.ready);
});
export const activeJobs = computed(() => Object.values(S.jobs).filter((j) => !jobDone(j)));
export const captureJob = computed(() => activeJobs.value.find((j) => j.type === "capture") ?? null);
export const trainJob = computed(() => activeJobs.value.find((j) => j.type === "train") ?? null);
export const checkJob = computed(() => activeJobs.value.find((j) => j.type === "check") ?? null);
export const busy = computed(() => ["running", "paused", "sampling"].includes(runState.value));

export const FAULT_TEXT: Record<string, string> = {
  MCU_DISCONNECTED: "下位机断线",
  PIPELINE_ERROR: "识别流程出错",
  CLASSIFIER_ERROR: "分类模型出错",
  MODEL_LOAD_FAILED: "方案加载失败，请重新调用方案",
};
export function faultText(code: string): string {
  if (FAULT_TEXT[code]) return FAULT_TEXT[code];
  let m = /^CAMERA_(\d+)_DISCONNECTED$/.exec(code);
  if (m) return `相机 ${m[1]} 掉线`;
  m = /^CAMERA_(\d+)_TIMEOUT$/.exec(code);
  if (m) return `相机 ${m[1]} 没有图像`;
  if (code.startsWith("MCU_FAULT_")) return "下位机故障 " + code.slice(10);
  if (code.startsWith("MCU_EVENT_")) return "下位机报警 " + code.slice(10);
  return code;
}

/** 运行条件清单（开始页与顶栏共用）。 */
export const runChecks = computed(() => [
  { key: "camera", label: "相机在线", ok: cameraOk.value, value: cameraOk.value ? "正常" : "不在线", go: "/advanced", fix: "高级设置 › 设备检测" },
  { key: "mcu", label: "下位机在线", ok: mcuOk.value, value: mcuOk.value ? "正常" : "不在线", go: "/advanced", fix: "检查下位机电源和网线" },
  {
    key: "model",
    label: "已调用方案",
    ok: deployedId.value != null,
    value: deployedId.value != null ? currentModel.value?.name || `模型 ${deployedId.value}` : "未调用",
    go: "/",
    fix: "点下方“调用方案”",
  },
  {
    key: "bg",
    label: "分割背景已设置",
    ok: backgroundOk.value,
    value: backgroundOk.value ? (S.params?.capture?.bg_mode === "column" ? "逐列背景" : "固定颜色") : "未设置",
    go: "/samples",
    fix: "图像 › 采集设置",
  },
  { key: "sampling", label: "没有正在进行的采样", ok: runState.value !== "sampling", value: runState.value === "sampling" ? "采样中" : "正常", go: "/samples", fix: "图像页停止采集" },
]);

/** 本机是不是总控（只管理其它盒子，不做分选）。 */
export const isMaster = computed(() => S.fleet?.role === "master");
export const LAYER_TEXT: Record<string, string> = { upper: "上层", lower: "下层", none: "未分层" };
const BOX_RUN_TEXT: Record<string, string> = { running: "运行中", paused: "已暂停", stopped: "已停止", sampling: "采样中", fault: "故障" };
/** 总控上一个盒子的状态小标签：box 是名单里的一行，st 是 /fleet/status 里它的那一行。 */
export function boxChip(box: any, st: any): { cls: string; text: string } {
  if (!box?.host) return { cls: "idle", text: "未填地址" };
  if (!st) return { cls: "idle", text: "查询中" };
  if (!st.online) return { cls: "bad", text: "离线" };
  if (st.faults?.length || st.run_state === "fault") return { cls: "bad", text: "在线 · 故障" };
  return { cls: st.run_state === "running" ? "ok" : "info", text: "在线 · " + (BOX_RUN_TEXT[st.run_state] ?? st.run_state ?? "") };
}

// ---------------------------------------------------------------- 加载
export async function refreshFleet() {
  S.fleet = await get("/fleet");
}
export async function refreshFleetStatus(force = false) {
  S.fleetStatus = await get("/fleet/status" + (force ? "?force=true" : ""));
}
export async function refreshMachine() {
  S.machine = await get("/machine");
}
export async function refreshLicense() {
  S.license = await get("/license");
}
/** 总控名单里某一层在用的盒子（填了地址的）。 */
export const layerBoxes = (layer: string): any[] => (S.fleet?.boxes ?? []).filter((b: any) => b.host && b.layer === layer);
/** 实际在用的层：只有一层有盒子时，按层的页面不显示切换。 */
export const layersInUse = computed<string[]>(() => ["upper", "lower"].filter((l) => layerBoxes(l).length > 0));
/** 一层各在线盒子的计数加在一起。 */
export function layerSum(layer: string, key: string): number {
  const ids = new Set(layerBoxes(layer).map((b) => b.id));
  return S.fleetStatus.filter((s) => ids.has(s.id) && s.online).reduce((a, s) => a + (s.stats?.[key] ?? 0), 0);
}
export async function refreshModels() {
  S.models = await get("/models");
}
export async function refreshParams() {
  S.params = await get("/params");
}
export async function refreshBackgrounds() {
  for (const c of S.cameras) {
    try {
      S.backgrounds[c.id] = await get(`/cameras/${c.id}/background`);
    } catch {
      /* 相机不存在等，忽略 */
    }
  }
}
export async function refreshClasses() {
  const c = await get("/config/classes");
  S.classNames = c.class_names;
  S.maxModels = c.max_models;
}

/** 修改一组参数；成功后用后端返回的实际值回填。 */
export async function saveParams(section: string, patch: Record<string, any>) {
  const r = await put(`/params/${section}`, patch);
  if (S.params) S.params[section] = r.applied;
  if (r.mcu_ack !== null && r.mcu_ack !== undefined) S.paramSync[section] = { mcu_ack: r.mcu_ack, error: null };
  if (section === "capture") refreshBackgrounds();
  return r as { applied: any; mcu_ack: boolean | null; warnings: string[] };
}

async function loadAll() {
  S.state = await get("/state");
  for (const j of S.state?.jobs ?? []) S.jobs[j.job_id] = j;
  await Promise.all([
    refreshParams(),
    refreshClasses(),
    refreshModels(),
    get("/cameras").then((c) => (S.cameras = c)),
    refreshFleet().catch(() => (S.fleet = null)),
  ]);
  await refreshBackgrounds();
  S.ready = true;
}

// ---------------------------------------------------------------- 事件流
let ws: WebSocket | null = null;
let retryTimer: number | undefined;

function handle(msg: any) {
  const d = msg.data;
  switch (msg.type) {
    case "ping":
      ws?.send(JSON.stringify({ type: "pong" }));
      break;
    case "state": {
      const prevDeployed = S.state?.deployed_model_id;
      S.state = d;
      for (const j of d?.jobs ?? []) S.jobs[j.job_id] = j;
      if (prevDeployed !== d?.deployed_model_id) refreshModels().catch(() => {});
      break;
    }
    case "stats":
      if (S.state) S.state.stats = d;
      break;
    case "mcu":
      if (S.state) S.state.mcu = d;
      break;
    case "job": {
      const before = S.jobs[d.job_id];
      S.jobs[d.job_id] = d;
      if (d.type === "capture" && !before) S.captureCount = 0;
      if (jobDone(d) && !jobDone(before)) {
        // 训练 / 部署 / 备份 / 采样结束后，模型列表里的张数、训练时间、提示都会变
        refreshModels().catch(() => {});
        emit("job_done", d);
      }
      break;
    }
    case "capture_sample":
      S.captureCount = d.count;
      break;
    case "param_sync":
      S.paramSync[d.section] = { mcu_ack: d.mcu_ack, error: d.error };
      break;
  }
  emit(msg.type, d);
}

function connect() {
  clearTimeout(retryTimer);
  ws = new WebSocket(wsUrl("/ws/events"));
  ws.onopen = () => {
    S.connected = true;
    loadAll().catch(() => {});
  };
  ws.onmessage = (ev) => {
    try {
      handle(JSON.parse(ev.data));
    } catch (e) {
      console.error(e);
    }
  };
  ws.onclose = () => {
    S.connected = false;
    retryTimer = window.setTimeout(connect, 1000);
  };
  ws.onerror = () => ws?.close();
}

export function start() {
  connect();
}
