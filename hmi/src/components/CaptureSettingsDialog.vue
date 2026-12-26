<script setup lang="ts">
// 采集设置弹窗：分割背景（取背景色 / 学习背景）+ 分割参数 + 预览。参数先改草稿，预览满意再保存。
import { computed, reactive, ref } from "vue";
import { get, post } from "../api";
import { S, busy, currentModel, refreshBackgrounds, saveParams } from "../store";
import { confirm, run, toast, toastWarnings } from "../ui";
import NumField from "./NumField.vue";

const props = defineProps<{ cameraId: number }>();
const emit = defineEmits<{ close: [] }>();

const draft = reactive<any>(JSON.parse(JSON.stringify(S.params.capture)));
const L = computed(() => S.params?.limits?.capture ?? {});
const lim = (k: string, d: [number, number]): [number, number] => L.value[k] ?? d;
const dirty = computed(() => JSON.stringify(draft) !== JSON.stringify(S.params.capture));
// 降像素处理：当前调用的模型是按哪种图训练的，和这里的设置不一样就提示重新训练
const modelScale = computed(() => (currentModel.value?.trained_at ? (currentModel.value.proc_scale ?? 1) : null));
const scaleMismatch = computed(() => modelScale.value != null && modelScale.value !== (draft.half_res ? 2 : 1));

const bg = ref<any>(S.backgrounds[props.cameraId] ?? null);
async function loadBg() {
  try {
    bg.value = await get(`/cameras/${props.cameraId}/background`);
  } catch {
    /* 忽略 */
  }
}
loadBg();
const bgReady = computed(() => draft.bg_mode === "color" || !!bg.value?.column?.learned);

// ---- 预览 ----
const preview = ref<{ url: string; w: number; h: number; count: number | null } | null>(null);
const loading = ref("");
const colorInfo = ref<{ p99: number; threshold: number } | null>(null);

async function doPreview() {
  if (loading.value) return;
  loading.value = "preview";
  const r = await run(() => post("/capture/preview", { camera_id: props.cameraId, settings: draft }));
  loading.value = "";
  if (!r) return;
  preview.value = { url: r.image_url + "?t=" + Date.now(), w: r.width, h: r.height, count: r.count };
  roi.value = null;
  toastWarnings(r.warnings);
}

// ---- 框选（在预览图上拖一块空皮带，换算成原图像素坐标）----
const box = ref<HTMLElement | null>(null);
const roi = ref<{ x0: number; y0: number; x1: number; y1: number } | null>(null); // 原图坐标
let dragStart: { x: number; y: number } | null = null;

function imgRect() {
  // 图片按 contain 显示在容器里，算出它实际占的区域（容器内坐标，未缩放前的 CSS 像素）
  const el = box.value!;
  const cw = el.clientWidth;
  const ch = el.clientHeight;
  const p = preview.value!;
  const s = Math.min(cw / p.w, ch / p.h);
  return { left: (cw - p.w * s) / 2, top: (ch - p.h * s) / 2, s, cw, ch };
}
function toImage(ev: PointerEvent) {
  const el = box.value!;
  const r = el.getBoundingClientRect();
  const k = el.clientWidth / r.width; // 整屏被 transform 缩放过，换回未缩放坐标
  const g = imgRect();
  const p = preview.value!;
  const x = ((ev.clientX - r.left) * k - g.left) / g.s;
  const y = ((ev.clientY - r.top) * k - g.top) / g.s;
  return { x: Math.min(p.w, Math.max(0, Math.round(x))), y: Math.min(p.h, Math.max(0, Math.round(y))) };
}
function down(ev: PointerEvent) {
  if (!preview.value) return;
  (ev.target as HTMLElement).setPointerCapture?.(ev.pointerId);
  dragStart = toImage(ev);
  roi.value = null;
}
function move(ev: PointerEvent) {
  if (!dragStart) return;
  const p = toImage(ev);
  roi.value = { x0: Math.min(dragStart.x, p.x), y0: Math.min(dragStart.y, p.y), x1: Math.max(dragStart.x, p.x), y1: Math.max(dragStart.y, p.y) };
}
function up() {
  dragStart = null;
  if (roi.value && (roi.value.x1 - roi.value.x0 < 8 || roi.value.y1 - roi.value.y0 < 8)) roi.value = null;
}
const roiStyle = computed(() => {
  if (!roi.value || !preview.value || !box.value) return null;
  const g = imgRect();
  const r = roi.value;
  return { left: g.left + r.x0 * g.s + "px", top: g.top + r.y0 * g.s + "px", width: (r.x1 - r.x0) * g.s + "px", height: (r.y1 - r.y0) * g.s + "px" };
});

// ---- 背景 ----
async function sampleColor() {
  if (loading.value) return;
  loading.value = "color";
  const body: any = { apply: false };
  if (roi.value) body.roi = [roi.value.x0, roi.value.y0, roi.value.x1, roi.value.y1];
  const r = await run(() => post(`/cameras/${props.cameraId}/background/color`, body));
  loading.value = "";
  if (!r) return;
  draft.bg_mode = "color";
  draft.bg_color = r.bg_color;
  colorInfo.value = { p99: r.distance_p99, threshold: r.bg_threshold };
  if (!preview.value) preview.value = { url: r.image_url + "?t=" + Date.now(), w: r.width, h: r.height, count: null };
  toastWarnings(r.warnings);
  if (!r.warnings?.length) toast("已取到背景色，点“预览效果”看分割结果");
}
async function learn() {
  if (loading.value) return;
  if (!(await confirm("学习背景", "请确认：皮带正在空转，上面没有矿石。\n学习大约需要几秒。", { okText: "开始学习" }))) return;
  loading.value = "learn";
  const r = await run(() => post(`/cameras/${props.cameraId}/background/learn`, { apply: false }));
  loading.value = "";
  if (!r) return;
  draft.bg_mode = "column";
  await loadBg();
  await refreshBackgrounds();
  preview.value = { url: r.image_url + "?t=" + Date.now(), w: r.width, h: r.height, count: null };
  toast(`背景已学习（${r.frames} 帧）。上面是学习用的画面，请确认是空皮带`);
}

async function save() {
  const r = await run(() => saveParams("capture", JSON.parse(JSON.stringify(draft))), "采集设置已保存");
  if (!r) return;
  toastWarnings(r.warnings);
  emit("close");
}
async function close() {
  if (dirty.value && !(await confirm("放弃修改", "有修改还没保存，确定关闭吗？", { okText: "放弃修改", danger: true }))) return;
  emit("close");
}
const fmtTime = (iso?: string | null) => (iso ? iso.slice(5, 16).replace("T", " ") : "");
</script>

<template>
  <Teleport to="#screen">
  <div class="mask" style="z-index: 20"></div>
  <div class="dlg" role="dialog" aria-label="采集设置" style="z-index: 21; left: 50px; top: 40px; width: 1180px; height: 720px">
    <div class="dlg-h">采集设置 <span style="font-size: 13px; font-weight: 400">决定怎样把矿石从皮带上切出来　·　相机 {{ cameraId }}</span></div>
    <div class="dlg-b" style="display: grid; grid-template-columns: minmax(0, 1fr) 420px; gap: 18px">
      <div style="display: flex; flex-direction: column; gap: 10px; min-height: 0">
        <div ref="box" class="belt" style="flex: 1; background: #0b0d12; touch-action: none" @pointerdown="down" @pointermove="move" @pointerup="up" @pointercancel="up">
          <img v-if="preview" :src="preview.url" alt="预览画面" draggable="false" />
          <div v-else style="position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #fff; font-size: 16px">点“预览效果”拍一张，看分割结果</div>
          <span v-if="roiStyle" :style="roiStyle" style="position: absolute; border: 2px dashed #fff; background: rgba(255, 255, 255, 0.12); pointer-events: none"></span>
        </div>
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 10px">
          <span style="font-size: 15px">
            <template v-if="preview && preview.count != null">检出 <b>{{ preview.count }}</b> 颗　</template>
            <span class="hint" style="font-size: 13px">{{ roi ? "已框选一块区域，点“取背景色”用它取色" : "框 = 会被切成样本的矿石；在图上拖动可框选一块空皮带用来取背景色" }}</span>
          </span>
          <button class="btn" :disabled="!!loading || !bgReady" @click="doPreview">{{ loading === "preview" ? "拍摄中…" : "预览效果" }}</button>
        </div>
      </div>

      <div style="display: flex; flex-direction: column; gap: 12px; min-height: 0">
        <section class="panel">
          <h2 class="ptitle">
            分割背景
            <span class="chip" :class="bgReady ? 'ok' : 'bad'">{{ bgReady ? "已设置" : "未设置" }}</span>
          </h2>
          <div class="tabs" role="radiogroup" aria-label="背景模式">
            <button class="tab" :class="{ on: draft.bg_mode === 'color' }" role="radio" :aria-checked="draft.bg_mode === 'color'" style="flex: 1" @click="draft.bg_mode = 'color'">固定颜色</button>
            <button class="tab" :class="{ on: draft.bg_mode === 'column' }" role="radio" :aria-checked="draft.bg_mode === 'column'" style="flex: 1" @click="draft.bg_mode = 'column'">逐列背景</button>
          </div>
          <div v-if="draft.bg_mode === 'color'" style="display: flex; align-items: center; gap: 10px; margin-top: 10px">
            <span aria-hidden="true" style="width: 44px; height: 44px; border-radius: 4px; border: 1px solid #7b818c" :style="{ background: `rgb(${draft.bg_color.join(',')})` }"></span>
            <span style="flex: 1; font-size: 14px">
              背景色 RGB {{ draft.bg_color.join(", ") }}
              <template v-if="colorInfo"><br /><span class="hint" :style="colorInfo.p99 > colorInfo.threshold ? 'color:#8c1d14' : ''">色差 {{ colorInfo.p99 }}，{{ colorInfo.p99 > colorInfo.threshold ? "大于阈值，选区不均匀" : "小于阈值，均匀" }}</span></template>
            </span>
            <button class="btn" :disabled="!!loading" @click="sampleColor">{{ loading === "color" ? "取色中…" : "取背景色" }}</button>
          </div>
          <div v-else style="display: flex; align-items: center; gap: 10px; margin-top: 10px">
            <span style="flex: 1; font-size: 14px">
              <template v-if="bg?.column?.learned">已学习，{{ bg.column.frames }} 帧<br /><span class="hint">{{ fmtTime(bg.column.learned_at) }}</span></template>
              <template v-else>还没有学习</template>
            </span>
            <button class="btn" :disabled="!!loading || busy" @click="learn">{{ loading === "learn" ? "学习中…" : "学习背景" }}</button>
          </div>
          <p class="hint" style="margin: 8px 0 0; font-size: 13px">
            {{ draft.bg_mode === "color" ? "皮带颜色均匀时用。皮带上有矿石时，先预览、在图上框一块空皮带再取色。" : "皮带两侧偏暗或有条纹时用。需要先停止运行，皮带空转且没有矿石。" }}
          </p>
        </section>

        <section class="panel" style="flex: 1; min-height: 0">
          <h2 class="ptitle">分割参数</h2>
          <div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 16px">
            <div class="field" style="font-size: 15px"><span>背景阈值</span><NumField title="背景阈值" decimal :width="84" :value="draft.bg_threshold" :min="lim('bg_threshold', [0, 255])[0]" :max="lim('bg_threshold', [0, 255])[1]" @commit="(v) => (draft.bg_threshold = v)" /></div>
            <div class="field" style="font-size: 15px"><span>裁切外扩</span><NumField title="裁切外扩（像素）" :width="84" :value="draft.margin_px" :min="lim('margin_px', [0, 200])[0]" :max="lim('margin_px', [0, 200])[1]" @commit="(v) => (draft.margin_px = v)" /></div>
            <div class="field" style="font-size: 15px"><span>腐蚀</span><NumField title="腐蚀（像素）" :width="84" :value="draft.erode_px" :min="lim('erode_px', [0, 50])[0]" :max="lim('erode_px', [0, 50])[1]" @commit="(v) => (draft.erode_px = v)" /></div>
            <div class="field" style="font-size: 15px"><span>膨胀</span><NumField title="膨胀（像素）" :width="84" :value="draft.dilate_px" :min="lim('dilate_px', [0, 50])[0]" :max="lim('dilate_px', [0, 50])[1]" @commit="(v) => (draft.dilate_px = v)" /></div>
            <div class="field" style="font-size: 15px"><span>最小面积</span><NumField title="最小面积（像素）" :width="84" :value="draft.min_area_px" :min="lim('min_area_px', [0, 16000000])[0]" :max="draft.max_area_px" @commit="(v) => (draft.min_area_px = v)" /></div>
            <div class="field" style="font-size: 15px"><span>最大面积</span><NumField title="最大面积（像素）" :width="84" :value="draft.max_area_px" :min="Math.max(1, draft.min_area_px)" :max="lim('max_area_px', [1, 16000000])[1]" style="font-size: 14px" @commit="(v) => (draft.max_area_px = v)" /></div>
          </div>
          <div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 16px">
            <label style="display: flex; align-items: center; gap: 10px; min-height: 44px; font-size: 15px"><input v-model="draft.split_touching" type="checkbox" class="check" /> 拆分粘连的矿石</label>
            <label style="display: flex; align-items: center; gap: 10px; min-height: 44px; font-size: 15px"><input v-model="draft.split_concave" type="checkbox" class="check" /> 切开重叠的矿石</label>
          </div>
          <label style="display: flex; align-items: center; gap: 10px; min-height: 44px; font-size: 15px"><input v-model="draft.half_res" type="checkbox" class="check" /> <span style="white-space: nowrap">降像素处理</span> <small class="hint" style="font-size: 13px">图缩一半再处理，分选快约一倍；下次开始运行时生效</small></label>
          <p v-if="scaleMismatch" class="hint" style="margin: 4px 0 0; font-size: 13px; color: #8c1d14">当前调用的模型是按{{ modelScale === 2 ? "降像素" : "原像素" }}训练的，和这里不一样，识别可能变差。请重新训练再调用，样本不用重采。</p>
          <p v-else class="hint" style="margin: 4px 0 0; font-size: 13px">矿石边缘被吃掉 → 阈值调小；皮带脏点被框出 → 阈值或最小面积调大。改完先预览，满意再保存。</p>
        </section>
      </div>
    </div>
    <div class="dlg-f">
      <span class="hint" style="font-size: 13px">{{ dirty ? "有修改未保存。" : "" }}保存后对采样和运行都生效；运行中保存也立即生效。</span>
      <div style="display: flex; gap: 10px">
        <button class="btn ghost" @click="close">关闭</button>
        <button class="btn" :disabled="!dirty || !bgReady" @click="save">保存</button>
      </div>
    </div>
  </div>
  </Teleport>
</template>
