<script setup lang="ts">
// 详细检查弹窗：把样本分 5 份轮流训练，每张都由没见过它的模型判一次，列出判错的并编号。
// 检查在后台进行，关掉弹窗不影响；结果留到下一次检查，样本页里对应的小图也带同样的编号。
import { computed, ref, watch } from "vue";
import { del, get, post, sid } from "../api";
import { S, checkJob, jobDone, runState, trainJob } from "../store";
import { confirm, run, toast, toastError } from "../ui";

const props = defineProps<{ model: any }>();
const emit = defineEmits<{ close: []; changed: [] }>();

const jobId = ref(checkJob.value?.model_id === props.model.id ? checkJob.value!.job_id : "");
const job = computed(() => (jobId.value ? S.jobs[jobId.value] : null));
const running = computed(() => !!job.value && !jobDone(job.value));
const blocked = computed(() => {
  if (trainJob.value) return "正在训练，训练完才能检查";
  if (checkJob.value && checkJob.value.model_id !== props.model.id) return "另一个方案正在检查";
  return "";
});
const doc = ref<any>(null);
const sel = ref<any>(null);

async function load() {
  try {
    const d = await get(`/models/${props.model.id}/check`);
    doc.value = d;
    sel.value = d.misjudged.find((m: any) => m.n === sel.value?.n) ?? d.misjudged[0] ?? null;
  } catch (e) {
    toastError(e);
  }
}
load();

const wrong = computed<any[]>(() => doc.value?.misjudged ?? []);
/** 按“标注 → 认成”分组，顺序与后端给的编号一致。 */
const groups = computed(() => {
  const out: { key: string; cls: string; pred: string; items: any[] }[] = [];
  for (const m of wrong.value) {
    const key = `${m.cls}>${m.pred}`;
    const last = out[out.length - 1];
    if (last?.key === key) last.items.push(m);
    else out.push({ key, cls: m.cls, pred: m.pred, items: [m] });
  }
  return out;
});

const pct = (v?: number | null) => (v == null ? "—" : (v * 100).toFixed(1) + "%");
const fmtTime = (iso?: string | null) => (iso ? iso.slice(5, 16).replace("T", " ") : "—");
function mins(s?: number | null) {
  if (!s) return "";
  const m = Math.max(1, Math.round(s / 60));
  return `约 ${m} 分钟`;
}
function stageText(stage?: string | null): string {
  if (!stage) return "准备中";
  const m = /^fold (\d+)\/(\d+) epoch (\d+)\/(\d+)/.exec(stage);
  if (m) return `第 ${m[1]} / ${m[2]} 遍，第 ${m[3]} / ${m[4]} 轮`;
  const map: Record<string, string> = { prepare: "准备数据", starting: "启动中", done: "完成", queued: "排队中" };
  return map[stage] ?? stage;
}
const progress = computed(() => Math.round((job.value?.progress ?? 0) * 100));

async function start() {
  const est = mins(doc.value?.estimate_s);
  const sorting = ["running", "paused"].includes(runState.value) ? "\n现在正在分选：检查会占用算力，分选可能变慢，建议停机后再做。" : "";
  const text = `把“${props.model.name}”的样本分成 5 份轮流训练，每一张都判一次，列出判错的。\n要训练 5 遍，${est ? "预计" + est : "用时是一次训练的几倍"}。不影响正在使用的方案。${sorting}`;
  if (!(await confirm("详细检查", text, { okText: "开始检查" }))) return;
  const r = await run(() => post(`/models/${props.model.id}/check`));
  if (r) jobId.value = r.job_id;
}
async function cancel() {
  if (!job.value || !(await confirm("取消检查", "确定要取消这次检查吗？上一次的检查结果会保留。", { okText: "取消检查", danger: true }))) return;
  await run(() => post(`/jobs/${job.value!.job_id}/cancel`));
}
watch(job, (j) => {
  if (!j || !jobDone(j)) return;
  if (j.status === "succeeded") {
    toast(`检查完成：${j.result?.total ?? 0} 张里判错 ${j.result?.misjudged ?? 0} 张`);
    load();
    emit("changed");
  } else if (j.status === "cancelled") toast("检查已取消", "warn");
  else toast("检查失败：" + (j.message || ""), "bad", 8000);
});

function step(d: number) {
  const i = wrong.value.indexOf(sel.value);
  const next = wrong.value[i + d];
  if (next) sel.value = next;
}
async function removeSelected() {
  const m = sel.value;
  if (!m?.exists) return;
  if (!(await confirm("删除样本", `确定把 #${m.n} 从 ${m.cls} 类样本里删除吗？\n可以到图像页用“撤销删除”恢复。删除后需要重新训练才生效。`, { okText: "删除", danger: true }))) return;
  if (await run(() => del(`/samples/${sid(m.sample_id)}`), `已删除 #${m.n}`)) {
    await load();
    emit("changed");
  }
}

// ---- 导出成一张图 ----
const exporting = ref(false);
function loadImage(url: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}
async function exportImage() {
  if (!doc.value?.available || exporting.value) return;
  exporting.value = true;
  try {
    const COLS = 8, T = 170, LBL = 26, PAD = 14, HEAD = 60, GH = 46;
    const FONT = '"PingFang SC","Microsoft YaHei","Noto Sans CJK SC","WenQuanYi Micro Hei",sans-serif';
    const rowsOf = (n: number) => Math.ceil(n / COLS);
    const height = HEAD + groups.value.reduce((h, g) => h + GH + rowsOf(g.items.length) * (T + LBL), 0) + PAD + (wrong.value.length ? 0 : 60);
    const canvas = document.createElement("canvas");
    canvas.width = COLS * T + PAD * 2;
    canvas.height = height;
    const c = canvas.getContext("2d")!;
    c.fillStyle = "#191919";
    c.fillRect(0, 0, canvas.width, canvas.height);
    c.textBaseline = "middle";
    c.fillStyle = "#ffdc50";
    c.font = `600 24px ${FONT}`;
    c.fillText(`${props.model.name} 详细检查：${doc.value.total} 张样本里判错 ${wrong.value.length} 张（${fmtTime(doc.value.checked_at)}）`, PAD, HEAD / 2 + 2);
    const images = await Promise.all(wrong.value.map((m) => (m.image_url ? loadImage(m.image_url) : Promise.resolve(null))));
    const imgOf = new Map(wrong.value.map((m, i) => [m.n, images[i]]));
    let y = HEAD;
    if (!wrong.value.length) {
      c.fillStyle = "#fff";
      c.font = `22px ${FONT}`;
      c.fillText("没有判错的样本。", PAD, y + 30);
    }
    for (const g of groups.value) {
      c.fillStyle = "#fff";
      c.font = `600 22px ${FONT}`;
      c.fillText(`采样时放在“${g.cls}”，模型认成“${g.pred}”（${g.items.length} 张）`, PAD, y + GH / 2);
      y += GH;
      g.items.forEach((m, i) => {
        const x = PAD + (i % COLS) * T;
        const ty = y + Math.floor(i / COLS) * (T + LBL);
        c.fillStyle = "#2d2d2d";
        c.fillRect(x + 2, ty + 2, T - 4, T - 4);
        const img = imgOf.get(m.n);
        if (img) {
          const s = Math.min((T - 12) / img.width, (T - 12) / img.height);
          const w = img.width * s, h = img.height * s;
          c.drawImage(img, x + (T - w) / 2, ty + (T - h) / 2, w, h);
        }
        c.fillStyle = "#c8c8c8";
        c.font = `17px ${FONT}`;
        c.fillText(`#${m.n}　把握 ${Math.round(m.conf * 100)}%`, x + 6, ty + T + LBL / 2 - 2);
      });
      y += rowsOf(g.items.length) * (T + LBL);
    }
    const blob: Blob | null = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    if (!blob) throw new Error("生成图片失败");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `判错样本_模型${props.model.id}.jpg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    toast("图片已保存到浏览器的下载目录");
  } catch (e) {
    toastError(e);
  } finally {
    exporting.value = false;
  }
}
</script>

<template>
  <Teleport to="#screen">
  <div class="mask" style="z-index: 20"></div>
  <div class="dlg" role="dialog" :aria-label="'详细检查 ' + model.name" style="z-index: 21; left: 130px; top: 60px; width: 1020px; height: 680px">
    <div class="dlg-h">详细检查 {{ model.name }} <span style="font-size: 13px; font-weight: 400">每一张样本都考一遍，列出判错的</span></div>
    <div class="dlg-b" style="display: grid; grid-template-columns: 300px minmax(0, 1fr); gap: 18px">
      <div style="display: flex; flex-direction: column; gap: 12px; min-height: 0">
        <section class="panel">
          <h2 class="ptitle">
            检查
            <span v-if="running" class="chip warn">检查中</span>
            <span v-else-if="doc?.available && doc.stale" class="chip warn">样本有改动</span>
            <span v-else-if="doc?.available" class="chip ok">已有结果</span>
            <span v-else class="chip idle">还没检查过</span>
          </h2>
          <template v-if="running">
            <div class="bar"><i :style="{ width: progress + '%' }"></i></div>
            <div style="display: flex; justify-content: space-between; font-size: 13px; color: #394150; margin-top: 6px">
              <span>{{ stageText(job?.stage) }}</span><span>{{ progress }}%</span>
            </div>
          </template>
          <template v-else-if="doc?.available">
            <div style="display: flex; gap: 18px; align-items: flex-end">
              <div><div class="hint">判错</div><div class="num" :style="wrong.length ? 'color:#8c1d14' : ''">{{ wrong.length }}<span style="font-size: 15px; font-weight: 400; color: #394150"> / {{ doc.total }} 张</span></div></div>
              <div><div class="hint">认对比例</div><div class="num" style="font-size: 24px">{{ pct(doc.accuracy) }}</div></div>
            </div>
            <p class="hint" style="margin: 8px 0 0; font-size: 13px">{{ fmtTime(doc.checked_at) }} 检查，类别 {{ doc.classes.join("、") }}。<span v-if="doc.stale" style="color: #6b4200">之后样本有增删：新采的还没查过，删掉的在右边变灰。编号不变；想看最新情况请重新检查。</span></p>
          </template>
          <p v-else class="hint" style="margin: 0; font-size: 13px; line-height: 1.6">普通训练只拿两成样本当考题。详细检查把样本分成 5 份轮流训练，每一张都由“没见过它”的模型判一次，判错的会编号列在右边。<template v-if="doc?.estimate_s">预计{{ mins(doc.estimate_s) }}。</template></p>
        </section>

        <section class="panel" style="flex: 1; display: flex; flex-direction: column; gap: 8px; min-height: 0">
          <h2 class="ptitle" style="margin-bottom: 0">
            <span v-if="sel">#{{ sel.n }}　放在 {{ sel.cls }}，认成 {{ sel.pred }}</span><span v-else>选中的样本</span>
            <span v-if="sel" style="font-size: 13px; font-weight: 400">把握 {{ Math.round(sel.conf * 100) }}%</span>
          </h2>
          <div class="belt" style="flex: 1; min-height: 0; background: #0b0d12">
            <img v-if="sel?.image_url" :src="sel.image_url" :alt="'判错样本 ' + sel.n" draggable="false" />
            <div v-else-if="sel" style="position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #c5c9d0; font-size: 14px">这张样本已被清除</div>
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px">
            <button class="btn ghost" :disabled="!sel || wrong.indexOf(sel) <= 0" @click="step(-1)">◀ 上一张</button>
            <button class="btn ghost" :disabled="!sel || wrong.indexOf(sel) >= wrong.length - 1" @click="step(1)">下一张 ▶</button>
            <button class="btn danger" style="grid-column: 1 / 3" :disabled="!sel?.exists" @click="removeSelected">{{ sel && !sel.exists ? "已从样本里删除" : "从样本里删除这张" }}</button>
          </div>
        </section>
      </div>

      <section class="panel" style="display: flex; flex-direction: column; min-height: 0">
        <h2 class="ptitle">判错的样本<span v-if="doc?.available" style="font-size: 13px; font-weight: 400">点小图在左边放大看；编号在下次检查前不变</span></h2>
        <div v-if="doc?.available && wrong.length" style="overflow: auto; flex: 1; min-height: 0; background: #0b0d12; border-radius: 4px; padding: 8px 10px">
          <template v-for="g in groups" :key="g.key">
            <div style="color: #fff; font-size: 15px; font-weight: 600; margin: 6px 0">采样时放在“{{ g.cls }}”，模型认成“{{ g.pred }}”<span style="font-weight: 400; color: #c5c9d0">　{{ g.items.length }} 张</span></div>
            <div style="display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; margin-bottom: 10px">
              <button v-for="m in g.items" :key="m.n" class="thumb" :class="{ sel: sel?.n === m.n }" style="height: 104px; position: relative; border-color: #3a3f48" :style="m.exists ? '' : 'opacity:.45'" :aria-label="'判错样本 ' + m.n" @click="sel = m">
                <img v-if="m.thumb_url" :src="m.thumb_url" alt="" loading="lazy" draggable="false" />
                <span style="position: absolute; left: 0; top: 0; background: #b3261e; color: #fff; font-size: 13px; font-weight: 600; padding: 1px 6px; border-radius: 0 0 4px 0">#{{ m.n }}</span>
              </button>
            </div>
          </template>
        </div>
        <div v-else style="flex: 1; display: flex; align-items: center; justify-content: center; color: #4a5260; text-align: center; line-height: 1.8">
          {{ running ? "检查完成后在这里列出判错的样本" : doc?.available ? "这次检查没有判错的样本。" : "还没有检查结果。点右下角“开始检查”。" }}
        </div>
      </section>
    </div>
    <div class="dlg-f">
      <span class="hint" style="font-size: 13px">{{ blocked || "检查在后台进行，可以关掉本窗口。检查和训练不能同时进行；调过灯光后要先重新采样、训练，再检查。" }}</span>
      <div style="display: flex; gap: 10px">
        <button class="btn ghost" :disabled="!doc?.available || exporting" @click="exportImage">导出图片</button>
        <button v-if="running" class="btn danger" @click="cancel">取消检查</button>
        <button v-else class="btn" :disabled="!!blocked" @click="start">{{ doc?.available ? "重新检查" : "开始检查" }}</button>
        <button class="btn ghost" @click="emit('close')">关闭</button>
      </div>
    </div>
  </div>
  </Teleport>
</template>
