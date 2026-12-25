<script setup lang="ts">
// 训练弹窗：选参加训练的类别 → 进度（可取消）→ 准确率与混淆矩阵。训练在后台进行，关掉弹窗不影响。
import { computed, ref, watch } from "vue";
import { ApiError, get, post } from "../api";
import { S, checkJob, deployedId, jobDone, trainJob } from "../store";
import { confirm, run, toast, toastError } from "../ui";

const props = defineProps<{ model: any }>();
const emit = defineEmits<{ close: [] }>();

const chosen = ref<Set<string>>(new Set(props.model.classes.filter((c: any) => c.sample_count > 0).map((c: any) => c.name)));
const insufficient = ref<Record<string, number>>({});
const jobId = ref(trainJob.value?.model_id === props.model.id ? trainJob.value!.job_id : "");
const job = computed(() => (jobId.value ? S.jobs[jobId.value] : null));
const otherTraining = computed(() => !!trainJob.value && trainJob.value.model_id !== props.model.id);
const running = computed(() => !!job.value && !jobDone(job.value));
const metrics = ref<any>(null);

async function loadMetrics() {
  try {
    metrics.value = await get(`/models/${props.model.id}/metrics`);
  } catch {
    metrics.value = null;
  }
}
if (props.model.trained_at) loadMetrics();

function toggle(c: string) {
  if (running.value) return;
  chosen.value.has(c) ? chosen.value.delete(c) : chosen.value.add(c);
}
const canStart = computed(() => !running.value && !otherTraining.value && !checkJob.value && chosen.value.size >= 2);

async function start() {
  insufficient.value = {};
  const classes = S.classNames.filter((c) => chosen.value.has(c));
  if (!(await confirm("开始训练", `用 ${classes.join("、")} 这 ${classes.length} 个类别训练“${props.model.name}”？\n训练需要几分钟，期间可以做别的。`, { okText: "开始训练" }))) return;
  try {
    const r = await post(`/models/${props.model.id}/train`, { classes });
    jobId.value = r.job_id;
    metrics.value = null;
  } catch (e) {
    if (e instanceof ApiError && e.detail?.insufficient) insufficient.value = e.detail.insufficient;
    toastError(e);
  }
}
async function cancel() {
  if (!job.value || !(await confirm("取消训练", "确定要取消这次训练吗？已有的旧模型不受影响。", { okText: "取消训练", danger: true }))) return;
  await run(() => post(`/jobs/${job.value!.job_id}/cancel`));
}
watch(job, (j) => {
  if (!j || !jobDone(j)) return;
  if (j.status === "succeeded") {
    toast("训练完成");
    loadMetrics();
  } else if (j.status === "cancelled") toast("训练已取消", "warn");
  else toast("训练失败：" + (j.message || ""), "bad", 8000);
});

const pct = (v?: number | null) => (v == null ? "—" : Math.round(v * 100) + "%");
/** 后端的阶段文字是英文缩写，换成操作员看得懂的说法。 */
function stageText(stage?: string | null): string {
  if (!stage) return "准备中";
  const m = /^epoch (\d+)\/(\d+)(?:.*val_f1=([\d.]+))?/.exec(stage);
  if (m) return `第 ${m[1]} / ${m[2]} 轮` + (m[3] ? `，当前得分 ${Number(m[3]).toFixed(2)}` : "");
  const map: Record<string, string> = { prepare: "准备数据", export: "导出模型", done: "完成", queued: "排队中" };
  return map[stage] ?? stage;
}
const progress = computed(() => Math.round((job.value?.progress ?? 0) * 100));
const lowAccuracy = computed(() => metrics.value && metrics.value.accuracy < 0.9);
function dur(s?: number) {
  if (!s) return "—";
  const n = Math.round(s);
  return n >= 60 ? `${Math.floor(n / 60)} 分 ${n % 60} 秒` : `${n} 秒`;
}
</script>

<template>
  <Teleport to="#screen">
  <div class="mask" style="z-index: 20"></div>
  <div class="dlg" role="dialog" :aria-label="'训练 ' + model.name" style="z-index: 21; left: 130px; top: 60px; width: 1020px; height: 680px">
    <div class="dlg-h">训练 {{ model.name }} <span style="font-size: 13px; font-weight: 400">三步：选类别 → 训练 → 看结果</span></div>
    <div class="dlg-b" style="display: grid; grid-template-columns: 300px minmax(0, 1fr); gap: 18px">
      <section class="panel" style="display: flex; flex-direction: column; min-height: 0">
        <h2 class="ptitle">1　参加训练的类别</h2>
        <div style="overflow: auto">
          <table class="tbl">
            <tbody>
              <tr v-for="c in model.classes" :key="c.name">
                <td>
                  <label style="display: flex; align-items: center; gap: 10px; min-height: 44px" :style="c.sample_count ? '' : 'color:#4a5260'">
                    <input type="checkbox" class="check" :checked="chosen.has(c.name)" :disabled="!c.sample_count || running" @change="toggle(c.name)" />
                    {{ c.name }}
                  </label>
                </td>
                <td style="text-align: right" :style="insufficient[c.name] != null ? 'color:#8c1d14;font-weight:600' : ''">
                  {{ c.sample_count ? c.sample_count + " 张" : "无样本" }}<span v-if="insufficient[c.name] != null">（太少）</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="hint" style="margin: auto 0 0; padding-top: 8px; font-size: 13px">至少选 2 个类别。某一类样本太少时会被拒绝并在这里标红，补够后再训练。</p>
      </section>

      <div style="display: flex; flex-direction: column; gap: 14px; min-height: 0">
        <section class="panel">
          <h2 class="ptitle">
            2　训练进度
            <span v-if="running" class="chip warn">训练中</span>
            <span v-else-if="job?.status === 'succeeded'" class="chip ok">已完成</span>
            <span v-else-if="job?.status === 'failed'" class="chip bad">失败</span>
            <span v-else-if="otherTraining" class="chip warn">另一个方案正在训练</span>
            <span v-else-if="checkJob" class="chip warn">正在详细检查，查完才能训练</span>
            <span v-else class="chip idle">未开始</span>
          </h2>
          <div class="bar"><i :style="{ width: (running ? progress : job?.status === 'succeeded' ? 100 : 0) + '%', background: job?.status === 'succeeded' ? '#1f7a3a' : '#2f6fd6' }"></i></div>
          <div style="display: flex; justify-content: space-between; font-size: 13px; color: #394150; margin-top: 6px">
            <span>{{ running ? stageText(job?.stage) : job?.status === "failed" ? job?.message : metrics ? `共 ${metrics.epochs ?? "—"} 轮，用时 ${dur(metrics.duration_s)}` : "同一时间只能训练一个方案" }}</span>
            <span v-if="running">{{ progress }}%</span>
          </div>
        </section>

        <section class="panel" style="flex: 1; display: flex; flex-direction: column; gap: 10px; min-height: 0">
          <h2 class="ptitle">3　训练结果</h2>
          <div v-if="metrics" style="display: grid; grid-template-columns: 180px minmax(0, 1fr); gap: 18px; flex: 1; min-height: 0">
            <div style="display: flex; flex-direction: column; gap: 12px">
              <div><div class="hint">验证准确率</div><div class="num" :style="lowAccuracy ? 'color:#8c1d14' : ''">{{ pct(metrics.accuracy) }}</div></div>
              <div><div class="hint">各类平均得分（F1）</div><div class="num" style="font-size: 26px">{{ (metrics.macro_f1 ?? 0).toFixed(2) }}</div></div>
              <p v-if="lowAccuracy" class="hint" style="margin: 0; font-size: 13px; color: #8c1d14">准确率偏低：补样本，或检查有没有放错类别的图。</p>
            </div>
            <div style="overflow: auto">
              <div class="hint" style="margin-bottom: 4px">每类矿石被认成了什么（行 = 实际，列 = 识别结果）</div>
              <table class="tbl" style="text-align: center">
                <thead>
                  <tr><th></th><th v-for="l in metrics.labels" :key="l" style="text-align: center">认成 {{ l }}</th><th style="text-align: center">认对比例</th></tr>
                </thead>
                <tbody>
                  <tr v-for="(row, i) in metrics.matrix" :key="i">
                    <th scope="row" style="text-align: left">实际 {{ metrics.labels[i] }}</th>
                    <td v-for="(v, j) in row" :key="j" :style="i === j ? 'background:#dff3e5' : v > 0 ? 'background:#fde4e1' : ''">{{ v }}</td>
                    <td>{{ pct(metrics.per_class?.[metrics.labels[i]]?.recall) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
          <div v-else style="flex: 1; display: flex; align-items: center; justify-content: center; color: #4a5260">{{ running ? "训练完成后显示结果" : "这个方案还没有训练结果" }}</div>
          <div v-if="metrics && model.id === deployedId" style="background: #dff3e5; color: #14532d; border-radius: 4px; padding: 8px 12px; font-size: 14px">这个方案正在使用，训练完成后会自动更新到算力盒，不用再点“调用方案”。</div>
        </section>
      </div>
    </div>
    <div class="dlg-f">
      <span class="hint" style="font-size: 13px">训练在后台进行，可以关掉本窗口去做别的。</span>
      <div style="display: flex; gap: 10px">
        <button v-if="running" class="btn danger" @click="cancel">取消训练</button>
        <button v-else class="btn" :disabled="!canStart" @click="start">{{ model.trained_at ? "重新训练" : "开始训练" }}</button>
        <button class="btn ghost" @click="emit('close')">关闭</button>
      </div>
    </div>
  </div>
  </Teleport>
</template>
