<script setup lang="ts">
// 开始页：运行 / 暂停 / 停止、使用方案（含调用方案弹窗）、运行条件、本次运行统计。
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { API, get, patch, post, upload } from "../api";
import { S, currentModel, deployedId, faultText, faults, jobDone, refreshModels, runChecks, runState } from "../store";
import { confirm, run, toast, toastWarnings } from "../ui";

// ---- 运行控制 ----
const pending = ref("");
async function act(what: "start" | "pause" | "stop") {
  if (pending.value) return;
  if (what === "stop" && runState.value === "running" && !(await confirm("停止运行", "确定要停止分选吗？", { okText: "停止" }))) return;
  pending.value = what;
  const r = await run(() => post(`/run/${what}`));
  pending.value = "";
  if (r && r.mcu_ack === false) toast("已执行，但下位机没有确认", "warn");
}
const canStart = computed(() => ["stopped", "paused"].includes(runState.value));
const canPause = computed(() => runState.value === "running");
const hint = computed(() => {
  switch (runState.value) {
    case "running":
      return "正在分选。暂停 = 继续识别但不吹气；停止 = 全部停下。";
    case "paused":
      return "已暂停：继续识别和统计，但不吹气。点“运行”恢复吹气。";
    case "sampling":
      return "正在采集样本，结束后才能运行。点“停止”会取消采集。";
    case "fault":
      return "设备故障，已自动停机。故障消除后需要重新点“运行”。";
    case "offline":
      return "连不上后端。";
    default:
      return runChecks.value.every((c) => c.ok) ? "已停止，可以点“运行”开始分选。" : "已停止。下面“运行条件”里有未满足的项，处理后才能运行。";
  }
});

// ---- 使用方案 ----
const desc = ref("");
watch(
  () => currentModel.value?.description,
  (v) => (desc.value = v ?? ""),
  { immediate: true },
);
const descDirty = computed(() => currentModel.value && desc.value !== (currentModel.value.description ?? ""));
async function saveDesc() {
  const m = currentModel.value;
  if (!m) return;
  if (await run(() => patch(`/models/${m.id}`, { description: desc.value }), "方案说明已保存")) await refreshModels();
}
function fmtTime(iso?: string | null) {
  if (!iso) return "—";
  const d = new Date(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
const pct = (v?: number | null) => (v == null ? "—" : Math.round(v * 100) + "%");
const trainedClasses = (m: any) =>
  (m?.classes ?? [])
    .filter((c: any) => c.sample_count > 0)
    .map((c: any) => c.name)
    .join(" · ") || "—";

// ---- 调用方案弹窗 ----
const showDeploy = ref(false);
const picked = ref<number | null>(null);
const deployJobId = ref("");
const deployJob = computed(() => (deployJobId.value ? S.jobs[deployJobId.value] : null));
const pickedModel = computed(() => S.models.find((m) => m.id === picked.value) ?? null);
const canDeploy = computed(() => !!pickedModel.value?.trained_at && !deployJobId.value && picked.value !== deployedId.value);

async function openDeploy() {
  await run(refreshModels);
  picked.value = null;
  deployJobId.value = "";
  showDeploy.value = true;
}
async function deploy() {
  const m = pickedModel.value;
  if (!m || !canDeploy.value) return;
  if (!(await confirm("调用方案", `确定把“${m.name}”部署到算力盒并作为当前方案吗？`, { okText: "部署并使用" }))) return;
  const r = await run(() => post(`/models/${m.id}/deploy`));
  if (r) deployJobId.value = r.job_id;
}
watch(deployJob, (j) => {
  if (!j || !jobDone(j)) return;
  if (j.status === "succeeded") {
    toast("方案已部署");
    toastWarnings(j.result?.warnings);
    showDeploy.value = false;
  } else {
    toast("部署失败：" + (j.message || j.status), "bad", 6000);
  }
  deployJobId.value = "";
});
// ---- 模型包：导出 / 导入（换到另一台盒子用）----
const importInput = ref<HTMLInputElement | null>(null);
const importing = ref(false);
const canExport = computed(() => !!pickedModel.value?.trained_at && !deployJobId.value);
function exportModel() {
  const m = pickedModel.value;
  if (!m || !canExport.value) return;
  // 浏览器直接下载；文件名由后端给
  const a = document.createElement("a");
  a.href = `${API}/models/${m.id}/export`;
  a.download = "";
  a.click();
  toast("正在导出，文件会保存到浏览器的下载目录");
}
async function importModel(ev: Event) {
  const input = ev.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  const m = pickedModel.value;
  if (!file || !m) return;
  const inUse = m.id === deployedId.value;
  if (m.created_at) {
    const text = `${m.id} 号“${m.name}”已经有内容。\n导入后它的训练结果会被换掉，样本保留。` + (inUse ? "\n这个方案正在使用，导入后会立即改用新的。" : "");
    if (!(await confirm("导入模型", text, { okText: "导入", danger: true }))) return;
  }
  importing.value = true;
  const q = `?overwrite=${!!m.created_at}&deploy=${inUse}`;
  const r = await run(() => upload(`/models/${m.id}/import${q}`, file));
  importing.value = false;
  if (!r) return;
  toast(`已导入到 ${m.id} 号`);
  toastWarnings(r.warnings);
  await refreshModels();
  if (r.deploy_job_id) deployJobId.value = r.deploy_job_id;
}
const originText = (m: any) => (m?.origin ? `导入自${m.origin.box ? ` ${m.origin.box} 号盒子` : m.origin.host ? ` ${m.origin.host}` : "其它盒子"}` : "");

function modelStatus(m: any) {
  if (!m.created_at) return { cls: "idle", text: "空" };
  if (m.id === deployedId.value) return { cls: "ok", text: "使用中" };
  if (m.trained_at) return { cls: "info", text: "已训练" };
  return { cls: "warn", text: "未训练" };
}

// ---- 石头密度（后端自动记录，这里只显示）----
const density = ref<any>(null);
const showDensity = ref(false);
async function loadDensity() {
  try {
    density.value = await get("/run/density");
  } catch {
    /* 保留上次结果 */
  }
}
loadDensity();
const densityTimer = window.setInterval(loadDensity, 2000);
onBeforeUnmount(() => clearInterval(densityTimer));
const LEVEL: Record<string, { cls: string; text: string }> = {
  empty: { cls: "idle", text: "空" },
  low: { cls: "ok", text: "稀" },
  mid: { cls: "info", text: "适中" },
  high: { cls: "warn", text: "密" },
};
const level = computed(() => LEVEL[density.value?.level] ?? LEVEL.empty);
const sorting = computed(() => runState.value === "running" || runState.value === "paused");
// 不到 10 秒的带一位小数：最密的那一档常常只有零点几秒，写成"0 秒"会被看成没有发生过
const dur = (s?: number) => (s == null ? "—" : s < 10 ? `${s.toFixed(1)} 秒` : s < 60 ? `${Math.round(s)} 秒` : `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒`);
const ms2 = (v?: number[]) => (v ? `${v[0]} / ${v[1]}` : "—");
function exportDensity() {
  const a = document.createElement("a");
  a.href = `${API}/run/density/export`;
  a.download = "";
  a.click();
  toast("正在导出，文件会保存到浏览器的下载目录");
}

// ---- 统计 ----
const stats = computed(() => S.state?.stats ?? {});
const blowSet = computed(() => new Set<string>(S.params?.blow?.classes ?? []));
const perClass = computed(() => {
  const m: Record<string, number> = stats.value.per_class_per_min ?? {};
  const names = S.classNames.filter((c) => (m[c] ?? 0) > 0 || currentModel.value?.classes?.find((x: any) => x.name === c && x.sample_count > 0));
  const max = Math.max(1, ...names.map((c) => m[c] ?? 0));
  return names.map((c) => ({ name: c, value: m[c] ?? 0, width: Math.round(((m[c] ?? 0) / max) * 100), blow: blowSet.value.has(c) }));
});
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 16px">
    <div style="display: flex; gap: 20px">
      <button class="btn big" :class="{ off: !canStart }" :style="runState === 'running' ? 'background:#1b4fa8;box-shadow:inset 0 0 0 4px #9cc0ff;color:#fff' : ''" :disabled="!canStart || !!pending" @click="act('start')">运行</button>
      <button class="btn big" :class="{ off: !canPause }" :style="runState === 'paused' ? 'background:#8a5a00;box-shadow:inset 0 0 0 4px #ffd98a;color:#fff' : ''" :disabled="!canPause || !!pending" @click="act('pause')">暂停</button>
      <button class="btn big" :disabled="!!pending || runState === 'offline'" @click="act('stop')">停止</button>
    </div>
    <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px">
      <span class="hint" style="font-size: 14px">{{ hint }}</span>
      <span v-if="!faults.length" class="chip ok">无故障</span>
      <span v-else class="chip bad">{{ faults.map((f) => faultText(f.code)).join("、") }}</span>
    </div>

    <div style="display: grid; grid-template-columns: 330px minmax(0, 1fr) minmax(0, 1fr); gap: 16px; flex: 1; min-height: 0">
      <section class="panel" style="display: flex; flex-direction: column; gap: 10px">
        <h2 class="ptitle">
          使用方案
          <span v-if="currentModel" class="chip ok">使用中</span>
          <span v-else class="chip warn">未调用</span>
        </h2>
        <template v-if="currentModel">
          <div style="font-size: 26px; font-weight: 700">{{ currentModel.name }}</div>
          <div class="hint" style="font-size: 13px">类别 {{ trainedClasses(currentModel) }}　|　准确率 {{ pct(currentModel.metrics_summary?.val_accuracy) }}　|　训练于 {{ fmtTime(currentModel.trained_at) }}</div>
          <div v-if="currentModel.needs_retrain" class="hint" style="font-size: 13px; color: #6b4200">样本有改动，建议到“图像”页重新训练</div>
          <label style="display: flex; flex-direction: column; gap: 6px; flex: 1; font-size: 13px; color: #394150; min-height: 0">
            方案说明
            <textarea v-model="desc" class="textin" style="flex: 1; font-size: 15px" placeholder="填写方案说明，例如：矿种、粒度、客户"></textarea>
          </label>
        </template>
        <div v-else style="flex: 1; display: flex; align-items: center; font-size: 15px; color: #394150">还没有调用方案。先到“图像”页采样并训练，再回来点“调用方案”。</div>
        <div style="display: flex; gap: 10px">
          <button class="btn ghost" style="flex: 1" :disabled="!descDirty" @click="saveDesc">保存说明</button>
          <button class="btn" style="flex: 1" @click="openDeploy">调用方案</button>
        </div>
      </section>

      <section class="panel" style="display: flex; flex-direction: column">
        <h2 class="ptitle">运行条件 <span class="hint">全部满足才能运行</span></h2>
        <table class="tbl">
          <tbody>
            <tr v-for="c in runChecks" :key="c.key">
              <td>
                {{ c.label }}
                <router-link v-if="!c.ok" :to="c.go" style="color: #8c1d14; font-size: 13px; margin-left: 8px">→ {{ c.fix }}</router-link>
              </td>
              <td style="text-align: right"><span class="chip" :class="c.ok ? 'ok' : 'bad'">{{ c.value }}</span></td>
            </tr>
          </tbody>
        </table>
        <p class="hint" style="margin: auto 0 0; font-size: 13px">红色的项不满足时点“运行”会被拒绝，按箭头后面的提示去处理。</p>
      </section>

      <section class="panel" style="display: flex; flex-direction: column; gap: 10px">
        <h2 class="ptitle">本次运行统计 <span class="hint">{{ runState === "running" || runState === "paused" ? "每秒刷新" : "上次运行的结果" }}</span></h2>
        <div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px">
          <div><div class="hint">颗粒 / 分钟</div><div class="num">{{ stats.particles_per_min ?? 0 }}</div></div>
          <div><div class="hint">吹出 / 分钟</div><div class="num">{{ stats.blown_per_min ?? 0 }}</div></div>
        </div>
        <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 4px">
          <div v-for="c in perClass" :key="c.name" style="display: grid; grid-template-columns: 44px minmax(0, 1fr) 76px; align-items: center; gap: 8px">
            <span style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap">{{ c.name }}</span>
            <div class="bar"><i :style="{ width: c.width + '%', background: c.blow ? '#a21caf' : '#2f6fd6' }"></i></div>
            <span style="text-align: right">{{ c.value }} /分</span>
          </div>
          <div v-if="!perClass.length" class="hint" style="font-size: 13px">还没有数据。</div>
        </div>
        <p class="hint" style="margin: 0; font-size: 13px">紫色 = 设为吹出的类别。</p>
        <div style="margin-top: auto; display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 14px">
          <span style="display: inline-flex; align-items: center; gap: 6px">石头密度 <b>{{ sorting ? (density?.occupancy_1min_pct ?? 0) + "%" : "—" }}</b> <span v-if="sorting" class="chip" :class="level.cls">{{ level.text }}</span></span>
          <button class="btn ghost sm" @click="showDensity = true">密度记录</button>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 13px; color: #394150">
          <span>累计颗粒 {{ stats.particles_total ?? 0 }}</span><span>累计吹出 {{ stats.blown_total ?? 0 }}</span><span>处理延时 {{ Math.round(stats.chunk_latency_ms_p50 ?? 0) }} ms</span>
        </div>
      </section>
    </div>

    <Teleport to="#screen">
    <template v-if="showDensity">
      <div class="mask" style="z-index: 20"></div>
      <div class="dlg" role="dialog" aria-label="密度记录" style="z-index: 21; left: 170px; top: 90px; width: 940px; height: 620px">
        <div class="dlg-h">密度记录 <span style="font-size: 13px; font-weight: 400">分选时自动记录，不影响分选速度</span></div>
        <div class="dlg-b" style="overflow: auto">
          <div style="display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px">
            <div><div class="hint">记录时长</div><div style="font-size: 20px; font-weight: 700">{{ dur(density?.elapsed_s) }}</div></div>
            <div><div class="hint">最密时占皮带</div><div style="font-size: 20px; font-weight: 700">{{ density?.occupancy_max_pct ?? 0 }}%</div></div>
            <div><div class="hint">来不及丢掉的画面</div><div style="font-size: 20px; font-weight: 700" :style="density?.dropped ? 'color:#8c1d14' : ''">{{ density?.dropped ?? 0 }} 段</div></div>
            <div><div class="hint">迟到的吹气指令</div><div style="font-size: 20px; font-weight: 700" :style="density?.eject_late ? 'color:#8c1d14' : ''">{{ density?.eject_late ?? 0 }} 条</div></div>
            <div><div class="hint">存下的密集画面</div><div style="font-size: 20px; font-weight: 700">{{ density?.images ?? 0 }} 张</div></div>
          </div>
          <table class="tbl">
            <thead>
              <tr><th>石头占皮带</th><th>时长</th><th>石头</th><th>排队 ms</th><th>找石头 ms</th><th>分类 ms</th><th>超时的画面</th><th>丢画面</th><th>指令迟到</th></tr>
            </thead>
            <tbody>
              <tr v-for="b in density?.buckets ?? []" :key="b.from_pct">
                <td>{{ b.from_pct }}% ~ {{ b.to_pct }}%</td>
                <td>{{ dur(b.seconds) }}</td>
                <td>{{ b.stones ?? "—" }} 颗</td>
                <td>{{ ms2(b.wait_ms) }}</td>
                <td>{{ ms2(b.segment_ms) }}</td>
                <td>{{ ms2(b.classify_ms) }}</td>
                <td :style="b.over_budget_pct >= 10 ? 'color:#8c1d14;font-weight:600' : ''">{{ b.over_budget_pct }}%</td>
                <td :style="b.dropped ? 'color:#8c1d14;font-weight:600' : ''">{{ b.dropped }}</td>
                <td :style="b.eject_late ? 'color:#8c1d14;font-weight:600' : ''">{{ b.eject_late }}</td>
              </tr>
              <tr v-if="!density?.buckets?.length"><td colspan="9" style="color: #4a5260">还没有记录，运行分选后自动开始。</td></tr>
            </tbody>
          </table>
          <p v-if="density?.budget_ms" class="hint" style="margin: 12px 0 0; font-size: 13px">耗时写的是“平均 / 最大”。“找石头”和“分类”同时进行，每一步都要在 {{ density.budget_ms }} ms 内算完，超过就会排队。越密的行超时越多，说明是石头太密处理不过来；“找石头”和“分类”哪一列大，就是哪一步慢。</p>
          <p v-if="density?.failed" class="hint" style="margin: 8px 0 0; font-size: 13px; color: #8c1d14">这次记录中途出错停止了，分选不受影响。</p>
        </div>
        <div class="dlg-f">
          <span class="hint" style="font-size: 13px">{{ sorting ? "停止分选后才能导出。" : "导出的文件里有每秒的记录和最密的画面。" }}</span>
          <div style="display: flex; gap: 10px">
            <button class="btn ghost" @click="showDensity = false">关闭</button>
            <button class="btn" :disabled="sorting || !density?.run_no" @click="exportDensity">导出记录</button>
          </div>
        </div>
      </div>
    </template>
    <template v-if="showDeploy">
      <div class="mask" style="z-index: 20"></div>
      <div class="dlg" role="dialog" aria-label="调用方案" style="z-index: 21; left: 170px; top: 90px; width: 940px; height: 620px">
        <div class="dlg-h">调用方案 <span style="font-size: 13px; font-weight: 400">选一个已训练的方案部署到算力盒</span></div>
        <div class="dlg-b" style="overflow: auto">
          <table class="tbl">
            <thead>
              <tr><th style="width: 60px">编号</th><th>名称</th><th>类别（样本数）</th><th style="width: 120px">训练时间</th><th style="width: 80px">准确率</th><th style="width: 110px">状态</th></tr>
            </thead>
            <tbody>
              <tr v-for="m in S.models" :key="m.id" :class="{ 'sel-row': picked === m.id }" style="cursor: pointer" @click="!deployJobId && !importing && (picked = m.id)">
                <td>{{ m.id }}</td>
                <template v-if="m.created_at">
                  <td>{{ m.name }}<span v-if="m.origin" class="hint" style="font-size: 12px; margin-left: 6px">{{ originText(m) }}</span></td>
                  <td>{{ m.classes.filter((c: any) => c.sample_count > 0).map((c: any) => `${c.name} ${c.sample_count}`).join(" · ") || "无样本" }}</td>
                  <td>{{ fmtTime(m.trained_at) }}</td>
                  <td>{{ pct(m.metrics_summary?.val_accuracy) }}</td>
                </template>
                <td v-else colspan="4" style="color: #4a5260">空（到“图像”页新建，或选中后点“导入”）</td>
                <td><span class="chip" :class="modelStatus(m).cls">{{ modelStatus(m).text }}</span></td>
              </tr>
            </tbody>
          </table>
          <div v-if="deployJob" style="margin-top: 16px; display: flex; flex-direction: column; gap: 6px">
            <div style="display: flex; justify-content: space-between; font-size: 14px"><span>正在部署 {{ pickedModel?.name }} … {{ deployJob.stage }}</span><span>{{ Math.round((deployJob.progress ?? 0) * 100) }}%</span></div>
            <div class="bar"><i :style="{ width: Math.round((deployJob.progress ?? 0) * 100) + '%' }"></i></div>
          </div>
        </div>
        <div class="dlg-f">
          <span class="hint" style="font-size: 13px">
            <template v-if="!pickedModel">点一行选择方案。</template>
            <template v-else-if="importing">正在导入…</template>
            <template v-else-if="pickedModel.id === deployedId">这个方案正在使用。</template>
            <template v-else-if="!pickedModel.created_at">空编号：可以把别的盒子导出的模型导入到这里。</template>
            <template v-else-if="!pickedModel.trained_at">这个方案还没训练，不能调用。请先到“图像”页训练。</template>
            <template v-else>已选：{{ pickedModel.name }}（准确率 {{ pct(pickedModel.metrics_summary?.val_accuracy) }}）</template>
          </span>
          <div style="display: flex; gap: 10px">
            <input ref="importInput" type="file" accept=".zip,application/zip" style="display: none" @change="importModel" />
            <button class="btn ghost" :disabled="!pickedModel || !!deployJobId || importing" title="把别的盒子导出的模型文件导入到选中的编号" @click="importInput?.click()">导入</button>
            <button class="btn ghost" :disabled="!canExport" title="导出成一个文件，拿到另一台盒子导入" @click="exportModel">导出</button>
            <button class="btn ghost" :disabled="!!deployJobId" @click="showDeploy = false">关闭</button>
            <button class="btn" :disabled="!canDeploy" @click="deploy">部署并使用</button>
          </div>
        </div>
      </div>
    </template>
    </Teleport>
  </main>
</template>
