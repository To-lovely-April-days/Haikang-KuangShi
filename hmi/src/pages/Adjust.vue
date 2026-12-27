<script setup lang="ts">
// 调整页：吹出哪些类别、最低置信度、粒度范围。改动立即保存并对运行中的识别生效（不经过下位机）。
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { get } from "../api";
import { S, currentModel, saveParams } from "../store";
import { run, toastWarnings } from "../ui";
import NumField from "../components/NumField.vue";
import ScoreDialog from "../components/ScoreDialog.vue";
import ScoreHist from "../components/ScoreHist.vue";

const B = computed(() => S.params?.blow);
const lim = (k: string): [number, number] => S.params?.limits?.blow?.[k] ?? [0, 255];

// 只列当前方案里有样本的类别；没有方案时列全部
const classes = computed<string[]>(() => {
  const m = currentModel.value;
  const withSamples = (m?.classes ?? []).filter((c: any) => c.sample_count > 0).map((c: any) => c.name);
  return withSamples.length ? withSamples : S.classNames;
});

async function save(patch: Record<string, any>) {
  const r = await run(() => saveParams("blow", patch));
  if (r) toastWarnings(r.warnings);
}
function toggleClass(c: string) {
  const set = new Set<string>(B.value.classes);
  set.has(c) ? set.delete(c) : set.add(c);
  save({ classes: S.classNames.filter((n) => set.has(n)) });
}

// 滑块拖动时先改本地值，松手再保存
const conf = ref(0);
const smin = ref(0);
const smax = ref(255);
watch(
  B,
  (b) => {
    if (!b) return;
    conf.value = b.min_confidence;
    smin.value = b.size_min;
    smax.value = b.size_max;
  },
  { immediate: true, deep: true },
);
function commitSize() {
  if (smin.value > smax.value) [smin.value, smax.value] = [smax.value, smin.value];
  save({ size_min: smin.value, size_max: smax.value });
}

// ---- 分数分布（后端分选时顺带记的，这里只显示）----
const scores = ref<any>(null);
const showScores = ref(false);
async function loadScores() {
  try {
    scores.value = await get("/run/scores");
  } catch {
    /* 保留上次结果 */
  }
}
loadScores();
const scoresTimer = window.setInterval(loadScores, 3000);
onBeforeUnmount(() => clearInterval(scoresTimer));
const hasScores = computed(() => !!scores.value?.available && scores.value.total > 0);
const wouldBlow = computed(() => (hasScores.value ? (scores.value.hist as number[]).slice(conf.value).reduce((a, b) => a + b, 0) : 0));
const blowNames = computed(() => (B.value?.classes ?? []).join("、"));

const stats = computed(() => S.state?.stats ?? {});
const ratio = computed(() => {
  const p = stats.value.particles_per_min ?? 0;
  return p > 0 ? Math.round(((stats.value.blown_per_min ?? 0) / p) * 100) + "%" : "—";
});
const perClass = computed(() => {
  const m: Record<string, number> = stats.value.per_class_per_min ?? {};
  const max = Math.max(1, ...classes.value.map((c) => m[c] ?? 0));
  return classes.value.map((c) => ({ name: c, value: m[c] ?? 0, width: Math.round(((m[c] ?? 0) / max) * 100), blow: B.value?.classes.includes(c) }));
});
</script>

<template>
  <main v-if="B" class="main" style="display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 16px">
    <div style="display: flex; flex-direction: column; gap: 16px">
      <section class="panel">
        <h2 class="ptitle">吹出哪些类别 <span class="hint">可多选；只列出当前方案里有样本的类别</span></h2>
        <div class="tabs">
          <button
            v-for="c in classes"
            :key="c"
            class="tab"
            :aria-pressed="B.classes.includes(c)"
            style="min-width: 120px; height: 56px; font-size: 20px"
            :style="B.classes.includes(c) ? 'background:#a21caf;border-color:#a21caf;color:#fff' : ''"
            @click="toggleClass(c)"
          >
            {{ c }}<em v-if="B.classes.includes(c)" style="font-size: 14px">吹出</em>
          </button>
        </div>
        <p class="hint" style="margin: 10px 0 0; font-size: 13px">没选中的类别留在皮带上。一个都不选 = 只识别不吹气。</p>
      </section>

      <section class="panel">
        <h2 class="ptitle">最低置信度 <span class="hint">{{ lim("min_confidence")[0] }}~{{ lim("min_confidence")[1] }}，石头的分数达到它才吹</span></h2>
        <div style="display: grid; grid-template-columns: minmax(0, 1fr) 104px; align-items: center; column-gap: 16px">
          <ScoreHist v-if="hasScores" :hist="scores.hist" :threshold="conf" :height="52" />
          <div v-else class="hint" style="height: 52px; display: flex; align-items: center; justify-content: center; font-size: 13px; border-bottom: 1px solid #9aa1ad; margin: 0 14px">分选一遍后，这里画出每颗石头的分数分布</div>
          <button class="btn ghost sm" style="padding: 0; align-self: end" :disabled="!hasScores" @click="showScores = true">看石头</button>
          <input v-model.number="conf" class="slider" type="range" aria-label="最低置信度" :min="lim('min_confidence')[0]" :max="lim('min_confidence')[1]" step="1" @change="save({ min_confidence: conf })" />
          <NumField title="最低置信度" :value="conf" :min="lim('min_confidence')[0]" :max="lim('min_confidence')[1]" @commit="(v) => save({ min_confidence: v })" />
        </div>
        <p class="hint" style="margin: 8px 0 0; font-size: 13px">
          当前 {{ conf }} ≈ {{ Math.round((conf / 255) * 100) }}%：像“{{ blowNames || "要吹的类别" }}”的程度到这个数就吹。<template v-if="hasScores">{{ scores.running ? "这一遍" : "最近一遍" }} {{ scores.total }} 颗，按这个门槛吹 {{ wouldBlow }} 颗。</template>调大：误吹减少，漏吹增多；调小则相反。
        </p>
      </section>

      <section class="panel" style="flex: 1">
        <h2 class="ptitle">粒度范围 <span class="hint">{{ lim("size_min")[0] }}~{{ lim("size_max")[1] }}，只吹这个大小范围内的矿石</span></h2>
        <div style="display: grid; grid-template-columns: 56px minmax(0, 1fr) 104px; align-items: center; column-gap: 16px; row-gap: 8px">
          <span>下限</span>
          <input v-model.number="smin" class="slider" type="range" aria-label="粒度下限" :min="lim('size_min')[0]" :max="lim('size_max')[1]" step="1" @change="commitSize" />
          <NumField title="粒度下限" :value="smin" :min="lim('size_min')[0]" :max="smax" @commit="(v) => save({ size_min: v })" />
          <span>上限</span>
          <input v-model.number="smax" class="slider" type="range" aria-label="粒度上限" :min="lim('size_min')[0]" :max="lim('size_max')[1]" step="1" @change="commitSize" />
          <NumField title="粒度上限" :value="smax" :min="smin" :max="lim('size_max')[1]" @commit="(v) => save({ size_max: v })" />
        </div>
        <p class="hint" style="margin: 8px 0 0; font-size: 13px">下限调大可以不吹碎屑。下限不能大于上限。数值对应的实际面积由后端换算。</p>
      </section>
    </div>

    <section class="panel" style="display: flex; flex-direction: column; gap: 12px">
      <h2 class="ptitle">调整效果 <span class="hint">最近 1 分钟</span></h2>
      <div><div class="hint">识别到</div><div class="num">{{ stats.particles_per_min ?? 0 }} <span style="font-size: 15px; font-weight: 400">颗/分</span></div></div>
      <div><div class="hint">吹出</div><div class="num" style="color: #7a1586">{{ stats.blown_per_min ?? 0 }} <span style="font-size: 15px; font-weight: 400">颗/分</span></div></div>
      <div><div class="hint">吹出比例</div><div class="num">{{ ratio }}</div></div>
      <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 4px">
        <div v-for="c in perClass" :key="c.name" style="display: grid; grid-template-columns: 44px minmax(0, 1fr) 44px; align-items: center; gap: 8px">
          <span style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap">{{ c.name }}</span>
          <div class="bar"><i :style="{ width: c.width + '%', background: c.blow ? '#a21caf' : '#2f6fd6' }"></i></div>
          <span style="text-align: right">{{ c.value }}</span>
        </div>
      </div>
      <p class="hint" style="margin: auto 0 0; font-size: 13px">本页改动立即保存、运行中立即生效。边调边看这里的数字变化。</p>
    </section>
    <ScoreDialog v-if="showScores && scores" :scores="scores" :conf="conf" :min="lim('min_confidence')[0]" :max="lim('min_confidence')[1]" :blow-names="blowNames || '要吹的类别'" @update:conf="(v) => (conf = v)" @commit="(v) => save({ min_confidence: v })" @close="showScores = false" />
  </main>
</template>
