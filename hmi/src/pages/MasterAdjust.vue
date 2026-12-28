<script setup lang="ts">
// 总控调整页：内容同盒子自己的调整页，按层改——改动发给这一层的全部盒子，分数分布是这一层各盒子合在一起的。
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { errorText, get, put } from "../api";
import { LAYER_TEXT, S, layerBoxes, layerSum, layersInUse } from "../store";
import { run, toast } from "../ui";
import NumField from "../components/NumField.vue";
import ScoreHist from "../components/ScoreHist.vue";

const layer = ref<string>(layersInUse.value[0] ?? "upper");
const LP = ref<any | null>(null);
const lpError = ref("");
const scores = ref<any | null>(null);
const conf = ref(0);
const smin = ref(0);
const smax = ref(0);

async function loadLayer() {
  try {
    LP.value = await get(`/fleet/layers/${layer.value}/params`);
    lpError.value = "";
    conf.value = LP.value.blow.min_confidence;
    smin.value = LP.value.blow.size_min;
    smax.value = LP.value.blow.size_max;
  } catch (e) {
    LP.value = null;
    lpError.value = errorText(e);
  }
}
async function loadScores() {
  try {
    scores.value = await get(`/fleet/layers/${layer.value}/scores`);
  } catch {
    /* 保留上次的 */
  }
}
watch(
  layer,
  () => {
    scores.value = null;
    loadLayer();
    loadScores();
  },
  { immediate: true },
);
watch(layersInUse, (ls) => {
  if (!ls.includes(layer.value) && ls.length) layer.value = ls[0];
});
const timer = window.setInterval(loadScores, 2000);
onBeforeUnmount(() => clearInterval(timer));

const B = computed(() => LP.value?.blow);
const lim = (k: string): [number, number] => LP.value?.limits?.blow?.[k] ?? [0, 255];
// 只列这一层方案里有样本的类别；方案是从别的盒子部署过来的（不带样本）或还没有方案时，列全部
const classes = computed<string[]>(() => (LP.value?.classes?.length ? LP.value.classes : S.classNames));
const blowNames = computed(() => (B.value?.classes ?? []).join("、"));
const n = computed(() => layerBoxes(layer.value).length);

async function save(patch: Record<string, any>) {
  const r = await run(() => put(`/fleet/layers/${layer.value}/params/blow`, patch));
  if (!r) return loadLayer();
  if (LP.value && r.applied) {
    LP.value.blow = r.applied;
    conf.value = r.applied.min_confidence;
    smin.value = r.applied.size_min;
    smax.value = r.applied.size_max;
  }
  const bad = (r.boxes ?? []).filter((b: any) => !b.ok);
  if (bad.length) toast(bad.map((b: any) => `${b.id} 号`).join("、") + "盒子没改上：" + bad[0].message, "warn", 8000);
}
function toggleClass(c: string) {
  const cur: string[] = B.value?.classes ?? [];
  const set = new Set(cur.includes(c) ? cur.filter((x) => x !== c) : [...cur, c]);
  const order = [...S.classNames, ...cur.filter((x) => !S.classNames.includes(x))];
  save({ classes: order.filter((x) => set.has(x)) });
}
function commitSize() {
  if (smin.value > smax.value) smin.value = smax.value;
  save({ size_min: smin.value, size_max: smax.value });
}
const hasScores = computed(() => !!scores.value?.available && scores.value.total > 0);
const wouldBlow = computed(() => (scores.value?.hist ?? []).slice(conf.value).reduce((a: number, b: number) => a + b, 0));
const particles = computed(() => layerSum(layer.value, "particles_per_min"));
const blown = computed(() => layerSum(layer.value, "blown_per_min"));
const ratio = computed(() => (particles.value > 0 ? Math.round((blown.value / particles.value) * 100) + "%" : "—"));
const differs = computed<number[]>(() => LP.value?.differs?.blow ?? []);
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 12px">
    <div style="display: flex; align-items: center; gap: 16px; min-height: 44px">
      <div v-if="layersInUse.length > 1" class="tabs" style="width: 420px">
        <button v-for="l in layersInUse" :key="l" class="tab" :class="{ on: layer === l }" style="flex: 1; font-size: 17px" @click="layer = l">{{ LAYER_TEXT[l] }}<em>{{ layerBoxes(l).length }} 个盒子</em></button>
      </div>
      <span class="hint" style="font-size: 14px">
        <template v-if="lpError">{{ lpError }}</template>
        <template v-else-if="differs.length">{{ differs.map((i) => i + " 号").join("、") }}盒子的设置和这里不一样（被单独改过），在这里改一次就统一了。</template>
        <template v-else>正在调{{ LAYER_TEXT[layer] }}。改动立即保存，发给{{ LAYER_TEXT[layer] }}的 {{ n }} 个盒子，运行中立即生效。</template>
      </span>
    </div>

    <div v-if="B" style="display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 16px; flex: 1; min-height: 0">
      <div style="display: flex; flex-direction: column; gap: 14px">
        <section class="panel">
          <h2 class="ptitle">吹出哪些类别 <span class="hint">可多选；只列出{{ LAYER_TEXT[layer] }}方案里有样本的类别</span></h2>
          <div class="tabs">
            <button v-for="c in classes" :key="c" class="tab" :aria-pressed="B.classes.includes(c)" style="min-width: 120px; height: 56px; font-size: 20px" :style="B.classes.includes(c) ? 'background:#a21caf;border-color:#a21caf;color:#fff' : ''" @click="toggleClass(c)">
              {{ c }}<em v-if="B.classes.includes(c)" style="font-size: 14px">吹出</em>
            </button>
          </div>
        </section>

        <section class="panel">
          <h2 class="ptitle">最低置信度 <span class="hint">{{ lim("min_confidence")[0] }}~{{ lim("min_confidence")[1] }}，石头的分数达到它才吹</span></h2>
          <div style="display: grid; grid-template-columns: minmax(0, 1fr) 104px; align-items: center; column-gap: 16px">
            <ScoreHist v-if="hasScores" :hist="scores.hist" :threshold="conf" :height="52" />
            <div v-else class="hint" style="height: 52px; display: flex; align-items: center; justify-content: center; font-size: 13px; border-bottom: 1px solid #9aa1ad; margin: 0 14px">分选一遍后，这里画出这一层每颗石头的分数分布</div>
            <span></span>
            <input v-model.number="conf" class="slider" type="range" aria-label="最低置信度" :min="lim('min_confidence')[0]" :max="lim('min_confidence')[1]" step="1" @change="save({ min_confidence: conf })" />
            <NumField title="最低置信度" :value="conf" :min="lim('min_confidence')[0]" :max="lim('min_confidence')[1]" @commit="(v) => save({ min_confidence: v })" />
          </div>
          <p class="hint" style="margin: 8px 0 0; font-size: 13px">
            当前 {{ conf }} ≈ {{ Math.round((conf / 255) * 100) }}%：像“{{ blowNames || "要吹的类别" }}”的程度到这个数就吹。<template v-if="hasScores">分布图是{{ LAYER_TEXT[layer] }} {{ scores.boxes.length }} 个盒子合在一起的：{{ scores.running ? "这一遍" : "最近一遍" }} {{ scores.total }} 颗，按这个门槛吹 {{ wouldBlow }} 颗。</template>调大：误吹减少，漏吹增多；调小则相反。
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
        </section>
      </div>

      <section class="panel" style="display: flex; flex-direction: column; gap: 12px">
        <h2 class="ptitle">{{ LAYER_TEXT[layer] }}调整效果 <span class="hint">最近 1 分钟</span></h2>
        <div><div class="hint">识别到</div><div class="num">{{ particles }} <span style="font-size: 15px; font-weight: 400">颗/分</span></div></div>
        <div><div class="hint">吹出</div><div class="num" style="color: #7a1586">{{ blown }} <span style="font-size: 15px; font-weight: 400">颗/分</span></div></div>
        <div><div class="hint">吹出比例</div><div class="num">{{ ratio }}</div></div>
        <p class="hint" style="margin: auto 0 0; font-size: 13px">数字是{{ LAYER_TEXT[layer] }} {{ n }} 个盒子的合计。要看门槛两边的石头小图，到“工程师”里进入某个盒子的调整页。</p>
      </section>
    </div>
    <div v-else style="margin: auto; font-size: 17px; color: #4a5260">{{ lpError || "正在读取这一层的设置…" }}</div>
  </main>
</template>
