<script setup lang="ts">
// 分数分布图：横轴是分数 0~255（和最低置信度同一把尺子），门槛线右边（要吹的）一种颜色、左边一种颜色。
// 两头的柱子往往比中间高几十倍，所以柱高按开方画，中间那些“拿不准”的石头才看得见。
// 左右各留 14px，是为了和下面滑块的滑钮位置对齐（滑钮宽 28px，中心只能走到离边 14px）。
import { computed } from "vue";

const props = defineProps<{ hist: number[]; threshold: number; height: number }>();
const GROUP = 4; // 每 4 个刻度并成一根柱子，颜色仍按每个刻度各自在门槛哪一边来分

const cols = computed(() => {
  const h = props.hist;
  const sums: number[] = [];
  for (let i = 0; i < 256; i += GROUP) sums.push(h.slice(i, i + GROUP).reduce((a, b) => a + (b || 0), 0));
  const max = Math.max(1, ...sums);
  const H = props.height;
  return Array.from({ length: 256 }, (_, v) => {
    const n = sums[Math.floor(v / GROUP)];
    const bar = n > 0 ? Math.max(2, Math.sqrt(n / max) * (H - 2)) : 0;
    return { v, y: H - bar, bar, blow: v >= props.threshold };
  });
});
</script>

<template>
  <div style="padding: 0 14px">
    <svg :viewBox="`-0.5 0 256 ${height}`" preserveAspectRatio="none" :style="{ display: 'block', width: '100%', height: height + 'px', overflow: 'visible' }" aria-hidden="true">
      <line x1="-0.5" x2="255.5" :y1="height" :y2="height" stroke="#9aa1ad" stroke-width="1" vector-effect="non-scaling-stroke" />
      <rect v-for="c in cols" :key="c.v" :x="c.v - 0.5" :y="c.y" width="1.02" :height="c.bar" :fill="c.blow ? '#a21caf' : '#2f6fd6'" />
      <line :x1="threshold - 0.5" :x2="threshold - 0.5" y1="0" :y2="height" stroke="#1f2329" stroke-width="2" stroke-dasharray="4 3" vector-effect="non-scaling-stroke" />
    </svg>
  </div>
</template>
