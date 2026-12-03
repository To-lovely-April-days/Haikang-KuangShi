<script setup lang="ts">
// 加减步进器：− / ＋ 每次改 1（按住连续改），点中间的数弹键盘。停手 400 ms 后发出一次 commit。
import { ref, watch } from "vue";
import { askNumber } from "../ui";

const props = defineProps<{ value: number; min: number; max: number; title: string; big?: boolean; disabled?: boolean }>();
const emit = defineEmits<{ commit: [value: number]; change: [value: number] }>();

const local = ref(props.value);
watch(
  () => props.value,
  (v) => (local.value = v),
);

let commitTimer: number | undefined;
let holdTimer: number | undefined;

function bump(d: number) {
  const v = Math.min(props.max, Math.max(props.min, local.value + d));
  if (v === local.value) return;
  local.value = v;
  emit("change", v);
  clearTimeout(commitTimer);
  commitTimer = window.setTimeout(() => emit("commit", local.value), 400);
}
function down(d: number) {
  if (props.disabled) return;
  bump(d);
  let delay = 350;
  const tick = () => {
    bump(d);
    delay = Math.max(40, delay * 0.8);
    holdTimer = window.setTimeout(tick, delay);
  };
  holdTimer = window.setTimeout(tick, delay);
}
function up() {
  clearTimeout(holdTimer);
}
async function open() {
  if (props.disabled) return;
  const v = await askNumber(props.title, local.value, props.min, props.max);
  if (v !== null && v !== local.value) {
    local.value = v;
    emit("change", v);
    emit("commit", v);
  }
}
</script>

<template>
  <div class="stepper" :class="{ big }">
    <button type="button" :aria-label="title + '减 1'" :disabled="disabled" @pointerdown.prevent="down(-1)" @pointerup="up" @pointerleave="up" @pointercancel="up">−</button>
    <button type="button" class="stepper-val" :aria-label="title" :disabled="disabled" @click="open">{{ local }}</button>
    <button type="button" :aria-label="title + '加 1'" :disabled="disabled" @pointerdown.prevent="down(1)" @pointerup="up" @pointerleave="up" @pointercancel="up">＋</button>
  </div>
</template>
