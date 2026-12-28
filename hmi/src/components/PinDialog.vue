<script setup lang="ts">
// 输入一串数字密码（工程师密码）。确定时把输入交给外面核对；外面给 error 就显示出来并清空重输。
import { ref, watch } from "vue";
import DigitPad from "./DigitPad.vue";

const props = defineProps<{ title: string; hint?: string; error?: string; busy?: boolean }>();
const emit = defineEmits<{ submit: [value: string]; cancel: [] }>();
const value = ref("");
watch(
  () => [props.error, props.title],
  () => (value.value = ""),
);
function key(k: string) {
  if (k === "清空") value.value = "";
  else if (k === "←") value.value = value.value.slice(0, -1);
  else if (value.value.length < 12) value.value += k;
}
</script>

<template>
  <div class="mask" style="z-index: 46"></div>
  <div class="dlg" role="dialog" :aria-label="title" style="z-index: 47; left: 450px; top: 120px; width: 380px">
    <div class="dlg-h">{{ title }}</div>
    <div class="dlg-b">
      <div class="kp-display" :class="{ bad: !!error && !value }" style="justify-content: center; letter-spacing: 8px; font-size: 28px">{{ value ? "●".repeat(value.length) : "&nbsp;" }}</div>
      <div style="min-height: 22px; font-size: 14px; margin: -4px 0 8px" :style="error ? 'color:#8c1d14;font-weight:600' : 'color:#4a5260'">{{ error || hint || "" }}</div>
      <DigitPad @key="key" />
    </div>
    <div class="dlg-f" style="justify-content: flex-end">
      <button class="btn ghost" style="min-width: 90px" @click="emit('cancel')">取消</button>
      <button class="btn" style="min-width: 90px" :disabled="value.length < 4 || busy" @click="emit('submit', value)">确定</button>
    </div>
  </div>
</template>
