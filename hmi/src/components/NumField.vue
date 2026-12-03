<script setup lang="ts">
// 数字输入框：点一下弹出屏幕数字键盘（触摸屏没有实体键盘），确认后才发出 commit。
import { askNumber } from "../ui";

const props = defineProps<{
  value: number | null | undefined;
  min: number;
  max: number;
  title: string;
  decimal?: boolean;
  disabled?: boolean;
  width?: number;
}>();
const emit = defineEmits<{ commit: [value: number] }>();

async function open() {
  if (props.disabled) return;
  const v = await askNumber(props.title, Number(props.value ?? 0), props.min, props.max, !!props.decimal);
  if (v !== null && v !== props.value) emit("commit", v);
}
</script>

<template>
  <button
    type="button"
    class="inp numfield"
    :class="{ off: disabled }"
    :style="width ? { width: width + 'px' } : undefined"
    :aria-label="title"
    :disabled="disabled"
    @click="open"
  >
    {{ value ?? "—" }}
  </button>
</template>
