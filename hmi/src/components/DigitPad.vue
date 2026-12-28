<script setup lang="ts">
// 数字键盘（密码、授权码用）：只管按键，输入的内容由外面保管。
const emit = defineEmits<{ key: [k: string] }>();
const KEYS = ["7", "8", "9", "4", "5", "6", "1", "2", "3", "清空", "0", "←"];
</script>

<template>
  <div class="kp-grid">
    <button v-for="k in KEYS" :key="k" type="button" class="kp-key" :style="k.length > 1 ? 'height:56px;font-size:17px' : 'height:56px'" :aria-label="k === '←' ? '退格' : k" @click="emit('key', k)">{{ k }}</button>
  </div>
</template>
