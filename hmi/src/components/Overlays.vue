<script setup lang="ts">
// 全局浮层：提示条、确认框、数字键盘。
import { computed } from "vue";
import { ui } from "../ui";

function answer(v: boolean) {
  ui.confirm?.resolve(v);
  ui.confirm = null;
}

const kp = computed(() => ui.keypad);
const num = computed(() => (kp.value && kp.value.value !== "" && kp.value.value !== "-" ? Number(kp.value.value) : NaN));
const valid = computed(() => !!kp.value && !Number.isNaN(num.value) && num.value >= kp.value.min && num.value <= kp.value.max);
let fresh = true; // 打开后第一次按数字键直接覆盖原值

function key(k: string) {
  const p = ui.keypad;
  if (!p) return;
  if (k === "C") p.value = "";
  else if (k === "←") p.value = p.value.slice(0, -1);
  else if (k === ".") {
    if (p.decimal && !p.value.includes(".")) p.value = (fresh ? "0" : p.value || "0") + ".";
  } else if (k === "±") {
    if (p.min < 0) p.value = p.value.startsWith("-") ? p.value.slice(1) : "-" + p.value;
  } else {
    p.value = fresh ? k : p.value === "0" ? k : p.value + k;
    if (p.value.length > 9) p.value = p.value.slice(0, 9);
  }
  fresh = false;
}
function closeKeypad(ok: boolean) {
  const p = ui.keypad;
  if (!p) return;
  if (ok && !valid.value) return;
  p.resolve(ok ? num.value : null);
  ui.keypad = null;
  fresh = true;
}
</script>

<template>
  <div class="toasts" aria-live="polite">
    <div v-for="t in ui.toasts" :key="t.id" class="toast" :class="t.kind">{{ t.text }}</div>
  </div>

  <template v-if="ui.confirm">
    <div class="mask" style="z-index: 50"></div>
    <div class="dlg" role="alertdialog" :aria-label="ui.confirm.title" style="z-index: 51; left: 390px; top: 250px; width: 500px">
      <div class="dlg-h">{{ ui.confirm.title }}</div>
      <div class="dlg-b" style="font-size: 17px; min-height: 80px; white-space: pre-line">{{ ui.confirm.text }}</div>
      <div class="dlg-f" style="justify-content: flex-end">
        <button class="btn ghost" style="min-width: 120px" @click="answer(false)">取消</button>
        <button class="btn" :class="{ danger: ui.confirm.danger }" style="min-width: 120px" @click="answer(true)">{{ ui.confirm.okText }}</button>
      </div>
    </div>
  </template>

  <template v-if="kp">
    <div class="mask" style="z-index: 60" @click="closeKeypad(false)"></div>
    <div class="dlg" role="dialog" :aria-label="kp.title" style="z-index: 61; left: 450px; top: 130px; width: 380px">
      <div class="dlg-h">
        {{ kp.title }} <span style="font-size: 13px; font-weight: 400">{{ kp.min }} ~ {{ kp.max }}</span>
      </div>
      <div class="dlg-b">
        <div class="kp-display" :class="{ bad: kp.value !== '' && !valid }">{{ kp.value || "&nbsp;" }}</div>
        <div class="kp-grid">
          <button v-for="k in ['7', '8', '9', '4', '5', '6', '1', '2', '3']" :key="k" class="kp-key" @click="key(k)">{{ k }}</button>
          <button class="kp-key" :disabled="!kp.decimal && kp.min >= 0" @click="key(kp.decimal ? '.' : '±')">{{ kp.decimal ? "." : kp.min < 0 ? "±" : "" }}</button>
          <button class="kp-key" @click="key('0')">0</button>
          <button class="kp-key" aria-label="退格" @click="key('←')">←</button>
        </div>
      </div>
      <div class="dlg-f">
        <button class="btn ghost" @click="key('C')">清空</button>
        <div style="display: flex; gap: 10px">
          <button class="btn ghost" style="min-width: 90px" @click="closeKeypad(false)">取消</button>
          <button class="btn" :class="{ off: !valid }" style="min-width: 90px" :disabled="!valid" @click="closeKeypad(true)">确定</button>
        </div>
      </div>
    </div>
  </template>
</template>
