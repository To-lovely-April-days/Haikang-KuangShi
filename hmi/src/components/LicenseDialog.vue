<script setup lang="ts">
// 输入授权码。blocking = 已到期：只能输码或关机，关不掉；否则是工程师页 / 到期提醒里主动打开的，可以取消。
import { computed, ref } from "vue";
import { post } from "../api";
import { S, dialogs, refreshLicense } from "../store";
import { confirm, run, toast } from "../ui";
import { errorText } from "../api";
import DigitPad from "./DigitPad.vue";

const props = defineProps<{ blocking: boolean }>();
const code = ref("");
const error = ref("");
const busy = ref(false);
const L = computed(() => S.license ?? {});
const group = (s: string) => (s || "").replace(/(\d{4})(?=\d)/g, "$1 ");
const groups = computed(() => [0, 1, 2, 3].map((i) => code.value.slice(i * 4, i * 4 + 4)));
const cur = computed(() => Math.min(3, Math.floor(code.value.length / 4)));
const waiting = computed(() => (L.value.retry_after_s ?? 0) > 0);

function key(k: string) {
  error.value = "";
  if (k === "清空") code.value = "";
  else if (k === "←") code.value = code.value.slice(0, -1);
  else if (code.value.length < 16) code.value += k;
}
async function submit() {
  if (code.value.length !== 16 || busy.value) return;
  busy.value = true;
  try {
    const r = await post("/license/code", { code: code.value });
    S.license = r;
    toast(r.state === "permanent" ? "已永久解锁" : `授权成功，可以用到 ${r.expires_on}`, "ok", 6000);
    code.value = "";
    dialogs.code = false;
  } catch (e) {
    error.value = errorText(e);
    code.value = "";
    refreshLicense().catch(() => {});
  }
  busy.value = false;
}
async function shutdown() {
  if (await confirm("关机", "确定要关机吗？\n各盒子会先正常关机，然后整机断电。", { okText: "关机", danger: true })) {
    await run(() => post("/machine/shutdown"));
  }
}
</script>

<template>
  <div class="mask" style="z-index: 44"></div>
  <div class="dlg" role="dialog" :aria-label="blocking ? '设备使用期限已到' : '输入授权码'" style="z-index: 45; left: 260px; top: 150px; width: 760px">
    <div class="dlg-h">{{ blocking ? (L.tampered ? "授权信息异常，设备已锁定" : "设备使用期限已到") : "输入授权码" }}</div>
    <div class="dlg-b">
      <div style="display: grid; grid-template-columns: minmax(0, 1fr) 260px; gap: 24px">
        <div style="display: flex; flex-direction: column; gap: 12px">
          <div style="font-size: 16px; line-height: 1.6">{{ blocking ? "请把下面的机器码告诉厂家，拿到授权码后输入，设备即可继续使用。" : "加密、续期、永久解锁都是输入厂家给的授权码。" }}</div>
          <div><div class="hint" style="font-size: 13px">本机机器码</div><div class="mono">{{ group(L.machine_code) }}</div></div>
          <div>
            <div class="hint" style="font-size: 13px; margin-bottom: 4px">授权码（16 位数字）</div>
            <div class="code"><span v-for="(g, i) in groups" :key="i" :class="{ cur: i === cur }">{{ g }}</span></div>
          </div>
          <div v-if="error" style="font-size: 14px; font-weight: 600; color: #8c1d14">{{ error }}</div>
          <div v-else-if="waiting" style="font-size: 14px; font-weight: 600; color: #8c1d14">输错次数太多，请 {{ Math.ceil(L.retry_after_s / 60) }} 分钟后再试。</div>
          <div class="hint" style="font-size: 13px; margin-top: auto">
            <template v-if="L.expires_on">到期日期 {{ L.expires_on }}。</template>输错 5 次后要等 10 分钟才能再输。
          </div>
        </div>
        <DigitPad @key="key" />
      </div>
    </div>
    <div class="dlg-f">
      <button v-if="blocking" class="btn danger" style="min-width: 120px" @click="shutdown">关机</button>
      <button v-else class="btn ghost" style="min-width: 120px" @click="dialogs.code = false">取消</button>
      <button class="btn" style="min-width: 160px" :disabled="code.length !== 16 || busy || waiting" @click="submit">确定</button>
    </div>
  </div>
</template>
