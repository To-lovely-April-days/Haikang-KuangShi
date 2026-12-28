<script setup lang="ts">
// 总控的全局弹窗和角标：清灰 / 开机自检 / 关机的进度窗、到期提醒、到期锁机、右下角的故障按钮。
import { computed } from "vue";
import { useRoute, useRouter } from "vue-router";
import { S, dialogs } from "../store";
import LicenseDialog from "./LicenseDialog.vue";

const router = useRouter();
const route = useRoute();
const M = computed(() => S.machine ?? {});
const L = computed(() => S.license ?? {});
const BLOCKING = ["clean", "selftest", "shutdown"];
const phase = computed(() => (M.value.phase && BLOCKING.includes(M.value.phase.key) ? M.value.phase : null));
const progress = computed(() => {
  const p = phase.value;
  if (!p) return 0;
  return Math.round((Math.max(0, p.index) / p.steps.length) * 100);
});
function stepNote(s: any, i: number) {
  const p = phase.value;
  if (!p || i !== p.index) return "";
  if (s.note) return s.note;
  return p.remaining_s != null && p.remaining_s > 0 ? `还剩 ${Math.ceil(p.remaining_s)} 秒` : "";
}
const tail = computed(() => {
  const p = phase.value;
  if (!p) return "";
  if (p.key === "shutdown") return "";
  const head = p.detail ? p.detail + "。" : "";
  return head + (p.key === "selftest" ? "自检期间不能操作，完成后这个窗口自动关闭。" : "清灰期间不能操作，结束后这个窗口自动关闭。");
});

const idle = computed(() => M.value.state === "idle");
// 到期：只在设备停着的时候锁，正在分选的这一轮不打断
const lockNow = computed(() => !!L.value.locked && idle.value && !phase.value);
const remindNow = computed(() => !!L.value.remind && !L.value.locked && !dialogs.remindSeen && idle.value && !phase.value && !dialogs.code);
const faultCount = computed(() => (M.value.faults ?? []).length);
const group = (s: string) => (s || "").replace(/(\d{4})(?=\d)/g, "$1 ");
</script>

<template>
  <button v-if="faultCount && route.path !== '/m/faults'" class="faultbtn" @click="router.push('/m/faults')">
    <svg aria-hidden="true" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l10 18H2z" /><path d="M12 10v5M12 18v.5" /></svg>
    故障 {{ faultCount }}
  </button>

  <template v-if="phase">
    <div class="mask" style="z-index: 40"></div>
    <div class="dlg" role="alertdialog" :aria-label="phase.title" style="z-index: 41; left: 350px; top: 190px; width: 580px">
      <div class="dlg-h">{{ phase.title }}<span v-if="phase.key === 'selftest'" style="font-size: 13px; font-weight: 400">每次开机自动进行</span></div>
      <div class="dlg-b">
        <div class="steps">
          <div v-for="(s, i) in phase.steps" :key="i" :class="s.status === 'pending' ? '' : s.status">
            <i>{{ s.status === "done" ? "✓" : i + 1 }}</i>{{ s.text }}<em v-if="stepNote(s, i)">{{ stepNote(s, i) }}</em>
          </div>
        </div>
        <div class="bar" style="height: 14px; border-radius: 7px; margin-top: 18px"><i :style="{ width: progress + '%' }"></i></div>
        <p v-if="phase.key === 'shutdown'" style="margin: 14px 0 0; font-size: 16px; font-weight: 700; color: #8c1d14">请不要拉闸断电，等设备自己断电。</p>
        <p v-else class="hint" style="margin: 12px 0 0; font-size: 14px">{{ tail }}</p>
      </div>
    </div>
  </template>

  <LicenseDialog v-else-if="lockNow" blocking />
  <LicenseDialog v-else-if="dialogs.code" :blocking="false" />

  <template v-else-if="remindNow">
    <div class="mask" style="z-index: 40"></div>
    <div class="dlg" role="alertdialog" aria-label="使用期限提醒" style="z-index: 41; left: 360px; top: 230px; width: 560px">
      <div class="dlg-h">使用期限提醒</div>
      <div class="dlg-b">
        <div style="font-size: 17px; line-height: 1.7">
          设备使用期限还剩 <b style="font-size: 24px">{{ L.days_left }}</b> 天，到期日期 {{ L.expires_on }}。<br />到期后需要输入授权码才能继续使用，请提前联系厂家。
        </div>
        <div style="margin-top: 12px"><span class="hint" style="font-size: 13px">本机机器码</span>　<span class="mono" style="font-size: 20px">{{ group(L.machine_code) }}</span></div>
      </div>
      <div class="dlg-f">
        <button class="btn ghost" style="min-width: 140px" @click="(dialogs.remindSeen = true), (dialogs.code = true)">输入授权码</button>
        <button class="btn" style="min-width: 140px" @click="dialogs.remindSeen = true">知道了</button>
      </div>
    </div>
  </template>
</template>
