<script setup lang="ts">
// 故障信息页：各盒子、主控板的故障汇总。点右下角的故障按钮进来，不需要工程师密码；工程师页里的"故障信息"也是它。
import { computed, onBeforeUnmount, ref } from "vue";
import { useRouter } from "vue-router";
import { get } from "../api";

defineProps<{ embedded?: boolean }>();
const router = useRouter();
const doc = ref<{ active: number; items: any[] }>({ active: 0, items: [] });
const onlyActive = ref(false);
async function load() {
  try {
    doc.value = await get("/machine/faults");
  } catch {
    /* 保留上次的 */
  }
}
load();
const timer = window.setInterval(load, 2000);
onBeforeUnmount(() => clearInterval(timer));

const rows = computed(() => (onlyActive.value ? doc.value.items.filter((i) => !i.until) : doc.value.items));
const p = (n: number) => String(n).padStart(2, "0");
function when(iso?: string | null, short = false) {
  if (!iso) return "";
  const d = new Date(iso);
  const t = `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
  return short ? t : `${p(d.getMonth() + 1)}-${p(d.getDate())} ${t}`;
}
function status(i: any) {
  if (!i.until) return { cls: "bad", text: "未恢复" };
  if (i.category === "event") return { cls: "info", text: "已记录" };
  return { cls: "ok", text: `${when(i.until, i.until.slice(0, 10) === i.since.slice(0, 10))} 恢复` };
}
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 12px">
    <div style="display: flex; align-items: center; justify-content: space-between">
      <div style="display: flex; align-items: center; gap: 14px">
        <button v-if="!embedded" class="btn ghost" @click="router.back()">← 返回</button>
        <b style="font-size: 20px">故障信息</b>
        <span v-if="doc.active" class="chip bad">当前有 {{ doc.active }} 个故障</span>
        <span v-else class="chip ok">当前没有故障</span>
      </div>
      <div class="tabs">
        <button class="tab" :class="{ on: !onlyActive }" @click="onlyActive = false">全部</button>
        <button class="tab" :class="{ on: onlyActive }" @click="onlyActive = true">只看未恢复</button>
      </div>
    </div>
    <section style="flex: 1; min-height: 0; overflow: auto; border: 1px solid #d9dce1; border-radius: 6px; padding: 6px 10px">
      <table class="tbl">
        <thead>
          <tr><th style="width: 150px">发生时间</th><th style="width: 170px">来源</th><th style="width: 220px">故障</th><th style="width: 170px">状态</th><th>怎么处理</th></tr>
        </thead>
        <tbody>
          <tr v-for="(i, n) in rows" :key="i.key + i.since + n">
            <td>{{ when(i.since) }}</td>
            <td>{{ i.source }}</td>
            <td style="font-weight: 600">{{ i.text }}</td>
            <td><span class="chip" :class="status(i).cls">{{ status(i).text }}</span></td>
            <td style="font-size: 14px">{{ i.hint || "—" }}</td>
          </tr>
          <tr v-if="!rows.length"><td colspan="5" style="color: #4a5260">{{ onlyActive ? "现在没有故障。" : "还没有故障记录。" }}</td></tr>
        </tbody>
      </table>
    </section>
    <p class="hint" style="margin: 0; font-size: 13px">保留最近 200 条。故障恢复后，右下角的故障按钮自动消失。</p>
  </main>
</template>
