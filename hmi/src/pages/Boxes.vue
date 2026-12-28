<script setup lang="ts">
// 总控首页：选一个盒子进去。每个盒子一张卡片（在哪一层、在线状态、当前模型、每分钟计数），点一下进入它自己的控制界面。
import { computed } from "vue";
import { useRouter } from "vue-router";
import { S, boxChip, engTab } from "../store";
import { toast } from "../ui";

const router = useRouter();
const statusOf = computed(() => {
  const m: Record<number, any> = {};
  for (const s of S.fleetStatus) m[s.id] = s;
  return m;
});
const groups = computed(() => {
  const used: any[] = (S.fleet?.boxes ?? []).filter((b: any) => b.host);
  return [
    { key: "upper", label: "上层", boxes: used.filter((b) => b.layer === "upper") },
    { key: "lower", label: "下层", boxes: used.filter((b) => b.layer === "lower") },
    { key: "none", label: "还没分层", boxes: used.filter((b) => b.layer === "none") },
  ].filter((g) => g.boxes.length);
});
const modelText = (b: any) => {
  const m = statusOf.value[b.id]?.model;
  return m ? m.name || `模型 ${m.id}` : "未调用方案";
};
function enter(b: any) {
  if (!statusOf.value[b.id]?.online) {
    toast(`${b.id} 号盒子连不上，检查它是否开机、网线是否插好`, "warn", 5000);
    return;
  }
  router.push(`/box/${b.id}`);
}
</script>

<template>
  <main class="main" style="display: flex; flex-direction: column; gap: 14px; overflow: auto">
    <div v-if="!groups.length" style="margin: auto; display: flex; flex-direction: column; align-items: center; gap: 16px; font-size: 18px; color: #4a5260">
      还没有添加盒子
      <button class="btn" @click="engTab = 'fleet'">去盒子管理添加</button>
    </div>
    <section v-for="g in groups" :key="g.key" class="panel">
      <h2 class="ptitle">{{ g.label }}<span class="hint" style="font-weight: 400">点一个盒子进入它的控制界面</span></h2>
      <div class="box-grid">
        <button v-for="b in g.boxes" :key="b.id" class="box-card" :class="{ off: !statusOf[b.id]?.online }" :aria-label="`进入 ${b.id} 号盒子`" @click="enter(b)">
          <span class="box-no">{{ b.id }}<small>号</small></span>
          <span class="chip" :class="boxChip(b, statusOf[b.id]).cls">{{ boxChip(b, statusOf[b.id]).text }}</span>
          <span class="box-line" :title="modelText(b)">{{ modelText(b) }}</span>
          <span class="box-line num">颗粒 {{ statusOf[b.id]?.stats?.particles_per_min ?? "—" }}/分　吹出 {{ statusOf[b.id]?.stats?.blown_per_min ?? "—" }}/分</span>
          <span class="box-line ip">{{ b.host }}　相机 {{ b.front_camera }}</span>
        </button>
      </div>
    </section>
  </main>
</template>

<style scoped>
.box-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 10px;
}
.box-card {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
  min-height: 176px;
  padding: 12px;
  border: 1px solid #8a8f98;
  border-radius: 6px;
  background: #fff;
  color: #1f2329;
  font-family: inherit;
  text-align: left;
  cursor: pointer;
}
.box-card:active {
  background: #e8effb;
  border-color: #2f6fd6;
}
.box-card.off {
  background: #f6f7f8;
  border-color: #c5c9d0;
}
.box-no {
  font-size: 40px;
  font-weight: 700;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}
.box-no small {
  margin-left: 4px;
  font-size: 15px;
  font-weight: 500;
  color: #4a5260;
}
.box-line {
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 14px;
}
.box-line.num {
  font-size: 13px;
  color: #30343b;
  font-variant-numeric: tabular-nums;
}
.box-line.ip {
  margin-top: auto;
  font-size: 12px;
  color: #6b7280;
}
</style>
