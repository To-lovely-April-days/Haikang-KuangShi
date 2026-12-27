<script setup lang="ts">
// 分数和门槛弹窗：大一点的分数分布图 + 门槛两边的石头小图。
// 让人看着石头定门槛：把线拖到“最后一颗不想吹的”和“第一颗想吹的”之间。
import { computed } from "vue";
import { API } from "../api";
import NumField from "./NumField.vue";
import ScoreHist from "./ScoreHist.vue";

const props = defineProps<{ scores: any; conf: number; min: number; max: number; blowNames: string }>();
const emit = defineEmits<{ "update:conf": [value: number]; commit: [value: number]; close: [] }>();

const SIDE = 14; // 门槛每一边最多摆几颗

const wouldBlow = computed(() => (props.scores.hist as number[]).slice(props.conf).reduce((a, b) => a + b, 0));
const share = computed(() => (props.scores.total > 0 ? Math.round((wouldBlow.value / props.scores.total) * 100) + "%" : "—"));
const thumbs = computed<any[]>(() => props.scores.thumbs ?? []);
const keep = computed(() => thumbs.value.filter((t) => t.score < props.conf).slice(-SIDE));
const blow = computed(() => thumbs.value.filter((t) => t.score >= props.conf).slice(0, SIDE));
const url = (t: any) => `${API}/run/scores/thumbs/${t.id}?camera_id=${props.scores.camera_id}`;
const pct = (v: number) => Math.round((v / 255) * 100);
</script>

<template>
  <Teleport to="#screen">
  <div class="mask" style="z-index: 20"></div>
  <div class="dlg" role="dialog" aria-label="分数和门槛" style="z-index: 21; left: 130px; top: 36px; width: 1020px; height: 728px">
    <div class="dlg-h">分数和门槛 <span style="font-size: 13px; font-weight: 400">{{ scores.running ? "正在分选，数字随时更新" : "最近一遍分选" }}</span></div>
    <div class="dlg-b" style="display: flex; flex-direction: column; gap: 12px">
      <section class="panel">
        <h2 class="ptitle">每颗石头的分数 <span class="hint" style="font-size: 13px">分数 = 模型认为它像“{{ blowNames }}”的程度，0~255；虚线是门槛，右边紫色的吹</span></h2>
        <div style="display: grid; grid-template-columns: minmax(0, 1fr) 104px; align-items: end; column-gap: 16px">
          <ScoreHist :hist="scores.hist" :threshold="conf" :height="110" />
          <div class="hint" style="font-size: 13px; text-align: center; padding-bottom: 4px">柱子越高<br />石头越多</div>
          <input :value="conf" class="slider" type="range" aria-label="最低置信度" :min="min" :max="max" step="1" @input="emit('update:conf', Number(($event.target as HTMLInputElement).value))" @change="emit('commit', conf)" />
          <NumField title="最低置信度" :value="conf" :min="min" :max="max" @commit="(v) => emit('commit', v)" />
        </div>
        <p style="margin: 8px 0 0; font-size: 15px">
          门槛 <b>{{ conf }}</b>（{{ pct(conf) }}%）：这一遍 {{ scores.total }} 颗里吹 <b style="color: #7a1586">{{ wouldBlow }}</b> 颗，占 {{ share }}。
          <span v-if="scores.excluded" class="hint" style="font-size: 13px">另有 {{ scores.excluded }} 颗被截断或粒度不在范围内，门槛怎么调都不吹。</span>
        </p>
      </section>

      <section class="panel" style="flex: 1; min-height: 0; display: flex; flex-direction: column">
        <h2 class="ptitle">门槛两边的石头 <span class="hint" style="font-size: 13px">每行从左到右分数越来越高，上面一行离门槛最近；小图下面是分数和模型认成的类别</span></h2>
        <div v-if="thumbs.length" style="flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 4px minmax(0, 1fr); gap: 10px; background: #0b0d12; border-radius: 4px; padding: 10px">
          <div v-for="side in [{ key: 'keep', title: '不吹：差一点到门槛', items: keep, color: '#8fb4f5' }, { key: 'gap' }, { key: 'blow', title: '吹：刚过门槛', items: blow, color: '#e4a3ec' }]" :key="side.key" :style="side.key === 'gap' ? 'background: repeating-linear-gradient(#fff 0 6px, transparent 6px 11px); border-radius: 2px' : 'min-width: 0; display: flex; flex-direction: column'">
            <template v-if="side.items">
              <div :style="{ color: side.color, fontSize: '15px', fontWeight: 600, marginBottom: '8px', textAlign: side.key === 'keep' ? 'right' : 'left' }">{{ side.title }}</div>
              <div style="display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 6px" :style="side.key === 'keep' ? 'direction: rtl' : ''">
                <div v-for="t in side.key === 'keep' ? [...side.items].reverse() : side.items" :key="t.id" style="direction: ltr; display: flex; flex-direction: column; align-items: center; gap: 2px">
                  <div style="width: 100%; height: 88px; background: #000; border: 2px solid; border-radius: 3px; display: flex; align-items: center; justify-content: center; overflow: hidden" :style="{ borderColor: side.color }">
                    <img :src="url(t)" alt="" draggable="false" style="max-width: 100%; max-height: 100%; display: block" />
                  </div>
                  <span style="color: #fff; font-size: 13px; white-space: nowrap">{{ t.score }} · {{ t.cls }}</span>
                </div>
              </div>
              <div v-if="!side.items.length" style="flex: 1; display: flex; align-items: center; justify-content: center; color: #c5c9d0; font-size: 14px">这一边没有留下小图</div>
            </template>
          </div>
        </div>
        <div v-else style="flex: 1; display: flex; align-items: center; justify-content: center; color: #4a5260; text-align: center; line-height: 1.8">
          还没有小图。分选一遍后，这里会排出分数挨着门槛的石头。
        </div>
      </section>
    </div>
    <div class="dlg-f">
      <span class="hint" style="font-size: 13px">把门槛拖到“最后一颗不想吹的”和“第一颗想吹的”之间。松手就保存，运行中立即生效。小图是抽着留的，每 8 个刻度最多 12 张；重新开始分选或重启后清空。</span>
      <button class="btn ghost" @click="emit('close')">关闭</button>
    </div>
  </div>
  </Teleport>
</template>
