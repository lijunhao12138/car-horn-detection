<script setup>
import { computed, onMounted, ref } from 'vue'

const props = defineProps({ modelId: String })
const models = ref([])
const selected = ref('')
const loading = ref(true)
const error = ref('')
const active = computed(() => models.value.find((model) => model.id === selected.value) || models.value[0])
const stages = ['before', 'after']
const categories = { siren: '警笛', engine_idling: '发动机怠速', air_conditioner: '空调' }
const extraNames = {
  siren: '警笛', engine: '发动机', drilling: '钻孔机', jackhammer: '风镐',
  clock_alarm: '闹钟', rain: '雨声', wind: '风声', train: '火车', airplane: '飞机',
  chainsaw: '链锯', hand_saw: '手锯', helicopter: '直升机', vacuum_cleaner: '吸尘器',
}
const extraCategories = computed(() =>
  Object.keys(models.value[0]?.before.extra_by_class || {}).filter((key) =>
    models.value.every((model) => stages.every((stage) => model[stage].extra_by_class?.[key])),
  ),
)
const metrics = { precision: '精确率', recall: '召回率', f1: 'F1', accuracy: '准确率' }

function percent(value) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—'
}

function modelLabel(model) {
  return { mfcc: 'MFCC', logmel: 'Log-Mel' }[model.id] || model.name
}

async function loadReport() {
  loading.value = true
  error.value = ''
  try {
    const response = await fetch('/api/noise-report', { cache: 'no-store' })
    if (response.status === 404) {
      error.value = '抗干扰实验报告尚未生成。'
      return
    }
    if (!response.ok) throw new Error()
    const report = await response.json()
    if (!report.models?.length || !report.models.every((model) =>
      model.overall && model.folds?.length &&
      stages.every((key) => model[key]?.by_class && model[key]?.demo),
    )) throw new Error()
    models.value = report.models
    selected.value = props.modelId
  } catch {
    error.value = '暂时无法读取抗干扰实验报告。'
  } finally {
    loading.value = false
  }
}

onMounted(loadReport)
</script>

<template>
  <p v-if="loading" class="empty-state" role="status">正在读取抗干扰实验结果…</p>
  <div v-else-if="error" class="empty-state card content-card" role="status">
    {{ error }} <button type="button" class="btn btn-secondary btn-sm" @click="loadReport">重试</button>
  </div>
  <template v-else>
    <section class="card content-card noise-report">
      <div class="card-head">
        <div>
          <h3>抗干扰测试 · 优化前后对照</h3>
          <p class="card-sub">同一段录音检出一次或多次鸣笛，均记为触发一段。背景触发越少越好，同时留意鸣笛检出是否减少。</p>
        </div>
      </div>
      <div class="noise-grid">
        <article v-for="model in models" :key="model.id">
          <table class="data-table" :aria-label="modelLabel(model) + ' 抗干扰对照'">
            <thead>
              <tr>
                <th scope="col">{{ modelLabel(model) }}</th>
                <th scope="col" class="num">优化前</th>
                <th scope="col" class="num">优化后</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">背景触发<br><small>Fold 10</small></th>
                <td v-for="key in stages" :key="key" class="num">
                  <strong>{{ percent(model[key].triggered / model[key].negative_count) }}</strong>
                  <small>{{ model[key].triggered }}/{{ model[key].negative_count }} 段</small>
                </td>
              </tr>
              <tr v-for="(name, category) in categories" :key="category" class="noise-category">
                <th scope="row">{{ name }}</th>
                <td v-for="key in stages" :key="key" class="num">
                  <template v-if="model[key].by_class[category]">
                    {{ model[key].by_class[category].triggered }}/{{ model[key].by_class[category].count }}
                    <div class="progress-bar" aria-hidden="true">
                      <span :style="{ width: percent(model[key].by_class[category].triggered / model[key].by_class[category].count) }"></span>
                    </div>
                  </template>
                  <template v-else>—</template>
                </td>
              </tr>
              <tr>
                <th scope="row">鸣笛检出<br><small>Fold 10</small></th>
                <td v-for="key in stages" :key="key" class="num">
                  {{ percent(model[key].hits / model[key].positive_count) }}
                  <small>{{ model[key].hits }}/{{ model[key].positive_count }} 段</small>
                </td>
              </tr>
              <tr v-if="model.before.extra && model.after.extra">
                <th scope="row">测试干扰声触发</th>
                <td v-for="key in stages" :key="key" class="num">{{ model[key].extra.triggered }}/{{ model[key].extra.count }} 段</td>
              </tr>
              <tr>
                <th scope="row">30 秒验收命中</th>
                <td v-for="key in stages" :key="key" class="num">
                  {{ model[key].demo.matched }}/{{ model[key].demo.truth }} 次
                  <small>共检出 {{ model[key].demo.detected }} 次</small>
                </td>
              </tr>
              <tr>
                <th scope="row">混合录音事件 F1</th>
                <td v-for="key in stages" :key="key" class="num">{{ percent(model[key].event_f1) }}</td>
              </tr>
            </tbody>
          </table>
        </article>
      </div>
      <p class="table-conclusion">背景与鸣笛按 UrbanSound8K 第 10 折的整段弱标签统计。两版都把短录音计入总数。原版跳过不足 0.5 秒的录音，优化后将其镜像补齐再检测。</p>
      <p class="card-sub">干扰声测试集来自 ESC-50 和施工声录音，与训练用的 ESC-50 样本来源互不重叠。这批样本未经逐段人工复核，触发比例不能直接代表真实道路误报率。</p>
      <p class="card-sub">事件 F1 按第 10 折的 3 段受控混合录音、共 9 次已标注鸣笛计算。开发期间已查看过这一折，结果用于诊断。</p>
      <details v-if="extraCategories.length" class="noise-details">
        <summary>干扰声测试集 · {{ extraCategories.length }} 类触发明细</summary>
        <div class="table-wrap">
          <table class="data-table extra-table" aria-label="干扰声测试集的触发段数与总段数">
            <thead>
              <tr>
                <th scope="col">声音类别</th>
                <template v-for="model in models" :key="model.id">
                  <th scope="col" class="num">{{ modelLabel(model) }} 优化前</th>
                  <th scope="col" class="num">{{ modelLabel(model) }} 优化后</th>
                </template>
              </tr>
            </thead>
            <tbody>
              <tr v-for="category in extraCategories" :key="category">
                <th scope="row">{{ extraNames[category] || category }}</th>
                <template v-for="model in models" :key="model.id">
                  <td v-for="key in stages" :key="key" class="num">
                    {{ model[key].extra_by_class[category].triggered }}/{{ model[key].extra_by_class[category].count }} 段
                  </td>
                </template>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </section>
    <section class="card content-card noise-report">
      <div class="card-head">
        <div>
          <h3>优化后 · 10 折交叉验证</h3>
          <p class="card-sub">每次留出一折，用其余九折和单独的 ESC-50 环境声训练。汇总行只统计 UrbanSound8K 原始四类录音，不含干扰声测试集。</p>
        </div>
        <div class="fold-selector" role="group" aria-label="选择交叉验证结果">
          <button v-for="model in models" :key="model.id" type="button" class="btn btn-sm"
            :class="active.id === model.id ? 'btn-primary' : 'btn-secondary'"
            :aria-pressed="active.id === model.id" @click="selected = model.id">
            {{ modelLabel(model) }}
          </button>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table fold-table" :aria-label="modelLabel(active) + ' 录音级交叉验证'">
          <thead>
            <tr>
              <th scope="col">{{ modelLabel(active) }}</th>
              <th scope="col" class="num">背景触发 / 总段数</th>
              <th v-for="(label, key) in metrics" :key="key" scope="col" class="num">{{ label }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, index) in [active.overall, ...active.folds]" :key="index" :class="{ best: index === 0 }">
              <th scope="row">{{ index === 0 ? '汇总' : 'Fold ' + row.fold }}</th>
              <td class="num">{{ row.triggered }} / {{ row.negative_count }}</td>
              <td v-for="(_, key) in metrics" :key="key" class="num">{{ percent(row[key]) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <template v-if="active.original_cv">
        <p class="table-conclusion">
          {{ modelLabel(active) }} 十折合计，背景触发从 {{ active.original_cv.overall.triggered }} 段降至 {{ active.overall.triggered }} 段。
          短于 0.5 秒的 {{ active.short.positive_count }} 段鸣笛，命中从 {{ active.original_cv.short.hits }} 段增至 {{ active.short.hits }} 段。
          其余 {{ active.complete.positive_count }} 段鸣笛，命中从 {{ active.original_cv.complete.hits }} 段降至 {{ active.complete.hits }} 段。
        </p>
        <p class="card-sub">十折对照使用原版流程重新训练，保留原版的跨折同源切片。上方第 10 折单独对照使用原权重，MFCC 背景触发与重训相差 1 段。</p>
      </template>
    </section>
  </template>
</template>
