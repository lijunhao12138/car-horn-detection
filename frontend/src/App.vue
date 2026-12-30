<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import NoiseReport from './components/NoiseReport.vue'

const audio = ref(null)
const waveform = ref(null)
const uploadInput = ref(null)
const libraryOpen = ref(false)
const libraryItems = ref([])
const libraryTotal = ref(0)
const libraryQuery = ref('')
const libraryClass = ref('all')
const libraryFold = ref('all')
const libraryPage = ref(0)
const libraryLoading = ref(false)
const events = ref([])
const audioUrl = ref('/api/audio')
const recordingName = ref('最终验收录音 · Fold10')
const recordingId = ref('demo:fold10')
const isUploadedRecording = ref(false)
const selectedFile = ref(null)
const currentTime = ref(0)
const duration = ref(0)
const playing = ref(false)
const loading = ref(true)
const analyzing = ref(false)
const analysisCompleted = ref(false)
const analysisProgress = ref(0)
const analysisCursor = ref(0)
const error = ref('')
const waveformData = ref([])
const recordingClassName = ref('合成演示录音')
const activeTab = ref('detect')
const mergeGap = ref(0.4)
const threshold = ref(0.5)
const models = ref([])
const modelId = ref('')
const uploadedFile = ref(null)
const comparisonSamples = ref([])
const comparisonCanvases = ref([])
const comparisonLoading = ref(false)
const experimentReport = ref(null)
const experimentLoading = ref(false)
const runtimeConfig = ref(null)
const hoverTime = ref(null)
const analyzedThreshold = ref(null)
const analyzedMergeGap = ref(null)
const analyzedWindows = ref(null)
let resizeObserver
let animationFrame
let libraryRequestId = 0
let librarySearchTimer

const activeModel = computed(
  () => models.value.find((model) => model.id === modelId.value) || null,
)
const defaultModelId = computed(
  () => runtimeConfig.value?.default_model_id || runtimeConfig.value?.model_id || models.value[0]?.id,
)
const currentEvent = computed(
  () => events.value.find((event) => currentTime.value >= event.start_time && currentTime.value <= event.end_time) || null,
)
const progress = computed(() => (duration.value ? currentTime.value / duration.value : 0))
const timelineMarks = computed(() => {
  const total = duration.value || 30
  const step = total <= 30 ? 5 : Math.ceil(total / 6 / 5) * 5
  const marks = []
  for (let mark = 0; mark < total; mark += step) marks.push(mark)
  marks.push(total)
  return marks
})
const fileTypeLabel = computed(() => {
  const name = selectedFile.value?.name || (isUploadedRecording.value ? recordingName.value : '')
  return /\.mp3$/i.test(name) ? 'MP3' : 'WAV'
})
const paramsChanged = computed(
  () => analysisCompleted.value
    && (analyzedThreshold.value === null
      || Number(analyzedThreshold.value) !== Number(threshold.value)
      || Number(analyzedMergeGap.value) !== Number(mergeGap.value)),
)
const scanStatus = computed(() => analysisProgress.value >= 1
  ? '正在确认事件'
  : `逐窗扫描 ${Math.floor(analysisProgress.value * 100)}%`,
)
const recordingStatus = computed(() => {
  if (loading.value) return { label: '正在加载', tone: 'neutral' }
  if (analyzing.value) return { label: scanStatus.value, tone: 'active' }
  if (paramsChanged.value) return { label: '参数已变更', tone: 'warning' }
  if (playing.value) return { label: '播放中', tone: 'active' }
  if (analysisCompleted.value && analyzedWindows.value === 0) return { label: '无可用窗口', tone: 'warning' }
  if (analysisCompleted.value) return { label: '检测完成', tone: 'success' }
  return { label: '等待检测', tone: 'neutral' }
})
const bestDevelopmentF1 = computed(() => {
  const configs = experimentReport.value?.development?.configs || []
  return configs.length ? Math.max(...configs.map((item) => Number(item.event?.event_f1 ?? 0))) : null
})
const bestModelF1 = computed(() => {
  const list = experimentReport.value?.models || []
  return list.length ? Math.max(...list.map((item) => Number(item.event?.event_f1 ?? 0))) : null
})

function formatTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0)
  if (duration.value > 0 && duration.value < 1) return `${safe.toFixed(2)} 秒`
  const minutes = Math.floor(safe / 60)
  const remainder = Math.floor(safe % 60)
  return `${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`
}

function acousticNote(item) {
  if (item.class === 'car_horn') {
    return '汽车鸣笛：能量集中在中低频，谐波结构相对稳定，持续时间通常较短（约 0.5–2.5 秒）。'
  }
  if (item.class === 'siren') {
    return '警笛：频率随时间周期性扫动，音高变化明显，谐波分布更宽，通常持续数秒。'
  }
  return ''
}

function exportEvents() {
  if (!analysisCompleted.value) return
  const rows = [
    ['事件编号', '开始时间(秒)', '结束时间(秒)', '持续时间(秒)', '置信分数'],
    ...events.value.map((event) => [
      event.event_id,
      Number(event.start_time).toFixed(3),
      Number(event.end_time).toFixed(3),
      Number(event.duration).toFixed(3),
      Number(event.score).toFixed(4),
    ]),
  ]
  const csv = `\uFEFF${rows.map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(',')).join('\r\n')}`
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = '鸣笛事件清单.csv'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function drawComparisonCanvas(canvas, samples, spectrum = false) {
  if (!canvas || !samples?.length) return
  const bounds = canvas.getBoundingClientRect()
  const ratio = window.devicePixelRatio || 1
  canvas.width = Math.max(1, Math.floor(bounds.width * ratio))
  canvas.height = Math.max(1, Math.floor(bounds.height * ratio))
  const context = canvas.getContext('2d')
  context.scale(ratio, ratio)
  const width = bounds.width
  const height = bounds.height
  context.fillStyle = '#FAFBFB'
  context.fillRect(0, 0, width, height)
  if (!spectrum) {
    const bucketSize = Math.max(1, Math.floor(samples.length / 800))
    const step = width / Math.ceil(samples.length / bucketSize)
    context.fillStyle = '#4C7A73'
    for (let start = 0, index = 0; start < samples.length; start += bucketSize, index += 1) {
      let peak = 0
      for (let pos = start; pos < Math.min(samples.length, start + bucketSize); pos += 1) peak = Math.max(peak, Math.abs(samples[pos]))
      const barHeight = Math.max(1, peak * height * 0.88)
      context.fillRect(index * step, (height - barHeight) / 2, Math.max(1, step * 0.7), barHeight)
    }
    return
  }
  const values = new Float32Array(1024)
  const center = Math.floor(samples.length / 2)
  for (let index = 0; index < values.length; index += 1) {
    const offset = center + index - values.length / 2
    values[index] = (samples[Math.max(0, Math.min(samples.length - 1, offset))] || 0)
      * (0.5 - 0.5 * Math.cos((2 * Math.PI * index) / (values.length - 1)))
  }
  const bars = 64
  const magnitudes = []
  for (let bar = 0; bar < bars; bar += 1) {
    const bin = Math.max(1, Math.round((bar + 1) * (values.length / 2 - 1) / bars))
    let real = 0
    let imaginary = 0
    for (let index = 0; index < values.length; index += 1) {
      const angle = (2 * Math.PI * bin * index) / values.length
      real += values[index] * Math.cos(angle)
      imaginary -= values[index] * Math.sin(angle)
    }
    magnitudes.push(Math.sqrt(real * real + imaginary * imaginary))
  }
  const maximum = Math.max(...magnitudes, 1e-9)
  const step = width / bars
  context.fillStyle = '#4C7A73'
  magnitudes.forEach((magnitude, index) => {
    const barHeight = (magnitude / maximum) * (height - 8)
    context.fillRect(index * step, height - barHeight, Math.max(1, step - 1), barHeight)
  })
  context.fillStyle = '#667085'
  context.font = '11px sans-serif'
  context.fillText('低频', 5, 13)
  context.fillText('高频', Math.max(5, width - 34), 13)
}

async function loadComparison() {
  if (comparisonLoading.value) return
  comparisonLoading.value = true
  try {
    const pairs = await Promise.all(['car_horn', 'siren'].map(async (className) => {
      const response = await fetch(`/api/library?class=${className}&limit=1&offset=0`)
      if (!response.ok) throw new Error('鸣笛/警笛样本读取失败')
      const result = await response.json()
      return result.items[0] || null
    }))
    comparisonSamples.value = pairs.filter(Boolean)
    await nextTick()
    for (const [index, item] of comparisonSamples.value.entries()) {
      const response = await fetch(item.audio_url)
      if (!response.ok) throw new Error(`${item.class_name}声音读取失败`)
      const bytes = await response.arrayBuffer()
      const AudioContextClass = window.AudioContext || window.webkitAudioContext
      const context = new AudioContextClass()
      const decoded = await context.decodeAudioData(bytes.slice(0))
      const samples = decoded.getChannelData(0)
      drawComparisonCanvas(comparisonCanvases.value[index * 2], samples)
      drawComparisonCanvas(comparisonCanvases.value[index * 2 + 1], samples, true)
      await context.close()
    }
  } catch (err) {
    error.value = err.message || '声音对比样本加载失败'
  } finally {
    comparisonLoading.value = false
  }
}

async function loadMetrics() {
  if (experimentLoading.value || experimentReport.value) return
  experimentLoading.value = true
  try {
    const response = await fetch('/api/experiment-report')
    if (!response.ok) throw new Error('实验结果读取失败')
    experimentReport.value = await response.json()
  } catch {
    experimentReport.value = null
  } finally {
    experimentLoading.value = false
  }
}

function selectTab(tab) {
  activeTab.value = tab
  if (tab === 'compare' && !comparisonSamples.value.length) loadComparison()
}

async function loadWaveform() {
  try {
    const response = await fetch(audioUrl.value)
    if (!response.ok) throw new Error('录音文件读取失败')
    const bytes = await response.arrayBuffer()
    const AudioContextClass = window.AudioContext || window.webkitAudioContext
    const context = new AudioContextClass()
    const decoded = await context.decodeAudioData(bytes.slice(0))
    const channel = decoded.getChannelData(0)
    const bucketCount = 1600
    const bucketSize = Math.max(1, Math.floor(channel.length / bucketCount))
    const peaks = []
    for (let start = 0; start < channel.length; start += bucketSize) {
      let peak = 0
      const end = Math.min(channel.length, start + bucketSize)
      for (let index = start; index < end; index += 1) peak = Math.max(peak, Math.abs(channel[index]))
      peaks.push(peak)
    }
    waveformData.value = peaks
    await context.close()
  } catch (err) {
    error.value = err.message || '波形加载失败'
  }
}

function drawWaveform() {
  const canvas = waveform.value
  if (!canvas || !waveformData.value.length) return
  const bounds = canvas.getBoundingClientRect()
  const ratio = window.devicePixelRatio || 1
  canvas.width = Math.max(1, Math.floor(bounds.width * ratio))
  canvas.height = Math.max(1, Math.floor(bounds.height * ratio))
  const context = canvas.getContext('2d')
  context.scale(ratio, ratio)
  const width = bounds.width
  const height = bounds.height
  context.clearRect(0, 0, width, height)
  context.fillStyle = '#FAFBFB'
  context.fillRect(0, 0, width, height)
  context.fillStyle = 'rgba(102, 112, 133, .12)'
  context.fillRect(0, Math.round(height / 2), width, 1)

  for (const event of events.value) {
    const left = (event.start_time / (duration.value || 30)) * width
    const right = (event.end_time / (duration.value || 30)) * width
    const selected = currentEvent.value?.event_id === event.event_id
    context.fillStyle = selected ? 'rgba(208, 128, 54, .30)' : 'rgba(208, 128, 54, .17)'
    context.fillRect(left, 0, Math.max(2, right - left), height)
    context.fillStyle = selected ? '#B86E27' : 'rgba(184, 110, 39, .55)'
    context.fillRect(left, 0, 1, height)
    context.fillRect(Math.max(left, right - 1), 0, 1, height)
  }

  const step = width / waveformData.value.length
  const mid = height / 2
  const visibleCount = Math.ceil(waveformData.value.length * progress.value)
  waveformData.value.forEach((peak, index) => {
    const barHeight = Math.max(2, peak * height * 0.78)
    context.fillStyle = index < visibleCount ? '#4C7A73' : '#C2D1CD'
    context.fillRect(index * step, mid - barHeight / 2, Math.max(1, step * 0.68), barHeight)
  })

  if (hoverTime.value !== null && duration.value) {
    const hoverX = (hoverTime.value / duration.value) * width
    context.fillStyle = 'rgba(31, 41, 51, .28)'
    context.fillRect(hoverX, 0, 1, height)
  }

  const playheadX = progress.value * width
  context.fillStyle = '#2F6E64'
  context.fillRect(playheadX - 1, 0, 2, height)
  context.beginPath()
  context.arc(playheadX, 8, 4, 0, Math.PI * 2)
  context.fill()
}

function setTimeFromPointer(event) {
  const bounds = waveform.value.getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width))
  seekTo(ratio * (duration.value || 30))
}

function updateHoverTime(event) {
  if (!waveform.value) return
  const bounds = waveform.value.getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width))
  hoverTime.value = ratio * (duration.value || 30)
}

function clearHoverTime() {
  hoverTime.value = null
}

function seekTo(seconds) {
  if (!audio.value || !analysisCompleted.value) return
  audio.value.currentTime = Math.max(0, Math.min(duration.value || 30, seconds))
  currentTime.value = audio.value.currentTime
}

function seekFromRange(event) {
  seekTo(Number(event.target.value))
}

async function togglePlayback() {
  if (!audio.value) return
  if (playing.value) audio.value.pause()
  else {
    try {
      await audio.value.play()
    } catch {
      error.value = '浏览器无法开始播放，请再点一次播放按钮。'
    }
  }
}

function openFilePicker() {
  uploadInput.value?.click()
}

async function loadLibrary() {
  const requestId = ++libraryRequestId
  libraryLoading.value = true
  try {
    const params = new URLSearchParams({
      q: libraryQuery.value,
      class: libraryClass.value,
      fold: libraryFold.value,
      limit: '30',
      offset: String(libraryPage.value * 30),
    })
    const response = await fetch(`/api/library?${params}`)
    if (!response.ok) throw new Error('录音库读取失败')
    const result = await response.json()
    if (requestId !== libraryRequestId) return
    libraryItems.value = result.items
    libraryTotal.value = result.total
  } catch (err) {
    error.value = err.message || '无法读取项目录音库'
  } finally {
    if (requestId === libraryRequestId) libraryLoading.value = false
  }
}

function openLibrary() {
  libraryOpen.value = true
  loadLibrary()
}

function resetLibraryPage() {
  libraryPage.value = 0
}

async function chooseRecording(item) {
  recordingId.value = item.id
  recordingName.value = item.name
  recordingClassName.value = item.class_name
  isUploadedRecording.value = false
  selectedFile.value = null
  uploadedFile.value = null
  audioUrl.value = item.audio_url
  libraryOpen.value = false
  await runAnalysis({ recording_id: item.id })
}

async function switchModel(model) {
  if (analyzing.value || model.id === modelId.value) return
  modelId.value = model.id
  threshold.value = Number(model.threshold)
  mergeGap.value = Number(model.merge_gap)
  analyzedWindows.value = null
  if (!analysisCompleted.value) return
  if (isUploadedRecording.value && uploadedFile.value) {
    await runAnalysis(null, uploadedFile.value)
  } else if (recordingId.value && !recordingId.value.startsWith('upload:')) {
    await runAnalysis({ recording_id: recordingId.value })
  }
}

function onFileSelected(event) {
  const file = event.target.files?.[0] || null
  selectedFile.value = file
  error.value = ''
  if (file && !/\.(wav|mp3)$/i.test(file.name)) {
    error.value = '目前支持 WAV 和 MP3 格式，请选择 .wav 或 .mp3 音频。'
    selectedFile.value = null
  } else if (file && file.size > 100 * 1024 * 1024) {
    error.value = '文件超过 100 MB，请选择较短的 WAV 或 MP3 录音。'
    selectedFile.value = null
  }
}

async function runAnalysis(recordingRequest = null, file = null) {
  if (analyzing.value) return
  analyzing.value = true
  error.value = ''
  events.value = []
  analysisCompleted.value = false
  analysisProgress.value = 0
  analysisCursor.value = 0
  analyzedWindows.value = null
  playing.value = false
  audio.value?.pause()
  try {
    if (file) {
      isUploadedRecording.value = true
      uploadedFile.value = file
      recordingId.value = 'upload:local'
      recordingClassName.value = /\.mp3$/i.test(file.name) ? '自选 MP3' : '自选 WAV'
    }
    const headers = {}
    let body
    if (file) {
      headers['Content-Type'] = file.type || 'audio/wav'
      headers['X-Filename'] = encodeURIComponent(file.name)
      body = file
    } else {
      headers['Content-Type'] = 'application/json'
      body = JSON.stringify({
        ...(recordingRequest || { recording_id: recordingId.value }),
        model_id: modelId.value,
        merge_gap: mergeGap.value,
        threshold: threshold.value,
      })
    }
    analyzedThreshold.value = Number(threshold.value)
    analyzedMergeGap.value = Number(mergeGap.value)
    const response = await fetch(
      `/api/analyze?merge_gap=${encodeURIComponent(mergeGap.value)}&threshold=${encodeURIComponent(threshold.value)}&model_id=${encodeURIComponent(modelId.value)}`,
      { method: 'POST', headers, body },
    )
    if (!response.ok) {
      const result = await response.json()
      throw new Error(result.error || '音频分析失败')
    }
    if (!response.body) throw new Error('浏览器不支持接收渐进式检测结果')
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let pending = ''
    let waveformPromise = Promise.resolve()
    const handleLine = async (line) => {
      if (!line.trim()) return
      const message = JSON.parse(line)
      if (message.type === 'start') {
        analyzedWindows.value = message.window_count
        recordingName.value = message.name
        audioUrl.value = message.audio_url
        duration.value = message.duration
        currentTime.value = 0
        waveformData.value = []
        await nextTick()
        audio.value?.load()
        waveformPromise = loadWaveform().then(drawWaveform)
      } else if (message.type === 'progress') {
        analysisProgress.value = message.progress
        analysisCursor.value = message.current_time
      } else if (message.type === 'event') {
        events.value = [...events.value, message.event].sort((a, b) => a.event_id - b.event_id)
      } else if (message.type === 'complete') {
        analysisProgress.value = 1
        analysisCompleted.value = true
      } else if (message.type === 'error') {
        throw new Error(message.error || '检测过程中发生错误')
      }
    }
    while (true) {
      const { value, done } = await reader.read()
      pending += decoder.decode(value || new Uint8Array(), { stream: !done })
      const lines = pending.split('\n')
      pending = lines.pop() || ''
      for (const line of lines) await handleLine(line)
      if (done) break
    }
    if (pending.trim()) await handleLine(pending)
    if (!analysisCompleted.value) throw new Error('检测结果流意外结束')
    await waveformPromise
    if (file && uploadInput.value) uploadInput.value.value = ''
    selectedFile.value = null
  } catch (err) {
    error.value = err.message || '音频分析失败，请检查 WAV 文件。'
  } finally {
    analyzing.value = false
  }
}

function analyzeCurrentRecording() {
  const file = selectedFile.value || uploadedFile.value
  if (file) runAnalysis(null, file)
  else runAnalysis({ recording_id: recordingId.value })
}

function playEvent(event) {
  if (!analysisCompleted.value) return
  seekTo(event.start_time)
  audio.value?.play()
}

function updateTime() {
  if (!audio.value) return
  currentTime.value = audio.value.currentTime
}

function startWaveAnimation() {
  drawWaveform()
  animationFrame = requestAnimationFrame(startWaveAnimation)
}

onMounted(async () => {
  try {
    const configResponse = await fetch('/api/config')
    if (configResponse.ok) {
      runtimeConfig.value = await configResponse.json()
      models.value = runtimeConfig.value.models || []
      modelId.value = defaultModelId.value || ''
      threshold.value = Number(runtimeConfig.value.threshold)
      mergeGap.value = Number(runtimeConfig.value.merge_gap)
    }
    const response = await fetch('/api/library?limit=30&offset=0')
    if (!response.ok) throw new Error('录音库读取失败')
    const library = await response.json()
    const demo = library.items.find((item) => item.id === 'demo:fold10')
    if (demo) {
      recordingId.value = demo.id
      audioUrl.value = demo.audio_url
    }
    await loadWaveform()
  } catch (err) {
    error.value = err.message || '无法连接本地检测服务'
  } finally {
    loading.value = false
    await nextTick()
    resizeObserver = new ResizeObserver(drawWaveform)
    if (waveform.value) resizeObserver.observe(waveform.value)
    startWaveAnimation()
  }
})

watch([libraryQuery, libraryClass, libraryFold], () => {
  if (libraryClass.value === 'noise') libraryFold.value = 'all'
  resetLibraryPage()
  clearTimeout(librarySearchTimer)
  librarySearchTimer = setTimeout(() => loadLibrary(), 220)
})

onBeforeUnmount(() => {
  cancelAnimationFrame(animationFrame)
  resizeObserver?.disconnect()
  clearTimeout(librarySearchTimer)
})
</script>

<template>
  <div class="app-shell">
    <header class="site-header">
      <a class="brand" href="#" aria-label="汽车鸣笛检测工作台首页" @click.prevent="selectTab('detect')">
        <span class="brand-mark" aria-hidden="true">声</span>
        <span class="brand-name">汽车鸣笛检测工作台</span>
      </a>
      <div class="header-meta">
        <span class="meta-chip"><span class="meta-dot"></span>{{ recordingClassName }}</span>
        <span class="meta-chip meta-chip-muted">{{ activeModel ? activeModel.name : 'MFCC / Log-Mel' }}</span>
      </div>
    </header>

    <div class="page-head">
      <div>
        <h1>汽车鸣笛检测</h1>
        <p class="page-subtitle">选择录音、调整检测参数，查看波形与鸣笛事件。</p>
      </div>
      <span class="status-badge" :class="`status-${recordingStatus.tone}`">
        <span class="status-dot"></span>{{ recordingStatus.label }}
      </span>
    </div>

    <nav class="tabs" aria-label="主导航">
      <button type="button" :class="{ active: activeTab === 'detect' }" :aria-current="activeTab === 'detect' ? 'page' : undefined" @click="selectTab('detect')">检测演示</button>
      <button type="button" :class="{ active: activeTab === 'compare' }" :aria-current="activeTab === 'compare' ? 'page' : undefined" @click="selectTab('compare')">声音对比</button>
      <button type="button" :class="{ active: activeTab === 'results' }" :aria-current="activeTab === 'results' ? 'page' : undefined" @click="selectTab('results')">实验结果</button>
      <button type="button" :class="{ active: activeTab === 'method' }" :aria-current="activeTab === 'method' ? 'page' : undefined" @click="selectTab('method')">数据与方法</button>
    </nav>

    <!-- 检测演示 -->
    <section v-show="activeTab === 'detect'" class="detect-view" aria-label="检测演示">
      <div class="workspace-grid">
        <section class="card player-card" aria-label="录音与波形">
          <div class="card-head player-head">
            <div class="recording-title">
              <h2 :title="recordingName">{{ recordingName }}</h2>
              <p class="recording-sub">
                <span class="file-type">{{ fileTypeLabel }}</span>
                <span>{{ formatTime(duration || 30) }}</span>
                <span>{{ recordingClassName }}</span>
                <template v-if="recordingId.startsWith('fold')">
                  <span>Fold {{ recordingId.match(/^fold(\d+)/)?.[1] }}</span>
                </template>
              </p>
            </div>
            <div class="toolbar">
              <input
                ref="uploadInput"
                class="visually-hidden"
                type="file"
                accept=".wav,.mp3,audio/wav,audio/mpeg"
                @change="onFileSelected"
              />
              <button class="btn btn-secondary" type="button" :disabled="analyzing" @click="openLibrary">更换录音</button>
              <button class="btn btn-secondary" type="button" :disabled="analyzing" @click="openFilePicker">上传 WAV / MP3</button>
              <button class="btn btn-primary" type="button" :disabled="analyzing" @click="analyzeCurrentRecording">
                <span v-if="analyzing" class="spinner" aria-hidden="true"></span>
                {{ analyzing ? scanStatus : analysisCompleted ? '重新检测' : '开始检测' }}
              </button>
            </div>
          </div>
          <p class="upload-hint">
            {{ selectedFile ? `已选择：${selectedFile.name}` : '支持 WAV / MP3 格式，单个文件不超过 100 MB；可从录音库选择或直接上传。' }}
          </p>
          <div v-if="error" class="error-box" role="alert">{{ error }}</div>

          <div class="model-switch" role="radiogroup" aria-label="演示模型">
            <div class="field-label">演示模型</div>
            <div class="model-options">
              <button
                v-for="model in models"
                :key="model.id"
                type="button"
                class="model-option"
                :class="{ active: modelId === model.id }"
                :disabled="analyzing"
                :aria-checked="modelId === model.id"
                role="radio"
                @click="switchModel(model)"
              >
                <span class="model-option-top">
                  <strong>{{ model.name }}</strong>
                  <em>{{ model.id === defaultModelId ? '课设默认' : '对比模型' }}</em>
                </span>
                <small>{{ model.feature_name }} · {{ model.dimensions }} 维 · 阈值 {{ Number(model.threshold).toFixed(2) }} · 合并间隔 {{ Number(model.merge_gap).toFixed(2) }} 秒</small>
              </button>
            </div>
            <p v-if="activeModel" class="model-switch-note">{{ activeModel.description }}</p>
          </div>

          <div class="waveform-stage" @mousemove="updateHoverTime" @mouseleave="clearHoverTime">
            <canvas
              ref="waveform"
              class="waveform"
              :class="{ locked: !analysisCompleted }"
              role="slider"
              aria-label="录音波形时间轴，点击可跳转播放"
              :aria-valuenow="Math.round(currentTime)"
              aria-valuemin="0"
              :aria-valuemax="Math.round(duration || 30)"
              tabindex="0"
              @click="setTimeFromPointer"
              @keydown.left.prevent="seekTo(currentTime - 1)"
              @keydown.right.prevent="seekTo(currentTime + 1)"
            ></canvas>
            <span
              v-if="hoverTime !== null"
              class="waveform-tooltip"
              :style="{ left: `${Math.min(96, Math.max(4, (hoverTime / (duration || 30)) * 100))}%` }"
            >{{ Number(hoverTime).toFixed(2) }} 秒</span>
            <span v-if="analyzing" class="waveform-overlay">{{ scanStatus }} · {{ formatTime(analysisCursor) }}</span>
          </div>
          <div class="timeline-ticks" aria-hidden="true">
            <span v-for="mark in timelineMarks" :key="mark" :style="{ left: `${(mark / (duration || 30)) * 100}%` }">
              {{ formatTime(mark) }}
            </span>
          </div>
          <div class="waveform-legend">
            <span><i class="legend-interval"></i>鸣笛区间</span>
            <span><i class="legend-playhead"></i>播放位置</span>
            <span class="legend-extra">点击波形跳转播放</span>
          </div>

          <div class="transport">
            <button class="play-button" type="button" :disabled="!analysisCompleted" :aria-label="playing ? '暂停' : '播放'" @click="togglePlayback">
              <span aria-hidden="true">{{ playing ? 'Ⅱ' : '▶' }}</span>
            </button>
            <span class="time-readout">{{ formatTime(currentTime) }}</span>
            <input
              class="seek-range"
              type="range"
              min="0"
              :max="duration || 30"
              step="0.05"
              :value="currentTime"
              :disabled="!analysisCompleted"
              aria-label="播放进度"
              @input="seekFromRange"
            />
            <span class="time-readout">{{ formatTime(duration || 30) }}</span>
            <audio
              ref="audio"
              class="native-audio"
              :src="audioUrl"
              preload="metadata"
              @loadedmetadata="duration = audio.duration"
              @timeupdate="updateTime"
              @play="playing = true"
              @pause="playing = false"
              @ended="playing = false"
            ></audio>
          </div>

          <div class="params-grid">
            <label class="param-control">
              <span class="param-head"><span>鸣笛置信分数阈值</span><strong>{{ Number(threshold).toFixed(2) }}</strong></span>
              <input v-model.number="threshold" type="range" min="0.01" max="0.99" step="0.01" :disabled="analyzing" aria-label="鸣笛置信分数阈值" />
              <small>阈值越高，越少触发检测，也越容易漏掉较弱的鸣笛。</small>
            </label>
            <label class="param-control">
              <span class="param-head"><span>事件合并间隔</span><strong>{{ Number(mergeGap).toFixed(2) }} 秒</strong></span>
              <input v-model.number="mergeGap" type="range" min="0" max="2" step="0.05" :disabled="analyzing" aria-label="鸣笛事件合并间隔" />
              <small>相邻命中窗口间隔不超过该值时，合并为同一次鸣笛。</small>
            </label>
          </div>
          <p v-if="paramsChanged" class="params-hint" role="status">参数已变更，当前结果对应上一次检测。点击“重新检测”应用新参数。</p>
        </section>

        <aside class="side-column">
          <section class="card info-card">
            <h3>录音信息</h3>
            <dl class="info-list">
              <div>
                <dt>当前录音类型</dt>
                <dd>{{ recordingClassName }}<template v-if="recordingId.startsWith('fold')"> · Fold {{ recordingId.match(/^fold(\d+)/)?.[1] }}</template></dd>
              </div>
              <div>
                <dt>录音时长</dt>
                <dd>{{ formatTime(duration || 30) }}</dd>
              </div>
              <div>
                <dt>分析窗口</dt>
                <dd v-if="activeModel">{{ activeModel.window_seconds }} 秒 / 步长 {{ activeModel.hop_seconds }} 秒</dd>
                <dd v-else>待加载</dd>
              </div>
              <div>
                <dt>检测状态</dt>
                <dd><span class="inline-status" :class="`text-${recordingStatus.tone}`">{{ recordingStatus.label }}</span></dd>
              </div>
            </dl>
            <div v-if="analysisCompleted && analyzedWindows === 0" class="params-hint" role="status">
              未获得可用的分析窗口，无法判断是否有鸣笛。
            </div>
            <div v-else-if="!analyzing" class="count-box">
              <span>已发现鸣笛</span>
              <strong>{{ events.length }}<small>次</small></strong>
            </div>
            <div v-if="analyzing" class="progress-block">
              <div class="progress-head"><span>窗口扫描进度</span><span>{{ Math.floor(analysisProgress * 100) }}%</span></div>
              <div class="progress-bar"><span :style="{ width: `${analysisProgress * 100}%` }"></span></div>
            </div>
            <p v-if="analysisCompleted && analyzedWindows === 1 && duration < activeModel?.window_seconds" class="info-hint">
              短录音已补齐为一个分析窗口，结果仅供参考。
            </p>
            <p v-else-if="analyzedWindows !== 0" class="info-hint">
              {{ analyzing ? '所有窗口评分完成后，系统会合并并显示鸣笛事件。' : analysisCompleted ? '检测完成。点击下方事件可跳转并播放对应片段。' : '选择或上传录音后，点击“开始检测”。' }}
            </p>
          </section>

          <section class="card tips-card">
            <h3>操作提示</h3>
            <ul class="tip-list">
              <li>点击波形任意位置可跳转到对应时间。</li>
              <li>点击事件行或“播放”按钮，回放对应鸣笛片段。</li>
              <li>调整阈值或合并间隔后，需要重新检测才会生效。</li>
            </ul>
          </section>
        </aside>
      </div>

      <section class="card event-panel" aria-label="鸣笛事件列表">
        <div class="card-head event-head">
          <div>
            <h2>鸣笛事件</h2>
            <p v-if="analyzedWindows !== 0" class="card-sub">
              {{ analyzing ? scanStatus : analysisCompleted ? `共检出 ${events.length} 次鸣笛` : '尚未检测' }}
            </p>
          </div>
          <button class="btn btn-secondary" type="button" :disabled="!analysisCompleted || analyzedWindows === 0" @click="exportEvents">导出 CSV</button>
        </div>

        <div v-if="loading" class="empty-state">正在读取录音…</div>
        <div v-else-if="!analysisCompleted && !events.length" class="empty-state">
          {{ analyzing ? `已扫描至 ${formatTime(analysisCursor)}，整段录音处理完成后显示事件列表。` : '选择录音并点击“开始检测”，鸣笛事件会显示在这里。' }}
        </div>
        <div v-else-if="analysisCompleted && analyzedWindows === 0" class="empty-state">没有可用的分析窗口，未计入检测。</div>
        <div v-else-if="analysisCompleted && !events.length" class="empty-state">检测完成，这段录音没有检出鸣笛。</div>
        <div v-else class="table-wrap">
          <table class="data-table event-table">
            <thead>
              <tr>
                <th class="col-index">序号</th>
                <th class="num">开始时间</th>
                <th class="num">结束时间</th>
                <th class="num">持续时长</th>
                <th class="num">置信分数</th>
                <th class="col-action">操作</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="event in events"
                :key="event.event_id"
                class="event-row"
                :class="{ selected: currentEvent?.event_id === event.event_id }"
                :aria-disabled="!analysisCompleted"
                tabindex="0"
                @click="playEvent(event)"
                @keydown.enter.prevent="playEvent(event)"
                @keydown.space.prevent="playEvent(event)"
              >
                <td class="col-index">{{ String(event.event_id).padStart(2, '0') }}</td>
                <td class="num">{{ Number(event.start_time).toFixed(2) }} 秒</td>
                <td class="num">{{ Number(event.end_time).toFixed(2) }} 秒</td>
                <td class="num">{{ Number(event.duration).toFixed(2) }} 秒</td>
                <td class="num">{{ (Number(event.score) * 100).toFixed(1) }}%</td>
                <td class="col-action">
                  <button class="btn btn-ghost btn-sm" type="button" @click.stop="playEvent(event)">▶ 播放</button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </section>

    <!-- 声音对比 -->
    <section v-show="activeTab === 'compare'" class="page-view" aria-label="声音对比">
      <div class="section-intro">
        <h2>声音对比</h2>
        <p>从录音库各取一段汽车鸣笛与警笛样本，对照波形、频谱和听感差异。</p>
      </div>
      <p v-if="comparisonLoading" class="empty-state">正在读取样本…</p>
      <div class="compare-grid">
        <article v-for="(item, index) in comparisonSamples" :key="item.id" class="card compare-card">
          <div class="compare-head">
            <span class="tag" :class="`tag-${item.class}`">{{ item.class_name }}</span>
            <span class="muted">{{ item.source_label || `Fold ${item.fold}` }}</span>
          </div>
          <h3 class="compare-name" :title="item.name">{{ item.name }}</h3>
          <audio controls preload="none" :src="item.audio_url"></audio>
          <div class="compare-visual">
            <div>
              <h4>波形</h4>
              <canvas :ref="(element) => { comparisonCanvases[index * 2] = element }" class="compare-canvas" aria-label="声音波形图"></canvas>
            </div>
            <div>
              <h4>频谱</h4>
              <canvas :ref="(element) => { comparisonCanvases[index * 2 + 1] = element }" class="compare-canvas spectrum-canvas" aria-label="声音频谱图"></canvas>
            </div>
          </div>
          <p class="compare-note">{{ acousticNote(item) }}</p>
        </article>
      </div>
      <p class="foot-note">鸣笛和警笛的频谱可能重叠，最终分类需要结合 MFCC 或 log-mel 特征和分类模型判断。</p>
    </section>

    <!-- 实验结果 -->
    <section v-show="activeTab === 'results'" class="page-view" aria-label="实验结果">
      <div class="section-intro">
        <h2>实验结果</h2>
        <p>对比优化前后的背景声触发和鸣笛检出情况。以下为离线实验结果，不受演示页手动调参影响。</p>
      </div>
      <NoiseReport v-if="activeTab === 'results'" :model-id="modelId" />
      <details class="history-panel" @toggle="$event.target.open && loadMetrics()">
        <summary>历史实验 · 优化前的特征对照与验收结果</summary>
        <p v-if="experimentLoading" class="empty-state">正在读取历史实验结果…</p>
        <template v-else-if="experimentReport">
          <div class="metric-grid" v-if="experimentReport.final">
            <article class="card metric-card">
              <span>事件 F1</span>
              <strong>{{ (experimentReport.final.event.event_f1 * 100).toFixed(1) }}%</strong>
              <small>{{ experimentReport.final.display_name || experimentReport.final.feature_name }}</small>
            </article>
            <article class="card metric-card">
              <span>事件召回率</span>
              <strong>{{ (experimentReport.final.event.event_recall * 100).toFixed(1) }}%</strong>
              <small>命中 {{ experimentReport.final.event.matched_event_count }}/{{ experimentReport.final.event.truth_event_count }} 个真值事件</small>
            </article>
            <article class="card metric-card">
              <span>事件精确率</span>
              <strong>{{ (experimentReport.final.event.event_precision * 100).toFixed(1) }}%</strong>
              <small>误报 {{ experimentReport.final.event.false_alarm_count }} 次</small>
            </article>
            <article class="card metric-card">
              <span>计数全对率</span>
              <strong>{{ (experimentReport.final.event.count_exact_rate * 100).toFixed(1) }}%</strong>
              <small>Fold10 三种受控条件</small>
            </article>
          </div>

          <section class="card content-card" v-if="experimentReport.models?.length">
            <div class="card-head">
              <div>
                <h3>原版模型对照</h3>
                <p class="card-sub">原版模型在 Fold10 三种受控混合录音上的结果，共 9 个鸣笛事件。</p>
              </div>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th class="label-col">模型与特征</th>
                    <th class="num">阈值</th>
                    <th class="num">窗口精确率</th>
                    <th class="num">窗口召回率</th>
                    <th class="num">事件精确率</th>
                    <th class="num">事件召回率</th>
                    <th class="num">事件 F1</th>
                    <th class="num">误报/分钟</th>
                    <th class="num">计数全对率</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="model in experimentReport.models" :key="model.id" :class="{ best: Number(model.event.event_f1) === bestModelF1 }">
                    <th class="label-col">
                      <span class="row-title">{{ model.display_name }}<em>{{ model.role === 'primary' ? '原版默认' : '原版对比' }}</em></span>
                      <small>{{ model.feature_name }}（{{ model.feature_dimensions }} 维）</small>
                    </th>
                    <td class="num">{{ Number(model.threshold).toFixed(2) }}</td>
                    <td class="num">{{ (model.window.precision * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (model.window.recall * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (model.event.event_precision * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (model.event.event_recall * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (model.event.event_f1 * 100).toFixed(1) }}%</td>
                    <td class="num">{{ Number(model.event.false_alarms_per_minute).toFixed(2) }}</td>
                    <td class="num">{{ (model.event.count_exact_rate * 100).toFixed(1) }}%</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <section class="card content-card" v-if="experimentReport.development?.configs?.length">
            <div class="card-head">
              <div>
                <h3>开发阶段特征对照</h3>
                <p class="card-sub">Fold1–9 交叉验证，3 种特征配置使用相同的逻辑回归分类器。</p>
              </div>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th class="label-col">模型与特征</th>
                    <th class="num">阈值</th>
                    <th class="num">窗口精确率</th>
                    <th class="num">窗口召回率</th>
                    <th class="num">事件精确率</th>
                    <th class="num">事件召回率</th>
                    <th class="num">事件 F1</th>
                    <th class="num">误报/分钟</th>
                    <th class="num">计数全对率</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in experimentReport.development.configs" :key="row.id" :class="{ best: Number(row.event.event_f1) === bestDevelopmentF1 }">
                    <th class="label-col">
                      <span class="row-title">{{ row.model_name }}</span>
                      <small>{{ row.feature_name }}</small>
                    </th>
                    <td class="num">{{ Number(row.threshold.mean).toFixed(2) }}</td>
                    <td class="num">{{ (row.window.precision * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (row.window.recall * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (row.event.event_precision * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (row.event.event_recall * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (row.event.event_f1 * 100).toFixed(1) }}%</td>
                    <td class="num">{{ Number(row.event.false_alarms_per_minute).toFixed(2) }}</td>
                    <td class="num">{{ (row.event.count_exact_rate * 100).toFixed(1) }}%</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p class="table-conclusion">{{ experimentReport.development?.ranking_rule || experimentReport.ranking_rule }}</p>
          </section>

          <section class="card content-card" v-if="experimentReport.final">
            <div class="card-head">
              <div>
                <h3>原版默认模型 Fold10 条件测试</h3>
                <p class="card-sub">{{ experimentReport.final.model_name }} · {{ experimentReport.final.feature_name }}，阈值 {{ Number(experimentReport.final.threshold).toFixed(2) }}，合并间隔 {{ Number(experimentReport.final.merge_gap).toFixed(2) }} 秒。</p>
              </div>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th class="label-col">测试条件</th>
                    <th class="num">真值事件</th>
                    <th class="num">命中</th>
                    <th class="num">事件精确率</th>
                    <th class="num">事件召回率</th>
                    <th class="num">事件 F1</th>
                    <th class="num">误报事件</th>
                    <th class="num">重复/碎片</th>
                    <th class="num">计数误差</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in [experimentReport.final.event, ...Object.values(experimentReport.final.event_by_condition)]" :key="row.name || 'all'">
                    <th class="label-col">{{ row.name || '全部条件' }}</th>
                    <td class="num">{{ row.truth_event_count }}</td>
                    <td class="num">{{ row.matched_event_count }}</td>
                    <td class="num">{{ (row.event_precision * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (row.event_recall * 100).toFixed(1) }}%</td>
                    <td class="num">{{ (row.event_f1 * 100).toFixed(1) }}%</td>
                    <td class="num">{{ row.false_alarm_count }}</td>
                    <td class="num">{{ row.duplicate_or_fragment_event_count }}</td>
                    <td class="num">{{ row.mean_absolute_count_error ?? row.count_error }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p class="table-conclusion" v-if="experimentReport.final_demo">
              30 秒验收录音：命中 {{ experimentReport.final_demo.matched_event_count }}/{{ experimentReport.final_demo.truth_event_count }}，误报 {{ experimentReport.final_demo.false_alarm_count }}，重复/碎片 {{ experimentReport.final_demo.duplicate_or_fragment_event_count }}。
            </p>
          </section>

          <section class="card content-card selection-card" v-if="experimentReport.selection">
            <h3>原版模型选择依据</h3>
            <p>{{ experimentReport.selection.primary_reason }}</p>
            <p>{{ experimentReport.selection.comparison_reason }}</p>
          </section>

          <details class="limitations-panel">
            <summary>实验局限性</summary>
            <div class="limitations-body">
              <p v-if="experimentReport.protocol">
                <strong>测试说明：</strong>{{ experimentReport.protocol.fold10_role }} {{ experimentReport.protocol.event_test }} {{ experimentReport.protocol.window_label_caveat }}
              </p>
              <p v-if="experimentReport.energy_gate">
                <strong>静音尾音过滤：</strong>{{ experimentReport.energy_gate.method }} {{ experimentReport.energy_gate.known_tradeoff }}
              </p>
              <p v-if="experimentReport.old_demo_under_final_model">
                <strong>历史录音：</strong>旧 30 秒录音在原版默认模型下命中 {{ experimentReport.old_demo_under_final_model.matched_event_count }}/{{ experimentReport.old_demo_under_final_model.truth_event_count }}，保留作历史对照。
              </p>
              <p v-if="experimentReport.real_road">
                <strong>真实道路录音：</strong>{{ experimentReport.real_road.status === 'not_available' ? experimentReport.real_road.reason : '已单独评估；请查看真实道路报告。' }}
              </p>
              <ul v-if="experimentReport.limitations?.length">
                <li v-for="item in experimentReport.limitations" :key="item">{{ item }}</li>
              </ul>
            </div>
          </details>
        </template>
        <p v-else class="empty-state">暂时无法读取历史报告。<button type="button" class="btn btn-secondary btn-sm" @click="loadMetrics">重试</button></p>
      </details>
    </section>

    <!-- 数据与方法 -->
    <section v-show="activeTab === 'method'" class="page-view" aria-label="数据与方法">
      <div class="section-intro">
        <h2>数据与方法</h2>
        <p>用 UrbanSound8K 和 ESC-50 的录音训练模型，并在独立的干扰声样本上检查误触发。</p>
      </div>
      <div class="steps">
        <article class="card step-card">
          <span class="step-index">1</span>
          <div class="step-body">
            <h3>数据整理</h3>
            <p class="step-meta">UrbanSound8K · 4 类 · 3358 段 · 单声道 · 16 kHz · 保留 Fold1–10</p>
            <p>UrbanSound8K 中的汽车鸣笛作为正样本，发动机怠速、警笛和空调作为背景样本。另选一批 ESC-50 环境声，按整段类别作为弱标注的负样本加入训练。</p>
            <p>单独留出 106 段 ESC-50 环境声和施工声做抗干扰测试。这些录音未逐段人工复核，与训练集没有同源录音。</p>
            <p>读取音频时统一为单声道并重采样到 16 kHz，短帧分帧参数为帧长 25 ms、帧移 10 ms。</p>
          </div>
        </article>
        <article class="card step-card">
          <span class="step-index">2</span>
          <div class="step-body">
            <h3>特征提取</h3>
            <p class="step-meta">MFCC 60 维 · Log-Mel 80 维</p>
            <p>提取特征时用 160 Hz 高通滤波器减弱风噪和低频轰鸣。回放和底噪能量判断仍使用原始信号。</p>
            <p>MFCC 模型逐帧提取 13 个梅尔频率倒谱系数，沿时间轴计算一阶差分。将系数、差分和频谱质心、带宽、滚降频率、平坦度分别取均值和标准差，得到 60 维特征。</p>
            <p>Log-Mel 模型对 40 个梅尔频带的能量取对数，再计算每个频带的均值和标准差，得到 80 维特征。</p>
          </div>
        </article>
        <article class="card step-card">
          <span class="step-index">3</span>
          <div class="step-body">
            <h3>模型训练与验证</h3>
            <p class="step-meta">逻辑回归 · UrbanSound8K 官方分组 · 10 折交叉验证</p>
            <p>每轮留出一折评估，用其余九折和单独的 ESC-50 训练样本拟合逻辑回归。只在训练集内找出易误触发的背景窗口，增加其权重后重新拟合。</p>
            <p>将同一训练折内的鸣笛和背景声按 0、6、12 dB 三种信噪比混合，模拟不同噪声强度。网页使用留出第 10 折时训练的模型。</p>
            <p v-for="model in models" :key="model.id">{{ model.name }} 默认阈值 {{ Number(model.threshold).toFixed(2) }}，事件合并间隔 {{ Number(model.merge_gap).toFixed(2) }} 秒。</p>
          </div>
        </article>
        <article class="card step-card">
          <span class="step-index">4</span>
          <div class="step-body">
            <h3>滑动窗口检测与事件合并</h3>
            <p v-if="activeModel" class="step-meta">{{ activeModel.name }} · 分析窗口 {{ activeModel.window_seconds }} 秒 · 步长 {{ activeModel.hop_seconds }} 秒</p>
            <p>整段录音不足一个窗口时，镜像补齐后检测一次。较长录音只分析完整窗口，忽略末尾不足一窗的部分。</p>
            <p>过滤低于底噪门限的窗口。根据谐波强度、窗口均方根振幅（RMS）相对底噪的增幅和相邻窗口的分数，调整鸣笛置信分数。</p>
            <p>达到阈值的窗口可触发鸣笛。相邻窗口若达到阈值的 55% 但低于完整阈值，只能延伸已触发的事件。最后按设定间隔合并事件并估计起止时间。</p>
          </div>
        </article>
        <article class="card step-card">
          <span class="step-index">5</span>
          <div class="step-body">
            <h3>回放、导出与评估</h3>
            <p class="step-meta">事件级匹配 IoU ≥ 0.3 · 漏检 / 误报 / 重复 / 计数误差</p>
            <p>检测完成后可在波形上点击区间回放、在事件列表中跳转播放，并导出 CSV 事件清单。</p>
            <p>受控混合录音按插入时间标记鸣笛，依据时间区间重叠程度逐个匹配检测事件。UrbanSound8K 原始录音只有整段类别标签，用于统计有无触发，无法精确判断具体片段是否误报。</p>
          </div>
        </article>
      </div>
    </section>

    <footer class="site-footer">
      <span>汽车鸣笛检测课程设计</span>
      <span>MFCC / Log-Mel · 逻辑回归 · 滑动窗口</span>
    </footer>

    <div v-if="libraryOpen" class="modal-overlay" @click.self="libraryOpen = false">
      <section class="modal" role="dialog" aria-modal="true" aria-labelledby="library-title">
        <div class="modal-head">
          <div>
            <h2 id="library-title">选择录音</h2>
            <p>共 {{ libraryTotal.toLocaleString() }} 段可用录音，选中后会立即开始逐窗检测。</p>
          </div>
          <button class="modal-close" type="button" aria-label="关闭" @click="libraryOpen = false">×</button>
        </div>
        <div class="modal-filters">
          <input v-model="libraryQuery" type="search" placeholder="搜索文件名或声音类别…" aria-label="搜索录音" />
          <select v-model="libraryClass" aria-label="按类别筛选">
            <option value="all">全部类别</option>
            <option value="demo">合成演示录音</option>
              <option value="noise">干扰声测试集</option>
            <option value="car_horn">汽车鸣笛</option>
            <option value="siren">警笛</option>
            <option value="engine_idling">发动机怠速</option>
            <option value="air_conditioner">空调</option>
          </select>
            <select v-model="libraryFold" :disabled="libraryClass === 'noise'" aria-label="按 Fold 筛选">
            <option value="all">全部 Fold</option>
            <option v-for="fold in 10" :key="fold" :value="String(fold)">Fold {{ fold }}</option>
          </select>
        </div>
        <div class="modal-list" aria-live="polite">
          <div v-if="libraryLoading" class="modal-message">正在查找录音…</div>
          <div v-else-if="!libraryItems.length" class="modal-message">没有找到符合条件的录音。</div>
          <button
            v-for="item in libraryItems"
            v-else
            :key="item.id"
            class="library-row"
            type="button"
            @click="chooseRecording(item)"
          >
            <span class="library-kind" :class="`kind-${item.class}`">{{ item.class_name }}</span>
            <span class="library-filename" :title="item.name">{{ item.name }}</span>
            <span class="library-fold">{{ item.source_label || (item.fold ? `Fold ${item.fold}` : '30 秒演示') }}</span>
            <span class="library-arrow" aria-hidden="true">›</span>
          </button>
        </div>
        <div class="modal-foot">
          <span>第 {{ libraryTotal ? libraryPage + 1 : 0 }} / {{ Math.max(1, Math.ceil(libraryTotal / 30)) }} 页</span>
          <div>
            <button class="btn btn-secondary" type="button" :disabled="libraryPage === 0 || libraryLoading" @click="libraryPage -= 1; loadLibrary()">上一页</button>
            <button class="btn btn-secondary" type="button" :disabled="(libraryPage + 1) * 30 >= libraryTotal || libraryLoading" @click="libraryPage += 1; loadLibrary()">下一页</button>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>
