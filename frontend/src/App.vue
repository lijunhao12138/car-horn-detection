<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'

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
const recordingName = ref('连续测试录音 · fold10')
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
const mergeGap = ref(0.65)
const comparisonSamples = ref([])
const comparisonCanvases = ref([])
const comparisonLoading = ref(false)
const metrics = ref([])
const metricsLoading = ref(false)
let resizeObserver
let animationFrame
let libraryRequestId = 0
let librarySearchTimer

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

function formatTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0)
  const minutes = Math.floor(safe / 60)
  const remainder = Math.floor(safe % 60)
  return `${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`
}

function formatSeconds(seconds) {
  return `${Number(seconds).toFixed(2)} 秒`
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
  context.fillStyle = '#f4f6f4'
  context.fillRect(0, 0, width, height)
  if (!spectrum) {
    const bucketSize = Math.max(1, Math.floor(samples.length / 800))
    const step = width / Math.ceil(samples.length / bucketSize)
    context.fillStyle = '#537b78'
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
  context.fillStyle = '#537b78'
  magnitudes.forEach((magnitude, index) => {
    const barHeight = (magnitude / maximum) * (height - 8)
    context.fillRect(index * step, height - barHeight, Math.max(1, step - 1), barHeight)
  })
  context.fillStyle = '#60716e'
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
  metricsLoading.value = true
  try {
    const response = await fetch('/api/metrics')
    if (!response.ok) throw new Error('10 折结果读取失败')
    metrics.value = await response.json()
  } catch (err) {
    error.value = err.message || '10 折结果读取失败'
  } finally {
    metricsLoading.value = false
  }
}

function selectTab(tab) {
  activeTab.value = tab
  if (tab === 'compare' && !comparisonSamples.value.length) loadComparison()
  if (tab === 'results' && !metrics.value.length) loadMetrics()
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
  context.fillStyle = '#f4f6f4'
  context.fillRect(0, 0, width, height)

  for (const event of events.value) {
    const left = (event.start_time / (duration.value || 30)) * width
    const right = (event.end_time / (duration.value || 30)) * width
    context.fillStyle = currentEvent.value?.event_id === event.event_id ? 'rgba(225, 82, 65, .22)' : 'rgba(225, 82, 65, .13)'
    context.fillRect(left, 0, Math.max(2, right - left), height)
  }

  const step = width / waveformData.value.length
  const mid = height / 2
  context.fillStyle = '#537b78'
  const visibleCount = Math.ceil(waveformData.value.length * progress.value)
  waveformData.value.slice(0, visibleCount).forEach((peak, index) => {
    const barHeight = Math.max(2, peak * height * 0.82)
    context.fillRect(index * step, mid - barHeight / 2, Math.max(1, step * 0.72), barHeight)
  })

  const playheadX = progress.value * width
  context.fillStyle = '#d94d3d'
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
  audioUrl.value = item.audio_url
  libraryOpen.value = false
  await runAnalysis({ recording_id: item.id })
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
  playing.value = false
  audio.value?.pause()
  try {
    if (file) {
      isUploadedRecording.value = true
      recordingId.value = 'upload:local'
      recordingClassName.value = '自选 WAV'
    }
    const headers = {}
    let body
    if (file) {
      headers['Content-Type'] = file.type || 'audio/wav'
      headers['X-Filename'] = encodeURIComponent(file.name)
      body = file
    } else {
      headers['Content-Type'] = 'application/json'
      body = JSON.stringify({ ...(recordingRequest || { recording_id: recordingId.value }), merge_gap: mergeGap.value })
    }
    const response = await fetch(`/api/analyze?merge_gap=${encodeURIComponent(mergeGap.value)}`, { method: 'POST', headers, body })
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
  if (selectedFile.value) runAnalysis(null, selectedFile.value)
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
  <main class="app-shell">
    <header class="topbar">
      <a class="brand" href="#" aria-label="汽车鸣笛检测工作台首页">
        <span class="brand-mark" aria-hidden="true">声</span>
        <span>声学实验室 <b>/</b> 事件检测</span>
      </a>
      <div class="top-meta">
        <span class="dataset-tag"><i></i> {{ recordingClassName }} · {{ isUploadedRecording ? '本地录音' : 'UrbanSound8K' }}</span>
        <span class="model-tag">Fold10 留出模型</span>
      </div>
    </header>

    <section class="page-heading">
      <div>
        <p class="eyebrow">COURSE PROJECT · AUDIO EVENT DETECTION</p>
        <h1>汽车鸣笛检测</h1>
        <p class="subtitle">选择录音、逐窗检测与鸣笛定位</p>
      </div>
      <div class="recording-status" :class="{ live: playing }">
        <span class="status-dot"></span>
        {{ playing ? '录音播放中' : '录音已就绪' }}
      </div>
    </section>

    <nav class="view-tabs" aria-label="项目讲解视图">
      <button type="button" :class="{ active: activeTab === 'detect' }" @click="selectTab('detect')">检测演示</button>
      <button type="button" :class="{ active: activeTab === 'compare' }" @click="selectTab('compare')">声音对比</button>
      <button type="button" :class="{ active: activeTab === 'results' }" @click="selectTab('results')">实验结果</button>
      <button type="button" :class="{ active: activeTab === 'method' }" @click="selectTab('method')">数据与方法</button>
    </nav>

    <section v-show="activeTab === 'detect'" class="summary-strip" aria-label="录音信息">
      <div class="summary-item">
        <span class="summary-label">录音时长</span>
        <strong>{{ formatTime(duration || 30) }}</strong>
      </div>
      <div class="summary-item">
        <span class="summary-label">已发现鸣笛</span>
        <strong>{{ events.length }} <small>次鸣笛</small></strong>
      </div>
      <div class="summary-item">
        <span class="summary-label">分析窗口</span>
        <strong>0.5 <small>秒</small></strong>
      </div>
      <div class="summary-item summary-note">
        <span class="summary-label">当前录音类别</span>
        <strong>{{ recordingClassName }}<template v-if="recordingId.startsWith('fold')"> · Fold {{ recordingId.match(/^fold(\d+)/)?.[1] }}</template></strong>
      </div>
    </section>

    <section v-show="activeTab === 'detect'" class="monitor-layout">
      <div class="main-column">
        <section class="player-panel" aria-label="录音播放器">
          <div class="panel-heading">
            <div>
              <p class="eyebrow">PLAYBACK MONITOR</p>
              <h2>录音监测</h2>
            </div>
            <span class="file-label"><span class="file-icon">WAV</span> {{ recordingName }}</span>
          </div>

          <div class="upload-bar">
            <input
              ref="uploadInput"
              class="visually-hidden"
              type="file"
              accept=".wav,.mp3,audio/wav,audio/mpeg"
              @change="onFileSelected"
            />
            <button class="secondary-button" type="button" :disabled="analyzing" @click="openLibrary">
              <span aria-hidden="true">▤</span> 更换录音
            </button>
            <button class="secondary-button" type="button" :disabled="analyzing" @click="openFilePicker">
              <span aria-hidden="true">＋</span> 上传 WAV / MP3
            </button>
            <button class="primary-button" type="button" :disabled="analyzing" @click="analyzeCurrentRecording">
              <span v-if="analyzing" class="button-spinner" aria-hidden="true"></span>
              {{ analyzing ? `正在检测 ${Math.round(analysisProgress * 100)}%` : analysisCompleted ? '重新检测' : '开始检测' }}
            </button>
            <span class="upload-filename" :title="selectedFile?.name || ''">
              {{ selectedFile ? selectedFile.name : '支持 WAV / MP3（不超过 100 MB）；录音库可搜索鸣笛、警笛、发动机与空调录音' }}
            </span>
          </div>
          <label class="merge-gap-control">
            <span>事件间隔容忍：<strong>{{ Number(mergeGap).toFixed(2) }} 秒</strong></span>
            <input v-model.number="mergeGap" type="range" min="0" max="2" step="0.05" :disabled="analyzing" aria-label="鸣笛事件最小合并间隔" />
            <small>两段命中间隔不超过这个值时，会合并成同一次鸣笛。</small>
          </label>

          <div class="waveform-wrap">
            <canvas
              ref="waveform"
              class="waveform"
              :class="{ locked: !analysisCompleted }"
              role="slider"
              aria-label="录音时间轴，点击可跳转播放"
              :aria-valuenow="Math.round(currentTime)"
              aria-valuemin="0"
              :aria-valuemax="Math.round(duration || 30)"
              tabindex="0"
              @click="setTimeFromPointer"
              @keydown.left.prevent="seekTo(currentTime - 1)"
              @keydown.right.prevent="seekTo(currentTime + 1)"
            ></canvas>
            <div class="timeline-ticks" aria-hidden="true">
              <span v-for="mark in timelineMarks" :key="mark" :style="{ left: `${(mark / (duration || 30)) * 100}%` }">
                {{ formatTime(mark) }}
              </span>
            </div>
            <div class="timeline-legend">
              <span><i class="legend-horn"></i>检测到的鸣笛</span>
              <span><i class="legend-playhead"></i>当前播放位置</span>
            </div>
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
            <span class="time-readout time-total">{{ formatTime(duration || 30) }}</span>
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
        </section>

        <section class="event-panel">
          <div class="panel-heading event-heading">
            <div>
              <p class="eyebrow">DETECTION RESULTS</p>
              <h2>鸣笛事件</h2>
            </div>
            <div class="event-actions">
              <span class="count-badge">{{ analyzing ? `扫描 ${Math.round(analysisProgress * 100)}%` : analysisCompleted ? `${events.length} EVENTS` : '尚未检测' }}</span>
              <button class="secondary-button export-button" type="button" :disabled="!analysisCompleted" @click="exportEvents">导出 CSV</button>
            </div>
          </div>

          <div v-if="loading" class="empty-state">正在读取录音…</div>
          <div v-else-if="!analysisCompleted && !events.length" class="empty-state">
            {{ analyzing ? `正在扫描到 ${formatTime(analysisCursor)}，命中的鸣笛会逐条出现在这里。` : '选择录音并点击“开始检测”。检测完成后，可点击事件跳转回放。' }}
          </div>
          <div v-else-if="analysisCompleted && !events.length" class="empty-state">检测完成，这段录音没有检出鸣笛。</div>
          <div v-else class="event-list">
            <button
              v-for="event in events"
              :key="event.event_id"
              class="event-row"
              :class="{ selected: currentEvent?.event_id === event.event_id }"
              type="button"
              :disabled="!analysisCompleted"
              @click="playEvent(event)"
            >
              <span class="event-index">{{ String(event.event_id).padStart(2, '0') }}</span>
              <span class="event-name">
                <strong>汽车鸣笛</strong>
                <small>点击跳转并播放</small>
              </span>
              <span class="event-time">{{ formatSeconds(event.start_time) }} <b>—</b> {{ formatSeconds(event.end_time) }}</span>
              <span class="event-duration">{{ Number(event.duration).toFixed(2) }}s</span>
              <span class="event-confidence">{{ Math.round(Number(event.score) * 100) }}%</span>
              <span class="row-play" aria-hidden="true">▶</span>
            </button>
          </div>
        </section>
      </div>

      <aside class="side-column">
        <section class="alert-panel" :class="{ active: currentEvent }" aria-live="polite">
          <div class="alert-topline">
            <span class="alert-light"></span>
            <span>{{ analyzing ? '逐窗检测中' : currentEvent ? '检测到鸣笛' : playing ? '同步播放中' : analysisCompleted ? '检测完成' : '等待检测' }}</span>
            <span class="alert-clock">{{ formatTime(currentTime) }}</span>
          </div>
          <div class="alert-body">
            <div class="alert-symbol" aria-hidden="true">{{ currentEvent ? '!' : '♪' }}</div>
            <div>
              <p class="eyebrow">LIVE EVENT NOTICE</p>
              <h2>{{ analyzing ? '正在分析音频' : currentEvent ? '汽车鸣笛' : analysisCompleted ? '检测已完成' : '开始检测录音' }}</h2>
              <p v-if="currentEvent" class="alert-detail">
                事件 {{ String(currentEvent.event_id).padStart(2, '0') }} ·
                {{ formatSeconds(currentEvent.start_time) }} – {{ formatSeconds(currentEvent.end_time) }}
              </p>
              <p v-else-if="analyzing" class="alert-detail">已扫描 {{ Math.round(analysisProgress * 100) }}%，新发现的鸣笛会逐条加入下方清单。</p>
              <p v-else-if="analysisCompleted" class="alert-detail">点击下方鸣笛事件，可跳到对应时间回放。</p>
              <p v-else class="alert-detail">开始检测后，鸣笛事件会随着扫描逐条出现。</p>
            </div>
          </div>
          <div class="alert-foot">
            <span>当前进度</span>
            <strong>{{ Math.round((analyzing ? analysisProgress : progress) * 100) }}%</strong>
          </div>
          <div class="progress-track"><span :style="{ width: `${(analyzing ? analysisProgress : progress) * 100}%` }"></span></div>
        </section>

        <section class="method-note">
          <span class="note-mark">i</span>
          <div>
            <strong>实验说明</strong>
            <p>当前使用 Fold10 留出模型（由 Fold1–9 训练）。Fold1–9 录音仅用于交互演示；要看未见样本效果，请筛选 Fold10。选择录音后逐窗分析，完成后可点击事件跳转回放。</p>
          </div>
        </section>

        <div v-if="error" class="error-note" role="alert">{{ error }}</div>
      </aside>
    </section>

    <section v-show="activeTab === 'compare'" class="info-view">
      <div class="view-intro"><p class="eyebrow">LISTEN AND COMPARE</p><h2>鸣笛和警笛，声音哪里不同？</h2><p>下面从录音库各取一段样本。可以直接播放原声，波形表示声音强弱，频谱表示不同频率成分的大致分布。</p></div>
      <p v-if="comparisonLoading" class="empty-state">正在读取并分析样本声音…</p>
      <div class="comparison-grid">
        <article v-for="(item, index) in comparisonSamples" :key="item.id" class="comparison-card">
          <div class="comparison-card-heading"><span class="library-kind" :class="`kind-${item.class}`">{{ item.class_name }}</span><span>Fold {{ item.fold }}</span></div>
          <strong class="comparison-name">{{ item.name }}</strong>
          <audio controls preload="none" :src="item.audio_url"></audio>
          <h3>波形</h3>
          <canvas :ref="(element) => { comparisonCanvases[index * 2] = element }" class="comparison-canvas" aria-label="声音波形图"></canvas>
          <h3>频谱</h3>
          <canvas :ref="(element) => { comparisonCanvases[index * 2 + 1] = element }" class="comparison-canvas spectrum-canvas" aria-label="声音频谱图"></canvas>
        </article>
      </div>
      <p class="plain-note">频谱能帮助观察音色差异，但鸣笛和警笛也可能重叠；程序最终还会结合 MFCC 特征和训练得到的分类模型判断。</p>
    </section>

    <section v-show="activeTab === 'results'" class="info-view">
      <div class="view-intro"><p class="eyebrow">TEN-FOLD CROSS VALIDATION</p><h2>10 组留一验证结果</h2><p>每次留出一组 Fold 测试，其余 9 组训练。这里展示鸣笛类别的精确率和召回率；数值来自窗口级分类统计。</p></div>
      <p v-if="metricsLoading" class="empty-state">正在读取结果…</p>
      <div v-else class="metrics-table-wrap">
        <table class="metrics-table"><thead><tr><th>测试组</th><th>精确率</th><th>召回率</th><th>精确率图</th><th>召回率图</th></tr></thead>
          <tbody><tr v-for="row in metrics" :key="row.fold"><th>Fold {{ row.fold }}</th><td>{{ (row.precision * 100).toFixed(1) }}%</td><td>{{ (row.recall * 100).toFixed(1) }}%</td><td><span class="metric-bar precision-bar" :style="{ width: `${row.precision * 100}%` }"></span></td><td><span class="metric-bar recall-bar" :style="{ width: `${row.recall * 100}%` }"></span></td></tr></tbody>
        </table>
      </div>
      <div class="plain-note"><strong>整体结果：精确率 42.5%，召回率 84.8%。</strong>通俗地说，模型找到了不少鸣笛，但把其他声音误认成鸣笛的情况也偏多。另有一段 Fold10 受控混合录音，3 次都检出；这只是那段特定测试录音的事件级结果，不能代表真实道路录音或所有环境。</div>
    </section>

    <section v-show="activeTab === 'method'" class="info-view">
      <div class="view-intro"><p class="eyebrow">DATA AND METHOD</p><h2>数据从哪里来，程序怎么判断？</h2><p>按课程要求保留 UrbanSound8K 官方 fold，避免把同一测试组混进训练。</p></div>
      <div class="method-grid">
        <article><span class="method-number">01</span><h3>整理声音</h3><p>使用 3358 段录音：汽车鸣笛作为正样本；发动机怠速、警笛和空调作为负样本。读取时转成单声道、16 kHz，并保留 Fold1–Fold10。</p></article>
        <article><span class="method-number">02</span><h3>提取特征</h3><p>每段音频切成短帧，计算 13 个 MFCC 系数；对分析窗口中的系数求平均值和标准差，组合成 26 个数字特征。</p></article>
        <article><span class="method-number">03</span><h3>训练与验证</h3><p>每轮留出一个 Fold 测试，其余 9 个 Fold 训练鸣笛/非鸣笛分类器。报告十轮的精确率与召回率。</p></article>
        <article><span class="method-number">04</span><h3>定位鸣笛事件</h3><p>用 0.5 秒分析窗口按 0.25 秒移动。连续命中窗口按上方设置的间隔合并，再给出开始、结束、时长、次数和置信分数。</p></article>
      </div>
      <div class="plain-note"><strong>演示边界：</strong>30 秒验收录音由 Fold10 音频片段混合制作，含一次长鸣和两次短鸣；检测模型用 Fold1–9 训练。这是受控混合测试，不是真实道路实录，也不代表模型对任意实录都有同样表现。上传功能支持 WAV 文件，不是麦克风实时收音。</div>
    </section>

    <footer class="page-footer">
      <span>汽车鸣笛检测课程设计</span>
      <span>MFCC 特征 · 逻辑回归 · 滑动窗口</span>
    </footer>

    <div v-if="libraryOpen" class="library-overlay" @click.self="libraryOpen = false">
      <section class="library-dialog" role="dialog" aria-modal="true" aria-labelledby="library-title">
        <div class="library-heading">
          <div>
            <p class="eyebrow">LOCAL AUDIO LIBRARY</p>
            <h2 id="library-title">选择一段录音</h2>
            <p>共 {{ libraryTotal.toLocaleString() }} 段可用录音。选中后会立即开始逐窗检测。</p>
          </div>
          <button class="dialog-close" type="button" aria-label="关闭" @click="libraryOpen = false">×</button>
        </div>
        <div class="library-filters">
          <input v-model="libraryQuery" type="search" placeholder="搜索文件名或声音类别…" aria-label="搜索录音" />
          <select v-model="libraryClass" aria-label="按类别筛选">
            <option value="all">全部类别</option>
            <option value="demo">合成演示录音</option>
            <option value="car_horn">汽车鸣笛</option>
            <option value="siren">警笛</option>
            <option value="engine_idling">发动机怠速</option>
            <option value="air_conditioner">空调</option>
          </select>
          <select v-model="libraryFold" aria-label="按 Fold 筛选">
            <option value="all">全部 Fold</option>
            <option v-for="fold in 10" :key="fold" :value="String(fold)">Fold {{ fold }}</option>
          </select>
        </div>
        <div class="library-list" aria-live="polite">
          <div v-if="libraryLoading" class="library-message">正在查找录音…</div>
          <div v-else-if="!libraryItems.length" class="library-message">没有找到符合条件的录音。</div>
          <button
            v-for="item in libraryItems"
            v-else
            :key="item.id"
            class="library-row"
            type="button"
            @click="chooseRecording(item)"
          >
            <span class="library-kind" :class="`kind-${item.class}`">{{ item.class_name }}</span>
            <span class="library-filename">{{ item.name }}</span>
            <span class="library-fold">{{ item.fold ? `Fold ${item.fold}` : '30 秒演示' }}</span>
            <span class="library-arrow">›</span>
          </button>
        </div>
        <div class="library-pagination">
          <span>第 {{ libraryTotal ? libraryPage + 1 : 0 }} / {{ Math.max(1, Math.ceil(libraryTotal / 30)) }} 页</span>
          <div>
            <button class="secondary-button" type="button" :disabled="libraryPage === 0 || libraryLoading" @click="libraryPage -= 1; loadLibrary()">上一页</button>
            <button class="secondary-button" type="button" :disabled="(libraryPage + 1) * 30 >= libraryTotal || libraryLoading" @click="libraryPage += 1; loadLibrary()">下一页</button>
          </div>
        </div>
      </section>
    </div>
  </main>
</template>
