<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'

const audio = ref(null)
const waveform = ref(null)
const events = ref([])
const currentTime = ref(0)
const duration = ref(0)
const playing = ref(false)
const loading = ref(true)
const error = ref('')
const waveformData = ref([])
let resizeObserver
let animationFrame

const currentEvent = computed(
  () => events.value.find((event) => currentTime.value >= event.start_time && currentTime.value <= event.end_time) || null,
)
const progress = computed(() => (duration.value ? currentTime.value / duration.value : 0))

function formatTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0)
  const minutes = Math.floor(safe / 60)
  const remainder = Math.floor(safe % 60)
  return `${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`
}

function formatSeconds(seconds) {
  return `${Number(seconds).toFixed(2)} 秒`
}

async function loadWaveform() {
  try {
    const response = await fetch('/api/audio')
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
  waveformData.value.forEach((peak, index) => {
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
  if (!audio.value) return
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

function playEvent(event) {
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
    const response = await fetch('/api/events')
    if (!response.ok) throw new Error('检测清单加载失败')
    events.value = await response.json()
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

onBeforeUnmount(() => {
  cancelAnimationFrame(animationFrame)
  resizeObserver?.disconnect()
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
        <span class="dataset-tag"><i></i> URBANSOUND8K · FOLD 10</span>
        <span class="model-tag">测试模型：fold1–9</span>
      </div>
    </header>

    <section class="page-heading">
      <div>
        <p class="eyebrow">COURSE PROJECT · AUDIO EVENT DETECTION</p>
        <h1>汽车鸣笛检测</h1>
        <p class="subtitle">连续录音回放与事件定位</p>
      </div>
      <div class="recording-status" :class="{ live: playing }">
        <span class="status-dot"></span>
        {{ playing ? '录音播放中' : '录音已就绪' }}
      </div>
    </section>

    <section class="summary-strip" aria-label="录音信息">
      <div class="summary-item">
        <span class="summary-label">录音时长</span>
        <strong>{{ formatTime(duration || 30) }}</strong>
      </div>
      <div class="summary-item">
        <span class="summary-label">检测事件</span>
        <strong>{{ events.length }} <small>次鸣笛</small></strong>
      </div>
      <div class="summary-item">
        <span class="summary-label">分析窗口</span>
        <strong>0.5 <small>秒</small></strong>
      </div>
      <div class="summary-item summary-note">
        <span class="summary-label">测试方式</span>
        <strong>留出 fold 合成连续录音</strong>
      </div>
    </section>

    <section class="monitor-layout">
      <div class="main-column">
        <section class="player-panel" aria-label="录音播放器">
          <div class="panel-heading">
            <div>
              <p class="eyebrow">PLAYBACK MONITOR</p>
              <h2>连续录音</h2>
            </div>
            <span class="file-label"><span class="file-icon">WAV</span> 测试录音 · 30 秒</span>
          </div>

          <div class="waveform-wrap">
            <canvas
              ref="waveform"
              class="waveform"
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
              <span v-for="mark in [0, 5, 10, 15, 20, 25, 30]" :key="mark" :style="{ left: `${(mark / 30) * 100}%` }">
                {{ mark }}s
              </span>
            </div>
            <div class="timeline-legend">
              <span><i class="legend-horn"></i>检测到的鸣笛</span>
              <span><i class="legend-playhead"></i>当前播放位置</span>
            </div>
          </div>

          <div class="transport">
            <button class="play-button" type="button" :aria-label="playing ? '暂停' : '播放'" @click="togglePlayback">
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
              aria-label="播放进度"
              @input="seekFromRange"
            />
            <span class="time-readout time-total">{{ formatTime(duration || 30) }}</span>
            <audio
              ref="audio"
              class="native-audio"
              src="/api/audio"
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
            <span class="count-badge">{{ events.length }} EVENTS</span>
          </div>

          <div v-if="loading" class="empty-state">正在读取录音和检测清单…</div>
          <div v-else-if="!events.length" class="empty-state">这段录音中没有检测到鸣笛。</div>
          <div v-else class="event-list">
            <button
              v-for="event in events"
              :key="event.event_id"
              class="event-row"
              :class="{ selected: currentEvent?.event_id === event.event_id }"
              type="button"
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
            <span>{{ currentEvent ? '检测到鸣笛' : playing ? '同步播放中' : '等待事件' }}</span>
            <span class="alert-clock">{{ formatTime(currentTime) }}</span>
          </div>
          <div class="alert-body">
            <div class="alert-symbol" aria-hidden="true">{{ currentEvent ? '!' : '♪' }}</div>
            <div>
              <p class="eyebrow">LIVE EVENT NOTICE</p>
              <h2>{{ currentEvent ? '汽车鸣笛' : '播放录音以开始检测' }}</h2>
              <p v-if="currentEvent" class="alert-detail">
                事件 {{ String(currentEvent.event_id).padStart(2, '0') }} ·
                {{ formatSeconds(currentEvent.start_time) }} – {{ formatSeconds(currentEvent.end_time) }}
              </p>
              <p v-else class="alert-detail">播放时，已检测到的区间会在这里同步提示。</p>
            </div>
          </div>
          <div class="alert-foot">
            <span>当前进度</span>
            <strong>{{ Math.round(progress * 100) }}%</strong>
          </div>
          <div class="progress-track"><span :style="{ width: `${progress * 100}%` }"></span></div>
        </section>

        <section class="method-note">
          <span class="note-mark">i</span>
          <div>
            <strong>实验说明</strong>
            <p>检测区间来自 fold10 合成连续录音；模型由 fold1–9 训练。提示按播放时间同步显示。</p>
          </div>
        </section>

        <div v-if="error" class="error-note" role="alert">{{ error }}</div>
      </aside>
    </section>

    <footer class="page-footer">
      <span>汽车鸣笛检测课程设计</span>
      <span>MFCC 特征 · 逻辑回归 · 滑动窗口</span>
    </footer>
  </main>
</template>
