// H.264 constrained baseline level 5.0 + AAC-LC, as muxed in studio/fragments.py.
const type = 'video/mp4; codecs="avc1.42C032, mp4a.40.2"'
const managed = (window as unknown as { ManagedMediaSource?: typeof MediaSource }).ManagedMediaSource
const Source = window.MediaSource?.isTypeSupported(type) ? window.MediaSource : managed

export function canStream() {
  return Boolean(window.AudioContext && window.AudioWorkletNode && Source?.isTypeSupported(type))
}

export class Stream {
  private context:AudioContext
  private input?:MediaStreamAudioSourceNode
  private mic?: AudioWorkletNode
  private source?: MediaSource
  private url = ''
  private buffer?: SourceBuffer
  private queue: ArrayBuffer[] = []
  private complete = false
  private closed = false
  private started = false
  private lastTime = performance.now()
  private frames = 0
  private dropped = 0

  constructor(private video: HTMLVideoElement, private notify:(playing:boolean)=>void,
              private fail:(message:string)=>void, private blocked:()=>void) {
    try { this.context = new AudioContext({sampleRate:16000}) }
    catch { this.context = new AudioContext() }
  }

  async prepare(input:MediaStream) {
    // Some browsers require the device and AudioContext to have the same rate.
    try { this.input = this.context.createMediaStreamSource(input) }
    catch {
      await this.context.close()
      if (this.closed) return
      this.context = new AudioContext()
      this.input = this.context.createMediaStreamSource(input)
    }
    await this.context.resume()
    await this.context.audioWorklet.addModule('/pcm.js')
    return this.context.sampleRate
  }

  capture(ws:WebSocket) {
    if (this.closed || !this.input) return
    this.mic = new AudioWorkletNode(this.context,'studio-pcm16',{numberOfOutputs:0})
    this.mic.port.onmessage = ({data})=>{
      if (ws.readyState !== WebSocket.OPEN) return
      if (ws.bufferedAmount > 64000) return this.fail('上行网络过慢，请重新连接。')
      ws.send(data)
    }
    this.input.connect(this.mic)
  }

  begin() {
    this.reset()
    if (!Source) throw Error('Unsupported media source')
    const source = this.source = new Source()
    this.video.disableRemotePlayback = true
    this.video.autoplay = false
    this.video.onended = () => {
      if (this.source === source) { this.reset(); this.notify(false) }
    }
    this.video.onplaying = () => {
      if (this.source === source) this.notify(true)
    }
    this.video.onerror = () => {
      if (this.source === source) this.fail('当前浏览器无法解码高清音视频。')
    }
    source.addEventListener('sourceopen', () => {
      if (this.source !== source || this.buffer) return
      try {
        this.buffer = source.addSourceBuffer(type)
        this.buffer.addEventListener('updateend', this.pump)
        this.pump()
      } catch { this.fail('无法创建高清播放缓冲区。') }
    }, {once:true})
    this.url = URL.createObjectURL(source)
    this.video.src = this.url
    this.frames = this.dropped = 0
    this.lastTime = performance.now()
  }

  push(data:ArrayBuffer) {
    if (!this.source) return
    if (this.queue.length > 80) return this.fail('视频缓冲已满，请检查网络。')
    this.queue.push(data)
    this.pump()
  }

  end() {
    this.complete = true
    this.pump()
  }

  private pump = () => {
    const buffer = this.buffer
    if (!buffer || buffer.updating || this.source?.readyState !== 'open') return
    try {
      const ranges = buffer.buffered
      // Vidu emits half-second blocks. A shorter lead can drain before block two arrives.
      if (ranges.length && !this.started && (this.complete || ranges.end(0) >= .5)) {
        this.started = true
        const active = this.source
        this.video.play().catch(()=>{
          if (active !== this.source) return
          this.video.muted = true
          this.blocked()
          void this.video.play().catch(()=>this.fail('无法播放视频。'))
        })
      }
      if (ranges.length && this.video.currentTime - ranges.start(0) > 7) {
        buffer.remove(0,this.video.currentTime-3)
      } else if(this.queue.length) {
        buffer.appendBuffer(this.queue.shift()!)
      } else if(this.complete) this.source.endOfStream()
    } catch { this.fail('无法追加音视频片段。') }
  }

  stats() {
    if (!this.source || this.video.paused) return {fps:null,lost:null}
    const now = performance.now()
    const q = this.video.getVideoPlaybackQuality?.()
    if (!q) return {fps:null,lost:null}
    const n = q.totalVideoFrames - q.droppedVideoFrames
    const fps = Math.round(1000 * (n-this.frames) / Math.max(now-this.lastTime,1))
    this.lastTime=now
    this.frames=n
    this.dropped=q.droppedVideoFrames
    return {fps,lost:this.dropped}
  }

  reset() {
    this.queue = []
    this.started = this.complete = false
    if (!this.source) return
    this.buffer?.removeEventListener('updateend', this.pump)
    this.source = this.buffer = undefined
    this.video.onerror = this.video.onplaying = this.video.onended = null
    this.video.pause()
    this.video.removeAttribute('src')
    this.video.load()
    URL.revokeObjectURL(this.url)
  }

  close() {
    this.closed = true
    this.reset()
    this.mic?.port.close()
    this.mic?.disconnect()
    this.input?.disconnect()
    void this.context.close()
  }
}
