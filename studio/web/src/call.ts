import { canStream, Stream } from './stream'

export type Stage = 'idle' | 'connecting' | 'listening' | 'hearing' | 'thinking' | 'speaking'
export type Message = { id: string; role: 'user' | 'assistant'; text: string; append?: boolean }
export type Levels = { fps: number | null; rtt: number | null; lost: number | null }
export type Config = {
  share: boolean; token: boolean; voices: Record<string, string>; defaultVoice: string
  transport:'websocket'|'webrtc'; targetBps:number; maxBps:number
  persona: string; device: string | null; precision: string; steps: number; blocks: number
  input: number[]; output: number[]; fps: number
}
type Options = {
  transport:Config['transport']
  voice: string; persona: string; portrait?: string; token: string; mic: string; muted: boolean
  video: HTMLVideoElement
  state: (s: Stage) => void
  message: (m: Message) => void
  stats: (s: Levels) => void
  error: (message: string) => void
  ended: () => void
  blocked: () => void
}

export class Call {
  private stream?: Stream
  private rtt:number|null = null
  private ws?: WebSocket
  private pc?: RTCPeerConnection
  private input?: MediaStream
  private received?: MediaStream
  private ended = false
  private connected = false
  private statsTimer = 0
  private timeout = 0
  private lastVideo?: { timestamp: number; framesDecoded: number }

  constructor(private options: Options) {}

  async start() {
    const o = this.options
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      return this.close('麦克风需要 HTTPS 或 localhost。')
    }
    if (o.transport === 'websocket') {
      if (!canStream()) return this.close('浏览器不支持 H.264 分段播放，请使用新版 Chrome 或 Safari。')
      this.stream = new Stream(o.video, playing=>o.state(playing?'speaking':'listening'),
        reason=>this.close(reason),o.blocked)
    } else if (!window.RTCPeerConnection) {
      return this.close('这台设备不支持服务器指定的 WebRTC 模式。')
    }
    try {
      this.input = await navigator.mediaDevices.getUserMedia({
        audio: { deviceId: o.mic ? { exact: o.mic } : undefined, echoCancellation: true,
                 noiseSuppression: true, autoGainControl: true },
      })
    } catch {
      return this.close('无法打开麦克风，请检查输入设备和浏览器权限。')
    }
    if (this.ended) {
      this.input.getTracks().forEach(t => t.stop())
      return
    }
    this.mute(o.muted)
    this.input.getAudioTracks()[0].onended = () => this.close('麦克风已断开。')
    const micRate = await this.stream?.prepare(this.input)
    if (this.ended) return
    const url = new URL('/call', location.href)
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = this.ws = new WebSocket(url)
    ws.binaryType = 'arraybuffer'
    this.timeout = window.setTimeout(() => this.close('连接超时，请检查服务器和网络。'), 45000)
    ws.onopen = () => this.send({ transport:o.transport, micRate, voice: o.voice, persona: o.persona, token: o.token, portrait: o.portrait })
    ws.onclose = () => this.close('连接已断开。')
    ws.onmessage = async (event) => {
      if (this.ended) return
      try {
        if (event.data instanceof ArrayBuffer) return this.stream?.push(event.data)
        const msg = JSON.parse(event.data)
        if (msg.type === 'ready' && this.stream) {
          this.stream.capture(ws)
          if(this.ended) return
          clearTimeout(this.timeout)
          o.state('listening')
          this.statsTimer=window.setInterval(()=>{
            this.send({type:'ping',at:performance.now()})
            o.stats({...this.stream!.stats(),rtt:this.rtt})
          },1000)
        }
        if (msg.type === 'pong') this.rtt=Math.round(performance.now()-msg.at)
        if (msg.type === 'begin') this.stream?.begin()
        if (msg.type === 'end') this.stream?.end()
        if (msg.type === 'reset') this.stream?.reset()
        if (msg.type === 'ice' && o.transport === 'webrtc') await this.negotiate(msg.servers)
        if (msg.type === 'answer') await this.pc?.setRemoteDescription({ type: 'answer', sdp: msg.sdp })
        if (msg.type === 'message' && msg.text) o.message(msg)
        if (msg.type === 'state') o.state(msg.value)
        if (msg.type === 'error') this.close(msg.message)
      } catch {
        this.close('媒体协商失败，请检查浏览器和连接。')
      }
    }
  }

  private async negotiate(servers: RTCIceServer[]) {
    const received = this.received = new MediaStream()
    const pc = this.pc = new RTCPeerConnection({ iceServers: servers })
    pc.onconnectionstatechange = () => {
      if (pc.connectionState === 'failed') this.close('无法连接音视频通道。')
      if (pc.connectionState === 'connected' && !this.connected) {
        this.connected = true
        clearTimeout(this.timeout)
        this.statsTimer = window.setInterval(() => void this.measure(), 1000)
      }
    }
    pc.ontrack = ({ track }) => {
      if (this.ended) return
      received.addTrack(track)
      const video = this.options.video
      video.srcObject = received
      video.play().catch(() => {
        if (!this.ended && video.paused) {
          video.muted = true
          this.options.blocked()
          void video.play().catch(() => this.close('浏览器无法播放远端视频。'))
        }
      })
    }
    pc.addTrack(this.input!.getAudioTracks()[0], this.input!)
    const rx = pc.addTransceiver('video', { direction: 'recvonly' })
    const codecs = RTCRtpReceiver.getCapabilities?.('video')?.codecs
    if (codecs && rx.setCodecPreferences) {
      const h264 = (codec: RTCRtpCodec) => Number(codec.mimeType === 'video/H264')
      rx.setCodecPreferences([...codecs].sort((a,b) => h264(b) - h264(a)))
    }
    await pc.setLocalDescription(await pc.createOffer())
    if (pc.iceGatheringState !== 'complete') {
      await new Promise<void>(resolve => {
        const timer = window.setTimeout(resolve, 6000)
        pc.onicegatheringstatechange = () => {
          if (pc.iceGatheringState === 'complete') { clearTimeout(timer); resolve() }
        }
      })
    }
    if (!this.ended) this.send({ type: 'offer', sdp: pc.localDescription!.sdp })
  }

  private async measure() {
    const values: Levels = { fps: null, rtt: null, lost: null }
    if (!this.pc || this.ended) return
    const stats = await this.pc.getStats()
    stats.forEach(item => {
      if (item.type === 'candidate-pair' && item.nominated && item.currentRoundTripTime != null) {
        values.rtt = Math.round(item.currentRoundTripTime * 1000)
      }
      if (item.type === 'inbound-rtp' && item.kind === 'video') {
        values.lost = item.packetsLost
        const prev = this.lastVideo
        if (prev && item.timestamp > prev.timestamp) {
          values.fps = Math.round((item.framesDecoded - prev.framesDecoded) * 1000 / (item.timestamp - prev.timestamp))
        }
        this.lastVideo = item
      }
    })
    if (!this.ended) this.options.stats(values)
  }

  mute(value: boolean) {
    this.options.muted = value
    this.input?.getAudioTracks().forEach(t => { t.enabled = !value })
  }

  send(payload: object) {
    if (!this.ended && this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(payload))
  }

  close(error?: string) {
    if (this.ended) return
    this.ended = true
    clearTimeout(this.timeout)
    clearInterval(this.statsTimer)
    this.ws?.close()
    this.stream?.close()
    this.pc?.close()
    this.input?.getTracks().forEach(t => t.stop())
    this.received?.getTracks().forEach(t => t.stop())
    this.options.video.srcObject = null
    this.options.ended()
    if (error) this.options.error(error)
  }
}
