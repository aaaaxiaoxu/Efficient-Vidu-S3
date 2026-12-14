import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowUp, AudioLines, Check, ChevronDown, CircleAlert, Cpu, Download, Expand, Github,
  ImagePlus, LoaderCircle, MessageSquareText, Mic, MicOff, Minimize, Phone, PhoneOff,
  RotateCcw, SlidersHorizontal, Square, Trash2, Volume2, VolumeX, X,
} from 'lucide-react'
import { Call } from './call'
import type { Config, Levels, Message, Stage } from './call'
import './style.css'

const states: Record<Stage, string> = {
  idle:'待机', connecting:'正在连接', listening:'正在聆听', hearing:'收到语音',
  thinking:'正在思考', speaking:'正在回答',
}
const empty: Levels = { fps:null, rtt:null, lost:null }
const clock = (seconds: number) => [Math.floor(seconds / 60), seconds % 60].map(x => String(x).padStart(2, '0')).join(':')
type IconProps = { title:string; action:()=>void; children:ReactNode; disabled?:boolean; toggle?:boolean }

function IconButton({title,action,children,disabled,toggle}:IconProps) {
  return <button type="button" className="icon" title={title} aria-label={title}
    aria-pressed={toggle} onClick={action} disabled={disabled}>{children}</button>
}

function Select({value, set, disabled, children, label}:{
  value:string; set:(s:string)=>void; disabled:boolean; children:ReactNode; label:string
}) {
  return <label className="field"><span>{label}</span><span className="select">
    <select disabled={disabled} value={value} onChange={e=>set(e.target.value)}>{children}</select>
    <ChevronDown size={16}/>
  </span></label>
}

async function loadPhoto(file:File) {
  if (file.size > 12 * 1024 * 1024 || !['image/jpeg','image/png','image/webp'].includes(file.type))
    throw Error('请选择 12 MB 以内的 JPG、PNG 或 WebP。')
  const picture = await createImageBitmap(file, {imageOrientation:'from-image'})
  const canvas = document.createElement('canvas')
  canvas.width = 864
  canvas.height = 1536
  const scale = Math.max(canvas.width / picture.width, canvas.height / picture.height)
  const w = picture.width * scale, h = picture.height * scale
  canvas.getContext('2d')!.drawImage(picture,(canvas.width-w)/2,(canvas.height-h)/2,w,h)
  picture.close()
  return canvas.toDataURL('image/jpeg', .94)
}

function Studio({cfg}:{cfg:Config}) {
  const [stage,setStage] = useState<Stage>('idle')
  const [photo,setPhoto] = useState('')
  const [voice,setVoice] = useState(cfg.defaultVoice)
  const [persona,setPersona] = useState(cfg.persona)
  const [token,setToken] = useState('')
  const [devices,setDevices] = useState<MediaDeviceInfo[]>([])
  const [mic,setMic] = useState('')
  const [muted,setMuted] = useState(false)
  const [quiet,setQuiet] = useState(false)
  const [expanded,setExpanded] = useState(false)
  const [duration,setDuration] = useState(0)
  const [metrics,setMetrics] = useState(empty)
  const [messages,setMessages] = useState<Message[]>([])
  const [draft,setDraft] = useState('')
  const [error,setError] = useState('')
  const [mobileSettings,showSettings] = useState(false)
  const [loading,setLoading] = useState(false)
  const [confirm,setConfirm] = useState(false)
  const call = useRef<Call | null>(null)
  const video = useRef<HTMLVideoElement>(null)
  const access = useRef<HTMLInputElement>(null)
  const upload = useRef<HTMLInputElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const inCall = stage !== 'idle'
  const connected = inCall && stage !== 'connecting'
  const transport = cfg.transport
  const image = photo || '/api/portrait'

  useEffect(()=>{
    const stop = () => call.current?.close()
    window.addEventListener('pagehide',stop)
    const key = (e:KeyboardEvent) => {
      if(e.key==='Escape') {setExpanded(false);showSettings(false);setConfirm(false)}
    }
    document.addEventListener('keydown',key)
    return () => {
      stop()
      document.removeEventListener('keydown',key)
      window.removeEventListener('pagehide',stop)
    }
  },[])
  useEffect(()=>{
    const media = navigator.mediaDevices
    if(!media?.enumerateDevices) return
    const refresh = () => media.enumerateDevices().then(list=>{
      const inputs = list.filter(d=>d.kind==='audioinput' && d.deviceId && d.deviceId!=='default')
      setDevices(inputs)
      if(mic && !inputs.some(d=>d.deviceId===mic)) setMic('')
    }).catch(()=>{})
    void refresh()
    media.addEventListener('devicechange',refresh)
    return ()=>media.removeEventListener('devicechange',refresh)
  },[connected,mic])
  useEffect(()=>{
    if(!connected) return
    const start=Date.now()
    const id=setInterval(()=>setDuration(Math.floor((Date.now()-start)/1000)),500)
    return ()=>clearInterval(id)
  },[connected])
  useEffect(()=>{
    if(log.current) log.current.scrollTop=log.current.scrollHeight
  },[messages])

  function receive(msg:Message) {
    setMessages(old=>{
      const index=old.findIndex(entry=>entry.id===msg.id)
      if(index<0) return [...old.slice(-199), msg]
      const list=[...old]
      list[index]={...msg, text:msg.append?list[index].text+msg.text:msg.text}
      return list
    })
  }

  function toggle() {
    if(call.current) return call.current.close()
    if(cfg.token && !token) {
      if (!cfg.share) showSettings(true)
      requestAnimationFrame(()=>access.current?.focus())
      setError('请先填写访问口令。')
      return
    }
    if(window.matchMedia('(max-width:980px)').matches){
      access.current?.blur()
      showSettings(false)
      window.scrollTo({top:0,behavior:'instant'})
    }
    setError('')
    setMetrics(empty)
    setDuration(0)
    setStage('connecting')
    const session = new Call({
      transport, voice, persona, mic, muted, token, portrait:photo.split(',')[1], video:video.current!,
      state:setStage, message:receive, error:setError, stats:setMetrics,
      blocked:()=>{setQuiet(true);setError('浏览器已静音，请打开扬声器。')},
      ended:()=>{call.current=null;setStage('idle')},
    })
    call.current=session
    void session.start().catch(()=>session.close('无法建立通话。'))
  }

  function saveTranscript() {
    const text=messages.map(m=>(m.role==='user'?'我':'数字人')+'：'+m.text).join('\n\n')
    const link=document.createElement('a')
    link.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}))
    link.download='vidu-conversation.txt'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  }

  function reset() {
    setPhoto('');setVoice(cfg.defaultVoice);setPersona(cfg.persona);setMic('');setError('')
  }

  return <>
    <header>
      <div className="brand"><AudioLines strokeWidth={2.7} size={30}/><h1>Vidu S3 <span>Studio</span></h1></div>
      <div className="header-tools">
        <span className="service"><i/>引擎就绪</span>
        <a className="icon" href="https://github.com/aaaaxiaoxu/Efficient-Vidu-s3" title="GitHub" aria-label="GitHub"
           target="_blank" rel="noreferrer"><Github size={21}/></a>
      </div>
    </header>
    <main className={mobileSettings?'settings-open':''}>
      <aside className="settings">
        <div className="heading">
          <h2><SlidersHorizontal/>角色设置</h2>
          <IconButton title="恢复默认设置" action={reset} disabled={inCall||loading}><RotateCcw/></IconButton>
        </div>
        <div className="identity">
          <img alt="" src={image}/>
          <div><strong>{photo?'自定义形象':'林夏'}</strong>
            <button type="button" className="change" onClick={()=>upload.current?.click()} disabled={loading||inCall}>
              <ImagePlus size={15}/>{loading?'载入中':'更换形象'}
            </button>
          </div>
          {photo && <IconButton disabled={inCall} title="使用默认形象" action={()=>setPhoto('')}><X/></IconButton>}
          <input ref={upload} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={async e=>{
            const file=e.target.files?.[0]
            e.target.value=''
            if(!file) return
            setLoading(true);setError('')
            try {setPhoto(await loadPhoto(file))}
            catch(err){setError(err instanceof Error?err.message:'人像载入失败。')}
            finally{setLoading(false)}
          }}/>
        </div>
        <Select label="对话音色" value={voice} set={setVoice} disabled={inCall}>
          {Object.entries(cfg.voices).map(([id,label])=><option key={id} value={id}>{label} · {id}</option>)}
        </Select>
        <label className="field"><span>角色设定 <small>{persona.length}/500</small></span>
          <textarea disabled={inCall} value={persona} maxLength={500} onChange={e=>setPersona(e.target.value)}
            placeholder={cfg.persona}/>
        </label>
        <Select label="麦克风" value={mic} set={setMic} disabled={inCall}>
          <option value="">系统默认</option>
          {devices.map((d,i)=><option key={d.deviceId} value={d.deviceId}>{d.label||'麦克风 '+(i+1)}</option>)}
        </Select>
        {cfg.token && !cfg.share && <label className="field"><span>访问口令</span><input ref={access} disabled={inCall} value={token}
          autoComplete="off" type="password" onChange={e=>setToken(e.target.value)}/></label>}
        <div className="model">
          <h3><Cpu size={17}/> Vidu S3 Avatar Mini</h3>
          <dl>
            <dt>去噪 / 层数</dt><dd>{cfg.steps} 步 / {cfg.blocks} 层</dd>
            <dt>推理精度</dt><dd>{cfg.precision}</dd>
            <dt>超分输出</dt><dd>{cfg.output.join(' × ')}</dd>
          </dl>
        </div>
      </aside>

      <section className={'stage'+(expanded?' expanded':'')} aria-label="数字人画面">
        <div className="screen">
          <img className="portrait" src={image} alt="数字人参考形象"/>
          <video ref={video} muted={quiet} autoPlay={transport==='webrtc'} playsInline
            className={(transport==='webrtc'?connected:stage==='speaking')?'visible':''}/>
          <div className="screen-head">
            <span className="state" role="status"><i className={connected?'online':''}/>{states[stage]}
              {connected&&<time>{clock(duration)}</time>}</span>
            <IconButton title={expanded?'退出大画面':'放大画面'} action={()=>setExpanded(!expanded)}>
              {expanded?<Minimize/>:<Expand/>}
            </IconButton>
          </div>
          <div className="bottom">
            {cfg.share && !inCall && <input ref={access} className="access" aria-label="访问口令"
              placeholder="输入访问口令" type="password" autoComplete="off" value={token}
              onChange={e=>setToken(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!loading) toggle()}}/>}
            {(stage==='speaking'||stage==='thinking') && <button className="stop" onClick={()=>call.current?.send({type:'interrupt'})}>
              <Square fill="currentColor" size={10}/>打断</button>}
            <div className="controls">
              <IconButton title={muted?'打开麦克风':'关闭麦克风'} toggle={muted}
                action={()=>{call.current?.mute(!muted);setMuted(!muted)}}>
                {muted?<MicOff/>:<Mic/>}
              </IconButton>
              <button className={'dial'+(inCall?' hang':'')} onClick={toggle} disabled={loading}>
                {stage==='connecting'?<LoaderCircle className="spin"/>:inCall?<PhoneOff/>:<Phone/>}
                {stage==='connecting'?'取消连接':inCall?'结束通话':'开始通话'}
              </button>
              <IconButton title={quiet?'打开扬声器':'关闭扬声器'} toggle={quiet} action={()=>{
                if(video.current) {
                  video.current.muted=!quiet
                  if(connected&&quiet) void video.current.play().catch(()=>setError('无法播放声音。'))
                }
                setQuiet(!quiet)
              }}>{quiet?<VolumeX/>:<Volume2/>}</IconButton>
            </div>
            <small>AI 生成</small>
          </div>
        </div>
      </section>

      <nav className="mobile" aria-label="面板">
        <button aria-pressed={!mobileSettings} onClick={()=>showSettings(false)}><MessageSquareText/>对话记录</button>
        <button aria-pressed={mobileSettings} onClick={()=>showSettings(true)}><SlidersHorizontal/>角色设置</button>
      </nav>
      <section className="transcript">
        <div className="heading">
          <h2><MessageSquareText/>对话记录</h2>
          <IconButton title="下载对话" action={saveTranscript} disabled={!messages.length}><Download/></IconButton>
          <IconButton title="清空对话" action={()=>setConfirm(true)} disabled={!messages.length}><Trash2/></IconButton>
        </div>
        {confirm && <div className="confirm">清空本地对话记录？
          <IconButton title="确认清空" action={()=>{setMessages([]);setConfirm(false)}}><Check/></IconButton>
          <IconButton title="取消" action={()=>setConfirm(false)}><X/></IconButton>
        </div>}
        <div className="log" ref={log} role="log" aria-label="通话转写">
          {!messages.length && <div className="empty">
            <div className={'wave '+(connected?'active':'')} aria-hidden="true">
              {[5,9,6,12,21,9,15,32,24,13,19,44,31,56,35,20,38,27,13,20,29,14,9,16,8,11,5].map((h,i)=>
                <s key={i} style={{height:h,animationDelay:-i*.14+'s'}}/>)}
            </div>
            {connected?states[stage]:'暂无对话'}
          </div>}
          {messages.map(m=><div key={m.id} className={'message '+m.role}>
            <small>{m.role==='user'?'我':photo?'数字人':'林夏'}</small>
            <p>{m.text}</p>
          </div>)}
        </div>
        <form onSubmit={e=>{
          e.preventDefault()
          if(!connected||!draft.trim()) return
          call.current?.send({type:'text',text:draft.trim()});setDraft('')
        }}>
          <input value={draft} maxLength={1000} placeholder="输入消息" aria-label="输入消息"
            onChange={e=>setDraft(e.target.value)} disabled={!connected}/>
          <button className="icon send" aria-label="发送" title="发送" disabled={!draft.trim()||!connected}><ArrowUp/></button>
        </form>
        <div className="health">
          <div><small>接收帧率</small><strong>{metrics.fps??'--'} <em>fps</em></strong></div>
          <div><small>往返延迟</small><strong>{metrics.rtt??'--'} <em>ms</em></strong></div>
          <div><small>{transport==='websocket'?'播放丢帧':'视频丢包'}</small><strong>{metrics.lost??'--'}</strong></div>
        </div>
      </section>
    </main>
    <footer><span>{cfg.device || '未连接模型'}</span>
      <span>{transport==='websocket'?(location.protocol==='https:'?'WSS':'WS')+' · H.264 · '+cfg.targetBps/1e6+' Mbps':'WebRTC'} · TinySR4x</span>
    </footer>
    {error&&<div className="error" role="alert"><CircleAlert/>{error}<IconButton title="关闭" action={()=>setError('')}><X/></IconButton></div>}
  </>
}

function App() {
  const [cfg,setConfig]=useState<Config>()
  const [failed,setFailed]=useState(false)
  useEffect(()=>{
    fetch('/api/status').then(r=>{
      if(!r.ok) throw Error()
      return r.json()
    }).then(setConfig).catch(()=>setFailed(true))
  },[])
  if(!cfg) return <div className="loading">{failed?<button onClick={()=>location.reload()}>服务不可用，重试</button>:<LoaderCircle className="spin"/>}</div>
  return <Studio cfg={cfg}/>
}

createRoot(document.getElementById('root')!).render(<App/>)
