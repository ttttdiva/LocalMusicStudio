import { useCallback, useEffect, useRef, useState } from 'react'
import { HelpPopover } from '../HelpPopover'
import { downloadText, type Melody, type Note } from './compositionApi'

export function PianoRoll({ melody, onChange }: { melody: Melody; onChange: (value: Melody) => void }) {
  const [selected, setSelected] = useState<string | null>(null)
  const [page, setPage] = useState(0)
  const [voice, setVoice] = useState<Note['voice']>('Vocal')
  const [error, setError] = useState('')
  const [playing, setPlaying] = useState(false)
  const context = useRef<AudioContext | null>(null)
  const timer = useRef<number>(0)
  const closeAudio = useCallback(() => {
    window.clearTimeout(timer.current)
    const ctx = context.current
    context.current = null
    if (ctx && ctx.state !== 'closed') void ctx.close().catch(() => undefined)
  }, [])
  const stop = () => { closeAudio(); setPlaying(false) }
  useEffect(() => {
    closeAudio()
    setPlaying(false)
    return closeAudio
  }, [closeAudio, melody, page])
  const note = melody.notes.find(n => n.id === selected)
  const low = Math.min(48, ...melody.notes.map(n => n.pitch)), high = Math.max(84, ...melody.notes.map(n => n.pitch))
  const label = (pitch: number) => `${['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'][pitch % 12]}${Math.floor(pitch / 12) - 1}`
  function updateNotes(notes: Note[]) {
    if (notes.length > 4096 || notes.some(n => n.start > 4096)) {
      setError('音符は4096個まで、開始位置は4096拍以内です。')
      return false
    }
    const ends = { Vocal: 0, Ins: 0 }
    for (const note of [...notes].sort((a, b) => a.start - b.start)) {
      if (note.start < ends[note.voice]) {
        setError('同じパートの音符は重ねられません。開始位置か長さを調整してください。')
        return false
      }
      ends[note.voice] = note.start + note.duration
    }
    setError(''); stop(); onChange({ ...melody, notes })
    return true
  }
  function updateNote(patch: Partial<Note>) { if (note) updateNotes(melody.notes.map(n => n.id === note.id ? { ...n, ...patch } : n)) }
  async function play() {
    stop()
    setError('')
    let ctx: AudioContext | undefined
    try {
      ctx = new AudioContext()
      context.current = ctx
      await ctx.resume()
    } catch {
      if (!ctx || context.current === ctx) {
        closeAudio()
        setError('メロディーを試聴できませんでした。')
      }
      return
    }
    if (context.current !== ctx) return
    setPlaying(true)
    const startBeat = page * 16, endBeat = startBeat + 16
    for (const n of melody.notes.filter(n => n.start < endBeat && n.start + n.duration > startBeat)) {
      const oscillator = ctx.createOscillator(), gain = ctx.createGain()
      oscillator.type = n.voice === 'Vocal' ? 'triangle' : 'sine'; oscillator.frequency.value = 440 * 2 ** ((n.pitch - 69) / 12)
      const start = ctx.currentTime + .06 + Math.max(0, n.start - startBeat) * 60 / melody.bpm
      const length = (Math.min(endBeat, n.start + n.duration) - Math.max(startBeat, n.start)) * 60 / melody.bpm
      gain.gain.setValueAtTime(0, start); gain.gain.linearRampToValueAtTime(.15, start + .01); gain.gain.exponentialRampToValueAtTime(.001, start + Math.max(.02, length))
      oscillator.connect(gain).connect(ctx.destination); oscillator.start(start); oscillator.stop(start + length + .03)
    }
    timer.current = window.setTimeout(stop, (16 * 60 / melody.bpm + .2) * 1000)
  }
  return <section className="piano-section" aria-label="ピアノロール">
    <h3>ピアノロール · メロディー<HelpPopover label="ピアノロール">空白をクリックして追加、音符を選んで下の数値で編集。4/4・16分音符単位。歌唱と楽器の各パートは単旋律です。</HelpPopover></h3>
    <div className="composition-row">
      <label>BPM<input aria-label="メロディーBPM" type="number" min="30" max="300" value={melody.bpm} onChange={e => onChange({ ...melody, bpm: Math.max(30, Math.min(300, Math.round(Number(e.target.value)))) })} /></label>
      <label>追加パート<select value={voice} onChange={e => setVoice(e.target.value as Note['voice'])}><option value="Vocal">歌唱メロディー</option><option value="Ins">楽器メロディー</option></select></label>
      <label>表示する4小節<input aria-label="ピアノロールページ" type="number" min="1" max="272" value={page + 1} onChange={e => setPage(Math.max(0, Math.min(271, Math.round(Number(e.target.value)) - 1)))} /></label>
      <button type="button" className="secondary-button" disabled={!melody.notes.length} onClick={() => playing ? stop() : void play()}>{playing ? 'メロディー停止' : '表示範囲のメロディー試聴'}</button>
      <button type="button" className="secondary-button" onClick={() => downloadText('melody.json', JSON.stringify(melody, null, 2))}>メロディーを書き出す</button>
      <button type="button" className="secondary-button" onClick={() => {const start=Math.max(0,...melody.notes.filter(n=>n.voice===voice).map(n=>n.start+n.duration));const n:Note={id:crypto.randomUUID(),pitch:60,start,duration:1,voice};if (updateNotes([...melody.notes,n])) {setSelected(n.id);setPage(Math.floor(start/16))}}}>末尾にノートを追加</button>
    </div>
    <div className="piano-scroll"><svg aria-label="音符グリッド" role="group" viewBox={`0 0 1074 ${(high-low+1)*16+24}`} onPointerDown={e => {
      const box = e.currentTarget.getBoundingClientRect(), x = (e.clientX-box.left)*1074/box.width, y = (e.clientY-box.top)*((high-low+1)*16+24)/box.height
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 50 || x >= 1074 || y < 24) return
      const n: Note = { id: crypto.randomUUID(), pitch: Math.max(low, Math.min(high, high-Math.floor((y-24)/16))), start: page*16+Math.floor((x-50)/16)/4, duration: .25, voice }
      if (updateNotes([...melody.notes, n])) setSelected(n.id)
    }}>
      {Array.from({ length: high-low+1 }, (_, i) => <g key={i}><rect x="50" y={24+i*16} width="1024" height="16" fill={[1,3,6,8,10].includes((high-i)%12) ? '#151c2e' : '#222b40'} /><text x="3" y={36+i*16} fill="#cbd5e1" fontSize="11">{label(high-i)}</text></g>)}
      {Array.from({ length: 65 }, (_, i) => <line key={i} x1={50+i*16} x2={50+i*16} y1="24" y2={(high-low+1)*16+24} stroke={i%16===0 ? '#a2aec2' : '#394457'} strokeWidth={i%4===0 ? 1 : .4} />)}
      {[0,4,8,12].map(beat => <text key={beat} x={52+beat*64} y="16" fill="#b7c8df" fontSize="12">小節 {page*4+beat/4+1}</text>)}
      {melody.notes.filter(n => n.start < page*16+16 && n.start+n.duration > page*16).map(n => <rect key={n.id} role="button" tabIndex={0} aria-label={`音符 ${label(n.pitch)} 開始${n.start} 長さ${n.duration}`} x={50+Math.max(0,n.start-page*16)*64} y={25+(high-n.pitch)*16} width={Math.max(4,(Math.min(n.start+n.duration,page*16+16)-Math.max(n.start,page*16))*64-1)} height="14" rx="2" fill={n.voice==='Vocal'?'#5eead4':'#c4b5fd'} stroke={selected===n.id?'white':'transparent'} strokeWidth="2" onPointerDown={e => {e.stopPropagation(); setSelected(n.id)}} onKeyDown={e => { if(e.key==='Enter') setSelected(n.id); if(e.key==='Delete') updateNotes(melody.notes.filter(x=>x.id!==n.id)) }} />)}
    </svg></div>
    {note ? <div className="composition-row">
      <label>音高 MIDI<input aria-label="ノート音高" type="number" min="36" max="96" value={note.pitch} onChange={e => updateNote({pitch: Math.max(36,Math.min(96,Math.round(Number(e.target.value))))})} /></label>
      <label>開始位置（拍）<input aria-label="ノート開始" type="number" min="0" max="4096" step="0.25" value={note.start} onChange={e => updateNote({start:Math.max(0,Math.min(4096,Math.round(Number(e.target.value)*4)/4))})} /></label>
      <label>長さ（拍）<input aria-label="ノート長さ" type="number" min="0.25" max="256" step="0.25" value={note.duration} onChange={e => updateNote({duration:Math.max(.25,Math.min(256,Math.round(Number(e.target.value)*4)/4))})} /></label>
      <button type="button" className="secondary-button" onClick={() => {updateNotes(melody.notes.filter(n=>n.id!==selected));setSelected(null)}}>選択ノートを削除</button>
    </div> : <p className="field-hint">{melody.notes.length}音符 · 編集する音符を選択してください。</p>}
    {error && <p role="alert">{error}</p>}
  </section>
}
