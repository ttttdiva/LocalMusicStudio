import { useEffect, useMemo, useRef, useState } from 'react'
import type { ArtifactRecord, RunResponse, RunEventResponse, TakeResponse } from '../../types'
import { audioApi, mediaUrl, type AudioAsset, type WaveformData } from '../audio/audioApi'
import { WaveformEditor } from '../audio/WaveformEditor'
import { compositionApi, compositionRequest, downloadText, draftFromYueTask, initialYueDraft, type CompositionEditor, type Draft, type Melody, type Reference } from './compositionApi'
import { validateLyrics, validateSeed } from '../../validators'
import { HelpPopover } from '../HelpPopover'
import { pauseOtherAudio } from '../AudioPlayer'
import { PianoRoll } from './PianoRoll'
import './composition.css'

const terminal = new Set(['completed', 'failed', 'cancelled', 'interrupted'])
type Props = {
  projectId: string | null; caption: string; lyrics: string; seed: number; editor: CompositionEditor
  reused: { projectId: string | null; draft: Draft } | null
  onReuseHandled: () => void
  onReady: (ready: boolean) => void
  onSeedChange: (seed: number) => void
  onRestore: (draft: Draft) => void
}

export function YueComposer({ projectId, caption, lyrics, seed, editor, reused, onReuseHandled, onReady, onSeedChange, onRestore }: Props) {
  const [draft, setDraft] = useState<Draft>(initialYueDraft)
  const [ready, setReady] = useState(false)
  const [saveStatus, setSaveStatus] = useState('読み込み中…')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [loadAttempt, setLoadAttempt] = useState(0)
  const [assets, setAssets] = useState<AudioAsset[]>([])
  const [wave, setWave] = useState<WaveformData | null>(null)
  const [runs, setRuns] = useState<RunResponse[]>([])
  const [runsError, setRunsError] = useState('')
  const runChanges = useRef(0)
  const [abc, setAbc] = useState('')
  const referenceAudio = useRef<HTMLAudioElement>(null)
  const selectionPlaying = useRef(false)
  const latest = useRef<Draft>({ ...initialYueDraft, caption, lyrics, seed })
  const mounted = useRef(true)
  const hydrated = useRef(false)
  const lastSaved = useRef<string | null>(null)
  const pendingSave = useRef<{ snapshot: string; task: Promise<Draft> } | null>(null)
  const current = useMemo(() => ({ ...draft, caption, lyrics, seed, editor }), [draft, caption, lyrics, seed, editor])
  const snapshot = JSON.stringify(current)
  latest.current = current
  const fail = (err: unknown) => { if (mounted.current) setError(err instanceof Error ? err.message : String(err)) }
  function save(value: Draft) {
    const snapshot = JSON.stringify(value)
    if (pendingSave.current?.snapshot === snapshot) return pendingSave.current.task
    const task = compositionApi.save(value, projectId)
    pendingSave.current = { snapshot, task }
    setSaveStatus('保存中…')
    void task.then(() => {
      lastSaved.current = snapshot
      if (pendingSave.current?.task === task && mounted.current && JSON.stringify(latest.current) === snapshot) {
        setSaveStatus('サーバーに保存済み')
      }
    }, err => {
      if (pendingSave.current?.task === task && mounted.current) {
        setSaveStatus('保存失敗')
        fail(err)
      }
    }).finally(() => { if (pendingSave.current?.task === task) pendingSave.current = null })
    return task
  }
  const apply = (value: Draft) => {
    selectionPlaying.current = false
    if (referenceAudio.current && !referenceAudio.current.paused) referenceAudio.current.pause()
    setDraft(value)
    onRestore(value)
  }
  const reuse = (run: RunResponse) => {
    apply({ ...draftFromYueTask(run.requested_payload), run_ids: draft.run_ids })
    setError('')
  }
  useEffect(() => {
    mounted.current = true
    const controller = new AbortController()
    setError('')
    setSaveStatus('読み込み中…')
    compositionApi.draft(projectId, controller.signal).then(value => {
      if (controller.signal.aborted) return
      if (value) apply(value)
      hydrated.current = true
      setReady(true)
      onReady(true)
      setSaveStatus(value ? 'サーバーから復元済み' : '未保存')
    }).catch(err => {
      if (!controller.signal.aborted) { setSaveStatus('読み込み失敗'); fail(err) }
    })
    return () => {
      controller.abort()
      mounted.current = false
      onReady(false)
      const value = latest.current
      const key = JSON.stringify(value)
      if (hydrated.current && key !== (pendingSave.current?.snapshot ?? lastSaved.current)) {
        void compositionApi.save(value, projectId).catch(() => undefined)
      }
    }
  }, [projectId, loadAttempt])
  useEffect(() => {
    if (!ready) return
    if (lastSaved.current === null) { lastSaved.current = snapshot; return }
    if (snapshot === (pendingSave.current?.snapshot ?? lastSaved.current)) return
    setSaveStatus('未保存の変更あり')
    const timer = window.setTimeout(() => void save(latest.current), 700)
    return () => window.clearTimeout(timer)
  }, [snapshot, ready])
  useEffect(() => {
    if (!ready || !reused || reused.projectId !== projectId) return
    apply({ ...reused.draft, run_ids: draft.run_ids })
    setError('')
    onReuseHandled()
  }, [ready, reused, projectId])
  useEffect(() => {
    const controller = new AbortController()
    let timer: number
    const refresh = async () => {
      const revision = runChanges.current
      try {
        const groups = await Promise.all(['yue2', 'sheetsage2'].map(engine => audioApi.engineRuns(engine, projectId, controller.signal)))
        if (controller.signal.aborted) return
        if (revision === runChanges.current) {
          setRuns(groups.flat().sort((a, b) => (b.created_at ?? '').localeCompare(a.created_at ?? '')))
        }
        setRunsError('')
      } catch (err) {
        if (!controller.signal.aborted) setRunsError(err instanceof Error ? err.message : String(err))
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 2000)
      }
    }
    void refresh()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [projectId])
  const newestCompletedYue = runs.find(run => run.engine_id === 'yue2' && run.status === 'completed')?.id
  useEffect(() => {
    let active = true
    audioApi.assets().then(value => { if (active) setAssets(value) }).catch(err => { if (active) fail(err) })
    return () => { active = false }
  }, [newestCompletedYue])
  const referenceId = draft.reference?.source_artifact_id
  const inLibrary = assets.some(asset => asset.id === referenceId)
  const [restoredSource, setRestoredSource] = useState<AudioAsset | null>(null)
  useEffect(() => {
    if (!referenceId || inLibrary) return
    const controller = new AbortController()
    audioApi.asset(referenceId, controller.signal).then(setRestoredSource).catch(err => { if (!controller.signal.aborted) fail(err) })
    return () => controller.abort()
  }, [referenceId, inLibrary])
  useEffect(() => {
    setWave(null); const controller = new AbortController()
    if (referenceId) audioApi.waveform(referenceId, controller.signal).then(value => {
      if (!controller.signal.aborted) setWave(value)
    }).catch(err => { if (!controller.signal.aborted) fail(err) })
    return () => controller.abort()
  }, [referenceId])
  useEffect(() => {
    let active=true; setAbc('')
    compositionApi.score(draft.melody).then(result=>{if(active)setAbc(result.abc)}).catch(err=>{if(active)fail(err)})
    return () => {active=false}
  }, [draft.melody])
  const source = assets.find(a => a.id === referenceId) ?? (restoredSource?.id === referenceId ? restoredSource : null)
  const referenceOptions = source && !inLibrary ? [source, ...assets] : assets
  const rangeValid = !!source && !!draft.reference && draft.reference.start_seconds >= 0 &&
    draft.reference.end_seconds - draft.reference.start_seconds >= 1 &&
    draft.reference.end_seconds - draft.reference.start_seconds <= 300 &&
    draft.reference.end_seconds <= source.audio.duration + 1e-6
  const conditioned = draft.use_melody && draft.melody.notes.length>0 && draft.cot!=='off'
  const inputError = validateSeed(seed) ?? validateLyrics(lyrics).errors[0]
  const canGenerate = ready && !busy && !!caption.trim() && !inputError && (!draft.use_melody || conditioned) && (!draft.reference || (rangeValid && conditioned && !!draft.reference.transcription_run_id))
  function selectReference(id: string) {
    selectionPlaying.current=false; referenceAudio.current?.pause()
    const asset=referenceOptions.find(a=>a.id===id)
    setDraft(d=>({...d, reference:asset?{source_artifact_id:id,start_seconds:0,end_seconds:Math.min(30,asset.audio.duration)}:null,use_melody:false}))
  }
  function changeRange(start: number,end: number) {
    if (start === draft.reference?.start_seconds && end === draft.reference.end_seconds) return
    selectionPlaying.current=false; referenceAudio.current?.pause()
    setDraft(d=>({...d, reference:d.reference?{...d.reference,start_seconds:start,end_seconds:end,transcription_run_id:null}:null,use_melody:false}))
  }
  async function importFile(file?: File) {
    if(!file)return;setBusy(true);setError('')
    try {
      const asset = await audioApi.import(file, projectId)
      if (!mounted.current) return
      selectionPlaying.current = false
      referenceAudio.current?.pause()
      setAssets(a => [asset, ...a.filter(x => x.id !== asset.id)])
      setDraft(d => ({ ...d, reference: { source_artifact_id: asset.id, start_seconds: 0, end_seconds: Math.min(30, asset.audio.duration) }, use_melody: false }))
    } catch (err) { fail(err) } finally { if (mounted.current) setBusy(false) }
  }
  async function submit(transcribe: boolean) {
    if (transcribe ? !rangeValid : !canGenerate) return
    setBusy(true); setError('')
    const snapshot = current
    try {
      await save(snapshot)
      const run = transcribe ? await compositionApi.transcribe(snapshot.reference!, projectId) : await compositionApi.generate(snapshot, projectId)
      if (!mounted.current) return
      updateRun(run)
      setDraft(d => ({ ...d, run_ids: [run.id, ...d.run_ids.filter(id => id !== run.id)].slice(0, 100) }))
    } catch (err) { fail(err) } finally { if (mounted.current) setBusy(false) }
  }
  function updateRun(run: RunResponse) {
    runChanges.current++
    setRuns(previous => previous.some(item => item.id === run.id)
      ? previous.map(item => item.id === run.id ? run : item)
      : [run, ...previous])
  }
  async function importComposition(file?: File) {
    if(!file)return;setBusy(true);setError('')
    try {
      if(file.size>2*1024*1024)throw new Error('作曲JSONは2MiB以内にしてください。')
      const value=JSON.parse(await file.text())
      if(value && Array.isArray(value.notes)) {
        const validated=await compositionApi.score(value)
        if (mounted.current) setDraft(d=>({...d,melody:validated.melody}))
      } else {
        const validated = await save(value)
        if (mounted.current) apply(validated)
      }
    }catch(err){fail(err)}finally{if (mounted.current) setBusy(false)}
  }
  async function useTranscription(run: RunResponse, report: Record<string, unknown>) {
    const task=run.requested_payload as unknown as Reference
    if (!report.melody) throw new Error('採譜結果にメロディーがありません。')
    const { melody } = await compositionApi.score(report.melody as Melody)
    if (!mounted.current) return
    const ref = latest.current.reference
    if(!ref || ['source_artifact_id','start_seconds','end_seconds'].some(k=>ref[k as keyof Reference]!==task[k as keyof Reference])) {setError('参照ファイルまたは範囲が変わっています。現在の範囲を再採譜してください。');return}
    if (referenceAudio.current && !referenceAudio.current.paused) referenceAudio.current.pause()
    setDraft(d=>({...d,melody,reference:{...ref,transcription_run_id:run.id},cot:'melody',use_melody:true}))
    setError('')
  }
  return <section className="panel yue-composer" aria-label="YuE2作曲ワークスペース">
    <div className="panel-heading"><div><span className="section-kicker">YuE2 / COMPOSITION</span><h2>参照音楽から、編集して作曲<HelpPopover label="YuE2作曲">参照は採譜した<strong>メロディーの音高・リズム</strong>として生成へ渡します。音色・声質のコピー、原曲との完全一致、厳密な歌詞と音符の対応指定には対応していません。</HelpPopover></h2></div><span role="status">{saveStatus}</span></div>
    {saveStatus === '読み込み失敗' && <button type="button" className="secondary-button" onClick={() => setLoadAttempt(n => n + 1)}>下書きの読み込みを再試行</button>}
    <fieldset disabled={!ready || busy}>
      <h3>1. 音楽ファイルと参照範囲<HelpPopover label="参照範囲と採譜">1–300秒を選択 → 採譜完了後に下の「採譜メロディーを適用」→ 音符を確認・編集。</HelpPopover></h3>
      <div className="composition-row"><label>音楽ファイルを取り込む<input aria-label="参照音楽を取り込む" type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a" onChange={e=>{void importFile(e.target.files?.[0]);e.target.value=''}} /></label>
      <label>参照音楽<select aria-label="参照音楽" value={referenceId ?? ''} onChange={e=>selectReference(e.target.value)}><option value="">参照なし</option>{referenceId && !source && <option value={referenceId}>{referenceId}</option>}{referenceOptions.map(a=><option key={a.id} value={a.id}>{a.name} · {a.audio.duration.toFixed(1)}秒</option>)}</select></label>
      <button type="button" className="secondary-button" disabled={!draft.reference} onClick={()=>selectReference('')}>参照を解除</button></div>
      {draft.reference && <><p><strong>{source?.name??draft.reference.source_artifact_id}</strong> · {draft.reference.start_seconds.toFixed(2)}–{draft.reference.end_seconds.toFixed(2)}秒 · 条件: 歌唱／楽器メロディー</p>
        <audio key={referenceId} aria-label="参照音楽プレイヤー" ref={referenceAudio} src={mediaUrl(source?.url??`/api/artifacts/${encodeURIComponent(draft.reference.source_artifact_id)}/download`)} controls
          onPlay={e => pauseOtherAudio(e.currentTarget)}
          onPause={() => { selectionPlaying.current = false }}
          onError={() => { selectionPlaying.current = false; setError('参照音楽を読み込めませんでした。') }}
          onTimeUpdate={e=>{if(selectionPlaying.current && e.currentTarget.currentTime>=draft.reference!.end_seconds){e.currentTarget.pause();selectionPlaying.current=false}}} />
        {wave && <WaveformEditor data={wave} start={draft.reference.start_seconds} end={draft.reference.end_seconds} onChange={changeRange} />}
        <div className="composition-row"><label>参照開始秒<input aria-label="参照開始秒" type="number" min="0" step="0.1" value={draft.reference.start_seconds} onChange={e=>changeRange(Math.max(0, Number(e.target.value)),draft.reference!.end_seconds)} /></label><label>参照終了秒<input aria-label="参照終了秒" type="number" min="0" step="0.1" value={draft.reference.end_seconds} onChange={e=>changeRange(draft.reference!.start_seconds,Math.max(0, Number(e.target.value)))} /></label>
          <button type="button" className="secondary-button" disabled={!rangeValid} onClick={async () => {
            const audio = referenceAudio.current
            if (!audio) return
            try {
              audio.currentTime = draft.reference!.start_seconds
              selectionPlaying.current = true
              await audio.play()
            } catch (err) {
              if (referenceAudio.current === audio) { selectionPlaying.current = false; fail(err) }
            }
          }}>選択範囲を試聴</button>
          <button type="button" className="primary-button" disabled={!rangeValid} onClick={()=>void submit(true)}>選択範囲を採譜</button></div>
        <p className="field-hint" role="status">{!rangeValid ? '音声内の1〜300秒の範囲を指定してください。' : draft.reference.transcription_run_id ? '採譜結果を適用済み。' : '現在の参照はまだ生成に使えません。'}</p></>}
      <h3>2. 作曲に使うメロディー<HelpPopover label="メロディー条件">採譜は推定です。ピアノロールでは一定BPM・4/4・16分音符に変換します。和音・テンポ変化は引き継ぎません。自作メロディーだけで作曲する場合は参照を解除してください。</HelpPopover></h3>
      <PianoRoll melody={draft.melody} onChange={melody=>setDraft(d=>({...d,melody}))} />
      <label className="inline-toggle"><input type="checkbox" checked={draft.use_melody} onChange={e=>setDraft(d=>({...d,use_melody:e.target.checked,cot:e.target.checked?'melody':d.cot}))} />このメロディーをYuE2のABC条件に使用</label>
      <details><summary>生成へ渡すABC譜 {draft.use_melody?'（有効）':'（未使用）'}</summary><pre>{abc}</pre><button type="button" className="secondary-button" onClick={()=>downloadText('melody.abc',abc,'text/vnd.abc')}>ABC譜を保存</button></details>
      <h3>3. 歌詞・条件を確認して生成</h3>
      <p role="status">上のCaptionとLyricsがそのまま使われます。YuE2重みはCC BY-NC 4.0です。</p>
      <div className="composition-row"><label>楽譜条件<select value={draft.cot} onChange={e=>setDraft(d=>({...d,cot:e.target.value as Draft['cot']}))}><option value="melody">メロディー</option><option value="full">メロディー＋和声の計画</option><option value="off" disabled={draft.use_melody}>計画なし</option></select></label>
        <label>Seed<input aria-label="YuE2 Seed" type="number" min="0" max={Number.MAX_SAFE_INTEGER} value={seed} onChange={e=>onSeedChange(Number(e.target.value))} /></label>
        <label>テキストCFG<input aria-label="YuE2 CFG" type="number" min="1" max="3" step="0.1" value={draft.cfg_scale} onChange={e=>setDraft(d=>({...d,cfg_scale:Number(e.target.value)}))} /></label>
        <label><span className="field-label-row">生成トークン上限<HelpPopover label="生成トークン上限">曲の長さは歌詞とモデルの終了判断に依存します。トークン上限は安全上限で、秒数指定ではありません。上限到達は結果に表示します。</HelpPopover></span><input aria-label="YuE2トークン上限" type="number" min="250" max="12000" step="250" value={draft.max_tokens} onChange={e=>setDraft(d=>({...d,max_tokens:Number(e.target.value)}))} /></label></div>
      <details><summary>今回の生成条件を確認</summary><pre>{JSON.stringify({caption, lyrics, seed, cot: draft.cot, reference: draft.reference, cfg_scale: draft.cfg_scale, max_tokens: draft.max_tokens, abc: draft.use_melody ? abc : null},null,2)}</pre></details>
      {inputError && <p role="status" className="field-hint">{inputError}</p>}
      <div className="composition-row"><button className="primary-button" type="button" disabled={!canGenerate} onClick={()=>void submit(false)}>YuE2で生成</button>
        <button className="secondary-button" type="button" onClick={()=>void save(current)}>歌詞・メロディー・参照・条件を保存</button>
        <button className="secondary-button" type="button" onClick={()=>downloadText('composition.json',JSON.stringify(current,null,2))}>作曲データを書き出す</button></div>
      <label>保存した作曲データ／メロディーを読み込む<input type="file" accept=".json,application/json" aria-label="作曲JSONを読み込む" onChange={e=>{void importComposition(e.target.files?.[0]);e.target.value=''}} /></label>
    </fieldset>
    {error && <div role="alert" className="validation-box">{error}</div>}
    <h3>4. 結果の試聴・比較・保存・再利用<HelpPopover label="YuE2結果">各テイクはサーバーに自動保存されます。再生・WAV保存・同じ条件の再利用ができます。採譜後の音符もこの画面へ戻せます。</HelpPopover></h3>
    {runsError && <p role="alert">{runsError}</p>}
    <div className="composition-results">{runs.map(run => <CompositionResult key={run.id} run={run} editorReady={ready && !busy} onApply={useTranscription} onReuse={reuse} onCancel={updateRun} />)}</div>
  </section>
}

function CompositionResult({ run, editorReady, onApply, onReuse, onCancel }: {
  run: RunResponse; editorReady: boolean
  onApply: (run: RunResponse, report: Record<string, unknown>) => Promise<void>
  onReuse: (run: RunResponse) => void; onCancel: (run: RunResponse) => void
}) {
  const [takes,setTakes]=useState<TakeResponse[]>([]),[error,setError]=useState('')
  const [event,setEvent]=useState<RunEventResponse | null>(null)
  const [applying, setApplying] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  useEffect(()=>{let active=true;const refresh=()=>audioApi.events(run.id).then(values=>{if(active)setEvent(values.at(-1)??null)}).catch(()=>undefined)
    void refresh();const timer=terminal.has(run.status)?null:window.setInterval(()=>void refresh(),2000)
    return()=>{active=false;if(timer)window.clearInterval(timer)}},[run.id,run.status])
  useEffect(()=>{let active=true;if(run.status==='completed')audioApi.takes(run.id).then(v=>{if(active)setTakes(v)}).catch(e=>{if(active)setError(String(e))});return()=>{active=false}},[run.id,run.status])
  const artifacts=takes.flatMap(t=>t.artifacts)
  const report=artifacts.find(a=>a.key==='composition.report')
  const download=(a:ArtifactRecord)=>a.download_url??`/api/artifacts/${a.id}/download`
  const canCancel = run.status === 'queued' || (run.engine_id === 'yue2' && ['loading', 'generating', 'decoding'].includes(run.status))
  async function cancel() {
    setCancelling(true); setError('')
    try { onCancel(await audioApi.cancel(run.id)) }
    catch (err) { setError(String(err)); setCancelling(false) }
  }
  return <article className="composition-result"><strong>{run.engine_id==='yue2'?'YuE2生成':'参照の採譜'} · {run.status}</strong><small>{run.created_at} · {run.id.slice(0,8)}</small>
    {event&&<p role="status">{String(event.data?.message??event.message??event.phase)} · {event.elapsed_seconds.toFixed(1)}秒</p>}
    {artifacts.filter(a=>a.media_type==='audio/wav').map(a=><div key={a.id}><ResultAudio label={`${run.engine_id} ${run.id.slice(0,8)} 結果`} url={mediaUrl(a.audio_url??download(a))} /><a className="secondary-button" href={mediaUrl(download(a))} download>WAVを保存</a></div>)}
    {run.status==='completed'&&run.engine_id==='sheetsage2'&&report&&<button type="button" className="secondary-button" disabled={!editorReady || applying} onClick={async () => {
      setApplying(true); setError('')
      try { await onApply(run, await compositionRequest<Record<string, unknown>>(download(report))) }
      catch (err) { setError(String(err)) }
      finally { setApplying(false) }
    }}>採譜メロディーを適用</button>}
    {terminal.has(run.status) && run.engine_id === 'yue2' && <button type="button" className="secondary-button" disabled={!editorReady} onClick={() => onReuse(run)}>この歌詞・メロディー・条件を再利用</button>}
    {canCancel && <button type="button" disabled={cancelling || event?.phase === 'cancelling'} onClick={cancel}>{cancelling || event?.phase === 'cancelling' ? '中止処理中…' : run.engine_id === 'yue2' ? '生成を中止' : '待機中の採譜を中止'}</button>}
    {run.error&&<pre role="alert">{JSON.stringify(run.error)}</pre>}{error&&<p role="alert">{error}</p>}
    {run.warnings?.length?<pre className="field-hint">{JSON.stringify(run.warnings,null,2)}</pre>:null}
    <details><summary>保存された条件と実際の入力</summary><pre>{JSON.stringify({requested:run.requested_payload,effective:run.effective_payload},null,2)}</pre>{report&&<a href={mediaUrl(download(report))} download>生成記録を保存</a>}</details>
  </article>
}

function ResultAudio({label,url}:{label:string;url:string}) {
  const player=useRef<HTMLAudioElement>(null)
  const [playing,setPlaying]=useState(false),[error,setError]=useState('')
  return <div><audio ref={player} controls preload="metadata" aria-label={label} src={url}
    onPause={()=>setPlaying(false)} onEnded={()=>setPlaying(false)}
    onError={() => { setPlaying(false); setError('結果の音声を読み込めませんでした。') }}
    onPlay={e => { setPlaying(true); setError(''); pauseOtherAudio(e.currentTarget) }} />
    <button type="button" className="secondary-button" aria-label={`${label} ${playing?'一時停止':'再生'}`} onClick={()=>{const audio=player.current;if(!audio)return;if(playing)audio.pause();else void audio.play().catch(e=>setError(String(e)))}}>{playing?'一時停止':'結果を再生'}</button>
    {error&&<p role="alert">{error}</p>}</div>
}
