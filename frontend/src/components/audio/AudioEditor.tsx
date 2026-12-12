import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react'
import type { RunResponse, TakeResponse, RunEventResponse } from '../../types'
import { audioApi, changingDuration, mediaUrl, seconds, type AudioAsset, type EditorDraft, type EditPlan, type EditTask, type Operation, type SetupStatus, type WaveformData } from './audioApi'
import { WaveformEditor } from './WaveformEditor'
import { ComparePlayer } from './ComparePlayer'
import { HelpPopover } from '../HelpPopover'
import './audioEditor.css'
import type { WorkerDiagnostics } from './audioApi'

const terminal = new Set(['completed', 'failed', 'cancelled', 'interrupted'])
const message = (error: unknown) => error instanceof Error ? error.message : String(error)
const defaults = (op?: Operation) => Object.fromEntries((op?.fields ?? []).map(f => [f.name, f.default ?? '']))
const initial: EditorDraft = { operationId: 'denoise', parameters: {}, start: 0, end: 0, outputMode: 'clip', quality: 'auk.base', target: 5, seed: '', numTakes: 1, chunk: 12, overlap: .1, autoVocals: false, isolatedVocals: false }

export function AudioEditor({ projectId, historyId, artifactId, onModels }: { projectId: string | null; historyId?: string | null; artifactId?: string | null; onModels: () => void }) {
  const [setup, setSetup] = useState<SetupStatus | null>(null)
  const [diagnostics, setDiagnostics] = useState<WorkerDiagnostics | null>(null)
  const [diagnosing, setDiagnosing] = useState(false)
  const [operations, setOperations] = useState<Operation[]>([])
  const [assets, setAssets] = useState<AudioAsset[]>([])
  const [draft, setDraft] = useState<EditorDraft>(initial)
  const [ready, setReady] = useState(false)
  const [retry, setRetry] = useState(0)
  const [source, setSource] = useState<AudioAsset | null>(null)
  const [wave, setWave] = useState<WaveformData | null>(null)
  const [result, setResult] = useState<AudioAsset | null>(null)
  const [plan, setPlan] = useState<EditPlan | null>(null)
  const [planError, setPlanError] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [uploading, setUploading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [hasMore, setHasMore] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const completedRefresh = useRef(new Set<string>())
  const [query, setQuery] = useState('')
  const [favoritesOnly, setFavoritesOnly] = useState(false)
  const [showArchived, setShowArchived] = useState(false)
  const [runs, setRuns] = useState<RunResponse[]>([])
  const [activeRun, setActiveRun] = useState<string | null>(null)
  const [events, setEvents] = useState<RunEventResponse[]>([])
  const [takes, setTakes] = useState<TakeResponse[]>([])
  const [assetName, setAssetName] = useState('')
  const [assetNote, setAssetNote] = useState('')
  const [regionName, setRegionName] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)
  const alive = useRef(true)
  const sourceRequest = useRef(0)
  const compareRequest = useRef(0)
  const [compareRange, setCompareRange] = useState<{ start: number; end: number; full: boolean; resultSeconds: number } | null>(null)
  const operation = operations.find(op => op.id === draft.operationId)
  const isTts = draft.operationId === 'tts'
  const isAuk = operation?.engine_id === 'auk'
  const start = draft.start ?? 0, end = draft.end ?? 0
  const patch = useCallback((values: Partial<EditorDraft>) => setDraft(old => ({ ...old, ...values })), [])

  useEffect(() => {
    alive.current = true
    setReady(false)
    let cancelled = false
    void audioApi.setup().then(value => { if (!cancelled) setSetup(value) }).catch(() => {})
    void Promise.all([audioApi.operations(), audioApi.assets(), audioApi.workspace(), audioApi.runs(), historyId ? audioApi.assetsForHistory(historyId) : Promise.resolve([])]).then(([catalog, library, saved, history, historyAssets]) => {
      if (cancelled) return
      setOperations(catalog.operations); setAssets(library); setHasMore(library.length === 500)
      const selected = catalog.operations.find(op => op.id === saved.operationId) ?? catalog.operations[0]
      const fromHistory = historyId ? historyAssets.sort((a, b) => a.take_index - b.take_index || Number(b.key === 'audio.primary') - Number(a.key === 'audio.primary'))[0] : undefined
      setDraft({ ...initial, ...saved, operationId: selected.id, parameters: { ...defaults(selected), ...saved.parameters },
        ...(historyId ? { sourceId: fromHistory?.id, start: 0, end: fromHistory?.audio.duration ?? 0, resultId: undefined } : {}),
        ...(artifactId ? { sourceId: artifactId, start: 0, end: 0, resultId: undefined } : {}) })
      setRuns(history.filter(run => ['auk.edit', 'audio-tools.edit'].includes(run.task_type)))
      setActiveRun(history.find(run => ['auk.edit', 'audio-tools.edit'].includes(run.task_type))?.id ?? null)
      if (historyId && !fromHistory) setError('この履歴の編集可能な音声が見つかりません。')
      setReady(true)
    }).catch(e => { if (!cancelled) setError(message(e)) })
    return () => { cancelled = true; alive.current = false }
  }, [historyId, artifactId, retry])

  const reloadAssets = useCallback(async () => {
    const list = await audioApi.assets()
    if (alive.current) { setAssets(list); setHasMore(list.length === 500) }
  }, [])

  useEffect(() => {
    if (!ready) return
    const abort = new AbortController(), generation = ++sourceRequest.current
    setSource(null); setWave(null); setPlan(null)
    if (!draft.sourceId) return () => abort.abort()
    void audioApi.asset(draft.sourceId, abort.signal).then(asset => {
      if (generation !== sourceRequest.current || abort.signal.aborted) return
      setSource(asset); setAssetName(asset.name); setAssetNote(asset.note)
      setDraft(old => {
        const valid = (old.end ?? 0) > (old.start ?? 0) && (old.end ?? 0) <= asset.audio.duration
        return valid ? old : { ...old, start: 0, end: asset.audio.duration }
      })
      return audioApi.waveform(asset.id, abort.signal)
    }).then(data => { if (data && !abort.signal.aborted) setWave(data) }).catch(e => { if (!abort.signal.aborted) setError(message(e)) })
    return () => abort.abort()
  }, [draft.sourceId, ready])

  useEffect(() => {
    if (!ready) return
    const timer = window.setTimeout(() => { void audioApi.saveWorkspace(draft).catch(e => { if (alive.current) setError(`編集状態の保存に失敗: ${message(e)}`) }) }, 700)
    return () => window.clearTimeout(timer)
  }, [draft, ready])

  const task = useMemo<EditTask | null>(() => {
    if (!operation || (!isTts && !source)) return null
    return { operation: operation.id, source_artifact_id: isTts ? null : source!.id,
      start_seconds: isTts ? 0 : start, end_seconds: isTts ? null : end,
      output_mode: (operation.id === 'remove' ? 'full' : ['trim', 'tts', 'reference_tts'].includes(operation.id) ? 'clip' : draft.outputMode) ?? 'clip',
      parameters: draft.parameters ?? {}, ...(changingDuration.has(operation.id) ? { target_seconds: draft.target ?? 5 } : {}),
      chunk_seconds: draft.chunk ?? 12, overlap_seconds: draft.overlap ?? .1,
      num_takes: isAuk ? draft.numTakes ?? 1 : 1, seed: draft.seed === '' || !draft.seed ? null : Number(draft.seed), preview: false,
      auto_extract_vocals: operation.id === 'lyrics' && !!draft.autoVocals,
      isolated_vocals: operation.id === 'lyrics' && !!draft.isolatedVocals }
  }, [operation, source, isTts, start, end, draft, isAuk])

  useEffect(() => {
    setPlan(null); setPlanError('')
    if (!task) return
    const abort = new AbortController()
    const timer = window.setTimeout(() => {
      if (task.seed !== null && (!Number.isSafeInteger(task.seed) || task.seed < 0)) { setPlanError('Seedは0〜9007199254740991の整数で入力してください。'); return }
      void audioApi.plan(task, abort.signal).then(setPlan).catch(e => { if (!abort.signal.aborted) setPlanError(message(e)) })
    }, 250)
    return () => { abort.abort(); window.clearTimeout(timer) }
  }, [task])

  useEffect(() => {
    if (!ready) return
    let cancelled = false, timer: number | undefined
    async function poll() {
      try {
        const history = await audioApi.runs()
        if (cancelled) return
        const edits = history.filter(run => ['auk.edit', 'audio-tools.edit'].includes(run.task_type))
        setRuns(edits)
        if (activeRun) {
          const [nextEvents, nextTakes] = await Promise.all([audioApi.events(activeRun), audioApi.takes(activeRun)])
          if (cancelled) return
          setEvents(nextEvents); setTakes(nextTakes)
          if (edits.find(run => run.id === activeRun)?.status === 'completed' && !completedRefresh.current.has(activeRun)) {
            const list = await audioApi.assets(); if (!cancelled) { setAssets(list); setHasMore(list.length === 500); completedRefresh.current.add(activeRun) }
          }
        }
      } catch (e) { if (!cancelled) setError(message(e)) }
      if (!cancelled) timer = window.setTimeout(poll, 2500)
    }
    void poll()
    return () => { cancelled = true; if (timer) window.clearTimeout(timer) }
  }, [ready, activeRun])

  async function importFiles(files: FileList | File[]) {
    if (uploading || !files.length) return
    setUploading(true); setError(''); setNotice('')
    try {
      if (files.length > 16) throw new Error('一度に取り込めるファイルは16個です。')
      for (const file of Array.from(files)) {
        if (file.size > 256 * 1024 * 1024) throw new Error(`${file.name}: 上限256 MiBを超えています。`)
        const asset = await audioApi.import(file, projectId)
        if (!alive.current) return
        compareRequest.current++; setResult(null); setCompareRange(null);
        patch({ sourceId: asset.id, start: 0, end: asset.audio.duration, resultId: undefined }); setNotice(`${file.name} を原本付きで保存しました。`)
      }
    } catch (e) { if (alive.current) setError(message(e)) }
    finally { if (alive.current) { setUploading(false); await reloadAssets().catch(e => setError(message(e))) } }
  }
  function choose(asset: AudioAsset) { compareRequest.current++; setResult(null); setCompareRange(null); patch({ sourceId: asset.id, start: 0, end: asset.audio.duration, resultId: undefined }); setError(''); setNotice('') }
  function chooseOperation(id: string) {
    const next = operations.find(op => op.id === id)
    patch({ operationId: id, parameters: defaults(next), autoVocals: false, isolatedVocals: false,
      ...(['tts', 'reference_tts', 'trim'].includes(id) ? { outputMode: 'clip' as const } : id === 'remove' ? { outputMode: 'full' as const } : {}) })
  }
  async function submit(preview: boolean) {
    if (!task || !plan || submitting) return
    setSubmitting(true); setError('')
    try {
      const payload = { ...task, preview, num_takes: preview ? 1 : task.num_takes }
      // Re-plan exactly what will be dispatched; long speaker/content tasks
      // must not become valid merely by pressing Preview.
      await audioApi.plan(payload)
      const run = await audioApi.submit(payload, isAuk ? draft.quality ?? 'auk.base' : 'audio-tools.builtin', projectId)
      setActiveRun(run.id); setRuns(old => [run, ...old.filter(r => r.id !== run.id)]); setTakes([]); setEvents([])
      setNotice('キューへ登録しました。元音声は変更しません。')
    } catch (e) { setError(message(e)) }
    finally { setSubmitting(false) }
  }
  async function updateNotes(values: Parameters<typeof audioApi.update>[1]) {
    if (!source) return
    try {
      const asset = await audioApi.update(source.id, values)
      setSource(old => old?.id === asset.id ? asset : old); setAssets(old => old.map(a => a.id === asset.id ? asset : a)); setNotice('素材情報を保存しました。')
    } catch (e) { setError(message(e)) }
  }
  function reuse(run: RunResponse) {
    const saved = run.requested_payload as Partial<EditTask>
    const selected = operations.find(op => op.id === saved.operation)
    if (!selected) { setError('この操作は現在のカタログにありません。'); return }
    compareRequest.current++; setResult(null); setCompareRange(null)
    const resolved = run.resolved_seed ?? run.effective_compute?.resolved_seed ?? saved.seed
    patch({ resultId: undefined, sourceId: saved.source_artifact_id ?? undefined, operationId: saved.operation,
      parameters: saved.parameters ?? defaults(selected), start: saved.start_seconds ?? 0, end: saved.end_seconds ?? 0,
      outputMode: saved.output_mode ?? 'clip', quality: run.engine_id === 'auk' ? run.installation_id : draft.quality,
      target: saved.target_seconds ?? 5, numTakes: saved.num_takes ?? 1,
      seed: typeof resolved === 'number' && Number.isSafeInteger(resolved) ? String(resolved) : '',
      chunk: saved.chunk_seconds ?? 12, overlap: saved.overlap_seconds ?? .1,
      autoVocals: saved.auto_extract_vocals ?? false, isolatedVocals: saved.isolated_vocals ?? false })
    setNotice('元の条件を編集欄に戻しました。実行は「編集テイクを作成」または「プレビューを作成」から行います。')
  }
  async function compare(id: string, restore = false) {
    const generation = ++compareRequest.current
    try {
      const asset = await audioApi.asset(id)
      const parent = asset.parent_artifact_id
      const original = parent ? await audioApi.asset(parent) : null
      const run = await audioApi.run(asset.run_id)
      if (!alive.current || generation !== compareRequest.current) return
      const payload = run.effective_payload ?? run.requested_payload
      // The actual executed plan (including Preview's shortened range), not
      // today's editable form, is the source of truth for synchronized A/B.
      const plans = payload.plans as EditPlan[] | undefined
      const executed = plans?.[0]
      const rangeStart = executed?.start_seconds ?? Number(payload.start_seconds ?? 0)
      const rangeEnd = executed?.end_seconds ?? Number(payload.end_seconds ?? original?.audio.duration ?? asset.audio.duration)
      if (!restore) {
        if (original) patch({ sourceId: original.id, start: rangeStart, end: rangeEnd })
        else patch({ sourceId: undefined, start: 0, end: 0 })
      }
      setResult(asset); patch({ resultId: asset.id })
      setCompareRange({ start: rangeStart, end: rangeEnd, resultSeconds: executed?.target_seconds ?? asset.audio.duration,
        full: (executed?.output_mode ?? payload.output_mode) === 'full' && asset.key === 'audio.primary' })
    } catch (e) { if (generation === compareRequest.current) setError(message(e)) }
  }
  useEffect(() => {
    if (ready && draft.resultId && result?.id !== draft.resultId) void compare(draft.resultId, true)
    // Restore the persisted comparison once; edited form values never retarget it.
  }, [ready, draft.resultId])
  const shown = assets.filter(a => (!query || `${a.name} ${a.note} ${a.operation ?? ''}`.toLowerCase().includes(query.toLowerCase())) && (!favoritesOnly || a.favorite) && (showArchived || !a.archived))
  const active = runs.find(run => run.id === activeRun)
  const latestEvent = events[events.length - 1]
  const groups = [...new Set(operations.map(op => op.group))]


  return <section className="audio-editor" aria-label="Audio Edit">
    <header className="ae-header"><div><span className="section-kicker">AUDIO WORKSPACE</span><h1>音声素材を編集<HelpPopover label="音声編集">原本を保管し、選択範囲から編集テイクを作成。生成した楽曲も、取り込んだ音声も同じ画面で扱えます。</HelpPopover></h1></div><button type="button" onClick={onModels}>モデル・実行環境を確認</button></header>
    {error && <div className="ae-error" role="alert">{error}<button type="button" onClick={() => setError('')}>閉じる</button>{!ready && <button type="button" onClick={() => { setError(''); setRetry(old => old + 1) }}>読み込みを再試行</button>}</div>}
    {notice && <p className="ae-notice" role="status">{notice}</p>}
    {!ready && !error && <p role="status">編集ワークスペースを読み込み中…</p>}
    <div className="ae-layout">
      <aside className="ae-library ae-card">
        <h2>素材ライブラリ<HelpPopover label="素材ライブラリ">ここへドロップ可 · 原本保持 · 1ファイル256 MiB / 30分まで · 選択中のProjectに保存。検索・絞り込みは読み込んだ素材が対象です。</HelpPopover></h2>
        <div className="ae-drop" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void importFiles(e.dataTransfer.files) }}>
          <input ref={fileInput} type="file" accept="audio/*,.wav,.flac,.ogg,.aiff,.mp3" multiple hidden aria-label="音声ファイルを取り込む" onChange={(e: ChangeEvent<HTMLInputElement>) => { if (e.target.files) void importFiles(e.target.files); e.target.value = '' }} />
          <button type="button" disabled={uploading} onClick={() => fileInput.current?.click()}>{uploading ? '取り込み中…' : '音声ファイルを取り込む'}</button>
        </div>
        <label>読み込んだ素材を検索<input value={query} onChange={e => setQuery(e.target.value)} placeholder="名前・メモ・処理名" /></label>
        <div className="ae-row"><label><input type="checkbox" checked={favoritesOnly} onChange={e => setFavoritesOnly(e.target.checked)} /> お気に入り</label><label><input type="checkbox" checked={showArchived} onChange={e => setShowArchived(e.target.checked)} /> 非表示も含む</label></div>
        <div className="ae-asset-list">{shown.map(asset => <button type="button" className={`ae-asset ${source?.id === asset.id ? 'selected' : ''}`} key={asset.id} onClick={() => choose(asset)}>
          <strong>{asset.favorite ? '★ ' : ''}{asset.name}</strong><span>{seconds(asset.audio.duration)} · {asset.audio.channels === 1 ? 'Mono' : 'Stereo'} · {asset.audio.sample_rate / 1000} kHz</span><small>{asset.engine_id} · {new Date(asset.created_at).toLocaleString()}{asset.archived ? ' · 非表示' : ''}</small>
        </button>)}{!shown.length && <p className="ae-hint">まだ素材がありません。音声を取り込むか、Studioで楽曲を生成してください。</p>}</div>
        {hasMore && <button type="button" disabled={loadingMore} onClick={() => {
          setLoadingMore(true)
          void audioApi.assets(assets.length).then(next => {
            setAssets(old => [...old, ...next.filter(item => !old.some(existing => existing.id === item.id))]); setHasMore(next.length === 500)
          }).catch(e => setError(message(e))).finally(() => setLoadingMore(false))
        }}>{loadingMore ? '読み込み中…' : '以前の素材を読み込む'}</button>}
        <p className="ae-hint" role="status">{assets.length}素材を読み込み済み</p>
        <button type="button" onClick={() => void reloadAssets().catch(e => setError(message(e)))}>ライブラリを更新</button>
      </aside>
      <div className="ae-center">
        <section className="ae-card">
          <div className="ae-row"><h2>{source?.name ?? '素材を選択'}</h2>{source && <button type="button" onClick={() => void updateNotes({ favorite: !source.favorite })}>{source.favorite ? 'お気に入り解除' : 'お気に入り'}</button>}</div>
          {wave ? <WaveformEditor data={wave} start={start} end={end} zoom={draft.zoom ?? 1} onZoomChange={zoom => patch({ zoom })} onChange={(a, b) => patch({ start: a, end: b })} /> : <div className="ae-wave-empty">{source ? '波形を解析中…' : '左のライブラリから素材を選択してください。説明からのTTSは素材なしでも実行できます。'}</div>}
          {source && <><div className="ae-range">
            <label>開始秒<input type="number" aria-label="開始秒" min="0" max={source.audio.duration} step="0.01" value={start} onChange={e => patch({ start: Number(e.target.value) })} /></label>
            <label>終了秒<input type="number" aria-label="終了秒" min="0" max={source.audio.duration} step="0.01" value={end} onChange={e => patch({ end: Number(e.target.value) })} /></label>
            <button type="button" onClick={() => patch({ start: 0, end: source.audio.duration })}>全範囲</button>
          </div><p className="ae-hint">選択 {seconds(Math.max(0, end - start))} · {source.audio.subtype} · {source.audio.sample_rate.toLocaleString()} Hz · {source.audio.channels} ch{wave ? ` · Peak ${wave.peak_dbfs?.toFixed(1) ?? '−∞'} dBFS · RMS ${wave.rms_dbfs?.toFixed(1) ?? '−∞'} dBFS · Clip ${(wave.clipping_ratio * 100).toFixed(3)}%` : ''}</p>
          <div className="ae-row"><input aria-label="保存する範囲の名前" placeholder="範囲に名前を付ける" value={regionName} onChange={e => setRegionName(e.target.value)} maxLength={100} /><button type="button" disabled={!regionName.trim() || end <= start} onClick={() => { void updateNotes({ regions: [...source.regions, { name: regionName, start, end }] }); setRegionName('') }}>範囲を保存</button></div>
          <div className="ae-regions">{source.regions.map((region, i) => <span key={`${i}-${region.name}`}><button type="button" onClick={() => patch({ start: region.start, end: region.end })}>{region.name} · {seconds(region.start)}</button><button type="button" aria-label={`${region.name}を削除`} onClick={() => void updateNotes({ regions: source.regions.filter((_, index) => index !== i) })}>×</button></span>)}</div></>}
        </section>
        <ComparePlayer sourceUrl={source?.url} resultUrl={result?.url} start={compareRange?.start ?? start} end={compareRange?.end ?? end} fullResult={compareRange?.full ?? false} resultSeconds={compareRange?.resultSeconds} loop={draft.loop ?? false} onLoopChange={loop => patch({ loop })} />
        {result && <section className="ae-card"><h3>比較中: {result.name}<HelpPopover label="比較中の結果">A/Bはこの結果を作成した範囲を再生します。フォームの範囲変更は比較中の範囲を変更しません。</HelpPopover></h3><p>{result.audio.sample_rate / 1000} kHz / {result.audio.channels} ch / {seconds(result.audio.duration)}</p><div className="ae-row"><a href={mediaUrl(result.url)} download>WAVを書き出す</a><button type="button" onClick={() => choose(result)}>この結果を次の編集元にする</button><button type="button" onClick={() => void audioApi.select(result.run_id, result.take_id, result.id).then(() => setNotice('このテイクを採用しました。')).catch(e => setError(message(e)))}>このテイクを採用</button></div>{result.warnings.map((warning, i) => <p className="ae-warning" key={i}>{warning}</p>)}</section>}
        <section className="ae-card ae-jobs"><div className="ae-row"><h2>編集キュー・テイク<HelpPopover label="編集キュー">実行した編集はここに残ります。再読み込み後もキューと結果を復元します。</HelpPopover></h2><span>{runs.filter(run => !terminal.has(run.status)).length}件 実行待ち／処理中</span></div>
          <div className="ae-run-list">{runs.slice(0, 40).map(run => <button type="button" className={activeRun === run.id ? 'selected' : ''} key={run.id} onClick={() => { setActiveRun(run.id); setTakes([]); setEvents([]) }}><strong>{String(run.requested_payload.operation ?? run.task_type)}</strong><span>{run.status}{run.requested_payload.preview ? ' · Preview' : ''}</span><small>{new Date(String(run.timing.submitted_at ?? '')).toLocaleString()}</small></button>)}</div>
          {active && <><button type="button" onClick={() => reuse(active)}>この実行の条件を読み込む</button><p><strong>{active.status}</strong> · {latestEvent?.phase ?? 'queued'}{latestEvent?.message ? ` · ${latestEvent.message}` : ''}</p>{latestEvent?.data && Object.keys(latestEvent.data).length > 0 && <pre>{JSON.stringify(latestEvent.data, null, 2)}</pre>}
            {!terminal.has(active.status) && <button type="button" onClick={() => void audioApi.cancel(active.id).then(() => setNotice('キャンセルを要求しました。モデル処理中の場合はチャンクの終了時に停止します。')).catch(e => setError(message(e)))}>編集をキャンセル</button>}
            {active.error && <p className="ae-error" role="alert">{String(active.error.message ?? JSON.stringify(active.error))}</p>}
            {takes.map(take => <div className="ae-take" key={take.id}><strong>Take {take.ordinal + 1}</strong>{take.artifacts.filter(a => a.media_type === 'audio/wav').map(a => <div className="ae-row" key={a.id}><span>{a.key ?? a.kind}</span><button type="button" onClick={() => void compare(a.id)}>A/Bで比較</button><a href={mediaUrl(`/api/artifacts/${encodeURIComponent(a.id)}/download`)} download>WAV</a></div>)}{take.artifacts.filter(a => a.media_type === 'application/json').map(a => <a key={a.id} href={mediaUrl(`/api/artifacts/${encodeURIComponent(a.id)}/download`)} download>実行プランJSON</a>)}</div>)}
            <details><summary>実行条件・出所</summary><pre>{JSON.stringify({ requested: active.requested_payload, effective: active.effective_payload, provenance: active.provenance, derivation: active.derivation }, null, 2)}</pre></details>
          </>}{!runs.length && <p className="ae-hint muted">編集実行はまだありません。</p>}
        </section>
        {source && <div className="ae-card ae-details-wrap"><div className="ae-details-head"><details><summary>素材情報・原本・メモ</summary><label>表示名<input value={assetName} onChange={e => setAssetName(e.target.value)} maxLength={180} /></label><label>メモ<textarea value={assetNote} onChange={e => setAssetNote(e.target.value)} maxLength={4000} /></label><div className="ae-row"><button type="button" onClick={() => void updateNotes({ name: assetName, note: assetNote })}>情報を保存</button><button type="button" onClick={() => void updateNotes({ archived: !source.archived })}>{source.archived ? '一覧に戻す' : '一覧から非表示'}</button><a href={mediaUrl(source.url)} download>編集用WAV</a>{source.original_available && <a href={mediaUrl(`/api/audio/assets/${source.id}/original`)} download>アップロード原本</a>}</div><code className="ae-hash">SHA-256: {source.sha256}</code>{source.parent_artifact_id && <button type="button" onClick={() => void audioApi.asset(source.parent_artifact_id!).then(choose).catch(e => setError(message(e)))}>親の音声へ戻る</button>}</details><HelpPopover label="素材情報">元音声は派生編集のため保持されます。非表示にしても削除しません。</HelpPopover></div></div>}
      </div>
      <aside className="ae-controls ae-card"><h2>編集操作<HelpPopover label="編集操作"><p>AuK本体: MIT。Qwen2.5-Omni-3B: 別のResearch License（商用利用はQwenへのライセンス申請が必要）。<a href="https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE" target="_blank" rel="noreferrer">ライセンス条件</a></p><p>プレビューは同じモデルで1テイク。分割可能な等長処理は先頭5秒。話者指定・内容変更・TTSは指定範囲と尺を使用します。モデルを自動で切り替えません。</p></HelpPopover></h2>
        <button type="button" disabled={diagnosing} onClick={() => {
          setDiagnosing(true)
          void audioApi.diagnostics().then(setDiagnostics).catch(e => setError(message(e))).finally(() => setDiagnosing(false))
        }}>{diagnosing ? '専用環境を診断中…' : 'AuK worker・CUDAを診断'}</button>
        {diagnostics && <div className="ae-setup" role="status"><p>{diagnostics.ready ? '専用環境のチェック通過（モデル推論は未確認）' : 'AuK環境の準備が必要です'}</p><p>CUDA: {diagnostics.cuda == null ? '未確認' : diagnostics.cuda ? '利用可能' : '利用不可'}{diagnostics.gpu ? ` · ${diagnostics.gpu}` : ''}</p>{diagnostics.issues.map((issue, index) => <p className="ae-warning" key={index}>{issue}</p>)}</div>}
        {setup && <details className="ae-setup"><summary>AuKの配置状態</summary><p>専用Python: {setup.worker_python_present ? '配置済み' : '未配置'}</p>{setup.models.map(model => <p key={model.id}>{model.id}: {model.enabled && model.files_present ? '配置済み' : `未準備 (${model.missing.join(', ') || '無効'})`}</p>)}<p className="ae-hint">{setup.note}</p><code>{setup.setup_command}</code><code>{setup.download_command}</code><button type="button" onClick={() => void audioApi.setup().then(setSetup).catch(e => setError(message(e)))}>配置状態を更新</button></details>}
        <label>操作<select aria-label="編集操作" value={draft.operationId} onChange={e => chooseOperation(e.target.value)}>{groups.map(group => <optgroup key={group} label={group}>{operations.filter(op => op.group === group).map(op => <option key={op.id} value={op.id}>{op.label}{op.engine_id === 'audio-tools' ? ' · GPU不要' : ''}</option>)}</optgroup>)}</select></label>
        {operation?.description && <p className="ae-hint">{operation.description}</p>}
        {operation?.fields.map(field => <label key={`${operation.id}-${field.name}`}>{field.label}{field.kind === 'select' ? <select value={draft.parameters?.[field.name] ?? field.default ?? ''} onChange={e => { const selected = field.options?.find(v => String(v) === e.target.value) ?? e.target.value; patch({ parameters: { ...draft.parameters, [field.name]: selected } }) }}>{field.options?.map(value => <option key={value} value={value}>{value}</option>)}</select> : field.kind === 'number' ? <input type="number" min={field.min} max={field.max} step={field.step} value={draft.parameters?.[field.name] ?? field.default ?? ''} onChange={e => patch({ parameters: { ...draft.parameters, [field.name]: Number(e.target.value) } })} /> : <textarea rows={3} maxLength={4000} value={draft.parameters?.[field.name] ?? ''} onChange={e => patch({ parameters: { ...draft.parameters, [field.name]: e.target.value } })} />}</label>)}
        {draft.operationId === 'lyrics' && <><label className="ae-check"><input type="checkbox" checked={!!draft.autoVocals} onChange={e => patch({ autoVocals: e.target.checked })} /> 先に歌声を抽出する</label><label className="ae-check"><input type="checkbox" checked={!!draft.isolatedVocals} onChange={e => patch({ isolatedVocals: e.target.checked })} /> 入力は分離済みアカペラ</label></>}
        {changingDuration.has(draft.operationId ?? '') && <label>生成する長さ（秒）<input type="number" min="0.1" max="29" step="0.1" value={draft.target ?? 5} onChange={e => patch({ target: Number(e.target.value) })} /></label>}
        <label>出力<select aria-label="出力方法" disabled={['tts', 'reference_tts', 'trim', 'remove'].includes(draft.operationId ?? '')} value={task?.output_mode ?? draft.outputMode} onChange={e => patch({ outputMode: e.target.value as 'clip' | 'full' })}><option value="clip">選択範囲を新しいクリップへ</option><option value="full">範囲外を残した全体版へ</option></select></label>
        {isAuk && <><label>モデル<select value={draft.quality} onChange={e => patch({ quality: e.target.value })}><option value="auk.base">AuK Base · 品質重視</option><option value="auk.flash">AuK Flash · 高速4-step</option>{draft.quality && !["auk.base", "auk.flash"].includes(draft.quality) && <option value={draft.quality}>{draft.quality}</option>}</select></label><div className="ae-range"><label>テイク数<input type="number" min="1" max="4" value={draft.numTakes ?? 1} onChange={e => patch({ numTakes: Number(e.target.value) })} /></label><label>Seed<input placeholder="空欄でランダム" inputMode="numeric" value={draft.seed ?? ''} onChange={e => patch({ seed: e.target.value })} /></label></div><div className="ae-details-head"><details><summary>長尺処理</summary><label>チャンク長（秒）<input type="number" min="1" max="14" step="0.5" value={draft.chunk} onChange={e => patch({ chunk: Number(e.target.value) })} /></label><label>重なり（秒）<input type="number" min="0" max="0.5" step="0.01" value={draft.overlap} onChange={e => patch({ overlap: Number(e.target.value) })} /></label></details><HelpPopover label="長尺処理">入力＋出力の29秒枠内に収まるよう調整。話者指定・内容編集は安全のため自動分割しません。</HelpPopover></div><p className="ae-warning">AI編集クリップはモノラルです。モデルの実レートを記録します。ステレオの完成曲を高忠実度で保つ通常エフェクトとは異なります。</p></>}
        {planError && <p className="ae-error" role="alert">{planError}</p>}
        {plan && <div className="ae-plan"><strong>実行プラン</strong><p>{seconds(plan.selected_seconds)} → {seconds(plan.output_seconds)} · {plan.calls_per_take}回/Take</p>{plan.warnings.map((warning, i) => <p className="ae-warning" key={i}>{warning}</p>)}{plan.instruction && <details><summary>実際にモデルへ送る指示</summary><pre>{plan.instruction}</pre></details>}</div>}
        <div className="ae-submit"><button type="button" className="primary-button" disabled={!ready || !plan || submitting || uploading} onClick={() => void submit(false)}>{submitting ? '登録中…' : '編集テイクを作成'}</button><button type="button" disabled={!ready || !plan || submitting || uploading || draft.operationId === 'remove'} onClick={() => void submit(true)}>プレビューを作成</button></div>
      </aside>
    </div>
  </section>
}
