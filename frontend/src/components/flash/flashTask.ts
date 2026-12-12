import { FLASH_GENERATE_TASK_ID, FLASH_MAX_SEED, FLASH_RETAKE_TASK_ID } from '../../types'

/** Studio controls of ACE Music v1 Flash; '' means "use the official default". */
export interface FlashOptions {
  abc: boolean
  autoDuration: boolean
  bpm: number | ''
  keyscale: string
  timesignature: string
  score: string
  streaming: boolean
  steps: number | ''
  cfgScale: number | ''
  temperature: number | ''
  topK: number | ''
  topP: number | ''
  penalty: number | ''
  keepSeconds: number
  retakeSourceArtifactId: string | null
}

export const DEFAULT_FLASH_OPTIONS: FlashOptions = {
  abc: true,
  autoDuration: false,
  bpm: '',
  keyscale: '',
  timesignature: '',
  score: '',
  streaming: true,
  steps: '',
  cfgScale: '',
  temperature: '',
  topK: '',
  topP: '',
  penalty: '',
  keepSeconds: 30,
  retakeSourceArtifactId: null,
}

export const FLASH_TIME_SIGNATURES = ['2', '3', '4', '6'] as const
export const isFlashTask = (taskId: string) => taskId.startsWith('ace-music-v1-flash.')

export interface FlashTaskInput {
  taskId: string
  caption: string
  lyrics: string
  instrumental: boolean
  duration: number
  seed: number
  preview: boolean
  options: FlashOptions
}

export function validateFlashInput(input: FlashTaskInput): string | null {
  if (!Number.isSafeInteger(input.seed) || input.seed < 0 || input.seed > FLASH_MAX_SEED) return `Flash seeds are 0–${FLASH_MAX_SEED.toLocaleString()} (32-bit).`
  if (input.taskId === FLASH_RETAKE_TASK_ID) {
    if (!input.options.retakeSourceArtifactId) return 'Choose a Flash take to keep the opening of.'
    if (!(input.options.keepSeconds > 0)) return 'Seconds to keep must be greater than 0.'
    return null
  }
  if (!input.caption.trim()) return 'Flash needs a caption (style, instruments, mood, voice).'
  const lyrics = input.instrumental ? '' : input.lyrics
  if (input.caption.trim().length + lyrics.trim().length > 4096) return 'Caption and lyrics together must fit 4,096 characters.'
  if (input.options.score.trim() && !/^K:/m.test(input.options.score)) return 'The ABC score needs a K: (key) header.'
  if (input.options.bpm !== '' && (input.options.bpm < 30 || input.options.bpm > 300)) return 'BPM must be 30–300.'
  return null
}

const optional = <T,>(key: string, value: T | '' | null | undefined) => (value === '' || value == null ? {} : { [key]: value })

/** Build the exact typed task submitted to `/api/runs`. */
export function buildFlashTask(input: FlashTaskInput): Record<string, unknown> {
  const options = input.options
  if (input.taskId === FLASH_RETAKE_TASK_ID) {
    return { source_artifact_id: options.retakeSourceArtifactId, keep_seconds: options.keepSeconds, seed: input.seed }
  }
  const sampling = {
    ...optional('temperature', options.temperature),
    ...optional('top_k', options.topK),
    ...optional('top_p', options.topP),
    ...optional('penalty', options.penalty),
  }
  const duration = input.preview ? 10 : options.autoDuration ? null : Math.min(600, Math.max(10, Math.round(input.duration)))
  return {
    caption: input.caption,
    lyrics: input.instrumental ? '' : input.lyrics,
    instrumental: input.instrumental,
    duration,
    seed: input.seed,
    abc: options.abc,
    streaming: options.streaming,
    type: input.preview ? 'preview' : 'full',
    ...optional('score', options.score.trim() ? options.score : ''),
    ...optional('bpm', options.bpm),
    ...optional('keyscale', options.keyscale.trim()),
    ...optional('timesignature', options.timesignature),
    ...optional('steps', options.steps),
    ...optional('cfg_scale', options.cfgScale),
    ...(Object.keys(sampling).length ? { sampling } : {}),
  }
}

export function randomFlashSeed(): number {
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    const value = new Uint32Array(1)
    globalThis.crypto.getRandomValues(value)
    return value[0]
  }
  return Math.floor(Math.random() * FLASH_MAX_SEED)
}

export { FLASH_GENERATE_TASK_ID, FLASH_RETAKE_TASK_ID }
