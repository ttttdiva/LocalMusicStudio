import { ApiRequestError } from './api'
import type { GenerationRequest, StructuredCaption } from './types'

export const SECTION_TAGS = [
  '[Intro]',
  '[Verse]',
  '[Pre-Chorus]',
  '[Chorus]',
  '[Post-Chorus]',
  '[Bridge]',
  '[Instrumental]',
  '[Solo]',
  '[Outro]',
] as const

export interface LyricsIssue {
  line: number
  content: string
  reason: 'inline-tag'
  message: string
}

export interface ValidationResult {
  valid: boolean
  errors: string[]
}

export interface FriendlyError {
  message: string
  code?: string
  details?: Record<string, unknown>
  action?: string
  missingComponents?: string[]
}

/** Find only the unsupported same-line section tag form. User text is never modified. */
export function findInlineTagIssues(lyrics: string): LyricsIssue[] {
  return lyrics
    .split(/\r\n|\r|\n/)
    .map((content, index) => ({ content, index }))
    .filter(({ content }) => /^\s*\[[^\]]+\]\s+\S/.test(content))
    .map(({ content, index }) => ({
      line: index + 1,
      content,
      reason: 'inline-tag' as const,
      message: 'Section tags must be on their own line. Add a newline after the tag.',
    }))
}

export function lineHasInlineSectionTag(line: string): boolean {
  return /^\s*\[[^\]]+\]\s+\S/.test(line)
}

/** Explicit, opt-in helper for the Fix action in the editor. */
export function fixInlineTagLine(line: string, lineEnding = '\n'): string {
  const match = line.match(/^(\s*\[[^\]]+\])\s+(.*)$/)
  return match ? `${match[1]}${lineEnding}${match[2]}` : line
}

type LineSpan = { content: string; ending: string; start: number; end: number }

function splitLineSpans(value: string): LineSpan[] {
  const spans: LineSpan[] = []
  let start = 0
  for (let index = 0; index < value.length; index += 1) {
    const char = value[index]
    if (char !== '\n' && char !== '\r') continue
    const ending = char === '\r' && value[index + 1] === '\n' ? '\r\n' : char
    const contentEnd = index
    spans.push({ content: value.slice(start, contentEnd), ending, start, end: index + ending.length })
    index += ending.length - 1
    start = index + 1
  }
  if (start < value.length || spans.length === 0) spans.push({ content: value.slice(start), ending: '', start, end: value.length })
  return spans
}

/**
 * Apply an explicit inline-tag fix while preserving every unrelated byte,
 * including CRLF/LF/mixed line endings elsewhere in the document.
 */
export function fixInlineTagAtLine(value: string, lineNumber: number): string {
  if (lineNumber < 1) return value
  const spans = splitLineSpans(value)
  const target = spans[lineNumber - 1]
  if (!target) return value
  const fallbackEnding = spans.find((span) => span.ending)?.ending ?? '\n'
  const insertionEnding = target.ending || fallbackEnding
  const fixed = fixInlineTagLine(target.content, insertionEnding)
  if (fixed === target.content) return value
  return `${value.slice(0, target.start)}${fixed}${target.ending}${value.slice(target.end)}`
}

export function buildInstrumentalLyrics(): string {
  return '[Intro]\n(instrumental)\n\n[Outro]\n(instrumental)'
}

export function buildEffectiveInstrumentalCaption(caption: string): string {
  // Whitespace is part of the reproducible prompt. Use trim only for blank and
  // suffix detection, then return/append against the original bytes unchanged.
  const content = caption.trim()
  if (!content) return 'instrumental, no vocals'
  if (/instrumental\s*,?\s*no vocals/i.test(content)) return caption
  return `${caption}\ninstrumental, no vocals`
}

export function buildStructuredCaption(parts: StructuredCaption): string {
  return [
    ['Global Metadata', parts.globalMetadata],
    ['Vocal Details', parts.vocalDetails],
    ['Arrangement', parts.arrangement],
  ]
    .map(([heading, value]) => `${heading}\n${value}`)
    .join('\n\n')
}

export function validateLyrics(lyrics: string, instrumental = false): ValidationResult {
  const errors: string[] = []
  if (!lyrics.trim()) {
    errors.push(instrumental ? 'Instrumental mode needs the minimum lyrics scaffold.' : 'Lyrics are required.')
  }
  const inline = findInlineTagIssues(lyrics)
  if (inline.length) errors.push(`${inline.length} section tag${inline.length === 1 ? '' : 's'} share a line with lyrics.`)
  return { valid: errors.length === 0, errors }
}

export function normalizeDuration(value: number | string, maxDuration = 300): number {
  const duration = typeof value === 'string' ? Number(value) : value
  if (!Number.isFinite(duration)) return 10
  const maximum = Number.isFinite(maxDuration) ? Math.max(10, Math.round(maxDuration)) : 300
  return Math.min(maximum, Math.max(10, Math.round(duration)))
}

export function validateDuration(value: number | string, maxDuration = 300): string | null {
  const duration = typeof value === 'string' && value.trim() === '' ? NaN : Number(value)
  const maximum = Number.isFinite(maxDuration) ? Math.max(10, Math.round(maxDuration)) : 300
  if (!Number.isFinite(duration)) return `Enter a duration between 10 and ${maximum} seconds.`
  if (duration < 10 || duration > maximum) return `Duration must be between 10 and ${maximum} seconds.`
  return null
}

export function validateSeed(value: number | string): string | null {
  const seed = typeof value === 'string' && value.trim() === '' ? NaN : Number(value)
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > Number.MAX_SAFE_INTEGER) return 'Seed must be a whole number from 0 to 9,007,199,254,740,991.'
  return null
}

export function validateGenerationRequest(request: Partial<GenerationRequest>, instrumental = false, maxDuration = 300): ValidationResult {
  const errors: string[] = []
  if (!request.caption?.trim()) errors.push(instrumental ? 'Caption will use the instrumental fallback.' : 'Caption is required.')
  errors.push(...validateLyrics(request.lyrics ?? '', instrumental).errors)
  const durationError = validateDuration(request.duration ?? NaN, maxDuration)
  if (durationError) errors.push(durationError)
  const seedError = validateSeed(request.seed ?? NaN)
  if (seedError) errors.push(seedError)
  return { valid: errors.length === 0, errors }
}

export function randomSeed(): number {
  // crypto is available in browsers; fallback keeps tests and older runtimes deterministic enough.
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    const buffer = new Uint32Array(2)
    globalThis.crypto.getRandomValues(buffer)
    return (buffer[0] % 2 ** 21) * 2 ** 32 + buffer[1]
  }
  return Math.floor(Math.random() * Number.MAX_SAFE_INTEGER)
}

export function formatSeconds(value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—'
  const minutes = Math.floor(value / 60)
  const seconds = Math.floor(value % 60)
  return `${minutes}:${String(seconds).padStart(2, '0')}`
}

function readMissingComponents(details?: Record<string, unknown>): string[] | undefined {
  if (!details) return undefined
  const missing = details.missing ?? details.missing_components
  if (Array.isArray(missing)) return missing.map(String)
  return undefined
}

function readAction(details?: Record<string, unknown>): string | undefined {
  if (!details) return undefined
  const action = details.action
  return typeof action === 'string' ? action : undefined
}

export function getFriendlyError(error: unknown): FriendlyError {
  if (error instanceof ApiRequestError) {
    const details = error.payload?.details
    const code = error.payload?.code
    return {
      message: error.message,
      code,
      details,
      action: readAction(details),
      missingComponents: readMissingComponents(details),
    }
  }
  if (error instanceof Error) return { message: error.message }
  if (typeof error === 'string') return { message: error }
  return { message: 'Something went wrong. Check the backend logs and try again.' }
}

export function friendlyErrorMessage(error: unknown): string {
  return getFriendlyError(error).message
}
