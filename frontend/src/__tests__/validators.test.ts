import { describe, expect, it } from 'vitest'
import { ApiRequestError } from '../api'
import {
  buildEffectiveInstrumentalCaption,
  buildInstrumentalLyrics,
  buildStructuredCaption,
  fixInlineTagAtLine,
  findInlineTagIssues,
  fixInlineTagLine,
  getFriendlyError,
  normalizeDuration,
  validateSeed,
  validateGenerationRequest,
} from '../validators'

describe('lyrics validator', () => {
  it('finds same-line section tags without changing the source', () => {
    const value = '[Verse] Keep me close\n[Chorus]\nOpen skies'
    expect(findInlineTagIssues(value)).toEqual([expect.objectContaining({ line: 1, reason: 'inline-tag' })])
    expect(value).toContain('[Verse] Keep me close')
    expect(fixInlineTagLine('[Verse] Keep me close')).toBe('[Verse]\nKeep me close')
  })

  it('keeps CRLF bytes outside the explicitly fixed line', () => {
    const value = '[Verse] Keep me close\r\n[Chorus]\r\nOpen skies\r\n'
    expect(fixInlineTagAtLine(value, 1)).toBe('[Verse]\r\nKeep me close\r\n[Chorus]\r\nOpen skies\r\n')
    expect(fixInlineTagAtLine(value, 2)).toBe(value)
  })

  it('builds a visible instrumental scaffold', () => {
    expect(buildInstrumentalLyrics()).toContain('[Intro]')
    expect(buildInstrumentalLyrics()).toContain('(instrumental)')
    expect(buildEffectiveInstrumentalCaption('')).toBe('instrumental, no vocals')
    const caption = '  bright piano sketch  '
    expect(buildEffectiveInstrumentalCaption(caption)).toBe(`${caption}\ninstrumental, no vocals`)
    const alreadyTagged = '  instrumental, no vocals  '
    expect(buildEffectiveInstrumentalCaption(alreadyTagged)).toBe(alreadyTagged)
  })
})

describe('request validation', () => {
  it('clamps duration presets and rejects invalid requests', () => {
    expect(normalizeDuration(4)).toBe(10)
    expect(normalizeDuration(301)).toBe(300)
    expect(normalizeDuration(600, 600)).toBe(600)
    expect(validateGenerationRequest({ caption: '', lyrics: '', duration: 60, seed: 7 }, false).valid).toBe(false)
    expect(validateGenerationRequest({ caption: 'A song', lyrics: '[Verse]\nhello', duration: 60, seed: 7 }, false).valid).toBe(true)
    expect(validateSeed(Number.MAX_SAFE_INTEGER)).toBeNull()
    expect(validateSeed(Number.MAX_SAFE_INTEGER + 1)).not.toBeNull()
  })
})

describe('structured errors', () => {
  it('maps ApiRequestError payloads into friendly details', () => {
    const error = new ApiRequestError('Snapshot incomplete', 500, {
      code: 'model_load_failed',
      message: 'Snapshot incomplete',
      details: { missing: ['transformer/weights'], action: 'redownload_model' },
    })
    expect(getFriendlyError(error)).toEqual(expect.objectContaining({
      message: 'Snapshot incomplete',
      code: 'model_load_failed',
      action: 'redownload_model',
      missingComponents: ['transformer/weights'],
    }))
  })
})

describe('structured payload', () => {
  it('keeps the three official headings in the final string', () => {
    const result = buildStructuredCaption({ globalMetadata: 'pop', vocalDetails: 'warm', arrangement: 'intro to chorus' })
    expect(result).toMatch(/Global Metadata[\s\S]+Vocal Details[\s\S]+Arrangement/)
  })
})
