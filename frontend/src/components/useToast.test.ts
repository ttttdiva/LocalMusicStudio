import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useToast } from './useToast'

describe('toast feedback lifetime', () => {
  afterEach(() => vi.useRealTimers())
  it('gives every new notice a full lifetime even when the text repeats', () => {
    vi.useFakeTimers()
    const { result, unmount } = renderHook(() => useToast())
    act(() => result.current.showToast('Saved', 'success'))
    const first = result.current.toast?.sequence
    act(() => vi.advanceTimersByTime(5000))
    act(() => result.current.showToast('Saved', 'success'))
    expect(result.current.toast?.sequence).not.toBe(first)
    act(() => vi.advanceTimersByTime(200))
    expect(result.current.toast?.message).toBe('Saved')
    act(() => vi.advanceTimersByTime(5000))
    expect(result.current.toast).toBeNull()
    act(() => result.current.showToast('Failed', 'error'))
    unmount()
    expect(vi.getTimerCount()).toBe(0)
  })
})
