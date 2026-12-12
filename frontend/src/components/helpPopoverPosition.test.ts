import { describe, expect, it } from 'vitest'
import { computeFloatingPosition } from './helpPopoverPosition'

describe('computeFloatingPosition', () => {
  it('opens below and aligns to the trigger right edge', () => {
    const pos = computeFloatingPosition(
      new DOMRect(200, 40, 24, 24),
      200,
      120,
      1280,
      900,
    )
    expect(pos.left).toBe(200 + 24 - 200)
    expect(pos.top).toBe(40 + 24 + 6)
  })

  it('flips above when there is not enough space below', () => {
    const pos = computeFloatingPosition(
      new DOMRect(100, 820, 24, 24),
      200,
      120,
      1280,
      900,
    )
    expect(pos.top).toBeLessThan(820)
    expect(pos.top).toBeGreaterThanOrEqual(8)
  })

  it('clamps horizontally near the right viewport edge', () => {
    const pos = computeFloatingPosition(
      new DOMRect(1260, 100, 24, 24),
      220,
      80,
      1280,
      900,
    )
    expect(pos.left + 220).toBeLessThanOrEqual(1280 - 8)
    expect(pos.left).toBeGreaterThanOrEqual(8)
  })
})
