export type FloatingPosition = { top: number; left: number }

const MARGIN = 8
const GAP = 6

/** Viewport-fixed placement for a popover anchored to a trigger (aligns panel right edge to trigger). */
export function computeFloatingPosition(
  trigger: DOMRect,
  panelWidth: number,
  panelHeight: number,
  viewportWidth: number,
  viewportHeight: number,
): FloatingPosition {
  const maxW = Math.max(0, viewportWidth - MARGIN * 2)
  const maxH = Math.max(0, viewportHeight - MARGIN * 2)
  const width = Math.min(panelWidth, maxW)
  const height = Math.min(panelHeight, maxH)

  let top = trigger.bottom + GAP
  let left = trigger.right - width

  if (top + height > viewportHeight - MARGIN) {
    const above = trigger.top - GAP - height
    if (above >= MARGIN) top = above
    else top = Math.max(MARGIN, viewportHeight - MARGIN - height)
  }

  left = Math.max(MARGIN, Math.min(left, viewportWidth - MARGIN - width))
  top = Math.max(MARGIN, Math.min(top, viewportHeight - MARGIN - height))

  return { top, left }
}
