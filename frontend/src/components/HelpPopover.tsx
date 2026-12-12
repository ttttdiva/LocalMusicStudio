import { CircleHelp } from 'lucide-react'
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode, type SyntheticEvent } from 'react'
import { createPortal } from 'react-dom'
import { computeFloatingPosition } from './helpPopoverPosition'
import './helpPopover.css'

let openPopoverId: string | null = null
const subscribers = new Set<(id: string | null) => void>()

function notifyOpenId(id: string | null) {
  openPopoverId = id
  subscribers.forEach((listener) => listener(openPopoverId))
}

/** Close every open help popover (e.g. on primary route change). */
export function closeAllHelpPopovers() {
  notifyOpenId(null)
}

function focusableElements(root: HTMLElement): HTMLElement[] {
  return Array.from(root.querySelectorAll<HTMLElement>(
    'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
  ))
}

export function HelpPopover({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  const reactId = useId()
  const instanceId = reactId.replace(/:/g, '')
  const popoverId = `${instanceId}-help-panel`
  const buttonRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const closeButtonRef = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const [dialogMode, setDialogMode] = useState(false)

  useEffect(() => {
    const sync = (current: string | null) => setOpen(current === instanceId)
    subscribers.add(sync)
    return () => {
      subscribers.delete(sync)
      if (openPopoverId === instanceId) openPopoverId = null
    }
  }, [instanceId])

  useEffect(() => {
    const mq = window.matchMedia('(max-width: 480px)')
    const update = () => setDialogMode(mq.matches)
    update()
    mq.addEventListener('change', update)
    return () => mq.removeEventListener('change', update)
  }, [])

  const close = useCallback(() => {
    notifyOpenId(null)
    window.setTimeout(() => {
      const button = buttonRef.current
      if (!button || !button.isConnected || openPopoverId !== null) return
      button.focus()
    }, 0)
  }, [])

  const toggle = useCallback((event?: SyntheticEvent) => {
    event?.stopPropagation()
    event?.preventDefault()
    if (openPopoverId === instanceId) close()
    else notifyOpenId(instanceId)
  }, [close, instanceId])

  useEffect(() => {
    if (!open || !dialogMode) return
    queueMicrotask(() => closeButtonRef.current?.focus())
  }, [open, dialogMode])

  useLayoutEffect(() => {
    if (!open || dialogMode) return
    const trigger = buttonRef.current
    const panel = panelRef.current
    if (!trigger || !panel) return

    const apply = () => {
      const rect = trigger.getBoundingClientRect()
      const { top, left } = computeFloatingPosition(
        rect,
        panel.offsetWidth,
        panel.offsetHeight,
        window.innerWidth,
        window.innerHeight,
      )
      panel.style.top = `${top}px`
      panel.style.left = `${left}px`
    }

    apply()
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(apply) : null
    observer?.observe(panel)
    window.addEventListener('resize', apply)
    window.addEventListener('scroll', apply, true)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', apply)
      window.removeEventListener('scroll', apply, true)
    }
  }, [open, dialogMode, children])

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        close()
        return
      }
      if (dialogMode && panelRef.current) {
        if (event.key === 'Tab') {
          const items = focusableElements(panelRef.current)
          if (!items.length) return
          const first = items[0]
          const last = items[items.length - 1]
          const active = document.activeElement as HTMLElement | null
          if (event.shiftKey && active === first) {
            event.preventDefault()
            last.focus()
          } else if (!event.shiftKey && active === last) {
            event.preventDefault()
            first.focus()
          }
          return
        }
        if (!panelRef.current.contains(event.target as Node)) {
          event.preventDefault()
          event.stopPropagation()
        }
        return
      }
      const target = event.target as Node
      if (panelRef.current?.contains(target) || buttonRef.current?.contains(target)) return
      event.preventDefault()
      event.stopPropagation()
    }
    document.addEventListener('keydown', onKeyDown, true)
    return () => document.removeEventListener('keydown', onKeyDown, true)
  }, [close, dialogMode, open])

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node
      if (buttonRef.current?.contains(target)) return
      if (panelRef.current?.contains(target)) return
      close()
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [close, open])

  useEffect(() => {
    if (!open) return
    const nav = document.querySelector('.main-nav')
    const onNav = () => close()
    nav?.addEventListener('click', onNav)
    return () => nav?.removeEventListener('click', onNav)
  }, [close, open])

  const ariaLabel = `${label}の説明`

  const panel = open ? (
    dialogMode ? (
      <div className="help-popover-backdrop" role="presentation" onPointerDown={(event) => { if (event.target === event.currentTarget) close() }}>
        <div
          ref={panelRef}
          id={popoverId}
          className="help-popover-panel help-popover-panel--dialog"
          role="dialog"
          aria-modal="true"
          aria-labelledby={`${popoverId}-title`}
          onPointerDown={(event) => event.stopPropagation()}
        >
          <div className="help-popover-dialog-header">
            <strong id={`${popoverId}-title`}>{label}</strong>
            <button ref={closeButtonRef} type="button" className="help-popover-close" onClick={close}>閉じる</button>
          </div>
          <div className="help-popover-body">{children}</div>
        </div>
      </div>
    ) : (
      <div ref={panelRef} id={popoverId} className="help-popover-panel help-popover-panel--floating" role="region" aria-label={ariaLabel}>
        <div className="help-popover-body">{children}</div>
      </div>
    )
  ) : null

  return (
    <span
      className={`help-popover-root${className ? ` ${className}` : ''}`}
      onClick={(event) => event.stopPropagation()}
      onPointerDown={(event) => event.stopPropagation()}
    >
      <button
        ref={buttonRef}
        type="button"
        className="help-popover-trigger"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-controls={popoverId}
        onClick={toggle}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault()
            event.stopPropagation()
            toggle(event)
          }
        }}
      >
        <CircleHelp size={16} strokeWidth={2} aria-hidden="true" />
      </button>
      {panel && createPortal(panel, document.body)}
    </span>
  )
}
