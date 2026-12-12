import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { FormEvent } from 'react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { HelpPopover, closeAllHelpPopovers } from './HelpPopover'

describe('HelpPopover', () => {
  it('opens and closes on click', async () => {
    const user = userEvent.setup()
    render(<HelpPopover label="Duration">Requested max duration.</HelpPopover>)
    const trigger = screen.getByRole('button', { name: 'Durationの説明' })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    await user.click(trigger)
    expect(trigger).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('Requested max duration.')).toBeVisible()
    await user.click(trigger)
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText('Requested max duration.')).not.toBeInTheDocument()
  })

  it('supports Enter and Space, Escape, and focus return', async () => {
    const user = userEvent.setup()
    render(<HelpPopover label="Seed">Keep the seed.</HelpPopover>)
    const trigger = screen.getByRole('button', { name: 'Seedの説明' })
    trigger.focus()
    fireEvent.keyDown(trigger, { key: 'Enter' })
    expect(screen.getByText('Keep the seed.')).toBeVisible()
    fireEvent.keyDown(document, { key: 'Escape' })
    await waitFor(() => expect(trigger).toHaveFocus())
    fireEvent.keyDown(trigger, { key: ' ' })
    expect(screen.getByText('Keep the seed.')).toBeVisible()
  })

  it('closes on outside click and restores focus', async () => {
    const user = userEvent.setup()
    render(<div><button type="button">Outside</button><HelpPopover label="Project">Persist runs.</HelpPopover></div>)
    const trigger = screen.getByRole('button', { name: 'Projectの説明' })
    await user.click(trigger)
    await user.click(screen.getByRole('button', { name: 'Outside' }))
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(screen.queryByText('Persist runs.')).not.toBeInTheDocument()
  })

  it('does not submit a parent form or bubble row clicks', async () => {
    const user = userEvent.setup()
    const onSubmit = vi.fn((event: FormEvent<HTMLFormElement>) => event.preventDefault())
    const onRowClick = vi.fn()
    render(
      <form onSubmit={onSubmit}>
        <div role="button" tabIndex={0} onClick={onRowClick} onKeyDown={() => undefined}>
          <HelpPopover label="Memory mode">Unload to change.</HelpPopover>
        </div>
        <button type="submit">Save</button>
      </form>,
    )
    await user.click(screen.getByRole('button', { name: 'Memory modeの説明' }))
    expect(onSubmit).not.toHaveBeenCalled()
    expect(onRowClick).not.toHaveBeenCalled()
  })

  it('keeps only one popover open at a time', async () => {
    const user = userEvent.setup()
    render(
      <>
        <HelpPopover label="A">Help A</HelpPopover>
        <HelpPopover label="B">Help B</HelpPopover>
      </>,
    )
    await user.click(screen.getByRole('button', { name: 'Aの説明' }))
    expect(screen.getByText('Help A')).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Bの説明' }))
    expect(screen.queryByText('Help A')).not.toBeInTheDocument()
    expect(screen.getByText('Help B')).toBeVisible()
  })

  it('closes all via closeAllHelpPopovers', async () => {
    const user = userEvent.setup()
    render(<HelpPopover label="Caption">Sketch presets.</HelpPopover>)
    await user.click(screen.getByRole('button', { name: 'Captionの説明' }))
    closeAllHelpPopovers()
    await waitFor(() => expect(screen.queryByText('Sketch presets.')).not.toBeInTheDocument())
  })

  it('dialog mode moves focus to close and traps Tab', async () => {
    const mq = {
      matches: true,
      media: '(max-width: 480px)',
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }
    vi.stubGlobal('matchMedia', vi.fn(() => mq))
    const user = userEvent.setup()
    render(<HelpPopover label="Mobile help">Dialog body.</HelpPopover>)
    const trigger = screen.getByRole('button', { name: 'Mobile helpの説明' })
    await user.click(trigger)
    const close = screen.getByRole('button', { name: '閉じる' })
    const dialog = screen.getByRole('dialog')
    expect(dialog).toHaveAttribute('aria-modal', 'true')
    await waitFor(() => expect(close).toHaveFocus())
    await user.tab()
    expect(close).toHaveFocus()
    await user.keyboard('{Escape}')
    await waitFor(() => expect(trigger).toHaveFocus())
    vi.unstubAllGlobals()
  })

  it('clicking help beside a details summary does not toggle details', async () => {
    const user = userEvent.setup()
    render(
      <div>
        <details>
          <summary>Section title</summary>
          <p>Inside details</p>
        </details>
        <HelpPopover label="Aside help">Help copy.</HelpPopover>
      </div>,
    )
    expect(screen.queryByText('Inside details')).not.toBeVisible()
    await user.click(screen.getByText('Section title'))
    expect(screen.getByText('Inside details')).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Aside helpの説明' }))
    expect(screen.getByText('Inside details')).toBeVisible()
    expect(screen.getByText('Help copy.')).toBeVisible()
  })
})
