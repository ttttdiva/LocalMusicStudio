import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AudioPlayer } from '../components/AudioPlayer'

describe('AudioPlayer playback state', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('keeps Play state when native playback rejects', async () => {
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockRejectedValue(new Error('decode failed'))
    render(<AudioPlayer src="/audio/song.wav" />)
    const play = screen.getByRole('button', { name: 'Play' })
    fireEvent.click(play)
    expect(await screen.findByRole('alert')).toHaveTextContent('Audio playback failed')
    expect(screen.getByRole('button', { name: 'Play' })).toBeInTheDocument()
  })

  it('keeps native duration and playback when only the history metadata changes', async () => {
    const { container, rerender } = render(<AudioPlayer src="/same.wav" />)
    const audio = container.querySelector('audio')!
    Object.defineProperty(audio, 'duration', { value: 3 })
    fireEvent.loadedMetadata(audio)
    fireEvent.play(audio)
    audio.currentTime = 2
    fireEvent.timeUpdate(audio)
    rerender(<AudioPlayer src="/same.wav" metadata={{ actual_duration: 4 }} />)
    expect(screen.getByRole('button', { name: 'Pause' })).toBeInTheDocument()
    expect(screen.getByLabelText('Seek audio')).toHaveAttribute('max', '3')
    expect(screen.getByLabelText('Seek audio')).toHaveValue('2')
    rerender(<AudioPlayer src="/next.wav" />)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Play' })).toBeInTheDocument())
    expect(screen.getByLabelText('Seek audio')).toBeDisabled()
  })
})
