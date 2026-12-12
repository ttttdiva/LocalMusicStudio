import { useState } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'
import { PianoRoll } from './PianoRoll'
import type { Melody } from './compositionApi'
afterEach(cleanup)
function Harness() {
  const [melody,setMelody]=useState<Melody>({bpm:120,notes:[]})
  return <><PianoRoll melody={melody} onChange={setMelody}/><output data-testid="notes">{JSON.stringify(melody.notes)}</output></>
}
it('adds, changes pitch/time/duration and deletes the persisted melody data',()=>{
  render(<Harness/>);fireEvent.click(screen.getByRole('button',{name:'末尾にノートを追加'}))
  fireEvent.change(screen.getByLabelText('ノート音高'),{target:{value:'64'}})
  fireEvent.change(screen.getByLabelText('ノート開始'),{target:{value:'2'}})
  fireEvent.change(screen.getByLabelText('ノート長さ'),{target:{value:'1.5'}})
  expect(JSON.parse(screen.getByTestId('notes').textContent!)[0]).toMatchObject({pitch:64,start:2,duration:1.5})
  fireEvent.click(screen.getByRole('button',{name:'選択ノートを削除'}))
  expect(screen.getByTestId('notes')).toHaveTextContent('[]')
})
it('rejects overlapping edits instead of silently discarding notes in generation',()=>{
  render(<Harness/>);fireEvent.click(screen.getByRole('button',{name:'末尾にノートを追加'}));fireEvent.click(screen.getByRole('button',{name:'末尾にノートを追加'}))
  fireEvent.change(screen.getByLabelText('ノート開始'),{target:{value:'.5'}})
  expect(screen.getByRole('alert')).toHaveTextContent('音符は重ねられません')
  expect(JSON.parse(screen.getByTestId('notes').textContent!)[1].start).toBe(1)
})
