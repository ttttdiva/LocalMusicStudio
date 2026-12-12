import { useCallback, useEffect, useRef, useState } from 'react'

export type Toast = { tone: 'info' | 'error' | 'success'; message: string; sequence: number }

export function useToast() {
  const [toast, setToast] = useState<Toast | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const sequence = useRef(0)
  const showToast = useCallback((message: string, tone: Toast['tone'] = 'info') => {
    clearTimeout(timer.current)
    setToast({ message, tone, sequence: ++sequence.current })
    timer.current = setTimeout(() => setToast(null), 5200)
  }, [])
  useEffect(() => () => clearTimeout(timer.current), [])
  return { toast, showToast }
}
