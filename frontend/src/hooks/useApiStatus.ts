import { useEffect, useState } from 'react'
import { checkHealth } from '@/services/api'

export type ApiStatus = 'warming' | 'ready' | 'offline'

const MAX_ATTEMPTS = 4
const RETRY_DELAY_MS = 3000

/**
 * Pings GET /health as soon as the page opens. On Modal the GPU container scales to zero, so this
 * wakes it up (about 11 s) while the user is still choosing a photo.
 */
export function useApiStatus(): ApiStatus {
  const [status, setStatus] = useState<ApiStatus>('warming')

  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined

    const attempt = async (n: number) => {
      try {
        const health = await checkHealth(controller.signal)
        setStatus(health.models_loaded ? 'ready' : 'warming')
        if (!health.models_loaded) timer = window.setTimeout(() => attempt(n), RETRY_DELAY_MS)
      } catch {
        if (controller.signal.aborted) return
        if (n >= MAX_ATTEMPTS) {
          setStatus('offline')
          return
        }
        timer = window.setTimeout(() => attempt(n + 1), RETRY_DELAY_MS)
      }
    }
    attempt(1)

    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [])

  return status
}
