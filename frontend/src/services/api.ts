import type { AnalysisResponse, HealthResponse } from '@/types/api'

export const API_URL = (import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000').replace(/\/+$/, '')

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png']
const ANALYZE_TIMEOUT_MS = 180_000

export class ApiError extends Error {
  readonly status: number | null

  constructor(message: string, status: number | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

const STATUS_MESSAGES: Record<number, string> = {
  400: 'The file is empty or corrupted. Please try another image.',
  413: 'The file is larger than 10 MB. Please upload a smaller image.',
  415: 'Unsupported file type. Please upload a JPG or PNG image.',
  422: 'This image size is not supported. Use an image between 64 and 8000 px per side and at most 40 megapixels.',
  500: 'The analysis failed on the server. Please try a different image.',
  503: 'The analysis server is still starting up. Please try again in a moment.',
  504: 'The analysis took too long. Please try again.',
}

/** Returns an error message if the file can be rejected without calling the API. */
export function validateFile(file: File): string | null {
  const extensionOk = /\.(jpe?g|png)$/i.test(file.name)
  if (!ACCEPTED_TYPES.includes(file.type) && !extensionOk) {
    return STATUS_MESSAGES[415]
  }
  if (file.size === 0) return STATUS_MESSAGES[400]
  if (file.size > MAX_UPLOAD_BYTES) return STATUS_MESSAGES[413]
  return null
}

export async function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_URL}/health`, { signal })
  if (!response.ok) throw new ApiError('Health check failed', response.status)
  return (await response.json()) as HealthResponse
}

export async function analyzeImage(file: File, signal?: AbortSignal): Promise<AnalysisResponse> {
  const body = new FormData()
  body.append('file', file)

  const timeout = AbortSignal.timeout(ANALYZE_TIMEOUT_MS)
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout

  let response: Response
  try {
    response = await fetch(`${API_URL}/analyze`, { method: 'POST', body, signal: combined })
  } catch (error) {
    if (signal?.aborted) throw error // cancelled by the user - not an error to display
    if (timeout.aborted) throw new ApiError(STATUS_MESSAGES[504], 504)
    throw new ApiError("Can't reach the analysis server. Check your connection and try again.")
  }

  if (!response.ok) {
    throw new ApiError(STATUS_MESSAGES[response.status] ?? `Unexpected server error (${response.status}).`, response.status)
  }
  return (await response.json()) as AnalysisResponse
}
