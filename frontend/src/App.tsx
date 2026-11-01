import { useCallback, useEffect, useRef, useState } from 'react'
import { ErrorView } from '@/components/ErrorView'
import { Header } from '@/components/Header'
import { LoadingView } from '@/components/LoadingView'
import { ResultsView } from '@/components/ResultsView'
import { UploadCard } from '@/components/UploadCard'
import { useApiStatus } from '@/hooks/useApiStatus'
import { useTheme } from '@/hooks/useTheme'
import { analyzeImage, ApiError, validateFile } from '@/services/api'
import type { AnalysisResponse } from '@/types/api'

type Phase =
  | { kind: 'idle' }
  | { kind: 'selected' }
  | { kind: 'analyzing' }
  | { kind: 'done'; result: AnalysisResponse }
  | { kind: 'error'; message: string; retryable: boolean }

export default function App() {
  const { theme, cycle } = useTheme()
  const apiStatus = useApiStatus()

  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' })
  const abortRef = useRef<AbortController | null>(null)

  // Object URLs must be released, otherwise every selected photo stays in memory.
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const clear = useCallback(() => {
    abortRef.current?.abort()
    setFile(null)
    setPreviewUrl(null)
    setPhase({ kind: 'idle' })
  }, [])

  const select = useCallback((picked: File) => {
    const problem = validateFile(picked)
    if (problem) {
      setFile(null)
      setPreviewUrl(null)
      setPhase({ kind: 'error', message: problem, retryable: false })
      return
    }
    setFile(picked)
    setPreviewUrl(URL.createObjectURL(picked))
    setPhase({ kind: 'selected' })
  }, [])

  const analyze = useCallback(async () => {
    if (!file) return
    const controller = new AbortController()
    abortRef.current = controller
    setPhase({ kind: 'analyzing' })
    try {
      const result = await analyzeImage(file, controller.signal)
      setPhase({ kind: 'done', result })
    } catch (error) {
      if (controller.signal.aborted) return // cancelled by the user
      const message = error instanceof ApiError ? error.message : 'Something went wrong. Please try again.'
      const retryable = !(error instanceof ApiError) || error.status === null || error.status >= 500
      setPhase({ kind: 'error', message, retryable })
    }
  }, [file])

  const cancel = useCallback(() => {
    abortRef.current?.abort()
    setPhase({ kind: 'selected' })
  }, [])

  return (
    <div className="min-h-screen bg-background text-foreground">
      <Header status={apiStatus} theme={theme} onToggleTheme={cycle} />

      <main className="mx-auto flex max-w-5xl flex-col gap-4 px-4 py-6">
        {phase.kind === 'idle' && (
          <div>
            <h2 className="text-2xl font-semibold tracking-tight">Check a fundus photo for signs of glaucoma</h2>
            <p className="mt-1 text-muted-foreground">
              Upload a retinal (fundus) photo. Seven AI models segment the vessels, locate the optic disc, segment the disc and cup, screen for glaucoma, grade its stage by a vote of three models, and show what influenced the decision.
            </p>
          </div>
        )}

        {phase.kind === 'error' && (
          <ErrorView message={phase.message} canRetry={phase.retryable && file !== null} onRetry={analyze} onReset={clear} />
        )}

        {phase.kind === 'analyzing' && <LoadingView previewUrl={previewUrl} onCancel={cancel} />}

        {phase.kind === 'done' && <ResultsView result={phase.result} onReset={clear} />}

        {(phase.kind === 'idle' || phase.kind === 'selected' || phase.kind === 'error') && (
          <UploadCard file={file} previewUrl={previewUrl} onSelect={select} onClear={clear} onAnalyze={analyze} />
        )}

        {phase.kind === 'idle' && (
          <p className="text-xs text-muted-foreground">
            Experimental research demo, not a medical device. Images are processed in memory to produce the result and are not stored.
          </p>
        )}
      </main>
    </div>
  )
}
