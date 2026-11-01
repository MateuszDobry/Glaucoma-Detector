import { useEffect, useState } from 'react'
import { LoaderCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'

const STEPS = [
  'Segmenting blood vessels on the whole photo',
  'Locating the optic disc',
  'Segmenting optic disc and cup',
  'Screening and grading (committee of 3 models)',
  'Generating 4 heat-map explanations',
]

export function LoadingView({ previewUrl, onCancel }: { previewUrl: string | null; onCancel: () => void }) {
  const [seconds, setSeconds] = useState(0)

  useEffect(() => {
    const timer = window.setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => window.clearInterval(timer)
  }, [])

  return (
    <Card>
      <CardContent className="flex flex-col items-center gap-5 py-6 text-center sm:flex-row sm:text-left">
        {previewUrl && (
          <img src={previewUrl} alt="" className="h-40 w-40 shrink-0 rounded-lg bg-black object-contain opacity-70 ring-1 ring-foreground/10" />
        )}
        <div className="flex flex-1 flex-col gap-3" role="status" aria-live="polite">
          <div className="flex items-center justify-center gap-2 sm:justify-start">
            <LoaderCircle className="size-5 animate-spin" />
            <span className="text-base font-medium">Analyzing image… {seconds}s</span>
          </div>
          <ul className="space-y-1 text-sm text-muted-foreground">
            {STEPS.map((step) => (
              <li key={step}>• {step}</li>
            ))}
          </ul>
          {seconds >= 6 && (
            <p className="text-sm text-muted-foreground">
              The GPU server was idle and is starting up. The first analysis after a pause can take about 15 seconds; the next ones take a
              second or two.
            </p>
          )}
          <div className="flex justify-center sm:justify-start">
            <Button variant="outline" size="sm" onClick={onCancel}>
              Cancel
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
