import { useEffect, useState } from 'react'
import { CircleCheck, Info, OctagonAlert, RotateCcw, TriangleAlert, X } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'
import type { AnalysisResponse, DiagnosisLabel } from '@/types/api'

export const DISCLAIMER =
  'Experimental AI research demo. The result is not a medical diagnosis and cannot replace an examination by an eye care professional.'

const VERDICTS: Record<DiagnosisLabel, { title: string; summary: string; icon: typeof CircleCheck; tone: string; bar: string }> = {
  normal: {
    title: 'No glaucoma detected',
    summary: 'The screening model classified this image as Normal.',
    icon: CircleCheck,
    tone: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300',
    bar: 'bg-emerald-500',
  },
  early_glaucoma: {
    title: 'Early glaucoma',
    summary: 'The screening model flagged glaucoma; the grading model classified it as Early.',
    icon: TriangleAlert,
    tone: 'border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300',
    bar: 'bg-amber-500',
  },
  advanced_glaucoma: {
    title: 'Advanced glaucoma',
    summary: 'The screening model flagged glaucoma; the grading model classified it as Advanced.',
    icon: OctagonAlert,
    tone: 'border-red-500/40 bg-red-500/10 text-red-800 dark:text-red-300',
    bar: 'bg-red-500',
  },
}

const pct = (value: number) => `${(value * 100).toFixed(1)}%`
const dataUrl = (base64: string) => `data:image/png;base64,${base64}`

function ProbabilityBar({ label, value, highlight, barClass }: { label: string; value: number; highlight: boolean; barClass: string }) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between text-sm">
        <span className={cn(highlight && 'font-semibold')}>{label}</span>
        <span className="tabular-nums text-muted-foreground">{pct(value)}</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-muted" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)}>
        <div className={cn('h-full rounded-full transition-all', highlight ? barClass : 'bg-muted-foreground/40')} style={{ width: `${Math.max(value * 100, 0.5)}%` }} />
      </div>
    </div>
  )
}

function ImageCard({ title, description, src, onOpen }: { title: string; description: string; src: string; onOpen: () => void }) {
  return (
    <figure className="flex flex-col gap-2">
      <button
        type="button"
        onClick={onOpen}
        className="group overflow-hidden rounded-lg bg-black ring-1 ring-foreground/10 outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
        aria-label={`Enlarge: ${title}`}
      >
        <img src={src} alt={title} className="aspect-square w-full object-contain transition-transform group-hover:scale-[1.02]" />
      </button>
      <figcaption>
        <p className="text-sm font-medium">{title}</p>
        <p className="text-xs text-muted-foreground">{description}</p>
      </figcaption>
    </figure>
  )
}

function Lightbox({ image, onClose }: { image: { src: string; title: string }; onClose: () => void }) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4" role="dialog" aria-modal="true" aria-label={image.title} onClick={onClose}>
      <Button variant="secondary" size="icon" className="absolute top-4 right-4" onClick={onClose} aria-label="Close">
        <X />
      </Button>
      <img src={image.src} alt={image.title} className="max-h-full max-w-full rounded-lg object-contain" onClick={(event) => event.stopPropagation()} />
    </div>
  )
}

export function ResultsView({ result, onReset }: { result: AnalysisResponse; onReset: () => void }) {
  const [zoomed, setZoomed] = useState<{ src: string; title: string } | null>(null)
  const verdict = VERDICTS[result.label]
  const VerdictIcon = verdict.icon
  const { stage1, stage2 } = result.probabilities
  const glaucoma = result.label !== 'normal'
  const images = result.images

  const gallery = images
    ? [
        {
          title: 'Original with detected ROI',
          description: result.roi_box ? 'The red box marks the optic disc region found by YOLO.' : 'No ROI was found; the whole image was analyzed.',
          src: dataUrl(images.original),
        },
        { title: 'Optic disc and cup', description: 'Disc in green, cup in blue (UNet++ segmentation).', src: dataUrl(images.disc_cup) },
        { title: 'Blood vessels', description: 'Vessel mask predicted by a U-Net.', src: dataUrl(images.vessels) },
        { title: 'Grad-CAM', description: 'Warmer colors mark areas that influenced the decision most.', src: dataUrl(images.gradcam) },
      ]
    : []

  return (
    <div className="flex flex-col gap-4">
      <div className={cn('flex items-start gap-3 rounded-xl border p-4', verdict.tone)} role="status">
        <VerdictIcon className="mt-0.5 size-6 shrink-0" />
        <div className="min-w-0 flex-1">
          <p className="text-xs font-medium tracking-wide uppercase opacity-80">Model result</p>
          <h2 className="text-xl font-semibold">{verdict.title}</h2>
          <p className="text-sm opacity-90">{verdict.summary}</p>
        </div>
        <Button variant="outline" size="sm" onClick={onReset} className="shrink-0 text-foreground">
          <RotateCcw /> New analysis
        </Button>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        <Card size="sm">
          <CardHeader>
            <CardTitle>Stage 1 · Screening</CardTitle>
            <CardDescription>Normal vs. glaucoma</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <ProbabilityBar label="Normal" value={stage1.normal} highlight={!glaucoma} barClass="bg-emerald-500" />
            <ProbabilityBar label="Glaucoma" value={stage1.glaucoma} highlight={glaucoma} barClass="bg-red-500" />
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>Stage 2 · Grading</CardTitle>
            <CardDescription>Early vs. advanced</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {stage2 ? (
              <>
                <ProbabilityBar label="Early" value={stage2.early} highlight={result.label === 'early_glaucoma'} barClass="bg-amber-500" />
                <ProbabilityBar label="Advanced" value={stage2.advanced} highlight={result.label === 'advanced_glaucoma'} barClass="bg-red-500" />
              </>
            ) : (
              <p className="text-sm text-muted-foreground">Skipped, because the screening stage predicted Normal.</p>
            )}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardTitle>vCDR</CardTitle>
            <CardDescription>Vertical cup-to-disc ratio</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <p className="text-3xl font-semibold tabular-nums">{result.vcdr.toFixed(3)}</p>
            <div className="h-2 w-full overflow-hidden rounded-full bg-muted" role="meter" aria-label="vCDR" aria-valuemin={0} aria-valuemax={1} aria-valuenow={result.vcdr}>
              <div className={cn('h-full rounded-full', verdict.bar)} style={{ width: `${Math.min(result.vcdr, 1) * 100}%` }} />
            </div>
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>0</span>
              <span>1</span>
            </div>
          </CardContent>
        </Card>
      </div>

      {gallery.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Visual explanation</CardTitle>
            <CardDescription>Click an image to enlarge it.</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
              {gallery.map((item) => (
                <ImageCard key={item.title} {...item} onOpen={() => setZoomed({ src: item.src, title: item.title })} />
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      <Card size="sm">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Info className="size-4" /> How to read this result
          </CardTitle>
        </CardHeader>
        <CardContent>
          <dl className="grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2">
            <div>
              <dt className="font-medium">Screening and grading</dt>
              <dd className="text-muted-foreground">
                Two models work in sequence. The first separates normal eyes from glaucoma; only if it predicts glaucoma does the second grade it as early or advanced. The
                percentages are the models' confidence, not a probability of disease.
              </dd>
            </div>
            <div>
              <dt className="font-medium">vCDR</dt>
              <dd className="text-muted-foreground">
                The height of the optic cup divided by the height of the optic disc. Larger values are generally associated with a higher glaucoma risk, but the ratio depends on the
                size of the disc and is only one of many clinical signs.
              </dd>
            </div>
            <div>
              <dt className="font-medium">Grad-CAM</dt>
              <dd className="text-muted-foreground">
                A heat map of the regions that influenced the deciding classifier. It helps to inspect the model's behavior, but it does not prove that the highlighted area is
                diseased.
              </dd>
            </div>
            <div>
              <dt className="font-medium">Segmentations</dt>
              <dd className="text-muted-foreground">
                Vessels, optic disc and cup are predicted automatically and can be imprecise on low-quality or atypical images. They are also used as inputs of the classifiers.
              </dd>
            </div>
          </dl>
        </CardContent>
      </Card>

      <div className="flex flex-col gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-900 dark:text-amber-200">
        <p className="font-medium">Not a medical diagnosis</p>
        <p>{DISCLAIMER}</p>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <Badge variant="outline">{(result.analysis.processing_time_ms / 1000).toFixed(2)} s processing</Badge>
        <Badge variant="outline">
          {result.analysis.image_width}×{result.analysis.image_height} px
        </Badge>
        <Badge variant="outline">{result.analysis.device.toUpperCase()}</Badge>
        {!result.analysis.roi_detected && <Badge variant="outline">No ROI crop</Badge>}
      </div>

      {zoomed && <Lightbox image={zoomed} onClose={() => setZoomed(null)} />}
    </div>
  )
}
