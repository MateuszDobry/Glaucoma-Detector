import { useEffect, useState } from 'react'
import { CircleCheck, Info, OctagonAlert, RotateCcw, TriangleAlert, X } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'
import type { AnalysisResponse, DiagnosisLabel, ImageMime, Stage2Probabilities, XaiMethod } from '@/types/api'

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
    summary: 'The screening model flagged glaucoma; the grading committee classified it as Early.',
    icon: TriangleAlert,
    tone: 'border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300',
    bar: 'bg-amber-500',
  },
  advanced_glaucoma: {
    title: 'Advanced glaucoma',
    summary: 'The screening model flagged glaucoma; the grading committee classified it as Advanced.',
    icon: OctagonAlert,
    tone: 'border-red-500/40 bg-red-500/10 text-red-800 dark:text-red-300',
    bar: 'bg-red-500',
  },
}

const XAI_METHODS: { key: XaiMethod; title: string; description: string }[] = [
  { key: 'gradcam', title: 'A. Grad-CAM', description: 'Classic map: average gradient of each feature channel.' },
  { key: 'gradcam_pp', title: 'B. Grad-CAM++', description: 'Higher-order gradients; better at several separate regions.' },
  { key: 'eigencam', title: 'C. Eigen-CAM', description: 'Main component of the features (SVD); independent of gradients.' },
  { key: 'input_grad', title: 'D. Input × Gradient', description: 'Pixel-level sensitivity, e.g. vessel and cup edges.' },
]

const pct = (value: number) => `${(value * 100).toFixed(1)}%`
const dataUrl = (base64: string, mime: ImageMime) => `data:${mime};base64,${base64}`

interface GalleryItem {
  title: string
  description: string
  src: string
}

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

function CommitteeCard({ stage2, label }: { stage2: Stage2Probabilities; label: DiagnosisLabel }) {
  const advanced = stage2.advanced >= stage2.threshold
  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle>Stage 2 · Grading committee</CardTitle>
        <CardDescription>Weighted vote of 3 models for Advanced</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div>
          <div className="mb-1 flex items-baseline justify-between text-sm">
            <span className="font-semibold">Soft vote: {advanced ? 'Advanced' : 'Early'}</span>
            <span className="tabular-nums text-muted-foreground">{pct(stage2.advanced)}</span>
          </div>
          <div className="relative h-2 w-full rounded-full bg-muted" role="meter" aria-label="Weighted probability of Advanced" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(stage2.advanced * 100)}>
            <div className={cn('h-full rounded-full', advanced ? 'bg-red-500' : 'bg-amber-500')} style={{ width: `${Math.max(stage2.advanced * 100, 0.5)}%` }} />
            <div className="absolute -top-1 h-4 w-0.5 bg-foreground" style={{ left: `${stage2.threshold * 100}%` }} title={`Threshold ${pct(stage2.threshold)}`} />
          </div>
          <p className="mt-1 text-xs text-muted-foreground">Advanced from {pct(stage2.threshold)} (marker)</p>
        </div>
        <ul className="flex flex-col gap-2 border-t pt-2">
          {stage2.members.map((m) => (
            <li key={m.name} className="text-sm">
              <div className="flex items-baseline justify-between gap-2">
                <span>
                  {m.display_name} <span className="text-xs text-muted-foreground">w = {m.weight.toFixed(2)}</span>
                </span>
                <span className="tabular-nums text-muted-foreground">{pct(m.advanced)}</span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-muted">
                <div className="h-full rounded-full bg-muted-foreground/60" style={{ width: `${Math.max(m.advanced * 100, 0.5)}%` }} />
              </div>
            </li>
          ))}
        </ul>
        {label === 'normal' && <p className="text-xs text-muted-foreground">Not used for the verdict, because the screening stage predicted Normal.</p>}
      </CardContent>
    </Card>
  )
}

function ImageCard({ title, description, src, onOpen }: GalleryItem & { onOpen: () => void }) {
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

function Gallery({ items, columns, onOpen }: { items: GalleryItem[]; columns: string; onOpen: (item: GalleryItem) => void }) {
  return (
    <div className={cn('grid grid-cols-2 gap-4', columns)}>
      {items.map((item) => (
        <ImageCard key={item.title} {...item} onOpen={() => onOpen(item)} />
      ))}
    </div>
  )
}

function Lightbox({ image, onClose }: { image: GalleryItem; onClose: () => void }) {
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
  const [zoomed, setZoomed] = useState<GalleryItem | null>(null)
  const verdict = VERDICTS[result.label]
  const VerdictIcon = verdict.icon
  const { stage1, stage2 } = result.probabilities
  const glaucoma = result.label !== 'normal'
  const images = result.images
  const targetName = result.xai_target === 'advanced' ? 'Advanced' : 'Early'

  const pipeline: GalleryItem[] = images
    ? [
        {
          title: '1. Fundus photo with ROI',
          description: result.roi_box ? 'The green box marks the optic disc region found by YOLO.' : 'No ROI was found; the whole image was analyzed.',
          src: dataUrl(images.original, images.formats.original),
        },
        { title: '2. Blood vessels', description: 'U-Net on the whole photo (green channel + CLAHE).', src: dataUrl(images.vessels, images.formats.vessels) },
        { title: '3. Optic disc and cup', description: `Disc in green, cup in blue (UNet++). vCDR = ${result.vcdr.toFixed(3)}.`, src: dataUrl(images.disc_cup, images.formats.disc_cup) },
        { title: '4. Committee Grad-CAM++', description: 'Fused heat map of the 3 grading models, projected onto the whole photo.', src: dataUrl(images.gradcam, images.formats.gradcam) },
      ]
    : []

  const methods: GalleryItem[] = images
    ? XAI_METHODS.map((m) => ({ title: m.title, description: m.description, src: dataUrl(images.xai[m.key], images.formats.xai) }))
    : []

  const committee: GalleryItem[] = images
    ? stage2.members
        .filter((m) => images.committee[m.name])
        .map((m) => ({
          title: m.display_name,
          description: `Weight ${m.weight.toFixed(2)} · votes ${pct(m.advanced)} Advanced`,
          src: dataUrl(images.committee[m.name], images.formats.committee),
        }))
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
            <CardDescription>Normal vs. glaucoma (EfficientNet-B0)</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <ProbabilityBar label="Normal" value={stage1.normal} highlight={!glaucoma} barClass="bg-emerald-500" />
            <ProbabilityBar label="Glaucoma" value={stage1.glaucoma} highlight={glaucoma} barClass="bg-red-500" />
          </CardContent>
        </Card>

        <CommitteeCard stage2={stage2} label={result.label} />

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

      {images && (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Diagnostic pipeline</CardTitle>
              <CardDescription>What each model produced. Click an image to enlarge it.</CardDescription>
            </CardHeader>
            <CardContent>
              <Gallery items={pipeline} columns="lg:grid-cols-4" onOpen={setZoomed} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Explainability: 4 heat-map methods</CardTitle>
              <CardDescription>
                Maps of the 3 grading models fused with their voting weights, shown on the optic disc region. They explain the class {targetName}.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              {!glaucoma && (
                <p className="rounded-lg bg-muted p-3 text-sm text-muted-foreground">
                  The result is Normal, so these maps show where the grading committee looked when scoring the Early class. They do not explain the screening decision.
                </p>
              )}
              <Gallery items={methods} columns="lg:grid-cols-4" onOpen={setZoomed} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Committee attention (Grad-CAM++)</CardTitle>
              <CardDescription>Where each grading model looked, side by side.</CardDescription>
            </CardHeader>
            <CardContent>
              <Gallery items={committee} columns="lg:grid-cols-3" onOpen={setZoomed} />
            </CardContent>
          </Card>
        </>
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
                The first model separates normal eyes from glaucoma. Three different models (Swin-Tiny, ConvNeXt-Tiny and EfficientNet-B0) then vote on the stage; their weighted vote
                must reach the threshold to grade the eye as advanced. The percentages are the models' confidence, not a probability of disease.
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
              <dt className="font-medium">Heat maps</dt>
              <dd className="text-muted-foreground">
                Four methods highlight the regions that influenced the grading models. Agreement between methods and models makes a region more trustworthy, but a highlighted area is not
                proof of disease.
              </dd>
            </div>
            <div>
              <dt className="font-medium">Segmentations</dt>
              <dd className="text-muted-foreground">
                Vessels, optic disc and cup are predicted automatically and can be imprecise on low-quality or atypical images. They are also used as inputs of all classifiers.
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
