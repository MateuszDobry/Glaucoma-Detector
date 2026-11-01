// Mirrors backend/app/schemas/analysis.py

export type DiagnosisLabel = 'normal' | 'early_glaucoma' | 'advanced_glaucoma'

export interface Stage1Probabilities {
  normal: number
  glaucoma: number
}

export interface CommitteeVote {
  name: string // swin_tiny | convnext_tiny | efficientnet_b0
  display_name: string
  /** soft-voting weight */
  weight: number
  /** P(Advanced) of this model */
  advanced: number
}

export interface Stage2Probabilities {
  early: number
  /** weighted soft-voting P(Advanced) of the committee */
  advanced: number
  /** advanced >= threshold -> Advanced (when stage 1 = Glaucoma) */
  threshold: number
  members: CommitteeVote[]
}

export interface Probabilities {
  stage1: Stage1Probabilities
  /** always computed; decides only when stage 1 predicts glaucoma */
  stage2: Stage2Probabilities
}

export interface RoiBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

export type ImageMime = 'image/jpeg' | 'image/png'

export type XaiMethod = 'gradcam' | 'gradcam_pp' | 'eigencam' | 'input_grad'

/** Base64-encoded images (no data: prefix); MIME types are in `formats`. */
export interface ResultImages {
  formats: {
    original: ImageMime
    roi: ImageMime
    vessels: ImageMime
    disc_cup: ImageMime
    gradcam: ImageMime
    xai: ImageMime
    committee: ImageMime
  }
  /** uploaded photo with the ROI box */
  original: string
  roi: string
  /** vessel mask of the full photo */
  vessels: string
  disc_cup: string
  /** committee Grad-CAM++ projected onto the full photo */
  gradcam: string
  /** committee-fused maps on the ROI */
  xai: Record<XaiMethod, string>
  /** Grad-CAM++ of every committee member on the ROI, keyed by member name */
  committee: Record<string, string>
}

export interface AnalysisInfo {
  processing_time_ms: number
  image_width: number
  image_height: number
  roi_detected: boolean
  device: string
}

export interface AnalysisResponse {
  label: DiagnosisLabel
  verdict: string
  vcdr: number
  probabilities: Probabilities
  /** stage-2 class explained by the heat maps (Early also for a Normal result) */
  xai_target: 'early' | 'advanced'
  roi_box: RoiBox | null
  images: ResultImages | null
  analysis: AnalysisInfo
  disclaimer: string
}

export interface HealthResponse {
  status: 'ok'
  models_loaded: boolean
  device: string
}
