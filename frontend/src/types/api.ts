// Mirrors backend/app/schemas/analysis.py

export type DiagnosisLabel = 'normal' | 'early_glaucoma' | 'advanced_glaucoma'

export interface Stage1Probabilities {
  normal: number
  glaucoma: number
}

export interface Stage2Probabilities {
  early: number
  advanced: number
}

export interface Probabilities {
  stage1: Stage1Probabilities
  /** null when stage 1 predicted Normal (grading is skipped) */
  stage2: Stage2Probabilities | null
}

export interface RoiBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

/** Base64-encoded PNGs (no data: prefix). */
export interface ResultImages {
  original: string
  roi: string
  vessels: string
  disc_cup: string
  gradcam: string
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
