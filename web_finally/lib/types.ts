// lib/types.ts

export type ViolenceLabel = 'ХҮЧИРХИЙЛЭЛ' | 'ХҮЧИРХИЙЛЭЛГҮЙ';
export type ConfidenceLevel = 'ӨНДӨР' | 'ДУНД' | 'БАГ';

export interface IncidentReport {
  label: ViolenceLabel;
  confidence: ConfidenceLevel;
  subjects: string;       // АЖИГЛАСАН СУБЪЕКТҮҮД
  actions: string;        // АЖИГЛАСАН ҮЙЛДЛҮҮД
  sequence: string;       // ҮЙЛ ЯВДЛЫН ЯВЦ
  evidence: string;       // НОТЛОХ БАРИМТ
  summary: string;        // ТОВЧ ДҮГНЭЛТ
  recommendations: string; // ЗӨВЛӨМЖ
  rawText: string;
  processedAt: string;
  frameCount: number;
  videoDuration?: number;
}

export interface AnalysisRequest {
  frames: string[]; // base64 encoded JPEG frames
  videoName: string;
  frameCount: number;
}

export interface AnalysisResponse {
  success: boolean;
  report?: IncidentReport;
  error?: string;
  processingTimeMs?: number;
}

export interface UploadedVideo {
  file: File;
  url: string;
  name: string;
  size: number;
  duration?: number;
}

export type ProcessingStage =
  | 'idle'
  | 'uploading'
  | 'extracting_frames'
  | 'analyzing'
  | 'parsing'
  | 'complete'
  | 'error';

export interface ProcessingState {
  stage: ProcessingStage;
  progress: number;
  message: string;
  error?: string;
}

export const SECTION_LABELS: Record<keyof Omit<IncidentReport, 'rawText' | 'processedAt' | 'frameCount' | 'videoDuration' | 'label' | 'confidence'>, { mn: string; en: string; icon: string }> = {
  subjects: { mn: 'АЖИГЛАСАН СУБЪЕКТҮҮД', en: 'Observed Subjects', icon: '👤' },
  actions: { mn: 'АЖИГЛАСАН ҮЙЛДЛҮҮД', en: 'Observed Actions', icon: '⚡' },
  sequence: { mn: 'ҮЙЛ ЯВДЛЫН ЯВЦ', en: 'Event Sequence', icon: '🎞' },
  evidence: { mn: 'НОТЛОХ БАРИМТ', en: 'Evidence', icon: '🔍' },
  summary: { mn: 'ТОВЧ ДҮГНЭЛТ', en: 'Summary', icon: '📋' },
  recommendations: { mn: 'ЗӨВЛӨМЖ', en: 'Recommendations', icon: '📌' },
};