// lib/report-parser.ts
// Parses raw Mongolian police report text into structured IncidentReport

import { IncidentReport, ViolenceLabel, ConfidenceLevel } from './types';

const SECTION_HEADERS = {
  label: 'ШОШГО',
  confidence: 'ИТГЭЛЦЭЛ',
  subjects: 'АЖИГЛАСАН СУБЪЕКТҮҮД',
  actions: 'АЖИГЛАСАН ҮЙЛДЛҮҮД',
  sequence: 'ҮЙЛ ЯВДЛЫН ЯВЦ',
  evidence: 'НОТЛОХ БАРИМТ',
  summary: 'ТОВЧ ДҮГНЭЛТ',
  recommendations: 'ЗӨВЛӨМЖ',
} as const;

const VIOLENCE_LABELS = ['ХҮЧИРХИЙЛЭЛ', 'ХҮЧИРХИЙЛЭЛГҮЙ'] as const;
const CONFIDENCE_LEVELS = ['ӨНДӨР', 'ДУНД', 'БАГ'] as const;

const NOT_VISIBLE = 'Тодорхой харагдахгүй';

function extractSection(text: string, header: string, nextHeaders: string[]): string {
  // Build a regex that matches "HEADER: content" up to the next header
  const escapedHeader = header.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

  // Build negative lookahead from next headers
  const nextEscaped = nextHeaders.map(h => h.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));

  const pattern = new RegExp(
    `${escapedHeader}\\s*:?\\s*([\\s\\S]*?)(?=(?:${nextEscaped.join('|')})\\s*:|$)`,
    'i'
  );

  const match = text.match(pattern);
  if (!match) return NOT_VISIBLE;

  const content = match[1].trim();
  return content || NOT_VISIBLE;
}

function parseViolenceLabel(text: string): ViolenceLabel {
  // Look for label section content
  const section = extractSection(text, SECTION_HEADERS.label, [SECTION_HEADERS.confidence]);

  for (const label of VIOLENCE_LABELS) {
    if (section.includes(label) || text.includes(label)) {
      return label as ViolenceLabel;
    }
  }

  // Fallback: check entire text
  if (text.includes('ХҮЧИРХИЙЛЭЛГҮЙ')) return 'ХҮЧИРХИЙЛЭЛГҮЙ';
  if (text.includes('ХҮЧИРХИЙЛЭЛ')) return 'ХҮЧИРХИЙЛЭЛ';

  return 'ХҮЧИРХИЙЛЭЛГҮЙ'; // Default safe
}

function parseConfidenceLevel(text: string): ConfidenceLevel {
  const section = extractSection(text, SECTION_HEADERS.confidence, [SECTION_HEADERS.subjects]);

  for (const level of CONFIDENCE_LEVELS) {
    if (section.includes(level)) return level as ConfidenceLevel;
  }

  // Check common patterns
  if (section.includes('өндөр') || section.includes('high')) return 'ӨНДӨР';
  if (section.includes('дунд') || section.includes('medium') || section.includes('mid')) return 'ДУНД';
  if (section.includes('баг') || section.includes('low')) return 'БАГ';

  return 'ДУНД'; // Default medium
}

export function parseReport(
  rawText: string,
  frameCount: number,
  videoDuration?: number
): IncidentReport {
  // Normalize text: remove extra whitespace, normalize colons
  const normalized = rawText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .trim();

  // All header keys in order for lookahead
  const allHeaders = Object.values(SECTION_HEADERS);

  const label = parseViolenceLabel(normalized);
  const confidence = parseConfidenceLevel(normalized);

  // Extract each narrative section
  const getSection = (header: string, idx: number) => {
    const nextHeaders = allHeaders.slice(idx + 1);
    return extractSection(normalized, header, nextHeaders);
  };

  const headerValues = Object.values(SECTION_HEADERS);

  const subjects = getSection(SECTION_HEADERS.subjects, 2);
  const actions = getSection(SECTION_HEADERS.actions, 3);
  const sequence = getSection(SECTION_HEADERS.sequence, 4);
  const evidence = getSection(SECTION_HEADERS.evidence, 5);
  const summary = getSection(SECTION_HEADERS.summary, 6);
  const recommendations = getSection(SECTION_HEADERS.recommendations, 7);

  return {
    label,
    confidence,
    subjects,
    actions,
    sequence,
    evidence,
    summary,
    recommendations,
    rawText: normalized,
    processedAt: new Date().toISOString(),
    frameCount,
    videoDuration,
  };
}

export function validateReport(report: IncidentReport): string[] {
  const issues: string[] = [];

  if (!VIOLENCE_LABELS.includes(report.label)) {
    issues.push(`Invalid label: ${report.label}`);
  }

  if (!CONFIDENCE_LEVELS.includes(report.confidence)) {
    issues.push(`Invalid confidence: ${report.confidence}`);
  }

  const sections = ['subjects', 'actions', 'sequence', 'evidence', 'summary', 'recommendations'] as const;
  for (const section of sections) {
    if (!report[section] || report[section].trim() === '') {
      issues.push(`Empty section: ${section}`);
    }
  }

  return issues;
}

export function getConfidencePercent(level: ConfidenceLevel): number {
  switch (level) {
    case 'ӨНДӨР': return 87;
    case 'ДУНД': return 62;
    case 'БАГ': return 38;
    default: return 50;
  }
}

export function getLabelColor(label: ViolenceLabel): 'danger' | 'safe' {
  return label === 'ХҮЧИРХИЙЛЭЛ' ? 'danger' : 'safe';
}

export function getConfidenceColor(level: ConfidenceLevel): string {
  switch (level) {
    case 'ӨНДӨР': return '#00ff88';
    case 'ДУНД': return '#ffb800';
    case 'БАГ': return '#ff2d55';
    default: return '#ffb800';
  }
}