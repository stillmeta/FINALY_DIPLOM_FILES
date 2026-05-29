'use client';

import { useState, useCallback, useEffect } from 'react';
import { useDropzone } from 'react-dropzone';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { extractFramesFromVideo, formatFileSize, formatDuration, getVideoDuration } from '../lib/frame-extractor';
import { analyzeFramesWithModel } from '../lib/hf-client';
import { parseReport, getConfidencePercent, getConfidenceColor } from '../lib/reports-parser';
import { cleanReportText } from '../lib/text-cleaner';
import type { IncidentReport, ProcessingState, UploadedVideo } from '../lib/types';

const STEPS = [
  { progress: 10,  label: 'ХҮРЭЭ ЗАДЛАЛТ' },
  { progress: 40,  label: 'AI ШИНЖИЛГЭЭ'  },
  { progress: 85,  label: 'ТАЙЛАН'        },
  { progress: 100, label: 'ДУУСАВ'        },
];

function LiveClock() {
  const [t, setT] = useState('');
  useEffect(() => {
    const fmt = () => setT(new Date().toLocaleTimeString('mn-MN', { hour12: false }));
    fmt();
    const id = setInterval(fmt, 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'rgba(0,212,255,0.55)', letterSpacing: '0.1em' }}>
      {t}
    </span>
  );
}

async function downloadPdf(report: IncidentReport, videoName: string) {
  const html2pdf = (await import('html2pdf.js')).default;
  const isViolence = report.label === 'ХҮЧИРХИЙЛЭЛ';

  const body = report.rawText
    .replace(/#{1,4}\s+(.+)/g, (_: string, t: string) => `<h3 style="font-size:13px;font-weight:700;margin:16px 0 5px;color:#222;text-transform:uppercase;letter-spacing:1px">${t}</h3>`)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/^- (.+)$/gm, '<li style="margin:3px 0;padding-left:4px">$1</li>')
    .replace(/(<li[^>]*>.*<\/li>\n?)+/g, (m: string) => `<ul style="padding-left:18px;margin:6px 0">${m}</ul>`)
    .replace(/\n{2,}/g, '</p><p style="margin:6px 0">')
    .replace(/\n/g, '<br>');

  const el = document.createElement('div');
  el.style.cssText = 'padding:40px 48px;font-family:Arial,sans-serif;color:#111;background:#fff;max-width:780px;font-size:13px;line-height:1.8';
  el.innerHTML = `
    <div style="border-bottom:2px solid #111;padding-bottom:14px;margin-bottom:22px">
      <div style="font-size:9px;letter-spacing:3px;color:#777;margin-bottom:6px;text-transform:uppercase">Монгол Улсын Цагдаагийн Байгууллага</div>
      <div style="font-size:20px;font-weight:800;letter-spacing:1px;margin-bottom:6px">ТАНДАЛТЫН ВИДЕО ШИНЖИЛГЭЭНИЙ ТАЙЛАН</div>
      <div style="font-size:11px;color:#555">
        Файл: <strong>${videoName}</strong> &nbsp;·&nbsp;
        Огноо: ${new Date(report.processedAt).toLocaleString('mn-MN')} &nbsp;·&nbsp;
        ${report.frameCount} хүрээ шинжлэгдсэн
      </div>
    </div>
    <div style="display:flex;gap:20px;margin-bottom:24px;padding:14px 18px;border:2px solid ${isViolence ? '#cc0000' : '#006600'};border-radius:6px;background:${isViolence ? '#fff5f5' : '#f5fff8'}">
      <div>
        <div style="font-size:9px;letter-spacing:2px;color:#888;margin-bottom:4px;text-transform:uppercase">Дүгнэлт</div>
        <div style="font-size:17px;font-weight:800;color:${isViolence ? '#cc0000' : '#006600'}">${isViolence ? 'ХҮЧИРХИЙЛЭЛ ИЛЭРЛЭЭ' : 'ХҮЧИРХИЙЛЭЛ ИЛЭРСЭНГҮЙ'}</div>
      </div>
      <div style="border-left:1px solid #ddd;padding-left:20px">
        <div style="font-size:9px;letter-spacing:2px;color:#888;margin-bottom:4px;text-transform:uppercase">Итгэлцэл</div>
        <div style="font-size:17px;font-weight:800;color:#333">${report.confidence} — ${getConfidencePercent(report.confidence)}%</div>
      </div>
    </div>
    <div style="font-size:13px;line-height:1.85;color:#222">${body}</div>
    <div style="margin-top:36px;padding-top:12px;border-top:1px solid #ddd;font-size:9px;color:#aaa;text-align:center;letter-spacing:1px">
      ЭНЭХҮҮ ТАЙЛАН НЬ АВТОМАТ AI ШИНЖИЛГЭЭНИЙ ҮР ДҮН БА ЭЦСИЙН ХУУЛИЙН ШИЙДВЭР БИШ БОЛНО
    </div>
  `;

  document.body.appendChild(el);
  await html2pdf().set({
    margin: 0,
    filename: `tailan_${new Date().toISOString().slice(0, 10)}.pdf`,
    image: { type: 'jpeg', quality: 0.98 },
    html2canvas: { scale: 2, useCORS: true },
    jsPDF: { unit: 'mm', format: 'a4', orientation: 'portrait' },
  }).from(el).save();
  document.body.removeChild(el);
}

export default function Home() {
  const [video, setVideo]           = useState<UploadedVideo | null>(null);
  const [processing, setProcessing] = useState<ProcessingState>({ stage: 'idle', progress: 0, message: '' });
  const [report, setReport]         = useState<IncidentReport | null>(null);
  const [pdfLoading, setPdfLoading] = useState(false);

  const onDrop = useCallback(async (files: File[]) => {
    const file = files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    let duration: number | undefined;
    try { duration = await getVideoDuration(file); } catch {}
    setVideo({ file, url, name: file.name, size: file.size, duration });
    setReport(null);
    setProcessing({ stage: 'idle', progress: 0, message: '' });
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'video/*': ['.mp4', '.avi', '.mov', '.mkv', '.webm'] },
    maxFiles: 1,
  });

  const handleAnalyze = async () => {
    if (!video) return;
    try {
      setProcessing({ stage: 'extracting_frames', progress: 10,  message: 'Видео хүрээ задлаж байна...' });
      const frames = await extractFramesFromVideo(video.file, { frameCount: 4, quality: 0.4, maxWidth: 320, maxHeight: 240 });

      setProcessing({ stage: 'analyzing',         progress: 40,  message: 'AI загвар шинжилж байна...' });
      const rawText = cleanReportText(await analyzeFramesWithModel(frames.map(f => f.base64), video.name));

      setProcessing({ stage: 'parsing',            progress: 85,  message: 'Тайлан боловсруулж байна...' });
      const parsed = parseReport(rawText, frames.length, video.duration);

      setProcessing({ stage: 'complete',           progress: 100, message: 'Дүн шинжилгээ дууслаа' });
      setReport(parsed);
    } catch (err: any) {
      setProcessing({ stage: 'error', progress: 0, message: err.message || 'Алдаа гарлаа' });
    }
  };

  const handleDownloadPdf = async () => {
    if (!report || !video) return;
    setPdfLoading(true);
    try { await downloadPdf(report, video.name); }
    finally { setPdfLoading(false); }
  };

  const isProcessing = ['uploading', 'extracting_frames', 'analyzing', 'parsing'].includes(processing.stage);
  const isViolence   = report?.label === 'ХҮЧИРХИЙЛЭЛ';

  return (
    <div className="min-h-screen bg-grid" style={{ background: 'var(--c-bg)', fontFamily: 'var(--font-mono)' }}>

      {/* ── HEADER ── */}
      <header style={{
        position: 'sticky', top: 0, zIndex: 50,
        borderBottom: '1px solid rgba(255,255,255,0.05)',
        background: 'rgba(5,5,10,0.88)',
        backdropFilter: 'blur(12px)',
        padding: '12px 24px',
      }}>
        <div style={{ maxWidth: 900, margin: '0 auto', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <div className="rec-dot" />
              <span style={{ fontSize: 11, letterSpacing: '0.18em', color: 'var(--c-red)', fontWeight: 600 }}>REC</span>
            </div>
            <div style={{ width: 1, height: 14, background: 'rgba(255,255,255,0.08)' }} />
            <span style={{ fontSize: 11, letterSpacing: '0.22em', color: 'rgba(255,255,255,0.25)' }}>
              CCTV — ХҮЧИРХИЙЛЭЛ ИЛРҮҮЛЭХ СИСТЕМ
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <LiveClock />
            <div style={{ width: 1, height: 14, background: 'rgba(255,255,255,0.08)' }} />
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--c-green)', boxShadow: '0 0 6px var(--c-green)', animation: 'pulseDot 2s ease-in-out infinite' }} />
              <span style={{ fontSize: 10, letterSpacing: '0.2em', color: 'rgba(0,255,136,0.6)' }}>LIVE</span>
            </div>
          </div>
        </div>
      </header>

      {/* ── MAIN ── */}
      <main style={{ maxWidth: 900, margin: '0 auto', padding: '48px 24px 80px', display: 'flex', flexDirection: 'column', gap: 36 }}>

        {/* Title */}
        <div>
          <div style={{ fontSize: 10, letterSpacing: '0.4em', color: 'rgba(0,212,255,0.35)', marginBottom: 10, textTransform: 'uppercase' }}>
            МНБ — Мөрдөн шалгах хэрэгсэл / v2.0
          </div>
          <h1
            className="glitch tglow-cyan"
            data-text="ВИДЕО ДҮН ШИНЖИЛГЭЭ"
            style={{
              fontFamily: 'var(--font-display)',
              fontSize: 'clamp(2rem, 5vw, 3.2rem)',
              letterSpacing: '0.06em', fontWeight: 600,
              color: '#fff', lineHeight: 1, textTransform: 'uppercase',
            }}
          >
            ВИДЕО ДҮН ШИНЖИЛГЭЭ
          </h1>
          <div className="h-line" style={{ marginTop: 18 }} />
        </div>

        {/* Upload zone */}
        <div
          {...getRootProps()}
          className={`bracketed upload-zone${isDragActive ? ' drag-active' : ''}`}
          style={{ borderRadius: 10, padding: '52px 32px', textAlign: 'center', cursor: 'pointer' }}
        >
          <input {...getInputProps()} />
          {video ? (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}>
              <div style={{
                width: 48, height: 48, borderRadius: 8,
                border: '1px solid rgba(0,212,255,0.3)', background: 'rgba(0,212,255,0.06)',
                display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: 4,
              }}>
                <div style={{ width: 14, height: 10, borderRadius: 2, background: 'rgba(0,212,255,0.6)' }} />
                <div style={{ width: 0, height: 0, marginLeft: 3, borderTop: '5px solid transparent', borderBottom: '5px solid transparent', borderLeft: '8px solid rgba(0,212,255,0.6)' }} />
              </div>
              <span style={{ fontSize: 13, color: 'var(--c-cyan)', letterSpacing: '0.05em' }}>{video.name}</span>
              <span style={{ fontSize: 11, color: 'rgba(255,255,255,0.25)' }}>
                {formatFileSize(video.size)}{video.duration ? ' / ' + formatDuration(video.duration) : ''}
              </span>
              <span style={{ fontSize: 10, color: 'rgba(0,212,255,0.3)', letterSpacing: '0.15em', marginTop: 4 }}>
                — ӨӨР ФАЙЛ СОЛИХЫГ ХҮСВЭЛ ДАРНА УУ —
              </span>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14 }}>
              <div style={{
                width: 56, height: 56, borderRadius: '50%',
                border: '1px solid rgba(0,212,255,0.2)', background: 'rgba(0,212,255,0.04)',
                display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: 2,
              }} className="glow-cyan">
                <div style={{ width: 18, height: 13, borderRadius: 3, border: '1.5px solid rgba(0,212,255,0.5)' }} />
              </div>
              <div>
                <div style={{ fontSize: 13, color: 'rgba(255,255,255,0.5)', marginBottom: 6 }}>Видео файл чирж оруулах эсвэл дарж сонгох</div>
                <div style={{ fontSize: 10, color: 'rgba(255,255,255,0.18)', letterSpacing: '0.25em' }}>MP4 · AVI · MOV · MKV · WEBM</div>
              </div>
            </div>
          )}
        </div>

        {/* Analyze button */}
        <button
          onClick={handleAnalyze}
          disabled={!video || isProcessing}
          style={{
            width: '100%', padding: '16px 24px', borderRadius: 8,
            border: `1px solid ${(!video || isProcessing) ? 'rgba(0,212,255,0.1)' : 'rgba(0,212,255,0.45)'}`,
            background: (!video || isProcessing) ? 'rgba(0,212,255,0.03)' : 'rgba(0,212,255,0.08)',
            color: (!video || isProcessing) ? 'rgba(0,212,255,0.25)' : 'var(--c-cyan)',
            fontFamily: 'var(--font-mono)', fontSize: 13, letterSpacing: '0.35em', textTransform: 'uppercase',
            cursor: (!video || isProcessing) ? 'not-allowed' : 'pointer', transition: 'all 0.25s',
            display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10,
            boxShadow: (!video || isProcessing) ? 'none' : '0 0 24px rgba(0,212,255,0.08)',
          }}
        >
          {isProcessing ? (
            <>
              <div style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--c-cyan)', boxShadow: '0 0 6px var(--c-cyan)', animation: 'pulseDot 0.8s ease-in-out infinite' }} />
              ШИНЖИЛЖ БАЙНА...
            </>
          ) : 'ШИНЖЛЭХ'}
        </button>

        {/* Progress */}
        {isProcessing && (
          <div className="bracketed scan-line" style={{ borderRadius: 10, padding: '20px 24px', background: 'rgba(0,212,255,0.02)', border: '1px solid rgba(0,212,255,0.12)', display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 11, color: 'rgba(0,212,255,0.6)', letterSpacing: '0.1em' }}>{processing.message}</span>
              <span style={{ fontSize: 12, color: 'var(--c-cyan)' }}>{processing.progress}%</span>
            </div>
            <div style={{ height: 2, borderRadius: 2, background: 'rgba(0,212,255,0.08)', overflow: 'hidden' }}>
              <div className="progress-fill" style={{ height: '100%', borderRadius: 2, transition: 'width 0.6s ease', width: processing.progress + '%' }} />
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              {STEPS.map(step => (
                <div key={step.progress} style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div style={{ height: 2, borderRadius: 2, background: processing.progress >= step.progress ? 'rgba(0,212,255,0.7)' : 'rgba(0,212,255,0.08)', transition: 'background 0.4s', boxShadow: processing.progress >= step.progress ? '0 0 6px rgba(0,212,255,0.4)' : 'none' }} />
                  <span style={{ fontSize: 8, letterSpacing: '0.15em', color: processing.progress >= step.progress ? 'rgba(0,212,255,0.5)' : 'rgba(255,255,255,0.12)', transition: 'color 0.4s' }}>{step.label}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Error */}
        {processing.stage === 'error' && (
          <div className="glow-red" style={{ borderRadius: 8, padding: '16px 20px', background: 'rgba(255,45,85,0.06)', border: '1px solid rgba(255,45,85,0.3)', fontSize: 12, color: 'var(--c-red)', display: 'flex', alignItems: 'flex-start', gap: 10, lineHeight: 1.6 }}>
            <span style={{ fontWeight: 700, flexShrink: 0 }}>ERR</span>
            <span style={{ opacity: 0.85 }}>{processing.message}</span>
          </div>
        )}

        {/* ── REPORT ── */}
        {report && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>

            {/* Status banner */}
            <div
              className={isViolence ? 'glow-red' : 'glow-green'}
              style={{
                borderRadius: 10, padding: '22px 26px',
                background: isViolence ? 'rgba(255,45,85,0.05)' : 'rgba(0,255,136,0.04)',
                border: `1px solid ${isViolence ? 'rgba(255,45,85,0.35)' : 'rgba(0,255,136,0.28)'}`,
                display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 16,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 20 }}>
                <div className={isViolence ? 'badge-threat' : 'badge-clear'} style={{ padding: '10px 22px', borderRadius: 6, fontFamily: 'var(--font-mono)', fontSize: 13, letterSpacing: '0.2em', fontWeight: 700 }}>
                  {isViolence ? '■ ХҮЧИРХИЙЛЭЛ' : '■ ХҮЧИРХИЙЛЭЛГҮЙ'}
                </div>
                <div>
                  <div style={{ fontSize: 9, letterSpacing: '0.3em', color: 'rgba(255,255,255,0.2)', marginBottom: 4 }}>ИТГЭЛЦЭЛ</div>
                  <div style={{ fontSize: 14, color: getConfidenceColor(report.confidence) }}>
                    {report.confidence} &mdash; {getConfidencePercent(report.confidence)}%
                  </div>
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: 9, letterSpacing: '0.3em', color: 'rgba(255,255,255,0.2)', marginBottom: 4 }}>ШИНЖИЛСЭН</div>
                  <div style={{ fontSize: 12, color: 'rgba(255,255,255,0.35)' }}>{report.frameCount} хүрээ</div>
                  <div style={{ fontSize: 10, color: 'rgba(0,212,255,0.35)', marginTop: 2 }}>{new Date(report.processedAt).toLocaleString('mn-MN')}</div>
                </div>
                {/* PDF button */}
                <button
                  onClick={handleDownloadPdf}
                  disabled={pdfLoading}
                  style={{
                    padding: '10px 18px', borderRadius: 6, cursor: pdfLoading ? 'wait' : 'pointer',
                    border: '1px solid rgba(0,212,255,0.3)', background: 'rgba(0,212,255,0.07)',
                    color: 'var(--c-cyan)', fontFamily: 'var(--font-mono)', fontSize: 11,
                    letterSpacing: '0.2em', transition: 'all 0.2s', flexShrink: 0,
                    opacity: pdfLoading ? 0.5 : 1,
                  }}
                  onMouseEnter={e => { if (!pdfLoading) (e.currentTarget.style.background = 'rgba(0,212,255,0.14)'); }}
                  onMouseLeave={e => { (e.currentTarget.style.background = 'rgba(0,212,255,0.07)'); }}
                >
                  {pdfLoading ? 'УНШИЖ...' : 'PDF ТАТАХ'}
                </button>
              </div>
            </div>

            {/* Confidence bar */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ fontSize: 9, letterSpacing: '0.3em', color: 'rgba(255,255,255,0.2)' }}>ИТГЭЛЦЛИЙН ТҮВШИН</span>
                <span style={{ fontSize: 10, color: getConfidenceColor(report.confidence) }}>{getConfidencePercent(report.confidence)}%</span>
              </div>
              <div style={{ height: 3, borderRadius: 2, background: 'rgba(255,255,255,0.05)', overflow: 'hidden' }}>
                <div style={{
                  height: '100%', width: getConfidencePercent(report.confidence) + '%', borderRadius: 2,
                  background: `linear-gradient(90deg, ${getConfidenceColor(report.confidence)}, ${getConfidenceColor(report.confidence)}66)`,
                  boxShadow: `0 0 8px ${getConfidenceColor(report.confidence)}88`,
                  transition: 'width 1s ease',
                }} />
              </div>
            </div>

            <div className="h-line" />

            {/* Markdown report */}
            <div
              className="md-report section-card bracketed"
              style={{ borderRadius: 10, padding: '28px 32px' }}
            >
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {report.rawText}
              </ReactMarkdown>
            </div>

          </div>
        )}
      </main>
    </div>
  );
}
