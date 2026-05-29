// lib/frame-extractor.ts
// Client-side video frame extraction using HTML5 Canvas

export interface ExtractedFrame {
  base64: string; // JPEG base64 without data: prefix
  timestamp: number; // seconds
  index: number;
}

export interface ExtractionConfig {
  frameCount?: number;    // How many frames to extract (default: 8)
  quality?: number;       // JPEG quality 0-1 (default: 0.7)
  maxWidth?: number;      // Max frame width (default: 640)
  maxHeight?: number;     // Max frame height (default: 480)
  skipStart?: number;     // Skip first N seconds (default: 0)
  skipEnd?: number;       // Skip last N seconds (default: 0)
}

export async function extractFramesFromVideo(
  videoFile: File,
  config: ExtractionConfig = {}
): Promise<ExtractedFrame[]> {
  const {
    frameCount = 8,
    quality = 0.7,
    maxWidth = 640,
    maxHeight = 480,
    skipStart = 0,
    skipEnd = 0,
  } = config;

  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');

    if (!ctx) {
      reject(new Error('Canvas 2D context not available'));
      return;
    }

    const objectUrl = URL.createObjectURL(videoFile);
    video.src = objectUrl;
    video.muted = true;
    video.playsInline = true;

    const cleanup = () => URL.revokeObjectURL(objectUrl);

    video.addEventListener('error', () => {
      cleanup();
      reject(new Error(`Video load error: ${video.error?.message || 'Unknown error'}`));
    });

    video.addEventListener('loadedmetadata', async () => {
      try {
        const duration = video.duration;
        if (isNaN(duration) || duration === 0) {
          throw new Error('Invalid video duration');
        }

        // Calculate effective range
        const effectiveStart = skipStart;
        const effectiveEnd = Math.max(duration - skipEnd, effectiveStart + 1);
        const effectiveDuration = effectiveEnd - effectiveStart;

        // Calculate canvas dimensions maintaining aspect ratio
        const videoAspect = video.videoWidth / video.videoHeight;
        let canvasWidth = Math.min(video.videoWidth, maxWidth);
        let canvasHeight = Math.round(canvasWidth / videoAspect);

        if (canvasHeight > maxHeight) {
          canvasHeight = maxHeight;
          canvasWidth = Math.round(canvasHeight * videoAspect);
        }

        canvas.width = canvasWidth;
        canvas.height = canvasHeight;

        const frames: ExtractedFrame[] = [];
        const actualFrameCount = Math.min(frameCount, Math.floor(effectiveDuration));

        // Generate timestamps (evenly distributed, avoiding exact boundaries)
        const timestamps = Array.from({ length: actualFrameCount }, (_, i) => {
          const progress = actualFrameCount === 1 ? 0.5 : i / (actualFrameCount - 1);
          return effectiveStart + progress * effectiveDuration * 0.95 + effectiveDuration * 0.025;
        });

        for (let i = 0; i < timestamps.length; i++) {
          const timestamp = timestamps[i];
          await seekToTime(video, timestamp);

          // Draw frame
          ctx.drawImage(video, 0, 0, canvasWidth, canvasHeight);

          // Convert to base64 JPEG
          const dataUrl = canvas.toDataURL('image/jpeg', quality);
          const base64 = dataUrl.split(',')[1];

          frames.push({
            base64,
            timestamp,
            index: i,
          });
        }

        cleanup();
        resolve(frames);
      } catch (err) {
        cleanup();
        reject(err);
      }
    });

    video.load();
  });
}

function seekToTime(video: HTMLVideoElement, time: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => {
      resolve(); // Don't reject on timeout, just use current frame
    }, 3000);

    const onSeeked = () => {
      clearTimeout(timeout);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
      resolve();
    };

    const onError = () => {
      clearTimeout(timeout);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
      reject(new Error(`Seek error at time ${time}`));
    };

    video.addEventListener('seeked', onSeeked);
    video.addEventListener('error', onError);
    video.currentTime = time;
  });
}

export async function getVideoDuration(file: File): Promise<number> {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    const url = URL.createObjectURL(file);
    video.src = url;
    video.muted = true;

    video.addEventListener('loadedmetadata', () => {
      URL.revokeObjectURL(url);
      resolve(video.duration);
    });

    video.addEventListener('error', () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not load video metadata'));
    });

    video.load();
  });
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}