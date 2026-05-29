// lib/hf-client.ts — server API route-аар дамжуулж дуудна (CORS-оос зайлсхийх)

export async function analyzeFramesWithModel(
  base64Frames: string[],
  videoName: string
): Promise<string> {
  const res = await fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ frames: base64Frames, videoName }),
  });

  const data = await res.json();

  if (!res.ok || data.error) {
    throw new Error(data.error || `Server алдаа: ${res.status}`);
  }

  return data.text;
}
