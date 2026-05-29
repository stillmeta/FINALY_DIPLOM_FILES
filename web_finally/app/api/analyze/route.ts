import { NextRequest, NextResponse } from 'next/server';

// Colab дээр colab_server.py ажиллуулсны дараа гарч ирэх ngrok URL
// .env.local-д: ANALYZE_API_URL=https://xxxx-xx-xx.ngrok-free.app
const API_URL = process.env.ANALYZE_API_URL || '';

export async function POST(req: NextRequest) {
  try {
    const { frames, videoName } = await req.json();

    if (!API_URL) {
      return NextResponse.json(
        { error: 'ANALYZE_API_URL тохируулагдаагүй.\n.env.local-д Colab-ийн ngrok URL-г нэмнэ үү.\nЖишээ: ANALYZE_API_URL=https://xxxx.ngrok-free.app' },
        { status: 500 }
      );
    }
    if (!frames?.length) {
      return NextResponse.json({ error: 'Хүрээ илгээгдээгүй' }, { status: 400 });
    }

    // 4 frame хангалттай — inference 2× хурдна
    const maxFrames = Math.min(frames.length, 4);
    const step = Math.max(1, Math.floor(frames.length / maxFrames));
    const selected: string[] = Array.from(
      { length: maxFrames },
      (_, i) => frames[Math.min(i * step, frames.length - 1)]
    );

    const res = await fetch(`${API_URL}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frames: selected, videoName }),
    });

    if (!res.ok) {
      const err = await res.text();
      throw new Error(`Colab сервер алдаа ${res.status}: ${err.slice(0, 300)}`);
    }

    const text = await res.text();
    if (!text) throw new Error('Загвараас хоосон хариу ирлээ');

    return NextResponse.json({ text });
  } catch (err: any) {
    return NextResponse.json({ error: err.message }, { status: 500 });
  }
}
