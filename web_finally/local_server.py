"""
Mac дээр нэг удаа ажиллуул — вэб app-г test хийх бүрд дахин ажиллуулах шаардлагагүй.

Суулгах (нэг удаа):
  pip install mlx-vlm fastapi uvicorn pillow

Ажиллуулах:
  python local_server.py

.env.local-д:
  ANALYZE_API_URL=http://localhost:8765
"""

import base64, io, tempfile, os, sys
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import uvicorn

SYSTEM_PROMPT = """Та Монгол цагдаагийн хэлтсийн видео мөрдөн шалгах хэрэгслийн мэргэшсэн AI юм.
Тандалтын видеоны хүрээнүүдийг дүн шинжилгээ хийж, нарийвчлан албан ёсны монгол хэлний цагдаагийн тайлан бичих үүрэгтэй.
ЧУХАЛ ДҮРМҮҮД:
1. Зөвхөн харагдаж байгаа зүйлийг тайлбарла.
2. Хувь хүнийг нэрээр нь тодорхойлж болохгүй.
3. Хуулийн шийдвэр гаргаж болохгүй.
4. Харагдахгүй бол "Тодорхой харагдахгүй" гэж бич.
5. Тайлан заавал монгол хэлээр байна."""

MODEL_PATH = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"

print(f"Загвар ачаалж байна: {MODEL_PATH}")
print("(Эхний удаа ~4GB татна, дараа нь cache-аас ачаална)\n")

try:
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    model, processor = load(MODEL_PATH)
    config = load_config(MODEL_PATH)
    print("✓ Загвар бэлэн! http://localhost:8765 дээр хүлээж байна\n")
except ImportError:
    print("mlx-vlm суулгаагүй байна.")
    print("Суулгахын тулд: pip install mlx-vlm")
    sys.exit(1)

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

class Req(BaseModel):
    frames: List[str]
    videoName: str

@app.post("/analyze")
async def analyze(req: Req):
    temp_paths = []
    try:
        for b64 in req.frames[:4]:
            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            img.save(tmp.name, quality=85)
            temp_paths.append(tmp.name)

        prompt_text = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Тандалтын камерын бичлэг: \"{req.videoName}\"\n"
            f"Дээрх {len(temp_paths)} дүрс нь видеоны гол хүрээнүүд юм.\n"
            "Цагдаагийн албан ёсны тайлан монгол хэлээр бичнэ үү."
        )

        formatted = apply_chat_template(
            processor, config, prompt_text, num_images=len(temp_paths)
        )

        output = generate(
            model, processor,
            image=temp_paths if len(temp_paths) > 1 else temp_paths[0],
            prompt=formatted,
            max_tokens=1500,
            temperature=0.1,
            verbose=False,
        )
        return {"text": output}
    finally:
        for p in temp_paths:
            try: os.unlink(p)
            except: pass

@app.get("/health")
async def health():
    return {"ok": True}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)
