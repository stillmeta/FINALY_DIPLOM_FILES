import gc, torch, os
gc.collect()
torch.cuda.empty_cache()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import base64, io, threading, asyncio
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from peft import PeftModel
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
import uvicorn

BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
ADAPTER    = "Erdenebayar0827/fight-video-qlora1"

SYSTEM_PROMPT = """Та хүчирхийллийн шинжилгээний туслах систем юм.
Танд видео кадрууд өгөгдөнө. Та зөвхөн харагдах зүйлд тулгуурлаж,
дараах форматаар хариулна:

ШОШГО: [ХҮЧИРХИЙЛЭЛ / ХҮЧИРХИЙЛЭЛГҮЙ]
ИТГЭЛЦЭЛ: [ӨНДӨР / ДУНД / БАГ]

АЖИГЛАСАН СУБЪЕКТҮҮД:
<Харагдаж буй хүмүүсийн тоо, дүр төрх, байрлал>

АЖИГЛАСАН ҮЙЛДЛҮҮД:
<Шууд ажиглагдсан үйлдлүүд>

ҮЙЛ ЯВДЛЫН ЯВЦ:
<Кадрын дарааллаар үйл явдлын явц>

НОТЛОХ БАРИМТ:
<Дүгнэлтийг дэмжих харагдах нотолгоо>

ТОВЧ ДҮГНЭЛТ:
<1-2 өгүүлбэр, зөвхөн харагдсан зүйлд тулгуурлана>

ЗӨВЛӨМЖ:
<Болгоомжтой дараагийн алхмын санал>

--- ЖИШЭЭ ГАРАЛТ ---

ШОШГО: ХҮЧИРХИЙЛЭЛГҮЙ
ИТГЭЛЦЭЛ: ӨНДӨР

АЖИГЛАСАН СУБЪЕКТҮҮД:
2 хүн харагдаж байна. Нэг нь хар өнгийн куртактай эрэгтэй, нөгөө нь цагаан цамцтай эмэгтэй. Хоёулаа гудамжинд зогсож байна.

АЖИГЛАСАН ҮЙЛДЛҮҮД:
Хоёр хүн хоорондоо ярилцаж байна. Гар хөдөлгөөн ажиглагдаж байгаа боловч хүчирхийллийн шинж тэмдэг байхгүй.

ҮЙЛ ЯВДЛЫН ЯВЦ:
Кадр 1-3: Хоёр хүн ойртож ярилцаж эхэлнэ.
Кадр 4-6: Ярилцлага үргэлжилж, гар хөдөлгөөнтэй харилцана.
Кадр 7-8: Хоёулаа тайван салж явна.

НОТЛОХ БАРИМТ:
Биеийн хүч хэрэглэсэн шинж тэмдэг ажиглагдаагүй. Хоёр хүний хоорондох зай тогтмол, довтолсон эсвэл цохисон хөдөлгөөн байхгүй.

ТОВЧ ДҮГНЭЛТ:
Хоёр хүн гудамжинд тайван ярилцаж байгаа бөгөөд хүчирхийллийн шинж тэмдэг ажиглагдаагүй.

ЗӨВЛӨМЖ:
Нэмэлт арга хэмжээ авах шаардлагагүй. Хэвийн үйл ажиллагаа.

--- ЖИШЭЭ ТӨГСГӨЛ ---

Дээрх жишээний форматыг яг дагаж хариулна уу. Хэсэг бүрийг заавал бөглөнө.

Хориглох зүйл:
- Хүний хэн болохыг баттай тогтоож бичихгүй
- Эцсийн хууль зүйн буруутгал хийхгүй
- Тодорхойгүй бол 'Тодорхой харагдахгүй' гэж тэмдэглэнэ
- Ижил өгүүлбэрийг давтахгүй
- Монгол хэлний зөв дүрмийг баримтлана"""

print("Загвар ачаалж байна...")

compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
)

processor = AutoProcessor.from_pretrained(
    BASE_MODEL, trust_remote_code=True, max_pixels=512 * 28 * 28
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map={"": 0},
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(model, ADAPTER)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.to(compute_dtype)
model.eval()

print("✓ Загвар бэлэн!")

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Req(BaseModel):
    frames: List[str]
    videoName: str


@app.post("/analyze")
async def analyze(req: Req):
    images = [
        Image.open(io.BytesIO(base64.b64decode(f))).convert("RGB")
        for f in req.frames[:8]
    ]
    loop = asyncio.get_running_loop()

    async def generate_stream():
        user_content = [{"type": "image"} for _ in images]
        user_content.append({
            "type": "text",
            "text": "Эдгээр видео кадруудыг шинжилж, хүчирхийллийн тайлан бичнэ үү.",
        })
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=text, images=images,
            return_tensors="pt", max_length=8192, truncation=True,
        ).to("cuda:0")

        streamer = TextIteratorStreamer(
            processor.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            **inputs,
            "max_new_tokens": 4096,
            "do_sample":      False,
            "temperature":    None,
            "top_p":          None,
            "streamer":       streamer,
        }
        token_queue: asyncio.Queue = asyncio.Queue()

        def _generate():
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=compute_dtype):
                    model.generate(**gen_kwargs)

        def _feed():
            for tok in streamer:
                loop.call_soon_threadsafe(token_queue.put_nowait, tok)
            loop.call_soon_threadsafe(token_queue.put_nowait, None)

        threading.Thread(target=_generate, daemon=True).start()
        threading.Thread(target=_feed,     daemon=True).start()

        while True:
            tok = await token_queue.get()
            if tok is None:
                break
            yield tok

    return StreamingResponse(generate_stream(), media_type="text/plain")


@app.get("/health")
async def health():
    mem = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0
    return {
        "status": "ok",
        "gpu_used_gb": round(mem, 2),
        "gpu_total_gb": round(total, 2),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
