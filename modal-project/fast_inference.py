import modal
import os

app = modal.App("fast-inference")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.49.0",
        "accelerate",
        "bitsandbytes",
        "peft",
        "Pillow",
        "opencv-python-headless",
        "huggingface_hub",
    )
)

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
<1-2 өгүүлбэр>

ЗӨВЛӨМЖ:
<Дараагийн алхам>"""


@app.cls(
    image=image,
    gpu="A100-40GB",
    timeout=60 * 60 * 3,
    scaledown_window=300,
)
class VideoAnalyzer:

    @modal.enter()
    def load_model(self):
        import torch
        from transformers import (
            Qwen2_5_VLForConditionalGeneration,
            AutoProcessor,
            BitsAndBytesConfig,
        )
        from peft import PeftModel

        BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
        ADAPTER    = "stillmeta/fight-video-qlora2"

        self.compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        print("Processor ачаалж байна ...")
        self.processor = AutoProcessor.from_pretrained(
            BASE_MODEL,
            trust_remote_code=True,
            min_pixels=64*28*28,
            max_pixels=128*28*28,   # ❗ 512 → 128 (санах ой хэмнэнэ)
        )

        print("Model ачаалж байна ...")
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb,
            device_map={"": 0},
            trust_remote_code=True,
        )

        print("Adapter ачаалж байна ...")
        self.model = PeftModel.from_pretrained(model, ADAPTER)
        for param in self.model.parameters():
            if param.requires_grad:
                param.data = param.data.to(self.compute_dtype)
        self.model.eval()

        # ❗ CUDA санах ойг цэвэрлэх
        import torch
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1024**3
        print(f"✓ Загвар бэлэн! GPU санах ой: {allocated:.1f} GB ашиглагдаж байна")

    @modal.method()
    def analyze(self, video_bytes: bytes, filename: str = "video.mp4", max_frames: int = 4):
        import torch, cv2, tempfile
        from PIL import Image

        # ❗ Inference өмнө санах ой цэвэрлэх
        torch.cuda.empty_cache()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_bytes)
            tmp_path = f.name

        try:
            cap   = cv2.VideoCapture(tmp_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            n     = min(max_frames, total)
            indices = [round(i*(total-1)/(n-1)) for i in range(n)] if n > 1 else [0]

            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            cap.release()
            print(f"  {filename}: {len(frames)} фрэйм / {total} нийт")

            user_content = [{"type": "image"} for _ in frames]
            user_content.append({
                "type": "text",
                "text": "Эдгээр видео кадруудыг шинжилж, хүчирхийллийн тайлан бичнэ үү."
            })

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_content},
            ]

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self.processor(
                text=text, images=frames,
                return_tensors="pt",
                max_length=4096,        # ❗ 8192 → 4096
                truncation=True,
            ).to("cuda:0")

            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=self.compute_dtype):
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=1024,    # ❗ 2048 → 1024
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                    )

            prompt_len = inputs["input_ids"].shape[1]
            generated  = output_ids[0, prompt_len:]
            report     = self.processor.tokenizer.decode(generated, skip_special_tokens=True)

            # ❗ Inference дараа санах ой цэвэрлэх
            del inputs, output_ids
            torch.cuda.empty_cache()

            return {
                "filename": filename,
                "frames":   len(frames),
                "report":   report,
            }

        finally:
            os.unlink(tmp_path)


@app.local_entrypoint()
def main():
    import glob, json

    VIDEO_FOLDER = "./videos"
    MAX_FRAMES   = 4           # ❗ 8 → 4 (санах ой хэмнэнэ)
    OUTPUT_FILE  = "results.json"

    video_files = (
        glob.glob(f"{VIDEO_FOLDER}/*.mp4") +
        glob.glob(f"{VIDEO_FOLDER}/*.avi") +
        glob.glob(f"{VIDEO_FOLDER}/*.mov")
    )

    if not video_files:
        print("videos/ фолдерт видео байхгүй байна!")
        return

    print(f"Нийт {len(video_files)} видео олдлоо:")
    for v in sorted(video_files):
        size = os.path.getsize(v) / 1024 / 1024
        print(f"  - {os.path.basename(v)} ({size:.1f} MB)")

    video_data = []
    for path in sorted(video_files):
        with open(path, "rb") as f:
            video_data.append((os.path.basename(path), f.read()))

    analyzer = VideoAnalyzer()
    results  = []

    for i, (filename, video_bytes) in enumerate(video_data):
        print(f"\n[{i+1}/{len(video_data)}] {filename} боловсруулж байна ...")
        try:
            result = analyzer.analyze.remote(video_bytes, filename, MAX_FRAMES)
            results.append(result)
            print(f"\n{'='*60}")
            print(f"ФАЙЛ: {result['filename']}  ({result['frames']} фрэйм)")
            print(f"{'='*60}")
            print(result["report"])
        except Exception as e:
            print(f"  Алдаа: {e}")
            results.append({"filename": filename, "error": str(e)})

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"ДУУСЛАА — {len(results)} видео боловсруулагдлаа")
    print(f"Хадгалагдсан: {OUTPUT_FILE}")
    print(f"{'='*60}")
