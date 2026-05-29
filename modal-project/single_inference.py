import modal
import os
import sys

app = modal.App("single-inference")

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
        "reportlab",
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
    timeout=60 * 30,
    scaledown_window=120,
)
class Analyzer:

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
            max_pixels=128*28*28,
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

        import torch as t
        t.cuda.empty_cache()
        used = t.cuda.memory_allocated() / 1024**3
        print(f"✓ Загвар бэлэн! GPU: {used:.1f}GB ашиглагдаж байна")

    @modal.method()
    def analyze(self, video_bytes: bytes, filename: str, max_frames: int = 6):
        import torch, cv2, tempfile
        from PIL import Image

        torch.cuda.empty_cache()

        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(filename)[1], delete=False) as f:
            f.write(video_bytes)
            tmp_path = f.name

        try:
            cap   = cv2.VideoCapture(tmp_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps   = cap.get(cv2.CAP_PROP_FPS)
            dur   = total / fps if fps > 0 else 0

            n = min(max_frames, total)
            indices = [round(i*(total-1)/(n-1)) for i in range(n)] if n > 1 else [0]

            frames = []
            frame_times = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    frame_times.append(f"{idx/fps:.1f}с" if fps > 0 else f"#{idx}")
            cap.release()

            print(f"  Видео: {filename}")
            print(f"  Нийт фрэйм: {total}, FPS: {fps:.1f}, Үргэлжлэх: {dur:.1f}с")
            print(f"  Шинжилгээнд авсан: {len(frames)} фрэйм ({', '.join(frame_times)})")

            user_content = [{"type": "image"} for _ in frames]
            user_content.append({
                "type": "text",
                "text": "Дээрх видео кадруудад хүчирхийлэл байгаа эсэхийг тодорхойлж, заавал ШОШГО, ИТГЭЛЦЭЛ, АЖИГЛАСАН СУБЪЕКТҮҮД, АЖИГЛАСАН ҮЙЛДЛҮҮД, ҮЙЛ ЯВДЛЫН ЯВЦ, НОТЛОХ БАРИМТ, ТОВЧ ДҮГНЭЛТ, ЗӨВЛӨМЖ гэсэн бүх хэсгийг бөглөн бичнэ үү."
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
                max_length=4096,
                truncation=True,
            ).to("cuda:0")

            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=self.compute_dtype):
                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=1024,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                    )

            prompt_len = inputs["input_ids"].shape[1]
            generated  = output_ids[0, prompt_len:]
            report     = self.processor.tokenizer.decode(generated, skip_special_tokens=True)

            del inputs, output_ids
            torch.cuda.empty_cache()

            return {
                "filename":    filename,
                "frames":      len(frames),
                "frame_times": frame_times,
                "total_frames": total,
                "fps":         round(fps, 1),
                "duration":    round(dur, 1),
                "report":      report,
            }

        finally:
            os.unlink(tmp_path)


def save_pdf(result: dict, output_path: str):
    """Тайланг PDF файлд хадгалах"""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import datetime

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()
    normal = styles["Normal"]
    normal.fontName = "Helvetica"
    normal.fontSize = 10
    normal.leading  = 14

    title_style = ParagraphStyle(
        "title",
        fontName="Helvetica-Bold",
        fontSize=14,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "section",
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=colors.HexColor("#185FA5"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "body",
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        spaceBefore=2,
    )

    story = []

    # Гарчиг
    story.append(Paragraph("ЦАГДААГИЙН ХҮЧИРХИЙЛЭЛ ИЛРҮҮЛЭЛТИЙН ТАЙЛАН", title_style))
    story.append(Paragraph("AI Violence Detection Report", ParagraphStyle(
        "sub", fontName="Helvetica", fontSize=10,
        textColor=colors.HexColor("#666666"), spaceAfter=12
    )))

    # Мета мэдээлэл
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        ["Файлын нэр:", result["filename"]],
        ["Боловсруулсан огноо:", now],
        ["Загвар:", "Qwen2.5-VL-7B + LoRA (stillmeta/fight-video-qlora2)"],
        ["Нийт фрэйм:", str(result["total_frames"])],
        ["Үргэлжлэх хугацаа:", f"{result['duration']} секунд"],
        ["FPS:", str(result["fps"])],
        ["Шинжилгээнд авсан:", f"{result['frames']} фрэйм ({', '.join(result['frame_times'])})"],
    ]
    t = Table(meta_data, colWidths=[4.5*cm, 12*cm])
    t.setStyle(TableStyle([
        ("FONTNAME",    (0,0), (-1,-1), "Helvetica"),
        ("FONTNAME",    (0,0), (0,-1),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("TEXTCOLOR",   (0,0), (0,-1),  colors.HexColor("#444444")),
        ("BACKGROUND",  (0,0), (-1,-1), colors.HexColor("#f8f9fa")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [colors.HexColor("#f8f9fa"), colors.white]),
        ("GRID",        (0,0), (-1,-1), 0.3, colors.HexColor("#dddddd")),
        ("TOPPADDING",  (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0),(-1,-1), 4),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))

    # Тайланг хэсэглэж задлах
    report_text = result["report"]
    sections = {
        "ШОШГО":               "Ангилал",
        "ИТГЭЛЦЭЛ":            "Итгэлцэлийн түвшин",
        "АЖИГЛАСАН СУБЪЕКТҮҮД":"Ажигласан субъектүүд",
        "АЖИГЛАСАН ҮЙЛДЛҮҮД":  "Ажигласан үйлдлүүд",
        "ҮЙЛ ЯВДЛЫН ЯВЦ":      "Үйл явдлын явц",
        "НОТЛОХ БАРИМТ":        "Нотлох баримт",
        "ТОВЧ ДҮГНЭЛТ":         "Товч дүгнэлт",
        "ЗӨВЛӨМЖ":              "Зөвлөмж",
    }

    current_section = None
    current_lines   = []
    parsed = {}

    for line in report_text.split("\n"):
        line = line.strip()
        found = False
        for key in sections:
            if line.startswith(key + ":") or line == key:
                if current_section:
                    parsed[current_section] = "\n".join(current_lines).strip()
                current_section = key
                current_lines   = [line.replace(key + ":", "").strip()]
                found = True
                break
        if not found and current_section:
            current_lines.append(line)

    if current_section:
        parsed[current_section] = "\n".join(current_lines).strip()

    if not parsed:
        story.append(Paragraph("Тайлан", section_style))
        for line in report_text.split("\n"):
            if line.strip():
                story.append(Paragraph(line.strip(), body_style))
    else:
        # Шошго онцолж харуулах
        if "ШОШГО" in parsed:
            label = parsed["ШОШГО"].strip()
            is_violence = "ХҮЧИРХИЙЛЭЛ" in label and "ХҮЧИРХИЙЛЭЛГҮЙ" not in label
            bg_color = colors.HexColor("#FFEBEE") if is_violence else colors.HexColor("#E8F5E9")
            text_color = colors.HexColor("#C62828") if is_violence else colors.HexColor("#2E7D32")

            label_table = Table([[label]], colWidths=[16.5*cm])
            label_table.setStyle(TableStyle([
                ("FONTNAME",     (0,0), (-1,-1), "Helvetica-Bold"),
                ("FONTSIZE",     (0,0), (-1,-1), 14),
                ("TEXTCOLOR",    (0,0), (-1,-1), text_color),
                ("BACKGROUND",   (0,0), (-1,-1), bg_color),
                ("ALIGN",        (0,0), (-1,-1), "CENTER"),
                ("TOPPADDING",   (0,0), (-1,-1), 10),
                ("BOTTOMPADDING",(0,0), (-1,-1), 10),
                ("ROUNDEDCORNERS", [4]),
            ]))
            story.append(label_table)
            story.append(Spacer(1, 8))

        for key, label in sections.items():
            if key == "ШОШГО":
                continue
            if key in parsed and parsed[key]:
                story.append(Paragraph(label, section_style))
                for line in parsed[key].split("\n"):
                    if line.strip():
                        story.append(Paragraph(line.strip(), body_style))

    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Энэхүү тайлан нь AI загварын дүн шинжилгээнд үндэслэсэн бөгөөд эцсийн шийдвэр гаргахад "
        "мэргэжилтний дүгнэлтийг шаардана.",
        ParagraphStyle("footer", fontName="Helvetica-Oblique", fontSize=8,
                       textColor=colors.HexColor("#888888"))
    ))

    doc.build(story)
    print(f"  PDF хадгалагдлаа: {output_path}")


@app.local_entrypoint()
def main():
    import json
    from datetime import datetime

    VIDEO_PATH  = "./videos/F_test.mp4"
    MAX_FRAMES  = 6
    OUTPUT_JSON = "report.json"
    OUTPUT_PDF  = "report.pdf"

    if not os.path.exists(VIDEO_PATH):
        print(f"Файл олдсонгүй: {VIDEO_PATH}")
        print("VIDEO_PATH-ыг засаарай")
        return

    filename = os.path.basename(VIDEO_PATH)
    size_mb  = os.path.getsize(VIDEO_PATH) / 1024 / 1024
    print(f"Видео: {filename} ({size_mb:.1f} MB)")
    print(f"Фрэйм: {MAX_FRAMES}")
    print("Inference эхлүүлж байна ...\n")

    with open(VIDEO_PATH, "rb") as f:
        video_bytes = f.read()

    analyzer = Analyzer()
    result   = analyzer.analyze.remote(video_bytes, filename, MAX_FRAMES)

    print(f"\n{'='*60}")
    print(f"ТАЙЛАН — {result['filename']}")
    print(f"{'='*60}")
    print(result["report"])
    print(f"{'='*60}\n")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"JSON: {OUTPUT_JSON}")

    save_pdf(result, OUTPUT_PDF)
    print(f"PDF: {OUTPUT_PDF}")
    print("\nДууслаа!")
