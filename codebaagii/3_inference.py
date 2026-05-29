import argparse
import json
import csv
import base64
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from tqdm import tqdm

MODEL_DIR      = "./checkpoints/qwen25vl-violence/final"
FRAMES_PER_VID = 8
IMG_SIZE       = (336, 336)
MAX_NEW_TOKENS = 512
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = """Та хүчирхийллийн шинжилгээний туслах систем юм. 
Танд видео кадрууд өгөгдөх бөгөөд та дараах форматаар хариулна:

ШОШГО: [ХҮЧИРХИЙЛЭЛ / ХҮЧИРХИЙЛЭЛГҮЙ]
ИТГЭЛЦЭЛ: [ӨНДӨР / ДУНД / БАГ]
ТОВЧ ДҮГНЭЛТ: <1-2 өгүүлбэр>
СУБЪЕКТҮҮД: <оролцогчдын тодорхойлолт>
ҮЙЛ ЯВДЛЫН ЯВЦ: <хронологийн тайлбар>
НОТЛОХ БАРИМТ: <итгэлцэлтэй элементүүд>
ЗӨВЛӨМЖ: <цагдаагийн үйл ажиллагааны зөвлөмж>"""


def load_model_and_processor():
    print(f"Loading model from {MODEL_DIR} …")
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, processor


def sample_frames(video_path: str, n: int = FRAMES_PER_VID) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, IMG_SIZE)
            frames.append(frame)
    cap.release()
    return frames


def frame_to_b64(frame: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode("utf-8")


def build_messages(frames: list[np.ndarray]) -> list[dict]:
    content = []
    for i, frame in enumerate(frames):
        content.append({
            "type": "image",
            "image": f"data:image/jpeg;base64,{frame_to_b64(frame)}",
        })
        content.append({"type": "text", "text": f"[Кадр {i+1}/{len(frames)}]"})
    content.append({
        "type": "text",
        "text": ("Эдгээр видео кадруудыг шинжилж, хүчирхийллийн үйл явдал байгаа эсэхийг "
                 "тодорхойлж, дэлгэрэнгүй тайлан бичнэ үү.")
    })
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": content},
    ]


@torch.inference_mode()
def run_inference(model, processor, frames: list[np.ndarray]) -> str:
    messages = build_messages(frames)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images = [f"data:image/jpeg;base64,{frame_to_b64(f)}" for f in frames]
    inputs = processor(
        text=text, images=images, return_tensors="pt"
    ).to(DEVICE)

    out_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=1.0,
        repetition_penalty=1.05,
    )
    
    new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def parse_label(report_text: str) -> str:
    """Extract ШОШГО value from model output."""
    m = re.search(r"ШОШГО:\s*(ХҮЧИРХИЙЛЭЛ|ХҮЧИРХИЙЛЭЛГҮЙ)", report_text)
    return m.group(1) if m else "ТОДОРХОЙГҮЙ"


def parse_confidence(report_text: str) -> str:
    m = re.search(r"ИТГЭЛЦЭЛ:\s*(ӨНДӨР|ДУНД|БАГ)", report_text)
    return m.group(1) if m else "ТОДОРХОЙГҮЙ"


def infer_single(video_path: str):
    model, processor = load_model_and_processor()
    frames = sample_frames(video_path)
    if not frames:
        print("Could not read frames from video.")
        return
    print(f"Sampled {len(frames)} frames from {video_path}")
    print("Running inference …\n")
    report = run_inference(model, processor, frames)
    print("=" * 60)
    print(report)
    print("=" * 60)
    label      = parse_label(report)
    confidence = parse_confidence(report)
    print(f"\n→ Label: {label}  |  Confidence: {confidence}")


def evaluate_test_set(test_file: str, output_csv: str):
    model, processor = load_model_and_processor()

    samples = []
    with open(test_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    results   = []
    correct   = 0
    total     = 0

    with open(output_csv, "w", newline="", encoding="utf-8") as csvf:
        writer = csv.DictWriter(
            csvf,
            fieldnames=["sample_id", "true_label", "pred_label",
                        "confidence", "correct", "report"]
        )
        writer.writeheader()

        for idx, sample in enumerate(tqdm(samples, desc="Evaluating")):
          
            gt_text = sample["messages"][-1]["content"]
            gt_label = "ХҮЧИРХИЙЛЭЛ" if "ШОШГО: ХҮЧИРХИЙЛЭЛ" in gt_text \
                       and "ХҮЧИРХИЙЛЭЛГҮЙ" not in gt_text.split("ШОШГО:")[1][:30] \
                       else "ХҮЧИРХИЙЛЭЛГҮЙ"

            frames = []
            for block in sample["messages"][1]["content"]:
                if block.get("type") == "image":
                    b64 = block["image"].split(",", 1)[-1]
                    arr = np.frombuffer(base64.b64decode(b64), np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        frames.append(frame)

            if not frames:
                continue

            report     = run_inference(model, processor, frames)
            pred_label = parse_label(report)
            conf       = parse_confidence(report)
            is_correct = int(pred_label == gt_label)
            correct   += is_correct
            total     += 1

            writer.writerow({
                "sample_id":  idx,
                "true_label": gt_label,
                "pred_label": pred_label,
                "confidence": conf,
                "correct":    is_correct,
                "report":     report.replace("\n", " | "),
            })

    accuracy = correct / total if total > 0 else 0
    print(f"\nEvaluation complete: {correct}/{total} correct  "
          f"→ Accuracy = {accuracy:.1%}")
    print(f"   Results saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Violence Detection Inference")
    parser.add_argument("--video",       type=str, help="Path to a single .mp4 file")
    parser.add_argument("--test_file",   type=str, help="Path to test.jsonl")
    parser.add_argument("--output_csv",  type=str, default="results.csv")
    parser.add_argument("--model_dir",   type=str, default=MODEL_DIR)
    args = parser.parse_args()

    MODEL_DIR = args.model_dir

    if args.video:
        infer_single(args.video)
    elif args.test_file:
        evaluate_test_set(args.test_file, args.output_csv)
    else:
        parser.print_help()
