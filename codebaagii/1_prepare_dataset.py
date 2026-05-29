
import os
import json
import random
import base64
import hashlib
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from tqdm import tqdm

DATASET_ROOT   = "Real Life Violence Dataset"
REPORTS_ROOT   = "./dataset"          # folders with _REPORT_* / _TAILAN_*
OUTPUT_DIR     = "./data"
FRAMES_PER_VID = 8
IMG_SIZE       = (336, 336)
SPLIT_RATIOS   = (0.80, 0.10, 0.10)
SEED           = 42

SYSTEM_PROMPT = """Та хүчирхийллийн шинжилгээний туслах систем юм. 
Танд видео кадрууд өгөгдөх бөгөөд та дараах форматаар хариулна:

ШОШГО: [ХҮЧИРХИЙЛЭЛ / ХҮЧИРХИЙЛЭЛГҮЙ]
ИТГЭЛЦЭЛ: [ӨНДӨР / ДУНД / БАГ]
ТОВЧ ДҮГНЭЛТ: <1-2 өгүүлбэр>
СУБЪЕКТҮҮД: <оролцогчдын тодорхойлолт>
ҮЙЛ ЯВДЛЫН ЯВЦ: <хронологийн тайлбар>
НОТЛОХ БАРИМТ: <итгэлцэлтэй элементүүд>
ЗӨВЛӨМЖ: <цагдаагийн үйл ажиллагааны зөвлөмж>"""

def sample_frames(video_path: str, n: int = FRAMES_PER_VID) -> list[np.ndarray]:
    """Uniformly sample n frames from a video file."""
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
    """Encode a BGR frame as base64 JPEG."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode("utf-8")


def build_image_content(frames: list[np.ndarray]) -> list[dict]:
    """Build the multimodal content list from frames."""
    content = []
    for i, frame in enumerate(frames):
        content.append({
            "type": "image",
            "image": f"data:image/jpeg;base64,{frame_to_b64(frame)}",
        })
        content.append({
            "type": "text",
            "text": f"[Кадр {i+1}/{len(frames)}]"
        })
    return content


def build_label_report(label: str, report_text: Optional[str] = None) -> str:
    """
    If a matching police report exists, use it as the gold answer.
    Otherwise, generate a minimal structured answer from the label alone.
    """
    if report_text:
        return report_text.strip()

    if label == "Violence":
        return (
            "ШОШГО: ХҮЧИРХИЙЛЭЛ\n"
            "ИТГЭЛЦЭЛ: ӨНДӨР\n"
            "ТОВЧ ДҮГНЭЛТ: Видео бичлэгт хүчирхийллийн үйл явдал илэрхий харагдаж байна.\n"
            "СУБЪЕКТҮҮД: Нэг буюу хэд хэдэн субъект биеийн хүч хэрэглэж байна.\n"
            "ҮЙЛ ЯВДЛЫН ЯВЦ: Субъектүүд хоорондын физик мөргөлдөөн болж байна.\n"
            "НОТЛОХ БАРИМТ: Цохилт, унах, эсвэл хүчтэй биеийн харилцаа холбоо илэрхий харагдаж байна.\n"
            "ЗӨВЛӨМЖ: Нэн даруй хөдөлгөөн авах шаардлагатай. Газар дээр очиж шалгана уу."
        )
    else:
        return (
            "ШОШГО: ХҮЧИРХИЙЛЭЛГҮЙ\n"
            "ИТГЭЛЦЭЛ: ӨНДӨР\n"
            "ТОВЧ ДҮГНЭЛТ: Видео бичлэгт ердийн, хүчирхийллийн бус үйл явдал харагдаж байна.\n"
            "СУБЪЕКТҮҮД: Субъектүүд тайван байдлаар харилцаж байна.\n"
            "ҮЙЛ ЯВДЛЫН ЯВЦ: Аюултай үйлдэл илрэлгүй.\n"
            "НОТЛОХ БАРИМТ: Тайван харилцаа, ердийн хөдөлгөөн ажиглагдаж байна.\n"
            "ЗӨВЛӨМЖ: Нэмэлт арга хэмжээ шаардлагагүй."
        )


def load_reports(reports_root: str) -> dict[str, str]:
    """
    Walk report directories and map video filename (stem) → report text.
    Supports .json and .txt report files.
    """
    mapping = {}
    root = Path(reports_root)
    for fpath in root.rglob("*"):
        if fpath.suffix.lower() not in (".json", ".txt"):
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
            # Use video_file field if JSON
            if fpath.suffix == ".json":
                data = json.loads(text)
                vid = data.get("video_file", "")
                stem = Path(vid).stem if vid else fpath.stem
                mapping[stem] = json.dumps(data, ensure_ascii=False, indent=2)
            else:
                # Plain text report — key by filename stem
                mapping[fpath.stem] = text
        except Exception:
            continue
    return mapping


def build_conversation(frames: list[np.ndarray], label: str,
                        report_text: Optional[str]) -> dict:
    """Build a single Qwen2.5-VL chat conversation sample."""
    user_content = build_image_content(frames)
    user_content.append({
        "type": "text",
        "text": ("Эдгээр видео кадруудыг шинжилж, хүчирхийллийн үйл явдал байгаа эсэхийг "
                 "тодорхойлж, дэлгэрэнгүй тайлан бичнэ үү.")
    })

    answer = build_label_report(label, report_text)

    return {
        "messages": [
            {"role": "system",  "content": SYSTEM_PROMPT},
            {"role": "user",    "content": user_content},
            {"role": "assistant","content": answer},
        ]
    }


def main():
    random.seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(" Loading report index …")
    reports = load_reports(REPORTS_ROOT)
    print(f"   Found {len(reports)} report(s).")

    samples = []
    for label in ("Violence", "NonViolence"):
        folder = Path(DATASET_ROOT) / label
        if not folder.exists():
            print(f"Folder not found: {folder}")
            continue
        for vid in sorted(folder.glob("*.mp4")):
            samples.append((str(vid), label, vid.stem))

    print(f"Total videos found: {len(samples)}")
    if not samples:
        print(" No videos found. Check DATASET_ROOT path.")
        return

    random.shuffle(samples)

    n_train = int(len(samples) * SPLIT_RATIOS[0])
    n_val   = int(len(samples) * SPLIT_RATIOS[1])
    splits  = {
        "train": samples[:n_train],
        "val":   samples[n_train:n_train + n_val],
        "test":  samples[n_train + n_val:],
    }

    for split_name, split_samples in splits.items():
        out_path = Path(OUTPUT_DIR) / f"{split_name}.jsonl"
        skipped  = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for vid_path, label, stem in tqdm(split_samples,
                                               desc=f"Processing {split_name}"):
                frames = sample_frames(vid_path)
                if not frames:
                    skipped += 1
                    continue
                report_text = reports.get(stem)
                conv = build_conversation(frames, label, report_text)
                f.write(json.dumps(conv, ensure_ascii=False) + "\n")

        print(f"{split_name}: {len(split_samples) - skipped} samples "
              f"→ {out_path}  (skipped {skipped})")

    print("\n Dataset preparation complete!")
    print(f"   Files saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
