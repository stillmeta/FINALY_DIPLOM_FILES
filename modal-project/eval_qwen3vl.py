import modal

app = modal.App("eval-qwen3vl")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "accelerate==1.3.0",
        "bitsandbytes>=0.46.1",
        "Pillow",
        "scikit-learn",
        "tqdm",
        "huggingface_hub",
    )
    .pip_install("git+https://github.com/huggingface/transformers.git")
)

volume = modal.Volume.from_name("qwen-vl-data")

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": volume},
    timeout=60 * 60 * 6,
)
def evaluate():
    import io, json, base64
    import torch
    import transformers
    print(f"transformers version: {transformers.__version__}", flush=True)

    from PIL import Image
    from tqdm import tqdm
    from transformers import AutoProcessor, BitsAndBytesConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score,
        recall_score, classification_report, confusion_matrix,
    )

    MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct"
    VAL_PATH   = "/data/val_cls.jsonl"
    MAX_FRAMES = 4
    LOG_PATH   = "/data/results_qwen3vl.json"

    print(f"Model ачаалж байна: {MODEL_NAME} ...", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        min_pixels=128*28*28,
        max_pixels=256*28*28,
        trust_remote_code=True,
    )
    print("✓ Model бэлэн", flush=True)

    def decode_image(data_uri):
        if "base64," in data_uri:
            data_uri = data_uri.split("base64,", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(data_uri))).convert("RGB")

    def extract_images_and_clean(messages):
        images, clean = [], []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            if isinstance(content, list):
                blocks = []
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "image":
                        raw = b.get("image", "")
                        if raw:
                            try:
                                images.append(decode_image(raw))
                                blocks.append({"type": "image"})
                            except:
                                pass
                    else:
                        blocks.append(b)
                clean.append({"role": role, "content": blocks})
            else:
                clean.append({"role": role, "content": content})
        return images, clean

    def get_true_label(messages):
        for msg in reversed(messages):
            if msg["role"] == "assistant":
                content = msg.get("content", "")
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and "text" in b:
                            return b["text"].strip()
                else:
                    return str(content).strip()
        return ""

    def normalize(text):
        if not text:
            return "no_fight"
        t = str(text).lower().strip()
        no_fight_kw = [
            "хүчирхийлэлгүй", "хүчирхийл гүй",
            "no_fight", "no fight", "non-violent",
            "nonviolent", "no violence", "not violent",
            "peaceful", "хүчирхийлэл байхгүй",
            "хүчирхийлэл үгүй", "хүчирхийлэл илрээгүй",
            "хүчирхийлэл агуулаагүй", "хүчирхийлэл харагдахгүй",
            "хүчирхийлэлгүй төлөөлөлт",
        ]
        for kw in no_fight_kw:
            if kw in t:
                return "no_fight"
        fight_kw = [
            "хүчирхийлэл", "хүчирхийлл",
            "зодолд", "зодоон", "тулалд", "дайрал",
            "fight", "violence", "violent", "yes",
            "хүчирхийллийн", "хүчирхийлэлд",
        ]
        for kw in fight_kw:
            if kw in t:
                return "fight"
        return "no_fight"

    def predict(messages):
        images, clean = extract_images_and_clean(messages)

        if len(images) > MAX_FRAMES:
            step = len(images) / MAX_FRAMES
            keep = sorted(set(round(i * step) for i in range(MAX_FRAMES)))
            images = [images[i] for i in keep]

            img_count = 0
            new_msgs = []
            for msg in clean:
                content = msg["content"]
                if isinstance(content, list):
                    new_blocks = []
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "image":
                            if img_count < MAX_FRAMES:
                                new_blocks.append(b)
                                img_count += 1
                        else:
                            new_blocks.append(b)
                    new_msgs.append({"role": msg["role"], "content": new_blocks})
                else:
                    new_msgs.append(msg)
            clean = new_msgs

        prompt_msgs = [m for m in clean if m["role"] != "assistant"]

        text = processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True,
        )
        inputs = processor(
            text=text, images=images if images else None,
            return_tensors="pt", padding=False,
        ).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
            )

        gen = out[0][inputs["input_ids"].size(1):]
        reply = processor.tokenizer.decode(gen, skip_special_tokens=True)
        return reply.strip()

    samples = []
    with open(VAL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    print(f"Нийт {len(samples)} sample", flush=True)

    raw_preds, raw_labels = [], []
    preds, labels = [], []

    for i, s in enumerate(tqdm(samples)):
        try:
            pred_text = predict(s["messages"])
            true_text = get_true_label(s["messages"])
            raw_preds.append(pred_text)
            raw_labels.append(true_text)
            preds.append(normalize(pred_text))
            labels.append(normalize(true_text))

            if (i + 1) % 10 == 0:
                interim = {
                    "model": MODEL_NAME,
                    "completed": i + 1,
                    "total": len(samples),
                    "accuracy": float(accuracy_score(labels, preds)),
                    "f1": float(f1_score(labels, preds, pos_label='fight', zero_division=0)),
                    "raw_preds": raw_preds,
                    "raw_labels": raw_labels,
                }
                with open(LOG_PATH, "w") as f:
                    json.dump(interim, f, ensure_ascii=False)
                volume.commit()
                print(f"[{i+1}/{len(samples)}] Interim saved. Acc={interim['accuracy']:.3f} F1={interim['f1']:.3f}", flush=True)

        except Exception as e:
            print(f"⚠ Sample {i} алдаа: {e}", flush=True)
            continue

    print("\n--- Эхний 10 sample ---")
    for i in range(min(10, len(raw_preds))):
        print(f"[{i}] True: {raw_labels[i][:50]!r}")
        print(f"     Pred: {raw_preds[i][:50]!r}")
        print(f"     → label={labels[i]} | pred={preds[i]}")

    print("\n" + "="*60)
    print(f"ҮР ДҮН — {MODEL_NAME}")
    print("="*60)
    print(f"Accuracy:  {accuracy_score(labels, preds):.4f}")
    print(f"F1:        {f1_score(labels, preds, pos_label='fight', zero_division=0):.4f}")
    print(f"Precision: {precision_score(labels, preds, pos_label='fight', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(labels, preds, pos_label='fight', zero_division=0):.4f}")
    print(classification_report(labels, preds, zero_division=0))

    cm = confusion_matrix(labels, preds, labels=["fight", "no_fight"])
    print(f"\nConfusion Matrix:")
    print(f"                pred_fight   pred_no_fight")
    print(f"true_fight        {cm[0][0]:5d}        {cm[0][1]:5d}")
    print(f"true_no_fight     {cm[1][0]:5d}        {cm[1][1]:5d}")

    results = {
        "model":     MODEL_NAME,
        "accuracy":  float(accuracy_score(labels, preds)),
        "f1":        float(f1_score(labels, preds, pos_label='fight', zero_division=0)),
        "precision": float(precision_score(labels, preds, pos_label='fight', zero_division=0)),
        "recall":    float(recall_score(labels, preds, pos_label='fight', zero_division=0)),
        "n_samples": len(preds),
        "raw_preds": raw_preds,
        "raw_labels": raw_labels,
    }
    with open(LOG_PATH, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    volume.commit()
    print(f"\n✓ Хадгалагдлаа: {LOG_PATH}")
    return {k: v for k, v in results.items() if k not in ("raw_preds", "raw_labels")}


@app.local_entrypoint()
def main():
    results = evaluate.remote()
    print("\n" + "="*60)
    print("ЭЦСИЙН ҮР ДҮН")
    print("="*60)
    for k, v in results.items():
        print(f"  {k}: {v}")
