import modal

app = modal.App("qwen-vl-fight-training")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "torchvision",
        "transformers==4.49.0",
        "accelerate",
        "peft",
        "bitsandbytes",
        "Pillow",
        "datasets",
        "sentencepiece",
        "protobuf",
        "qwen-vl-utils",
    )
    .apt_install("git")
)

volume = modal.Volume.from_name("qwen-vl-data", create_if_missing=True)

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": volume},
    timeout=60 * 60 * 12,
)
def train():
    import os, io, json, base64
    import torch
    from PIL import Image
    from torch.utils.data import Dataset
    from transformers import (
        Qwen2_5_VLForConditionalGeneration,
        AutoProcessor,
        BitsAndBytesConfig,
        TrainingArguments,
        Trainer,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    TRAIN_FILE  = "/data/train_cls.jsonl"
    VAL_FILE    = "/data/val_cls.jsonl"
    OUTPUT_DIR  = "/data/checkpoints"
    BASE_MODEL  = "Qwen/Qwen2.5-VL-7B-Instruct"

    LORA_R      = 16
    LORA_ALPHA  = 32
    EPOCHS      = 5
    BATCH_SIZE  = 1
    GRAD_ACCUM  = 8
    LR          = 2e-4
    MAX_SEQ     = 1024
    MAX_FRAMES  = 4

    def decode_image(data_uri):
        if "base64," in data_uri:
            data_uri = data_uri.split("base64,", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(data_uri))).convert("RGB")

    def extract_images_and_clean(messages):
        images, clean = [], []
        for msg in messages:
            role    = msg["role"]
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

    class ViolenceDataset(Dataset):
        def __init__(self, path, processor, max_len):
            self.processor = processor
            self.max_len   = max_len
            self.samples   = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.samples.append(json.loads(line))
            print(f"  {path}: {len(self.samples)} sample")

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            try:
                sample = self.samples[idx]
                images, clean_msgs = extract_images_and_clean(sample["messages"])

                if len(images) > MAX_FRAMES:
                    step         = len(images) / MAX_FRAMES
                    keep_indices = sorted(set(round(i * step) for i in range(MAX_FRAMES)))
                    images       = [images[i] for i in keep_indices]

                    img_count = 0
                    new_msgs  = []
                    for msg in clean_msgs:
                        role    = msg["role"]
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
                            new_msgs.append({"role": role, "content": new_blocks})
                        else:
                            new_msgs.append(msg)
                    clean_msgs = new_msgs

                text = self.processor.apply_chat_template(
                    clean_msgs, tokenize=False, add_generation_prompt=False,
                )

                img_token = "<|image_pad|>"
                n_tokens  = text.count(img_token)

                if n_tokens == 0 and len(images) > 0:
                    images = []
                elif n_tokens > 0 and len(images) == 0:
                    raise ValueError(f"Token={n_tokens}, image={len(images)}")

                inputs = self.processor(
                    text=text,
                    images=images if images else None,
                    return_tensors="pt",
                    padding=False,
                )
                inputs = {k: v.squeeze(0) for k, v in inputs.items()}

                input_ids = inputs["input_ids"]
                if input_ids.size(0) > self.max_len:
                    raise ValueError(f"Too long: {input_ids.size(0)}")

                labels   = input_ids.clone()
                im_start = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
                sep_pos  = (input_ids == im_start).nonzero(as_tuple=True)[0]
                if len(sep_pos) > 0:
                    last     = sep_pos[-1].item()
                    mask_end = last
                    for off in range(1, 7):
                        pos = last + off
                        if pos >= len(input_ids):
                            break
                        mask_end = pos
                        if input_ids[pos].item() == self.processor.tokenizer.convert_tokens_to_ids("\n"):
                            break
                    labels[:mask_end + 1] = -100

                pad_id = self.processor.tokenizer.pad_token_id
                if pad_id is not None:
                    labels[labels == pad_id] = -100

                inputs["labels"] = labels
                return inputs

            except Exception as e:
                print(f"Skip sample {idx}: {e}")
                return self.__getitem__((idx + 1) % len(self))

    class PadCollator:
        def __init__(self, pad_id):
            self.pad_id = pad_id

        def __call__(self, batch):
            max_len = max(b["input_ids"].size(0) for b in batch)

            def pad_1d(t, val):
                diff = max_len - t.size(0)
                if diff <= 0:
                    return t
                return torch.cat([torch.full((diff,), val, dtype=t.dtype), t])

            result = {
                "input_ids":      torch.stack([pad_1d(b["input_ids"], self.pad_id) for b in batch]),
                "attention_mask": torch.stack([pad_1d(torch.ones(b["input_ids"].size(0), dtype=torch.long), 0) for b in batch]),
                "labels":         torch.stack([pad_1d(b["labels"], -100) for b in batch]),
            }
            pv_list  = [b["pixel_values"]   for b in batch if "pixel_values"   in b]
            thw_list = [b["image_grid_thw"] for b in batch if "image_grid_thw" in b]
            if pv_list:
                result["pixel_values"]   = torch.cat(pv_list,  dim=0)
            if thw_list:
                result["image_grid_thw"] = torch.cat(thw_list, dim=0)
            return result

    print("Loading model ...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(
        BASE_MODEL,
        min_pixels=128*28*28,
        max_pixels=256*28*28,
    )
    processor.tokenizer.padding_side = "left"

    print("Loading dataset ...")
    train_ds = ViolenceDataset(TRAIN_FILE, processor, MAX_SEQ)
    val_ds   = ViolenceDataset(VAL_FILE,   processor, MAX_SEQ)
    pad_id   = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    collator = PadCollator(pad_id)

    args = TrainingArguments(
        output_dir                    = OUTPUT_DIR,
        num_train_epochs              = EPOCHS,
        per_device_train_batch_size   = BATCH_SIZE,
        per_device_eval_batch_size    = 1,
        gradient_accumulation_steps   = GRAD_ACCUM,
        learning_rate                 = LR,
        bf16                          = True,
        fp16                          = False,
        logging_steps                 = 20,
        eval_strategy                 = "steps",
        eval_steps                    = 100,
        save_strategy                 = "steps",
        save_steps                    = 100,
        save_total_limit              = 2,
        load_best_model_at_end        = True,
        metric_for_best_model         = "eval_loss",
        remove_unused_columns         = False,
        gradient_checkpointing        = True,
        gradient_checkpointing_kwargs = {"use_reentrant": False},
        optim                         = "adamw_torch",
        lr_scheduler_type             = "cosine",
        warmup_ratio                  = 0.05,
        report_to                     = "none",
        dataloader_num_workers        = 2,
    )

    trainer = Trainer(
        model            = model,
        args             = args,
        train_dataset    = train_ds,
        eval_dataset     = val_ds,
        data_collator    = collator,
        processing_class = processor,
    )

    print("Starting training ...")
    trainer.train()

    print("Saving adapter ...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/adapter")
    processor.save_pretrained(f"{OUTPUT_DIR}/adapter")
    volume.commit()
    print(f"Saved: {OUTPUT_DIR}/adapter")


@app.local_entrypoint()
def main():
    train.remote()
