import os
import json
import math
import torch
import wandb
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from torch.utils.data import Dataset, DataLoader
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    get_cosine_schedule_with_warmup,
)
from transformers.trainer_utils import EvalPrediction
import transformers

@dataclass
class TrainConfig:
    
    model_name: str     = "Qwen/Qwen2.5-VL-7B-Instruct"
    output_dir: str     = "./checkpoints/qwen25vl-violence"

    train_file: str     = "./data/train.jsonl"
    val_file:   str     = "./data/val.jsonl"
    max_seq_len: int    = 2048

    num_epochs:        int   = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps:  int = 8
    learning_rate:     float = 1e-5
    weight_decay:      float = 0.01
    warmup_ratio:      float = 0.05
    max_grad_norm:     float = 1.0

   
    bf16: bool = True
    fp16: bool = False

    logging_steps:    int = 10
    eval_steps:       int = 200
    save_steps:       int = 200
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model:  str  = "eval_loss"

    use_wandb:     bool = True
    wandb_project: str  = "violence-detection-qwen25vl"
    run_name:      str  = "full-finetune-7b"


cfg = TrainConfig()

class ViolenceDataset(Dataset):
    """
    Reads a JSONL file where each line is a chat conversation
    (messages: system / user / assistant) built by 1_prepare_dataset.py.
    """

    def __init__(self, jsonl_path: str, processor, max_len: int):
        self.processor = processor
        self.max_len   = max_len
        self.samples   = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        messages = sample["messages"]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        images = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if block.get("type") == "image":
                        images.append(block["image"])

        inputs = self.processor(
            text=text,
            images=images if images else None,
            return_tensors="pt",
            max_length=self.max_len,
            truncation=True,
            padding=False,
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        
        input_ids = inputs["input_ids"]
        labels    = input_ids.clone()

        assistant_token_id = self.processor.tokenizer.convert_tokens_to_ids(
            "<|im_start|>"
        )
        
        sep_positions = (input_ids == assistant_token_id).nonzero(as_tuple=True)[0]
        if len(sep_positions) >= 1:
            last_assistant_start = sep_positions[-1].item()
            labels[:last_assistant_start + 1] = -100

        inputs["labels"] = labels
        return inputs


def collate_fn(batch, pad_token_id: int):
    """Left-pad all sequences to the same length within a batch."""
    max_len = max(item["input_ids"].size(0) for item in batch)

    def pad(tensor, pad_val, target_len):
        pad_size = target_len - tensor.size(0)
        return torch.cat([torch.full((pad_size,), pad_val, dtype=tensor.dtype), tensor])

    padded = {
        "input_ids":      [],
        "attention_mask": [],
        "labels":         [],
    }
    optional_keys = ["pixel_values", "image_grid_thw"]

    for item in batch:
        seq_len = item["input_ids"].size(0)
        padded["input_ids"].append(pad(item["input_ids"], pad_token_id, max_len))
        padded["attention_mask"].append(
            pad(torch.ones(seq_len, dtype=torch.long), 0, max_len)
        )
        padded["labels"].append(pad(item["labels"], -100, max_len))

    result = {k: torch.stack(v) for k, v in padded.items()}

    for key in optional_keys:
        vals = [item[key] for item in batch if key in item]
        if vals:
            result[key] = torch.cat(vals, dim=0)

    return result



def compute_metrics(eval_pred: EvalPrediction):
    """Simple perplexity metric computed from eval loss."""
    loss = eval_pred.predictions
    
    return {}

def main():
   
    if cfg.use_wandb:
        wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=cfg.__dict__)

    
    print(f"Loading processor from {cfg.model_name} …")
    processor = AutoProcessor.from_pretrained(
        cfg.model_name,
        trust_remote_code=True,
        max_pixels=1280 * 28 * 28,
    )
    processor.tokenizer.padding_side = "left"

    print(f" Loading model …")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"   Model loaded: {total_params:.1f}B parameters")

    print("Building datasets …")
    train_ds = ViolenceDataset(cfg.train_file, processor, cfg.max_seq_len)
    val_ds   = ViolenceDataset(cfg.val_file,   processor, cfg.max_seq_len)
    print(f"   Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    training_args = TrainingArguments(
        output_dir                  = cfg.output_dir,
        num_train_epochs            = cfg.num_epochs,
        per_device_train_batch_size = cfg.per_device_train_batch_size,
        per_device_eval_batch_size  = 1,
        gradient_accumulation_steps = cfg.gradient_accumulation_steps,
        learning_rate               = cfg.learning_rate,
        weight_decay                = cfg.weight_decay,
        warmup_ratio                = cfg.warmup_ratio,
        max_grad_norm               = cfg.max_grad_norm,
        bf16                        = cfg.bf16,
        fp16                        = cfg.fp16,
        logging_dir                 = f"{cfg.output_dir}/logs",
        logging_steps               = cfg.logging_steps,
        eval_strategy               = "steps",
        eval_steps                  = cfg.eval_steps,
        save_strategy               = "steps",
        save_steps                  = cfg.save_steps,
        save_total_limit            = cfg.save_total_limit,
        load_best_model_at_end      = cfg.load_best_model_at_end,
        metric_for_best_model       = cfg.metric_for_best_model,
        greater_is_better           = False,
        report_to                   = ["wandb"] if cfg.use_wandb else ["none"],
        dataloader_num_workers      = 4,
        remove_unused_columns       = False,
        gradient_checkpointing      = True,
        optim                       = "adamw_torch_fused",
        lr_scheduler_type           = "cosine",
        ddp_find_unused_parameters  = False,
    )

    trainer = Trainer(
        model           = model,
        args            = training_args,
        train_dataset   = train_ds,
        eval_dataset    = val_ds,
        data_collator   = lambda b: collate_fn(b, pad_id),
        compute_metrics = compute_metrics,
        tokenizer       = processor,
    )

    print("Starting training …")
    trainer.train()

    final_dir = f"{cfg.output_dir}/final"
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)
    print(f"Model saved to {final_dir}")

    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
