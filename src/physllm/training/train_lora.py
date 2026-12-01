"""LoRA supervised fine-tuning of Qwen3-8B on verified (prompt, response) pairs.

The prompt is rendered with the same chat template and system prompt used at evaluation time
(physllm.inference.generate.build_prompt, non-thinking mode), and the loss is applied to the response only.

    python -m physllm.training.train_lora --model $ROOT/models/Qwen3-8B --data data/sft/distill.jsonl \
        --out $ROOT/ckpt/sft_r16 --rank 16 --epochs 2
"""
from __future__ import annotations

import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-data", help="optional held-out SFT jsonl for eval loss")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", help="continue training from an existing adapter (else fresh LoRA)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", choices=("code", "spec"), default="code", help="system prompt (see inference.generate)")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from ..inference.generate import build_prompt

    tok = AutoTokenizer.from_pretrained(a.model)
    end = "<|im_end|>"

    def load(path):
        with open(path) as fh:
            rows = [json.loads(l) for l in fh]
        if a.limit:
            rows = rows[: a.limit]
        return Dataset.from_list([{"prompt": build_prompt(tok, r["prompt"], thinking=False, task=a.task),
                                   "completion": r["response"].strip() + end + "\n"} for r in rows])

    train = load(a.data)
    val = load(a.val_data) if a.val_data else None
    lens = sorted(len(tok(p + c).input_ids) for p, c in zip(train["prompt"], train["completion"]))
    print(f"train rows {len(train)}; tokens p50={lens[len(lens) // 2]} p95={lens[int(.95 * len(lens))]} max={lens[-1]}",
          flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_config = None
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=a.dropout,
                                 target_modules="all-linear", task_type="CAUSAL_LM")

    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=a.batch, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.03,  # <1 = ratio
        weight_decay=0.0, bf16=True, gradient_checkpointing=True, max_length=a.max_length,
        completion_only_loss=True, packing=False, logging_steps=5, save_strategy="no",
        eval_strategy="epoch" if val is not None else "no", report_to="none", seed=a.seed,
        dataloader_num_workers=2,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=val, processing_class=tok,
                         peft_config=peft_config)
    t0 = time.time()
    res = trainer.train()
    dt = time.time() - t0
    trainer.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    info = {"train_seconds": dt, "metrics": res.metrics, "args": vars(a), "n_train": len(train),
            "token_lengths": {"p50": lens[len(lens) // 2], "max": lens[-1]},
            "log_history": trainer.state.log_history,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(os.path.join(a.out, "train_info.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(f"done in {dt / 60:.1f} min, peak mem {info['peak_mem_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
