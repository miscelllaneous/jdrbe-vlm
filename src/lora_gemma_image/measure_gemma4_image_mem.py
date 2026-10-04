"""Peak GPU memory of gemma-4-31B-it (BF16) with image input on one 96-GB GPU.

Two modes, each run as a separate process so that the peaks do not mix:

  infer : generate answers to radiology image questions (1 or several images per prompt)
  lora  : LoRA fine-tuning on image-question-answer triples

Dataset: flaviagiammarino/vqa-rad (VQA-RAD; radiology images with questions and
answers), downloaded from the Hugging Face Hub.

LoRA is applied to the attention projections (q_proj, v_proj) of the language model
only. The vision tower is left untouched and frozen: its linear layers are wrapped
in Gemma4ClippableLinear, which PEFT cannot adapt (peft#3129), and replacing that
class with nn.Linear (as src/lora_gemma/train_lora_bf16.py does for its text-only run) makes the
vision-tower weights fail to load. The loss is computed on the answer tokens only.

Reported for each run: torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved,
and the memory in use reported by nvidia-smi at the end, appended to results.jsonl.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python measure_gemma4_image_mem.py --mode check
    CUDA_VISIBLE_DEVICES=0 uv run python measure_gemma4_image_mem.py --mode infer --images 1
    CUDA_VISIBLE_DEVICES=0 uv run python measure_gemma4_image_mem.py --mode lora --rank 16 --batch 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch


from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_PATH = "/mnt/data/models/gemma-4-31b-it-BF16"
DATASET = "flaviagiammarino/vqa-rad"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.jsonl"


def gib(x: int) -> float:
    return round(x / 1e9, 2)


def nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout
        import os
        for line in out.splitlines():
            pid, used = (s.strip() for s in line.split(","))
            if int(pid) == os.getpid():
                return int(used)
    except Exception:
        pass
    return None


def record(row: dict) -> None:
    row["allocated_peak_gb"] = gib(torch.cuda.max_memory_allocated())
    row["reserved_peak_gb"] = gib(torch.cuda.max_memory_reserved())
    row["nvidia_smi_used_mib"] = nvidia_smi_used_mib()
    row["gpu"] = torch.cuda.get_device_name(0)
    row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("RESULT", json.dumps(row, ensure_ascii=False))


def build_messages(example: dict, n_images: int, with_answer: bool) -> list:
    content = [{"type": "image", "image": example["image"].convert("RGB")} for _ in range(n_images)]
    content.append({"type": "text", "text": example["question"]})
    msgs = [{"role": "user", "content": content}]
    if with_answer:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": str(example["answer"])}]})
    return msgs


def encode(processor, example: dict, n_images: int, with_answer: bool,
           generation_prompt: bool | None = None) -> dict:
    if generation_prompt is None:
        generation_prompt = not with_answer
    return processor.apply_chat_template(
        build_messages(example, n_images, with_answer),
        add_generation_prompt=generation_prompt,
        tokenize=True, return_dict=True, return_tensors="pt")


def load_model():
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map={"": 0})
    print(f"loaded in {time.time() - t0:.0f} s; allocated {gib(torch.cuda.memory_allocated())} GB")
    return model


def mode_check(args) -> None:
    """No GPU needed: dataset, processor, and token counts."""
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    ds = load_dataset(DATASET, split=f"train[:{args.samples}]")
    print(ds)
    for n_images in (1, 4):
        lens = [encode(processor, ds[i], n_images, True)["input_ids"].shape[1] for i in range(8)]
        print(f"images per prompt = {n_images}: sequence lengths of 8 samples = {lens}")
    enc = encode(processor, ds[0], 1, True)
    print({k: (tuple(v.shape), str(v.dtype)) for k, v in enc.items()})
    print("image size of sample 0:", ds[0]["image"].size)


def mode_infer(args) -> None:
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    ds = load_dataset(DATASET, split=f"train[:{args.samples}]")
    model = load_model().eval()
    after_load = gib(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    n_in, n_out, t0 = [], [], time.time()
    for i in range(args.samples):
        enc = encode(processor, ds[i], args.images, False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 min_new_tokens=args.max_new_tokens, do_sample=False)
        n_in.append(enc["input_ids"].shape[1])
        n_out.append(out.shape[1] - enc["input_ids"].shape[1])
    record({"mode": "infer", "images_per_prompt": args.images, "samples": args.samples,
            "input_tokens_max": max(n_in), "new_tokens": max(n_out),
            "weights_allocated_gb": after_load, "seconds": round(time.time() - t0, 1)})


def mode_lora(args) -> None:
    from peft import LoraConfig, get_peft_model

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    pad_id = processor.tokenizer.pad_token_id
    n_header = len(processor.tokenizer("<|turn>model\n", add_special_tokens=False)["input_ids"])
    ds = load_dataset(DATASET, split=f"train[:{args.samples}]")
    model = load_model()
    after_load = gib(torch.cuda.memory_allocated())
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable {trainable / 1e6:.1f}M of {total / 1e9:.2f}B")

    def collate(idx: list[int]) -> dict:
        encs = [encode(processor, ds[i], args.images, True) for i in idx]
        # Tokens up to and including the model-turn header are not scored. The generation
        # prompt of the chat template cannot be used for this length: it appends an empty
        # thinking channel that is absent from the training sequence.
        n_prompt = [encode(processor, ds[i], args.images, False, generation_prompt=False)
                    ["input_ids"].shape[1] + n_header for i in idx]
        width = max(e["input_ids"].shape[1] for e in encs)
        batch: dict = {}
        ids = torch.full((len(encs), width), pad_id, dtype=torch.long)
        att = torch.zeros((len(encs), width), dtype=torch.long)
        for r, e in enumerate(encs):
            n = e["input_ids"].shape[1]
            ids[r, :n], att[r, :n] = e["input_ids"][0], 1
        batch["input_ids"], batch["attention_mask"] = ids, att
        labels = ids.clone()
        labels[att == 0] = -100
        for r, n in enumerate(n_prompt):
            labels[r, :n] = -100
        assert (labels != -100).any(dim=1).all(), "a sample has no scored tokens"
        batch["labels"] = labels
        for k in encs[0]:
            if k in ("input_ids", "attention_mask"):
                continue
            per_token = all(e[k].dim() == 2 and e[k].shape[1] == e["input_ids"].shape[1] for e in encs)
            if per_token:   # e.g. mm_token_type_ids: one value per token, pad to the batch width
                tt = torch.zeros((len(encs), width), dtype=encs[0][k].dtype)
                for r, e in enumerate(encs):
                    tt[r, : e[k].shape[1]] = e[k][0]
                batch[k] = tt
            else:           # image tensors: concatenate over images
                batch[k] = torch.cat([e[k] for e in encs], dim=0)
        return batch

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    order = list(range(args.samples))
    seq_max, losses, t0 = 0, [], time.time()
    steps = 0
    for b in range(0, len(order), args.batch):
        batch = collate(order[b: b + args.batch])
        seq_max = max(seq_max, batch["input_ids"].shape[1])
        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        (loss / args.grad_accum).backward()
        losses.append(loss.item())
        steps += 1
        if steps % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
    dt = time.time() - t0
    record({"mode": "lora", "rank": args.rank, "batch": args.batch, "grad_accum": args.grad_accum,
            "images_per_sample": args.images, "samples": args.samples, "seq_len_max": seq_max,
            "trainable_params_m": round(trainable / 1e6, 1), "weights_allocated_gb": after_load,
            "loss_first": round(losses[0], 3), "loss_last": round(sum(losses[-5:]) / 5, 3),
            "samples_per_s": round(args.samples / dt, 2)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "infer", "lora"], required=True)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--images", type=int, default=1, help="images per prompt (the image is repeated)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()
    {"check": mode_check, "infer": mode_infer, "lora": mode_lora}[args.mode](args)


if __name__ == "__main__":
    main()
