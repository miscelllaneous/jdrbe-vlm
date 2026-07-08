"""BF16 LoRA fine-tuning tutorial for Gemma-4-31B-it on 1 GPU (96GB VRAM).

Dataset: dair-ai/emotion (6 classes, English tweets)
         Auto-downloaded from Hugging Face Hub.
"""

import torch
import torch.nn as nn

# --- Patch Gemma4ClippableLinear → nn.Linear (peft#3129) ---
from transformers.models.gemma4 import modeling_gemma4


class PatchedClippableLinear(nn.Linear):
    def __init__(self, config, in_features, out_features):
        nn.Linear.__init__(self, in_features, out_features, bias=False)
        self.use_clipped_linears = getattr(config, "use_clipped_linears", False)
        if self.use_clipped_linears:
            self.register_buffer("input_min", torch.tensor(-float("inf")))
            self.register_buffer("input_max", torch.tensor(float("inf")))
            self.register_buffer("output_min", torch.tensor(-float("inf")))
            self.register_buffer("output_max", torch.tensor(float("inf")))

    def forward(self, x):
        if self.use_clipped_linears:
            x = torch.clamp(x, self.input_min, self.input_max)
        out = nn.Linear.forward(self, x)
        if self.use_clipped_linears:
            out = torch.clamp(out, self.output_min, self.output_max)
        return out


modeling_gemma4.Gemma4ClippableLinear = PatchedClippableLinear
# --- End patch ---

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
from datasets import load_dataset

MODEL_PATH = "/path/to/your/gemma-4-31B-it"  # or "google/gemma-4-31B-it" to download from Hub
OUTPUT_DIR = "./output_bf16"

LABEL_MAP = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}

# ── 1. Dataset (auto-download) ──
print("Downloading dataset: dair-ai/emotion ...")
ds = load_dataset("dair-ai/emotion", split="train[:100]")  # 100 samples for demo


def format_chat(example):
    label = LABEL_MAP[example["label"]]
    example["text"] = (
        f"<start_of_turn>user\n"
        f'Classify the emotion of this tweet: "{example["text"]}"\n'
        f"<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"{label}<end_of_turn>"
    )
    return example


ds = ds.map(format_chat)

# ── 2. Model (BF16, no quantization) ──
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading model (BF16, ~62GB)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    trust_remote_code=True,
    dtype=torch.bfloat16,
)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

# ── 3. LoRA ──
peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()


# ── 4. Tokenize ──
def tokenize(example):
    out = tokenizer(
        example["text"], truncation=True, max_length=256, padding="max_length"
    )
    out["labels"] = out["input_ids"].copy()
    return out


tokenized = ds.map(tokenize, remove_columns=ds.column_names)

# ── 5. Train ──
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    max_grad_norm=1.0,
    warmup_steps=5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
)

print("Training...")
trainer.train()

print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done. Adapter saved to {OUTPUT_DIR}")

# ── Benchmark results (RTX PRO 6000 Blackwell 96GB , gemma-4-31B-it BF16) ──
#
# | r  | batch | grad_accum | trainable         | Peak VRAM | samples/s | loss (100 samples, 1ep) |
# |----|-------|------------|-------------------|-----------|-----------|-------------------------|
# | 16 |   1   |     4      | 21.9M  (0.07%)    | 64.1 GB   | 2.8       | 22.0 → 19.8            |
# | 32 |   2   |     4      | 43.8M  (0.14%)    | 65.6 GB   | 3.3       | 20.97 avg               |
#
