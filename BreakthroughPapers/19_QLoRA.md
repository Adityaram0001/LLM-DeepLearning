# QLoRA: Efficient Finetuning of Quantized Language Models (2023)

**Authors:** Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer

**Institution:** University of Washington

**Paper Link:** https://arxiv.org/abs/2305.14314

**The Accessibility Paper:** Made it possible to fine-tune a 65B parameter model on a single 48GB GPU by combining 4-bit quantization with LoRA.

---

## Core Innovation

QLoRA introduces three technical innovations that together enable fine-tuning massive models on consumer hardware:

```
Standard Fine-tuning LLaMA-65B: ~780 GB GPU memory → 10+ A100s
LoRA Fine-tuning LLaMA-65B: ~130 GB GPU memory → 2 A100s
QLoRA Fine-tuning LLaMA-65B: ~48 GB GPU memory → 1 A100! (or 2 RTX 4090s)
```

---

## Three Innovations

### 1. 4-bit NormalFloat (NF4) Quantization

```
Key insight: Neural network weights are approximately normally distributed

Standard INT4: Equally spaced quantization levels
NF4: Quantization levels match normal distribution quantiles

For N(0,1), the 16 quantization levels are placed at:
[-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]

Information-theoretically optimal for normally distributed data!
Minimizes quantization error for weight distributions
```

### 2. Double Quantization

```
1st quantization: Weights FP16 → NF4
   Each block of 64 weights shares one FP32 scaling factor (4 bytes)
   Memory per weight: 4 bits + 4/(64) bytes = 4.5 bits

2nd quantization: Quantize the scaling factors themselves!
   FP32 scaling factors → FP8 (8-bit float)
   Memory per weight: 4 bits + 8/(64) bits = 4.127 bits

Saves 0.373 bits per parameter
For 65B model: 0.373 × 65B / 8 = ~3 GB savings
```

### 3. Paged Optimizers

```
Problem: Optimizer states (Adam m, v) can cause OOM spikes
During gradient checkpointing, memory spikes are unpredictable

Solution: Paged optimizers using NVIDIA unified memory
- Automatically page optimizer states between GPU and CPU
- When GPU memory is full, least-recently-used pages evict to CPU
- When needed, pages are fetched back to GPU

Like virtual memory for GPU!
Prevents OOM crashes during training spikes
```

---

## Training Setup

```python
# QLoRA training (simplified)
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",        # NormalFloat 4-bit
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,    # Double quantization
)

# Load model in 4-bit
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    quantization_config=bnb_config,
)

# Add LoRA adapters (trained in BF16)
lora_config = LoraConfig(r=64, lora_alpha=16, target_modules="all-linear")
model = get_peft_model(model, lora_config)

# Train! Fits on single 48GB GPU
trainer.train()
```

---

## Results

### Quality Preservation

```
LLaMA-65B on MMLU (5-shot):

Full FP16 fine-tuning: 63.4% (theoretical, too expensive)
QLoRA (NF4 + LoRA r=64): 63.9% ← Matches or exceeds!
QLoRA (FP4 + LoRA r=64): 63.5%
QLoRA (INT4 + LoRA r=64): 62.8%

NF4 is the best quantization scheme for fine-tuning
```

### Guanaco Model (QLoRA fine-tuned)

```
Guanaco-65B (QLoRA fine-tuned on OASST1):
- Achieves 99.3% of ChatGPT performance on Vicuna benchmark!
- Trained in 24 hours on a single 48GB GPU
- Only 524 MB of LoRA weights

Guanaco-33B: 97.8% of ChatGPT
Guanaco-7B: 83.1% of ChatGPT
```

### Data Efficiency

```
Guanaco was trained on only 9,846 examples!
(OASST1 dataset - high quality human conversations)

Quality > Quantity for fine-tuning
```

---

## 15-Point Quick Summary

1. **4-bit NF4 quantization** — information-optimal for normal distributions
2. **Double quantization** — quantize the quantization constants (saves 3 GB)
3. **Paged optimizers** — prevent OOM via GPU/CPU memory paging
4. **65B model on single 48GB GPU** — previously needed 10+ GPUs
5. **Matches 16-bit fine-tuning quality** on benchmarks
6. **Guanaco-65B: 99.3% of ChatGPT** trained in 24 hours
7. **LoRA adapters trained in BF16** on top of NF4 base
8. **Only 524 MB checkpoint** for 65B model fine-tune
9. **9,846 training examples** sufficient for strong performance
10. **NF4 > INT4 > FP4** for quantization quality
11. **bitsandbytes library** for easy implementation
12. **Democratized LLM fine-tuning** — anyone with RTX 4090 can fine-tune
13. **Block-wise quantization** with 64-element blocks
14. **Gradient checkpointing** compatible with paged optimizers
15. **Industry standard** for affordable LLM customization
