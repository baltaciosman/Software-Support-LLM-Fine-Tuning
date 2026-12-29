[🇹🇷 Türkçe versiyon](README.tr.md)

# Software Support LLM Fine-Tuning

Corporate IT and software support teams repeatedly answer routine technical tickets that require consistent, step-by-step guidance. This project provides a 4-bit QLoRA fine-tuning, dataset validation, and inference pipeline that adapts `Qwen/Qwen2.5-1.5B-Instruct` to act as a Turkish corporate software support specialist on consumer GPU hardware.

## Key Features

- **4-Bit QLoRA Fine-Tuning (`train.py`)**: Quantizes `Qwen/Qwen2.5-1.5B-Instruct` using BitsAndBytes NF4 double quantization and trains LoRA adapters (`r=8`, `lora_alpha=16`) on attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) via `trl.SFTTrainer`.
- **Low-VRAM & Float16 Hardware Compatibility**: Uses `batch_size=1` with `gradient_accumulation_steps=4`, `paged_adamw_32bit`, and an explicit pre-training pass casting any `bfloat16` parameters and buffers to `float16` for GPUs without native BF16 support.
- **ChatML Dataset Validation (`kontrol.py`)**: Verifies JSONL syntax and Qwen ChatML `messages` schema before training to catch malformed entries early.
- **Tuned Inference Script (`test.py`)**: Loads the saved LoRA adapter (`yazilim_botu_son`) onto the base model and generates bounded responses using `temperature=0.6`, `top_p=0.90`, `top_k=40`, and `repetition_penalty=1.0`.
- **Privacy-Safe Sample Data (`ornek_veri_seti.jsonl`)**: The original 800-entry corporate ticket dataset is excluded under NDA; a synthetic ChatML sample file is included to document the expected schema.

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- PEFT (LoRA)
- TRL (`SFTTrainer`)
- BitsAndBytes (4-bit NF4 quantization)
- Hugging Face Datasets

## Architecture / Preview

```text
ChatML JSONL Dataset ──► kontrol.py (Schema Validation)
                                │
                                ▼
Qwen2.5-1.5B-Instruct + 4-bit NF4 + LoRA ──► train.py (SFTTrainer) ──► yazilim_botu_son/
                                                                              │
                                                                              ▼
                                                            test.py (PEFT Inference on CUDA)
```

<!-- TODO: Add screenshot here -->

## Quick Start

1. **Clone the repository and install dependencies** (CUDA-enabled PyTorch environment required):

```bash
git clone https://github.com/baltaciosman/Software-Support-LLM-Fine-Tuning.git
cd Software-Support-LLM-Fine-Tuning
pip install torch transformers datasets peft trl bitsandbytes accelerate
```

2. **Prepare the dataset** (`train.py` and `kontrol.py` read `final_qwen_egitim_verisi.jsonl`; to test the pipeline with the included synthetic sample):

```bash
cp ornek_veri_seti.jsonl final_qwen_egitim_verisi.jsonl
```

3. **Validate the JSONL dataset format**:

```bash
python kontrol.py
```

4. **Run LoRA fine-tuning** (saves the adapter and tokenizer to `yazilim_botu_son/`):

```bash
python train.py
```

5. **Run inference with the fine-tuned adapter**:

```bash
python test.py
```
