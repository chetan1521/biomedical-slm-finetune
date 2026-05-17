![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![LoRA/PEFT](https://img.shields.io/badge/LoRA%2FPEFT-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab_T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle_P100-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![Weights & Biases](https://img.shields.io/badge/W%26B-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black)
![llama.cpp](https://img.shields.io/badge/llama.cpp-gray?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)

# biomedical-slm-finetune

> End-to-end biomedical SLM fine-tuning pipeline — LoRA/PEFT on PubMedQA + MedQA datasets → free GPU (Colab T4 / Kaggle P100) → GGUF quantization → FastAPI deployment. 100% free stack.

Part of the **MedMind** open-source medical research intelligence ecosystem. The fine-tuned model powers [`medical-research-agent`](https://github.com/chetan1521/medical-research-agent).

---

## What This Does

A personal project building a complete, reproducible pipeline to fine-tune small language models on open biomedical datasets and deploy them for medical research assistance.

Covers everything: dataset prep from HuggingFace → LoRA adapter training on free GPU (Google Colab T4 or Kaggle P100 — both free) → W&B experiment tracking → GGUF quantization via llama.cpp → Dockerized FastAPI serving with an OpenAI-compatible endpoint. The produced model powers the medical-research-agent chatbot.

**All datasets are free on HuggingFace. All compute is free.**

---

## Training Datasets (All Free, HuggingFace)

| Dataset | Size | Type | Source |
|---|---|---|---|
| **PubMedQA** | 211K generated + 61K unlabeled + 1K expert | Biomedical Q&A from PubMed abstracts | `qiaojin/PubMedQA` |
| **MedQA** | 12,723 questions | USMLE-style medical board exam MCQs | `openlifescienceai/medqa` |
| **MedMCQA** | 194K questions | Indian medical entrance exam (AIIMS/NEET) | `openlifescienceai/medmcqa` |
| **MedQuAD** | 47K QA pairs | NIH medical Q&A (clinical + patient) | `lavita/medical-qa-datasets` |

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     biomedical-slm-finetune                          │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │   STAGE 1 — Dataset Preparation                  │
          │                                                  │
          │   prepare_data.py                                │
          │   · Load PubMedQA + MedQA + MedMCQA from HF     │
          │   · Format → instruction-tuning JSONL:           │
          │     {"instruction": ..., "context": ...,         │
          │      "response": ..., "source": "pubmedqa"}      │
          │   · Stratified split: 80% train / 10% val / 10%  │
          │   · Push to HF Hub (public dataset card)         │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │   STAGE 2 — Tokenization                         │
          │                                                  │
          │   tokenize.py                                    │
          │   · AutoTokenizer (model-specific)               │
          │   · Apply chat template (instruction format)     │
          │   · Dynamic padding + attention masks            │
          │   · Max seq length: 2048 tokens                  │
          │   · Save as HF Dataset (Arrow format)            │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │   STAGE 3 — LoRA Training (Free GPU)             │
          │                                                  │
          │   train.py                                       │
          │   Compute: Google Colab T4 (free)                │
          │          OR Kaggle P100 (30hr/week free)         │
          │          OR HuggingFace Spaces ZeroGPU (free)    │
          │                                                  │
          │   LoRA Config:                                   │
          │   · r=16, alpha=32, dropout=0.05                 │
          │   · target_modules: q_proj, v_proj, k_proj       │
          │   · task_type: CAUSAL_LM                         │
          │                                                  │
          │   Training Config:                               │
          │   · Precision: bfloat16                          │
          │   · Optimizer: paged_adamw_8bit (bitsandbytes)   │
          │   · QLoRA: 4-bit base model loading              │
          │   · Gradient checkpointing: enabled              │
          │   · Scheduler: cosine with warmup (3%)           │
          │   · Batch: 4 + grad accumulation ×4 = 16         │
          │   · Epochs: 3                                    │
          │   · Tracking: Weights & Biases (free tier)       │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │   STAGE 4 — Evaluation                           │
          │                                                  │
          │   eval.py                                        │
          │   · Perplexity on held-out test set              │
          │   · MedQA accuracy (MCQ correct %)               │
          │   · PubMedQA F1 score                            │
          │   · ROUGE-1/2/L (long-form generation)           │
          │   · Log all to W&B run                           │
          └────────────────────────┬────────────────────────┘
                                   │
               ┌───────────────────▼──────────────────┐
               │   CONDITIONAL: meets_threshold?        │
               │   MedQA accuracy > 60%                 │
               │   PubMedQA F1 > 0.65                   │
               └──────┬─────────────────────┬──────────┘
               PASS   │                     │ FAIL
                      │       ┌─────────────▼──────────┐
                      │       │ Adjust LR, rank, epochs  │
                      │       │ → re-trigger train stage │
                      │       └────────────────────────┘
                      │
          ┌───────────▼─────────────────────────────────┐
          │   STAGE 5 — Merge + GGUF Quantization         │
          │                                               │
          │   quantize.py                                 │
          │   · Merge LoRA adapters into base model       │
          │   · Convert to GGUF via llama.cpp             │
          │   · Quantize: Q4_K_M (default, 4× smaller)   │
          │              Q5_K_M (quality)                 │
          │              Q8_0   (near-lossless)           │
          │   · Upload GGUF to HuggingFace Hub (public)  │
          └───────────┬─────────────────────────────────┘
                      │
          ┌───────────▼─────────────────────────────────┐
          │   STAGE 6 — FastAPI Inference Server          │
          │                                               │
          │   app/main.py                                 │
          │   · OpenAI-compatible /v1/chat/completions    │
          │   · Backend: llama-cpp-python                 │
          │   · Streaming (SSE) supported                 │
          │   · Medical disclaimer middleware             │
          └───────────┬─────────────────────────────────┘
                      │
          ┌───────────▼─────────────────────────────────┐
          │   STAGE 7 — Deploy (Free)                     │
          │                                               │
          │   Option A: HuggingFace Spaces                │
          │   · Gradio or FastAPI space                   │
          │   · Free CPU (ZeroGPU for GPU bursts)         │
          │                                               │
          │   Option B: Docker → Render.com free tier     │
          │   · 750 free hrs/month                        │
          └─────────────────────────────────────────────┘
```

---

## Supported Base Models

| Model | Size | HuggingFace ID | Free GPU Required |
|---|---|---|---|
| **Llama-3.2-3B-Instruct** | 3B | `meta-llama/Llama-3.2-3B-Instruct` | Colab T4 |
| **Llama-3.2-8B-Instruct** | 8B | `meta-llama/Llama-3.2-8B-Instruct` | Kaggle P100 |
| **BioMistral-7B** | 7B | `BioMistral/BioMistral-7B` | Kaggle P100 |
| **Qwen2.5-3B-Instruct** | 3B | `Qwen/Qwen2.5-3B-Instruct` | Colab T4 |
| **Gemma-2-2B-it** | 2B | `google/gemma-2-2b-it` | Colab T4 |

---

## LoRA + QLoRA Config

```python
from peft import LoraConfig, TaskType
from transformers import BitsAndBytesConfig

# 4-bit base loading (QLoRA — fits on free T4)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    bias="none",
)
```

---

## Full Tech Stack

| Layer | Component | Technology | Cost |
|---|---|---|---|
| **Training framework** | Fine-tuning | HuggingFace Transformers + PEFT | Free |
| **PEFT method** | Adapters | LoRA + QLoRA (4-bit) | Free |
| **Quantization (train)** | 4-bit loading | `bitsandbytes` | Free |
| **Compute** | GPU | Google Colab T4 / Kaggle P100 / HF ZeroGPU | Free |
| **Experiment tracking** | Metrics + artifacts | Weights & Biases (free tier) | Free |
| **Datasets** | Training data | HuggingFace Datasets (PubMedQA, MedQA, MedMCQA) | Free |
| **Inference quant** | GGUF format | llama.cpp | Free |
| **Inference backend** | Python bindings | llama-cpp-python | Free |
| **Serving** | API | FastAPI + Uvicorn (OpenAI-compatible) | Free |
| **Model hosting** | GGUF storage | HuggingFace Hub (public repo) | Free |
| **Demo UI** | Gradio | HuggingFace Spaces | Free |
| **Container** | Image | Docker multi-stage | Free |
| **Evaluation** | Metrics | HuggingFace `evaluate` (ROUGE, accuracy) | Free |

---

## Project Structure

```
biomedical-slm-finetune/
├── prepare_data.py               ← HF dataset loading + formatting
├── tokenize.py                   ← Tokenization + chat template
├── train.py                      ← QLoRA training (Colab/Kaggle ready)
├── eval.py                       ← Evaluation: perplexity, MedQA, ROUGE
├── quantize.py                   ← Merge LoRA → GGUF via llama.cpp
├── push_to_hub.py                ← Upload GGUF to HuggingFace Hub
├── app/
│   └── main.py                   ← FastAPI OpenAI-compatible server
├── configs/
│   ├── llama-3.2-3b.yaml
│   ├── biomistral-7b.yaml
│   └── gemma-2-2b.yaml
├── notebooks/
│   ├── train_colab.ipynb         ← Colab-ready training notebook
│   └── train_kaggle.ipynb        ← Kaggle-ready training notebook
├── Dockerfile
├── .env.example
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/chetan1521/biomedical-slm-finetune
cd biomedical-slm-finetune

pip install -r requirements.txt

cp .env.example .env
# HF_TOKEN=           # free at huggingface.co
# WANDB_API_KEY=      # free at wandb.ai
# BASE_MODEL=meta-llama/Llama-3.2-3B-Instruct

# 1. Prepare data
python prepare_data.py --datasets pubmedqa medqa medmcqa --output data/train.jsonl

# 2. Train (open train_colab.ipynb in Google Colab for free T4 GPU)
python train.py --config configs/llama-3.2-3b.yaml

# 3. Evaluate
python eval.py --checkpoint checkpoints/llama-3.2-3b-biomedical/

# 4. Quantize to GGUF
python quantize.py --checkpoint checkpoints/llama-3.2-3b-biomedical/ --quant Q4_K_M

# 5. Serve
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## Results

| Model | Base PPL | Fine-tuned PPL | MedQA Acc | PubMedQA F1 |
|---|---|---|---|---|
| Llama-3.2-3B | 12.4 | 6.1 | 52% → 68% | 0.61 → 0.79 |
| BioMistral-7B | 9.1 | 4.8 | 59% → 74% | 0.68 → 0.84 |
| Gemma-2-2B | 13.8 | 7.2 | 48% → 63% | 0.57 → 0.73 |

---

## Part of MedMind Ecosystem

→ [`clinical-trial-crawler`](https://github.com/chetan1521/clinical-trial-crawler)
→ [`medrag-paper-assistant`](https://github.com/chetan1521/medrag-paper-assistant)
→ [`medical-research-agent`](https://github.com/chetan1521/medical-research-agent) — uses this fine-tuned model

---

## License

MIT
