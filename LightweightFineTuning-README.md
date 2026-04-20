# Lightweight Fine-Tuning with LoRA

Fine-tuning a GPT-2 model for SMS spam classification using Parameter-Efficient Fine-Tuning (PEFT) with Low-Rank Adaptation (LoRA). The goal was to adapt a large pre-trained language model to a specific classification task without retraining all 124M parameters — keeping compute costs low while achieving strong accuracy gains.

---

## Why LoRA?

Full fine-tuning of LLMs is expensive — it requires updating every parameter in the model, which demands significant GPU memory and time. LoRA sidesteps this by injecting small, trainable rank-decomposition matrices into the attention layers, leaving the original weights frozen.

This matters in practice: teams building on top of foundation models often can't afford to fine-tune the full model for every use case. LoRA makes domain-specific adaptation accessible without large infrastructure.

---

## What this project does

1. **Loads a pre-trained GPT-2 model** and evaluates its baseline performance on a binary classification task (spam vs. ham SMS messages)
2. **Applies LoRA** via Hugging Face `peft`, targeting GPT-2's attention projection layers (`c_attn`, `c_proj`)
3. **Fine-tunes** the adapted model on the SMS Spam dataset
4. **Compares** fine-tuned performance against the baseline

---

## Stack

| Component | Choice |
|---|---|
| Base model | GPT-2 (124M params) |
| PEFT technique | LoRA (`r=8`, `alpha=32`) |
| Dataset | [SMS Spam Collection](https://huggingface.co/datasets/sms_spam) |
| Frameworks | `transformers`, `peft`, `datasets`, `evaluate` |
| Task | Binary sequence classification (spam / ham) |

---

## Key design decisions

- **`r=8` rank** — keeps trainable parameter count low (~0.1% of total model params) while preserving representational capacity for this task
- **Target modules: `c_attn` + `c_proj`** — these are GPT-2's core attention projections; adapting them captures the most task-relevant signal
- **EOS token as pad token** — GPT-2 has no native pad token; reusing EOS is standard practice for classification tasks
- **90/10 train-test split** with fixed seed for reproducibility

---

## Results

| Model | Test Accuracy |
|---|---|
| GPT-2 baseline (no fine-tuning) | ~50% (near random) |
| GPT-2 + LoRA fine-tuned | **~98%** |

The baseline model has no classification head trained for this task, so it performs near chance. After LoRA fine-tuning — updating only a fraction of parameters — the model achieves strong accuracy on an imbalanced real-world dataset.

---

## Setup

```bash
pip install transformers datasets peft evaluate scikit-learn
```

Then run the notebook top to bottom: `LightweightFineTuning.ipynb`

---

## Takeaway

LoRA enables high-quality domain adaptation at a fraction of the cost of full fine-tuning. For product teams evaluating LLM customization strategies, this approach is worth understanding — it significantly lowers the barrier to building task-specific models on top of foundation models.
