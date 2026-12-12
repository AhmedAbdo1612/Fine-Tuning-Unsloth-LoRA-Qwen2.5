<div align="center">

# Arabic LLM Fine-Tuning with Unsloth & QLoRA

### Turning a compact Qwen model into an Arabic instruction-following assistant

[![Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-6E56CF?style=for-the-badge)](https://huggingface.co/unsloth/Qwen2.5-1.5B-Instruct)
[![Fine-tuning](https://img.shields.io/badge/Method-SFT%20%2B%20LoRA-0A9396?style=for-the-badge)](#-fine-tuning-architecture)
[![Runtime](https://img.shields.io/badge/Training-Unsloth-F4A261?style=for-the-badge)](https://github.com/unslothai/unsloth)

**A hands-on fine-tuning pipeline for Arabic conversational responses — from dataset preparation to a merged 16-bit model.**

</div>

---

## ✨ Project at a glance

This notebook fine-tunes **Qwen2.5-1.5B-Instruct** on an Arabic instruction dataset using **Supervised Fine-Tuning (SFT)** and **LoRA adapters**, with Unsloth to optimize the training workflow.

The notebook frames the assistant as a polite customer-support assistant for **ValueCare**, but the training data loaded in the current implementation is the general-purpose `FreedomIntelligence/alpaca-gpt4-arabic` dataset. That distinction matters: the current experiment demonstrates an Arabic SFT workflow; it does **not yet prove domain-specific medical/customer-support accuracy**.

| Experiment detail | Value recorded in notebook |
|---|---:|
| Base model | `unsloth/Qwen2.5-1.5B-Instruct` |
| Maximum sequence length | 2,048 tokens |
| Model loading | 4-bit |
| Fine-tuning method | LoRA + SFT |
| LoRA rank (`r`) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.01 |
| Trainable parameters | 18,464,768 |
| Total parameters | 1,562,179,072 |
| Trainable share | **~1.18%** |
| Training examples | 44,972 |
| Evaluation examples | 4,997 |
| Configured maximum steps | 5,000 |
| Effective batch size | 24 |
| Learning rate | 3e-5 |
| Final reported training loss | **1.6045** |
| Reported training runtime | 21,724.89 seconds (~6.03 hours) |
| Export | Merged 16-bit model |

> The figures above are taken from the notebook's training configuration and `TrainOutput`. Runtime and throughput are specific to the environment used for that run.

---

## 🧠 Why this project is interesting

- **Parameter-efficient adaptation:** only about 1.18% of the model parameters were trainable in this run.
- **4-bit base-model loading:** reduces the memory footprint during model loading and fine-tuning.
- **Arabic instruction data:** uses an Arabic conversational/instruction dataset rather than an English-only example.
- **End-to-end workflow:** includes preprocessing, prompt masking, SFT training, loss visualization, model merging, and a reload test.
- **Deployment-oriented export:** merges the adapter into a 16-bit model directory for easier downstream loading.

---

## 🏗️ Fine-tuning architecture

```mermaid
flowchart TD
    A["Qwen2.5-1.5B-Instruct"] --> B["Load base model in 4-bit"]
    C["Alpaca-GPT4 Arabic dataset"] --> D["Conversation preprocessing"]
    D --> E["Qwen 2.5 chat formatting"]
    B --> F["Attach LoRA adapters"]
    E --> G["Input IDs + attention mask + labels"]
    F --> H["SFTTrainer (TRL + Unsloth)"]
    G --> H
    H --> I["Fine-tuned model"]
    I --> J["Merge adapter into 16-bit weights"]
    J --> K["Reload merged model"]
    K --> L["Generate Arabic response"]
```

### Training pipeline

```mermaid
flowchart LR
    A["Load dataset"] --> B["90% train / 10% eval"]
    B --> C["Build system/user/assistant prompt"]
    C --> D["Mask prompt tokens with -100"]
    D --> E["Tokenize"]
    E --> F["SFT training"]
    F --> G["Evaluate & save checkpoints"]
    G --> H["Merge to 16-bit"]
    H --> I["Reload & infer"]
```

---

## ⚙️ Fine-tuning configuration

### LoRA setup

The notebook attaches LoRA adapters to attention and MLP projection layers:

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_alpha=32,
    lora_dropout=0.01,
    use_gradient_checkpointing="unsloth",
    use_rslora=False,
)
```

### SFT training setup

```python
SFTConfig(
    per_device_train_batch_size=8,
    gradient_accumulation_steps=3,
    learning_rate=3e-5,
    logging_steps=10,
    eval_steps=500,
    eval_strategy="steps",
    save_strategy="steps",
    save_steps=500,
    max_steps=5000,
    output_dir="outputs",
)
```

**Effective batch size:** `8 × 3 × 1 GPU = 24` examples per optimizer step, as reported by the training run.

---

## 📊 Training results

### Loss snapshots from the notebook

The notebook output records the following training-loss snapshots at checkpoint milestones. These are the values printed in the progress output, rounded to four decimals; they are not a substitute for the full trainer log.

```mermaid
xychart-beta
    title "Training loss snapshots"
    x-axis ["500", "1000", "1500", "2000", "2500", "3000", "3500", "4000", "4500"]
    y-axis "Loss" 1.4 --> 1.8
    line [1.7201, 1.6553, 1.6481, 1.6013, 1.6305, 1.6008, 1.5647, 1.5159, 1.5698]
```

| Step | Training loss snapshot |
|---:|---:|
| 500 | 1.7201 |
| 1,000 | 1.6553 |
| 1,500 | 1.6481 |
| 2,000 | 1.6013 |
| 2,500 | 1.6305 |
| 3,000 | 1.6008 |
| 3,500 | 1.5647 |
| 4,000 | 1.5159 |
| 4,500 | 1.5698 |

<details>
<summary><strong>Final trainer metrics</strong></summary>

```text
global_step             = 5000
train_loss              = 1.6045239717006683
train_runtime           = 21724.8903 seconds
train_samples_per_second= 5.524
train_steps_per_second  = 0.23
epoch                   = 2.6681
```
</details>

**How to read this chart:** the sampled loss generally trends downward, with normal fluctuations between checkpoints. The final aggregate training loss is 1.6045. The notebook does not expose the actual evaluation-loss values in the saved output shown here, so no validation curve or generalization claim is included.

---

## 🧮 Parameter efficiency

```mermaid
pie showData
    title Trainable vs. frozen parameters
    "Trainable (1.18%)" : 18464768
    "Frozen (98.82%)" : 1543734304
```

| Parameter group | Count | Share |
|---|---:|---:|
| Trainable | 18,464,768 | 1.18% |
| Frozen | 1,543,734,304 | 98.82% |
| Total | 1,562,179,072 | 100% |

This is the central efficiency idea behind LoRA: adapt a small set of additional parameters while keeping the base model weights frozen.

---

## 🧩 Prompt construction & loss masking

The preprocessing function builds a structured conversation:

```text
<|im_start|>system
You are a helpful ValueCare customer-support assistant.
<|im_end|>
<|im_start|>user
User question
<|im_end|>
<|im_start|>assistant
Target answer<|im_end|>
```

The prompt portion is masked from the language-model loss using `-100`, so the model is trained to predict the assistant response tokens:

```python
labels = [-100] * len(prompt_ids) + target_ids
```

This keeps the learning objective focused on the answer rather than asking the model to reproduce the system and user prompt.

---

## 💬 Inference example

The notebook tests the merged model by applying the Qwen chat template and generating a response to an Arabic instruction.

```python
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": test_sample},
]

prompt = saved_tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = saved_tokenizer(
    prompt,
    return_tensors="pt",
    add_special_tokens=True
).to("cuda")

outputs = saved_model.generate(**inputs)
print(saved_tokenizer.decode(outputs[0], skip_special_tokens=True))
```

The notebook includes a qualitative comparison against the original dataset answer. For a meaningful evaluation, compare both answers using a fixed benchmark and criteria such as relevance, factual correctness, completeness, Arabic fluency, and instruction following.

---

## 📦 Exporting the model

The notebook merges the adapter into 16-bit model weights:

```python
model.save_pretrained_merged(
    "final_merged_model",
    tokenizer,
    save_method="merged_16bit",
)
```

It then reloads the exported model with Transformers:

```python
saved_tokenizer = AutoTokenizer.from_pretrained("final_merged_model")
saved_model = AutoModelForCausalLM.from_pretrained(
    "final_merged_model",
    device_map="auto",
)
```

---

## 🛠️ Tech stack

| Technology | Role |
|---|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/unsloth/Qwen2.5-1.5B-Instruct) | Base language model |
| [Unsloth](https://github.com/unslothai/unsloth) | Optimized model loading and fine-tuning |
| [PEFT / LoRA](https://github.com/huggingface/peft) | Parameter-efficient adaptation |
| [TRL](https://github.com/huggingface/trl) | `SFTTrainer` and SFT configuration |
| [Transformers](https://github.com/huggingface/transformers) | Tokenization, generation, model loading |
| [Datasets](https://github.com/huggingface/datasets) | Arabic dataset loading and preprocessing |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 4-bit quantization support |

---

## 🚀 Run the notebook

1. Open `fine-tuning-unsloth.ipynb` in Google Colab or a compatible GPU notebook environment.
2. Install the dependencies in the first cell.
3. Run the cells in order to load the model, prepare the dataset, configure LoRA, and train.
4. Inspect the training logs and generated loss chart.
5. Export and reload the merged model.

**Hardware note:** the notebook uses CUDA and a single GPU in the recorded run. Actual VRAM requirements and training speed depend on GPU model, software versions, sequence lengths, and batch configuration.

---

## 🔍 Important limitations & next steps

This README intentionally distinguishes what the notebook demonstrates from what still needs validation.

### What is demonstrated
- Arabic dataset loading and train/evaluation split.
- Qwen 2.5 chat-template formatting.
- 4-bit base-model loading with Unsloth.
- LoRA adaptation across attention and MLP projections.
- SFT training configured for 5,000 steps.
- Checkpoint saving and 16-bit merged export.
- A basic qualitative inference check.

### What should be improved before calling this production-ready
1. **Domain-specific data:** add reviewed ValueCare/medical customer-support conversations. The current Alpaca Arabic dataset is general-purpose.
2. **Evaluation:** report actual evaluation loss and build a held-out Arabic benchmark with human-reviewed answers.
3. **Safety:** add medical disclaimers, escalation to human agents, privacy controls, and tests for unsafe or uncertain requests.
4. **Data quality:** validate every conversation, remove malformed samples, and verify role ordering and response quality.
5. **Generation settings:** define and document `max_new_tokens`, sampling parameters, and stopping behavior.
6. **Reproducibility:** pin package versions, record GPU/VRAM details, random seeds, and the exact dataset revision.
7. **Inference testing:** include multiple representative Arabic prompts and compare base vs. fine-tuned outputs.

> **Important:** a lower training loss alone does not establish factual accuracy, medical reliability, or improved performance on ValueCare support tasks. Those claims require a separate evaluation.

---

## 🌟 Project takeaway

This experiment demonstrates a practical Arabic SFT workflow using a compact instruction model and parameter-efficient adaptation. It brings together quantized loading, LoRA, prompt masking, training monitoring, and merged-model export — a solid foundation for building and evaluating a specialized Arabic assistant.

<div align="center">

**Built with curiosity, experimentation, and open-source AI.**

</div>
