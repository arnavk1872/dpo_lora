---
base_model: meta-llama/Llama-2-7b-hf
library_name: peft
---

# DPO LoRA Adapter

A LoRA (Low-Rank Adaptation) adapter for Llama-2-7b-hf trained using Direct Preference Optimization (DPO). This is an example DPO training run.

## Model Details

### Model Description

This model is a PEFT (Parameter-Efficient Fine-Tuning) adapter trained on Meta's Llama-2-7b-hf base model using DPO. The adapter uses LoRA with rank 16 and alpha 32, targeting all attention projection layers.

- **Base Model:** meta-llama/Llama-2-7b-hf
- **Model Type:** LoRA Adapter (PEFT)
- **Task Type:** Causal Language Modeling
- **Training Method:** Direct Preference Optimization (DPO)
- **Framework:** PEFT 0.11.1

### LoRA Configuration

- **Rank (r):** 16
- **Alpha:** 32
- **Dropout:** 0.05
- **Target Modules:** q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **Bias:** none

## How to Use

### Loading the Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.float16,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

model = PeftModel.from_pretrained(base_model, ".")
model = model.merge_and_unload()

tokenizer.pad_token = tokenizer.eos_token
```

### Inference

```python
inputs = tokenizer("Your prompt here", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_length=512)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## Training Details

### Training Procedure

- **Training Steps:** 48
- **Epochs:** 1 (0.99 epochs completed)
- **Batch Size:** 1
- **Evaluation Steps:** 500
- **Logging Steps:** 10
- **Save Steps:** 200

### Training Metrics

Final training metrics (step 48):
- **Loss:** 0.005
- **Reward Accuracy:** 1.0
- **Reward Margin:** 10.6
- **Chosen Reward:** 7.43
- **Rejected Reward:** -3.17

The model achieved perfect reward accuracy (1.0) by the end of training, indicating successful preference learning.

### Checkpoints

- **Checkpoint-48:** Final checkpoint saved at step 48
  - Location: `checkpoint-48/`
  - Contains: adapter weights, optimizer state, scheduler state, tokenizer files

## Files

- `adapter_config.json` - LoRA adapter configuration
- `adapter_model.safetensors` - Trained adapter weights
- `checkpoint-48/` - Training checkpoint directory
- Tokenizer files (tokenizer.json, tokenizer_config.json, special_tokens_map.json)

## Technical Specifications

### Model Architecture

- **Base Architecture:** Llama-2-7b-hf (7 billion parameters)
- **Adapter Type:** LoRA (Low-Rank Adaptation)
- **Trainable Parameters:** Only LoRA adapter weights (significantly fewer than full fine-tuning)

### Framework Versions

- PEFT 0.11.1

## Limitations

- This adapter requires the base Llama-2-7b-hf model to function
- Inherits all limitations and biases from the base Llama-2 model
- Training was performed on a preference dataset (details not specified)
- Users should evaluate the model on their specific use cases

## License

This adapter inherits the license of the base Llama-2-7b-hf model. Please refer to Meta's Llama-2 license terms.
