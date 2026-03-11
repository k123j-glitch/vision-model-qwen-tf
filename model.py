import os
import math
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, Dict
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        self.rank, self.scale = rank, alpha / rank
        in_f, out_f = base_layer.in_features, base_layer.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)
        # Ensure LoRA uses the same float type as the input (bfloat16)
        lora_path = (self.dropout(x) @ self.lora_A.to(x.dtype).T @ self.lora_B.to(x.dtype).T) * self.scale
        return result + lora_path


class LoRAAdapter:
    def __init__(self, model, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        self.model = model
        self.rank, self.alpha, self.dropout = rank, alpha, dropout
        self._lora_layers: Dict[str, LoRALinear] = {}

    def inject(self, targets=None):
        targets = targets or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        compute_dtype = torch.bfloat16  # Force bfloat16 for LoRA math

        for name, module in list(self.model.named_modules()):
            if name.split(".")[-1] in targets and isinstance(module, nn.Linear):
                device = next(module.parameters()).device
                parent = self.model
                parts = name.split(".")
                for part in parts[:-1]: parent = getattr(parent, part)

                new_layer = LoRALinear(module, self.rank, self.alpha, self.dropout)
                new_layer.to(device=device, dtype=compute_dtype)
                setattr(parent, parts[-1], new_layer)
                self._lora_layers[name] = new_layer
        return self

    def freeze_base(self):
        for p in self.model.parameters(): p.requires_grad = False
        for l in self._lora_layers.values():
            l.lora_A.requires_grad = True
            l.lora_B.requires_grad = True

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        weights = {n: {"A": l.lora_A.data.cpu(), "B": l.lora_B.data.cpu()} for n, l in self._lora_layers.items()}
        torch.save(weights, os.path.join(path, "custom_lora.pt"))


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    quantization: Optional[str] = "int4"  # Changed to int4
    dtype: str = "bfloat16"


class QwenVLModel:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model, self.processor = None, None

    def load(self):
        # QLoRA (4-bit) Configuration
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )

        # MEMORY FIX: Gradient Checkpointing
        self.model.gradient_checkpointing_enable()

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28
        )
        return self

    def prepare_input(self, image_path, question, answer=None):
        from qwen_vl_utils import process_vision_info

        # 1. Prepare prompt
        messages = [
            {"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": question}]}]
        prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if answer:
            # 2. Prepare full sequence (Prompt + Answer)
            full_messages = messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
            full_text = self.processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)

            inputs = self.processor(text=[full_text], images=process_vision_info(messages)[0], return_tensors="pt").to(
                self.model.device)
            prompt_inputs = self.processor(text=[prompt_text], images=process_vision_info(messages)[0],
                                           return_tensors="pt")

            # 3. MASKING FIX: Set labels for prompt tokens to -100
            prompt_len = prompt_inputs["input_ids"].shape[1]
            labels = inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100  # Mask the question
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            inputs["labels"] = labels
        else:
            inputs = self.processor(text=[prompt_text], images=process_vision_info(messages)[0],
                                    return_tensors="pt").to(self.model.device)

        return inputs