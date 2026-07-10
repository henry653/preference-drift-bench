"""Local HuggingFace chat client for open-weight checkpoints (e.g. PBT models).

Kept in its own module so the core pipeline does not require torch/transformers;
install them with `pip install -r requirements-hf.txt` (or in Colab). Greedy
decoding by default to match the temperature=0 convention of the API clients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _is_peft_adapter(model_id: str) -> bool:
    """True when model_id is a PEFT adapter repo/dir (e.g. the PBT checkpoints)."""
    from pathlib import Path

    local = Path(model_id)
    if local.exists():
        return (local / "adapter_config.json").exists()
    from huggingface_hub import file_exists

    return file_exists(model_id, "adapter_config.json")


@dataclass
class HFLocalChatClient:
    model: str
    load_in_4bit: bool = False
    max_new_tokens: int = 512
    temperature: float = 0.0
    # For PEFT adapters: load the base from this repo instead of the one in
    # adapter_config.json (e.g. an ungated mirror of a gated base).
    peft_base: str | None = None
    _pipeline: Any = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "hf-local provider needs torch + transformers: pip install -r requirements-hf.txt"
            ) from exc

        model_kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": "auto"}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )

        if _is_peft_adapter(self.model):
            try:
                from peft import PeftConfig, PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    f"{self.model} is a PEFT adapter; pip install peft (see requirements-hf.txt)"
                ) from exc
            # Adapter repos ship no tokenizer; take it from the base model.
            base_model = self.peft_base or PeftConfig.from_pretrained(self.model).base_model_name_or_path
            self._tokenizer = AutoTokenizer.from_pretrained(base_model)
            base = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
            self._model = PeftModel.from_pretrained(base, self.model)
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model)
            self._model = AutoModelForCausalLM.from_pretrained(self.model, **model_kwargs)
        self._model.eval()

    def complete(self, messages: list[dict[str, str]]) -> str:
        import torch

        encoded = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = encoded["input_ids"].to(self._model.device)
        attention_mask = encoded["attention_mask"].to(self._model.device)

        do_sample = self.temperature > 0
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output = self._model.generate(inputs, attention_mask=attention_mask, **generate_kwargs)
        completion_ids = output[0][inputs.shape[-1]:]
        return self._tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
