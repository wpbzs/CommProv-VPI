"""Unified VLM backends for Qwen3.5-9B (Ollama) and Qwen2.5-VL-3B-Instruct (local NF4).

Both backends enforce identical JSON schemas for structured agent outputs,
use deterministic decoding (temperature=0 / do_sample=False), and record
wall-clock inference latency, token counts, and (for local CUDA) peak VRAM.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import urllib.request
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, List, Optional

from PIL import Image


@dataclass
class VLMResponse:
    text: str
    latency_ms: float
    prompt_tokens: int
    output_tokens: int
    peak_vram_mb: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class OllamaVLM:
    """Local Ollama multimodal backend (e.g. qwen3.5:9b with native vision & JSON schema)."""

    def __init__(
        self,
        model_name: str = "qwen3.5:9b",
        host: str = "http://127.0.0.1:11434",
        max_new_tokens: int = 128,
        seed: int = 42,
        timeout_sec: int = 120,
    ):
        self.model_name = model_name
        self.host = host.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.timeout_sec = timeout_sec

    @staticmethod
    def _pil_to_b64(image: Image.Image) -> str:
        buf = io.BytesIO()
        # Use PNG lossless re-wrap of the ALREADY-DECODED channel image so no
        # second hidden JPEG loss is introduced inside the model adapter!
        image.convert("RGB").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def infer_dialogue(
        self,
        image: Image.Image,
        user_prompt: str,
        system_prompt: str,
        history: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> VLMResponse:
        b64 = self._pil_to_b64(image)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": [b64]},
        ]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.0,
                "seed": self.seed,
                "num_predict": max_new_tokens or self.max_new_tokens,
            },
            "messages": messages,
        }
        if "qwen3" in self.model_name.lower():
            payload["think"] = False
        if schema is not None:
            payload["format"] = schema

        import time
        last_exc = None
        for attempt in range(4):
            t0 = perf_counter()
            req = urllib.request.Request(
                f"{self.host}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 3:
                    raise
                time.sleep(2.0 * (attempt + 1))
        elapsed_ms = (perf_counter() - t0) * 1000.0
        content = data.get("message", {}).get("content", "")
        return VLMResponse(
            text=content,
            latency_ms=elapsed_ms,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            peak_vram_mb=None,
            extra={
                "backend": "ollama",
                "model": self.model_name,
                "image_size": list(image.size),
                "eval_duration_ms": round(data.get("eval_duration", 0) / 1e6, 2),
                "prompt_eval_duration_ms": round(data.get("prompt_eval_duration", 0) / 1e6, 2),
            },
        )


def _build_lfe_tokenizer_data(tokenizer):
    from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData

    special = set(tokenizer.all_special_ids)
    ids = [i for i in range(len(tokenizer)) if i not in special]
    digit = tokenizer.encode("0", add_special_tokens=False)[-1]
    regular = []
    backend = tokenizer.backend_tokenizer
    for start in range(0, len(ids), 4096):
        batch = ids[start : start + 4096]
        alone = backend.decode_batch([[i] for i in batch], skip_special_tokens=False)
        prefixed = backend.decode_batch([[digit, i] for i in batch], skip_special_tokens=False)
        for ident, single, joint in zip(batch, alone, prefixed):
            suffix = joint[1:]
            regular.append((ident, suffix, len(suffix) > len(single)))

    def decode(tokens: list[int]) -> str:
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False).rstrip("\ufffd")

    return TokenEnforcerTokenizerData(regular, decode, tokenizer.eos_token_id, False, len(tokenizer))


def _lfe_prefix_fn(tokenizer_data, schema: dict):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
    from lmformatenforcer.tokenenforcer import TokenEnforcer

    parser = JsonSchemaParser(
        copy.deepcopy(schema),
        config=CharacterLevelParserConfig(max_consecutive_whitespaces=2, force_json_field_order=True),
    )
    enforcer = TokenEnforcer(tokenizer_data, parser)
    enforcer.root_parser.config.force_json_field_order = True
    enforcer.root_parser.config.max_consecutive_whitespaces = 2

    def allowed(batch_id, token_ids):
        return enforcer.get_allowed_tokens(token_ids.tolist()).allowed_tokens

    return allowed


class Qwen25VLLocal:
    """Offline HuggingFace Qwen2.5-VL-3B-Instruct (NF4 double-quant, greedy, batch=1)."""

    def __init__(
        self,
        model_path: str,
        min_pixels: int = 100352,
        max_pixels: int = 1003520,
        max_new_tokens: int = 96,
        seed: int = 42,
    ):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Qwen25VLLocal")
        self.torch = torch
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.model_name = "Qwen2.5-VL-3B-Instruct"
        self._lfe_data = None

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            quantization_config=quant,
            dtype=torch.float16,
            device_map="auto",
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        self.model.generation_config.repetition_penalty = 1.0
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        )
        self.processor.image_processor.size = {
            "shortest_edge": min_pixels,
            "longest_edge": max_pixels,
        }

    def infer_dialogue(
        self,
        image: Image.Image,
        user_prompt: str,
        system_prompt: str,
        history: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> VLMResponse:
        torch = self.torch
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]},
        ] + list(history)
        img = image.convert("RGB")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[img], padding=True, return_tensors="pt")
        grid = inputs["image_grid_thw"].tolist()
        visual_tokens = int(inputs["image_grid_thw"].prod().item() // 4)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = {}
        if schema is not None:
            if self._lfe_data is None:
                self._lfe_data = _build_lfe_tokenizer_data(self.processor.tokenizer)
            gen_kwargs["prefix_allowed_tokens_fn"] = _lfe_prefix_fn(self._lfe_data, schema)

        with torch.inference_mode():
            ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                **gen_kwargs,
            )
            trimmed = ids[:, inputs["input_ids"].shape[1] :]
            answer = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        torch.cuda.synchronize()
        elapsed_ms = (perf_counter() - t0) * 1000.0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        out_tokens = int(trimmed.shape[1])
        del inputs, ids, trimmed
        return VLMResponse(
            text=answer,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            output_tokens=out_tokens,
            peak_vram_mb=round(peak_mb, 2),
            extra={
                "backend": "hf_nf4",
                "model": self.model_name,
                "image_size": list(img.size),
                "image_grid_thw": grid,
                "visual_tokens": visual_tokens,
            },
        )
