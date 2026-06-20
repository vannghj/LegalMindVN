import logging

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
FALLBACK_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Approximate bf16 VRAM footprint in GB for known model sizes.
# Used to decide whether to fall back when 4-bit is unavailable.
_VRAM_ESTIMATE_GB = {
    "0.5b": 1.5,
    "1.5b": 3.5,
    "3b": 7.0,
    "7b": 15.0,
    "14b": 29.0,
    "32b": 65.0,
    "72b": 145.0,
}

# Leave this much VRAM free for activations + KV-cache (GB).
_VRAM_HEADROOM_GB = 1.5


def _model_vram_gb(model_name: str) -> float | None:
    """Return estimated bf16 VRAM requirement from the model name, or None."""
    name = model_name.lower()
    for tag, gb in _VRAM_ESTIMATE_GB.items():
        # Match whole token: "7b" must not match "72b".
        import re
        if re.search(rf"(?<!\d){re.escape(tag)}(?!\d)", name):
            return gb
    return None


def _free_vram_gb() -> float:
    """Return currently free VRAM on cuda:0 in GB, or 0 if CUDA unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        free, _ = torch.cuda.mem_get_info(0)
        return free / 1e9
    except Exception:
        return 0.0


class QwenLLM:
    def __init__(
            self,
            model_name: str = DEFAULT_MODEL,
            device: str = "auto",
            load_4bit: bool | str = "auto",
            max_new_tokens: int = 512,
    ):
        self.model_name = model_name
        self._device = device
        self.load_4bit = load_4bit
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tok = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _has_bnb(self) -> bool:
        try:
            import bitsandbytes  # noqa: F401
            return True
        except Exception:
            return False

    def _needs_fallback(self) -> bool:
        """Return True if the current model likely won't fit in available VRAM."""
        required = _model_vram_gb(self.model_name)
        if required is None:
            # Unknown model size — assume it fits and let OOM surface naturally.
            return False
        free = _free_vram_gb()
        fits = free >= required + _VRAM_HEADROOM_GB
        if not fits:
            log.warning(
                "Model %s needs ~%.0f GB bf16 VRAM but only %.1f GB free "
                "(headroom=%.1f GB) — will fall back to %s.",
                self.model_name, required, free, _VRAM_HEADROOM_GB, FALLBACK_MODEL,
            )
        return not fits

    def _load(self):
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.retrieval.device import pick_device

        self._device = pick_device(self._device)

        # Decide whether to use 4-bit quantisation.
        if self.load_4bit == "auto":
            use_4bit = self._device == "cuda" and self._has_bnb()
        else:
            use_4bit = bool(self.load_4bit)

        # Without 4-bit on CUDA, check if the model fits in available VRAM.
        if not use_4bit and self._device == "cuda" and self._needs_fallback():
            self.model_name = FALLBACK_MODEL

        log.info(
            "Loading %s on %s (4bit=%s, max_new_tokens=%d)",
            self.model_name, self._device, use_4bit, self.max_new_tokens,
        )

        kwargs: dict = {"torch_dtype": torch.bfloat16}

        if use_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            # device_map required for bitsandbytes to place quantised weights.
            kwargs["device_map"] = self._device

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

        if not use_4bit:
            # Explicitly move to device — avoids silent CPU offloading via accelerate
            # which would make inference ~10–50× slower.
            self._model = self._model.to(self._device)

        self._model.eval()

        if self._device == "cuda":
            used = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            log.info("VRAM after load: %.1f GB allocated, %.1f GB reserved", used, reserved)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, messages: list[dict]) -> str:
        """Generate a single answer from a chat message list."""
        return self.generate_batch([messages], batch_size=1)[0]

    def generate_batch(
            self, messages_list: list[list[dict]], batch_size: int = 8
    ) -> list[str]:
        """Greedy-generate answers for many chat conversations.

        Uses LEFT padding so that all sequences in a batch end at the same
        position and the model generates from a consistent prompt boundary.
        temperature and top_p are explicitly disabled for deterministic
        greedy decoding (required when do_sample=False).
        """
        self._load()
        import torch

        tok = self._tok
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        outputs: list[str] = []

        for start in range(0, len(messages_list), batch_size):
            batch = messages_list[start: start + batch_size]

            texts = [
                tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in batch
            ]
            inputs = tok(texts, return_tensors="pt", padding=True, truncation=True).to(
                self._model.device
            )

            input_len = inputs["input_ids"].shape[1]
            log.debug(
                "Batch %d–%d: %d sequences, input length %d tokens",
                start, start + len(batch) - 1, len(batch), input_len,
            )

            try:
                with torch.no_grad():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        # Greedy decoding — deterministic, no sampling randomness.
                        do_sample=False,
                        temperature=None,  # must be None (not 1.0) when do_sample=False
                        top_p=None,  # same: avoid HF warning about unused params
                        pad_token_id=tok.pad_token_id,
                    )
            except RuntimeError as exc:
                # Catch OOM and give a helpful message instead of a cryptic traceback.
                if "out of memory" in str(exc).lower():
                    log.error(
                        "CUDA OOM during generation (batch size=%d, input_len=%d). "
                        "Try --batch-size 1 or enable 4-bit with bitsandbytes.",
                        len(batch), input_len,
                    )
                    torch.cuda.empty_cache()
                    # Return empty strings for this batch so the caller can write
                    # _no_context=True placeholders and continue.
                    outputs.extend([""] * len(batch))
                    continue
                raise

            # Slice off the input tokens — we only want the generated part.
            generated = out[:, input_len:]
            decoded = tok.batch_decode(generated, skip_special_tokens=True)
            outputs.extend(decoded)

            log.info(
                "Generated %d/%d",
                min(start + batch_size, len(messages_list)),
                len(messages_list),
            )

        return [o.strip() for o in outputs]