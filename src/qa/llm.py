
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
FALLBACK_MODEL = "Qwen/Qwen2.5-3B-Instruct"


class QwenLLM:
    def __init__(self, model_name=DEFAULT_MODEL, device="auto", load_4bit="auto",
                 max_new_tokens=512):
        self.model_name = model_name
        self._device = device
        self.load_4bit = load_4bit
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tok = None

    def _has_bnb(self):
        try:
            import bitsandbytes  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.retrieval.device import pick_device

        self._device = pick_device(self._device)
        use_4bit = self.load_4bit if self.load_4bit != "auto" else (
            self._device == "cuda" and self._has_bnb())

        kwargs = {"dtype": torch.bfloat16}
        if use_4bit:
            # bitsandbytes needs device_map to place the quantized weights.
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = self._device
        elif self._device == "cuda" and "7B" in self.model_name:
            # No 4-bit: a 7B won't fit 8 GB in bf16 -> use the smaller model.
            print(f"[llm] bitsandbytes unavailable -> falling back to {FALLBACK_MODEL}",
                  flush=True)
            self.model_name = FALLBACK_MODEL

        print(f"[llm] loading {self.model_name} on {self._device} (4bit={use_4bit})",
              flush=True)
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not use_4bit:
            # Load whole model onto the device explicitly (no accelerate offload,
            # which would silently put layers on CPU and crawl).
            self._model = self._model.to(self._device)
        self._model.eval()
        if self._device == "cuda":
            import torch as _t
            print(f"[llm] VRAM used: {_t.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    def generate(self, messages):
        return self.generate_batch([messages], batch_size=1)[0]

    def generate_batch(self, messages_list, batch_size=8):
        """Greedy-generate answers for many chat conversations. Decoder-only
        generation needs LEFT padding so the generated tokens align."""
        self._load()
        import torch
        tok = self._tok
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        outputs = []
        for start in range(0, len(messages_list), batch_size):
            batch = messages_list[start:start + batch_size]
            texts = [tok.apply_chat_template(m, tokenize=False,
                                             add_generation_prompt=True) for m in batch]
            inputs = tok(texts, return_tensors="pt", padding=True).to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens,
                    do_sample=False, temperature=None, top_p=None,
                    pad_token_id=tok.pad_token_id)
            gen = out[:, inputs["input_ids"].shape[1]:]
            outputs.extend(tok.batch_decode(gen, skip_special_tokens=True))
            print(f"[llm] generated {min(start + batch_size, len(messages_list))}"
                  f"/{len(messages_list)}", flush=True)
        return [o.strip() for o in outputs]
