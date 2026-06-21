DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"


class Reranker:
    def __init__(self, corpus, model_name=DEFAULT_MODEL, device="auto",
                 max_length=1024, batch_size=32):
        self.corpus = corpus
        self.model_name = model_name
        self._device = device
        # Raised from 512 -> 1024: legal articles often place the operative
        # detail a question targets (penalty amounts, deadlines, conditions)
        # in later clauses. 512 truncated those, so the cross-encoder scored
        # the correct article low. 1024 captures more clauses at ~2x cost on
        # the rerank stage only (50 candidates/query). Batch lowered to 32 to
        # keep VRAM in check at the longer sequence length.
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            from .device import pick_device
            self._device = pick_device(self._device)
            print(f"[rerank] {self.model_name} on {self._device} (max_len={self.max_length})")
            self._model = CrossEncoder(self.model_name, device=self._device,
                                       max_length=self.max_length)
        return self._model

    def release(self):
        self._model = None
        try:
            import torch, gc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    def rerank(self, query, candidates, top_k=10):
        if not candidates:
            return []
        model = self._load_model()
        idxs = [i for i, _ in candidates]
        pairs = [(query, self.corpus.text_for_index(i)) for i in idxs]
        scores = model.predict(pairs, batch_size=self.batch_size)
        ranked = sorted(zip(idxs, scores), key=lambda x: -float(x[1]))
        return [(int(i), float(s)) for i, s in ranked[:top_k]]