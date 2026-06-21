import os
import numpy as np

DEFAULT_MODEL = "BAAI/bge-m3"
CACHE_DIR = os.path.join("data", "processed", "embeddings")


class DenseRetriever:
    def __init__(self, corpus, model_name=DEFAULT_MODEL, batch_size=None,
                 device="auto", max_seq_length=4096):
        self.corpus = corpus
        self.model_name = model_name
        self._device = device
        self.batch_size = batch_size
        # bge-m3 supports up to 8192 tokens. Legal articles can be long (many
        # clauses); capping too low drops the tail clauses from the embedding,
        # which hurts recall on questions targeting a specific later clause.
        # Use the full 8192 so no article content is silently truncated.
        self.max_seq_length = max_seq_length
        self._model = None
        self.doc_emb = None  # (N, d) float32, L2-normalized

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            from .device import pick_device
            self._device = pick_device(self._device)
            if self.batch_size is None:
                # Longer sequences need smaller batches to fit VRAM.
                self.batch_size = 8 if self._device == "cuda" else 4
            print(f"[dense] {self.model_name} on {self._device} "
                  f"(batch={self.batch_size}, max_len={self.max_seq_length})")
            self._model = SentenceTransformer(self.model_name, device=self._device)
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def _cache_path(self):
        tag = self.model_name.replace("/", "_")
        return os.path.join(CACHE_DIR, f"{tag}_{len(self.corpus)}.npy")

    def build(self, force=False):
        """Embed all articles (cached to disk)."""
        path = self._cache_path()
        if not force and os.path.exists(path):
            self.doc_emb = np.load(path)
            return self
        os.makedirs(CACHE_DIR, exist_ok=True)
        model = self._load_model()
        texts = [self.corpus.text_for_index(i) for i in range(len(self.corpus))]
        emb = model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=True, convert_to_numpy=True,
        ).astype("float32")
        np.save(path, emb)
        self.doc_emb = emb
        return self

    def release(self):
        """Free the encoder from GPU memory (doc embeddings stay in RAM)."""
        self._model = None
        try:
            import torch, gc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    def search(self, query, top_k=20):
        if self.doc_emb is None:
            self.build()
        model = self._load_model()
        q = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.doc_emb @ q  # cosine (vectors are normalized)
        if top_k >= len(scores):
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, top_k)[:top_k]
            order = part[np.argsort(-scores[part])]
        return [(int(i), float(scores[i])) for i in order]