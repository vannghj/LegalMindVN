


def pick_device(prefer="auto"):
    """Return 'cuda' if a CUDA GPU is available, else 'cpu'.
    Imported lazily so BM25-only usage needs no torch."""
    if prefer != "auto":
        return prefer
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
