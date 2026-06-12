
import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)

STOPWORDS = {
    "và", "của", "các", "có", "được", "cho", "trong", "là", "này", "đã",
    "với", "theo", "tại", "về", "đến", "khi", "hoặc", "những", "một", "the",
}


def normalize(text):
    """Unicode-normalize (NFC) and lowercase."""
    return unicodedata.normalize("NFC", text or "").lower()


def tokenize(text, remove_stopwords=True):
    """Return a list of syllable-level tokens."""
    toks = _WORD.findall(normalize(text))
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks
