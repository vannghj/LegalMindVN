
import os
import json

DEFAULT_PATH = os.path.join("data", "processed", "articles.jsonl")


class Corpus:

    def __init__(self, articles):
        self.articles = articles
        self.id_to_idx = {a["article_id"]: i for i, a in enumerate(articles)}

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, idx):
        return self.articles[idx]

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        with open(path, "r", encoding="utf-8") as f:
            articles = [json.loads(line) for line in f if line.strip()]
        return cls(articles)

    def text_for_index(self, idx):
        a = self.articles[idx]
        title = f"{a['article']} {a.get('title', '')}".strip()
        return f"{title}\n{title}\n{a['content']}"

    def cite(self, idx):
        a = self.articles[idx]
        return f"{a['article']} — {a['doc_name']}"
