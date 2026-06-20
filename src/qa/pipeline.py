
from src.qa.prompt import build_messages
from src.qa.submission import build_record


class QAPipeline:
    def __init__(self, retriever, corpus, llm=None,
                 n_retrieve=10, n_submit=3, max_ctx_chars=1200):
        self.retriever = retriever
        self.corpus = corpus
        self.llm = llm                 # None -> retrieval-only (empty answer)
        self.n_retrieve = n_retrieve   # candidates fed to the LLM as context
        self.n_submit = n_submit       # articles reported in relevant_articles
        self.max_ctx_chars = max_ctx_chars

    def retrieve(self, question):
        hits = self.retriever.search(question, top_k=self.n_retrieve)
        return [self.corpus[i] for i, _ in hits]

    def generate_answer(self, question, articles):
        if self.llm is None:
            return ""
        messages = build_messages(question, articles[:self.n_retrieve],
                                  max_chars=self.max_ctx_chars)
        return self.llm.generate(messages)

    def answer(self, qid, question):
        articles = self.retrieve(question)
        answer = self.generate_answer(question, articles)
        return build_record(qid, question, articles[:self.n_submit], answer=answer)

    def run_batch(self, questions, on_progress=None):
        """Two-phase: retrieve all -> free retriever GPU -> generate all."""
        retrieved = []
        for item in questions:
            arts = self.retrieve(item["question"])
            retrieved.append((item, arts))
            if on_progress:
                on_progress("retrieve", item, arts)

        if self.llm is not None:
            self.retriever.release()  # free bge-m3 + reranker before loading the LLM

        records = []
        for item, arts in retrieved:
            answer = self.generate_answer(item["question"], arts)
            records.append(build_record(item["id"], item["question"],
                                        arts[:self.n_submit], answer=answer))
            if on_progress:
                on_progress("answer", item, arts)
        return records
