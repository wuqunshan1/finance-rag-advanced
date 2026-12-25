import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    text = text.lower()
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)
    return [word for word in words if word.strip()]


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(chunk["text"]) for chunk in chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_freqs = self._build_doc_freqs()

    def _build_doc_freqs(self) -> Counter:
        doc_freqs: Counter = Counter()
        for tokens in self.doc_tokens:
            for token in set(tokens):
                doc_freqs[token] += 1
        return doc_freqs

    def score(self, query: str, chunk_index: int) -> float:
        query_terms = tokenize(query)
        if not query_terms:
            return 0.0

        score = 0.0
        total_docs = len(self.chunks)
        doc_length = self.doc_lengths[chunk_index] or 1
        term_freq = self.term_freqs[chunk_index]

        for term in query_terms:
            if term not in term_freq:
                continue

            df = self.doc_freqs.get(term, 0)
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            freq = term_freq[term]
            denom = freq + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
            score += idf * (freq * (self.k1 + 1)) / denom

        return score

    def search(self, query: str, top_k: int) -> list[dict]:
        scored = []
        for index, chunk in enumerate(self.chunks):
            score = self.score(query, index)
            if score > 0:
                scored.append({**chunk, "bm25_score": score})

        scored.sort(key=lambda item: item["bm25_score"], reverse=True)
        return scored[:top_k]
