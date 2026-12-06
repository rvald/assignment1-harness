"""Problem (bm25): the index behind ``adapters.run_bm25_build`` and ``run_bm25_search``."""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict

from cs329z_hw1.tokenizer import tokenize


class BM25Index:
    """A BM25 index over a fixed list of documents (k1 = 1.5, b = 0.75,
    Lucene IDF). Document ids are positions in that list."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = 0
        self.average_doc_length = 0.0
        self.doc_lengths: list[int] = []
        # term -> [(doc_id, tf), ...] in increasing doc_id
        self.inverted_index: dict[str, list[tuple[int, int]]] = {}

    def tokenize(self, text: str) -> list[str]:
        return tokenize(text)

    def index(self, documents: list[str]) -> "BM25Index":
        """Builds the index over ``documents``, replacing any earlier one,
        and returns this object. A document with no tokens still counts in N
        and in the average length."""
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for doc_id, doc in enumerate(documents):
            tokens = self.tokenize(doc)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term].append((doc_id, tf))

        self.N = len(documents)
        self.doc_lengths = lengths
        self.average_doc_length = sum(lengths) / self.N if self.N else 0.0
        self.inverted_index = dict(postings)
        return self

    def compute_idf(self, term: str) -> float:
        """Lucene IDF: always positive, so every matching term adds to a score."""
        n = len(self.inverted_index.get(term, ()))
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """The top ``top_k`` (doc_id, score) pairs, best first, ties broken
        by lower doc_id. Only documents sharing a term with the query are
        returned. Reads only the postings of the query's terms."""
        if top_k <= 0:
            return []
        k1, b, avgdl = self.k1, self.b, self.average_doc_length
        scores: dict[int, float] = defaultdict(float)
        for term in set(self.tokenize(query)):  # a repeated query term counts once
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf = self.compute_idf(term)
            for doc_id, tf in postings:
                # avgdl > 0 here: a posting means some document has a token.
                norm = k1 * (1 - b + b * self.doc_lengths[doc_id] / avgdl)
                scores[doc_id] += idf * tf * (k1 + 1) / (tf + norm)
        best = heapq.nsmallest(top_k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [(doc_id, float(score)) for doc_id, score in best]
