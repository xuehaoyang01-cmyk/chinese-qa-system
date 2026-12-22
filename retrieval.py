import json
import math
import heapq
import pickle
import re
import unicodedata
from collections import Counter, defaultdict


def load_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    for part in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text):
        if part.isascii():
            yield part
        else:
            yield from part
            for i in range(len(part) - 1):
                yield part[i:i+2]


class Retriever:
    """Inverted index for BM25 or a character TF-IDF reference run."""

    def __init__(self, method="bm25"):
        if method not in ("bm25", "tfidf"):
            raise ValueError(method)
        self.method = method

    def build(self, contexts):
        self.contexts = list(dict.fromkeys(contexts))
        postings = defaultdict(list)
        lengths = []
        for i, context in enumerate(self.contexts):
            counts = Counter(terms(context))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                postings[term].append((i, count))
        if not postings:
            raise ValueError("Empty corpus")
        n = len(lengths)
        avg = sum(lengths) / n
        norms = [0.0] * n
        self.idf = {}
        for term, rows in postings.items():
            df = len(rows)
            if self.method == "bm25":
                idf = math.log((n + 1) / (df + 0.5))
                for j, (i, tf) in enumerate(rows):
                    k = 1.2 * (0.25 + 0.75 * lengths[i] / avg)
                    rows[j] = (i, idf * tf * 2.2 / (tf + k))
            else:
                idf = 1 + math.log((1 + n) / (1 + df))
                for j, (i, tf) in enumerate(rows):
                    weight = (1 + math.log(tf)) * idf
                    norms[i] += weight ** 2
                    rows[j] = (i, weight)
            self.idf[term] = idf
        if self.method == "tfidf":
            for rows in postings.values():
                for j, (i, weight) in enumerate(rows):
                    rows[j] = (i, weight / math.sqrt(norms[i]))
        self.postings = dict(postings)

    def retrieve(self, question, top_k=3, return_scores=False):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores = defaultdict(float)
        for term, count in Counter(terms(question)).items():
            if term not in self.postings:
                continue
            # The query norm is constant across documents for TF-IDF ranking.
            q = (1 + math.log(count)) * self.idf[term] if self.method == "tfidf" else 1
            for i, weight in self.postings[term]:
                scores[i] += q * weight
        best = heapq.nsmallest(top_k, scores, key=lambda i: (-scores[i], i))
        return [dict(context=self.contexts[i], index=i,
                     **({"score": scores[i]} if return_scores else {})) for i in best]

    def save(self, path):
        with open(path, "wb") as stream:
            pickle.dump(self.__dict__, stream)

    def load(self, path):
        # Only load a locally generated, trusted index.
        with open(path, "rb") as stream:
            self.__dict__.update(pickle.load(stream))


def benchmark(index, records):
    hits = Counter()
    for record in records:
        for rank, result in enumerate(index.retrieve(record["question"], 5), 1):
            if result["context"] == record["context"]:
                hits[rank] += 1
                break
    return {k: sum(hits[r] for r in range(1, k+1)) for k in (1, 3, 5)}


if __name__ == "__main__":
    import sys
    train, dev = [load_jsonl(p) for p in sys.argv[1:]]
    for split in (train, dev):
        for row in split:
            for field in ("question", "context", "answer"):
                row[field] = row[field].strip()
        split[:] = [r for r in split if r["context"] and r["question"] and r["answer"]]
    for method in ("tfidf", "bm25"):
        index = Retriever(method)
        index.build(r["context"] for r in train + dev)
        print(method, len(index.contexts), len(dev), benchmark(index, dev), flush=True)
        del index
