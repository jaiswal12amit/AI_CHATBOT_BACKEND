"""BM25 keyword search: finds exact codes, names and numbers."""
import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    # keeps codes such as HR-204 or 4.2.1 together
    words = re.findall(r"\w+(?:[-./]\w+)*", text.lower())
    # also index the parts, so "clear" matches "jamesclear.com/getting-clear"
    parts = [p for w in words if re.search(r"[-./]", w) for p in re.split(r"[-./]", w)]
    return words + parts


def bm25_rank(query: str, texts: list[str], k1=1.5, b=0.75) -> list[int]:
    docs = [Counter(tokenize(t)) for t in texts]
    if not docs:
        return []
    avg = sum(sum(d.values()) for d in docs) / len(docs) or 1
    scores = [0.0] * len(docs)
    for term in set(tokenize(query)):
        df = sum(term in d for d in docs)
        if not df:
            continue
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            tf = d[term]
            if tf:
                norm = k1 * (1 - b + b * sum(d.values()) / avg)
                scores[i] += idf * tf * (k1 + 1) / (tf + norm)
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])