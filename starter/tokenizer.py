"""Byte-level BPE tokenizer, merges trained only on train_corpus.txt (see
train_tokenizer.py). Still fundamentally byte-level: the base vocab is the
256 raw bytes, so any UTF-8 text — including sequences never seen in
training — decomposes to those base bytes wherever no learned merge
applies. That keeps encode() total and lossless: decode(encode(text)) ==
text exactly, since every merge just fuses two *adjacent* existing tokens
into one token spanning their concatenated bytes.

If bpe_merges.json (saved next to this file) is missing, falls back to the
plain ByteTokenizer.

Interface load()/.encode()/.decode()/.vocab_size is unchanged from the
starter so train.py and evaluate.py need no changes.
"""
import json
import os

import numpy as np

_MERGES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_merges.json")


def merge_all(arr, a, b, new_id):
    """Replace every non-overlapping occurrence of adjacent pair (a, b) in
    arr with new_id, left to right. Vectorized; only falls back to a Python
    loop (over matches, not the full array) to resolve overlaps, which can
    only happen when a == b (e.g. merging repeated bytes)."""
    if len(arr) < 2:
        return arr
    match_mask = (arr[:-1] == a) & (arr[1:] == b)
    positions = np.flatnonzero(match_mask)
    if len(positions) == 0:
        return arr
    if a == b and len(positions) > 1:
        keep = []
        last_end = -2
        for p in positions.tolist():
            if p > last_end:
                keep.append(p)
                last_end = p + 1
        positions = np.array(keep, dtype=np.int64)
    out = arr.copy()
    out[positions] = new_id
    del_mask = np.zeros(len(arr), dtype=bool)
    del_mask[positions + 1] = True
    return out[~del_mask]


class BPETokenizer:
    def __init__(self, merges):
        # merges: list of [a, b] pairs in the rank order they were learned;
        # token id (256 + rank) is that merge's result, so ids are derivable
        # without storing them explicitly.
        self.merges = [tuple(m) for m in merges]
        self.vocab_size = 256 + len(self.merges)
        self.vocab_bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab_bytes.append(self.vocab_bytes[a] + self.vocab_bytes[b])
        V = self.vocab_size
        self._V = V
        n_merges = len(self.merges)
        self._rank_table = np.full(V * V, n_merges, dtype=np.int32)
        for rank, (a, b) in enumerate(self.merges):
            self._rank_table[a * V + b] = rank

    def encode(self, text):
        data = text.encode("utf-8")
        if not data:
            return []
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        n_merges = len(self.merges)
        while len(arr) >= 2 and n_merges:
            keys = arr[:-1] * self._V + arr[1:]
            ranks = self._rank_table[keys]
            min_rank = int(ranks.min())
            if min_rank >= n_merges:
                break
            a, b = self.merges[min_rank]
            arr = merge_all(arr, a, b, 256 + min_rank)
        return arr.tolist()

    def decode(self, ids):
        return b"".join(self.vocab_bytes[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "bpe", "merges": self.merges}, f)


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "byte"}, f)


def load(path=None):
    """Return the tokenizer used by evaluate.py. Requires no arguments."""
    path = path or _MERGES_PATH
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved.get("type") == "bpe":
            return BPETokenizer(saved["merges"])
    return ByteTokenizer()
