"""Train byte-level BPE merges on train_corpus.txt ONLY, save to
bpe_merges.json next to tokenizer.py. Run once before training with the BPE
tokenizer:

    python train_tokenizer.py --data ../data/train_corpus.txt --vocab_size 768
"""
import argparse
import time

import numpy as np

from tokenizer import merge_all


def train_bpe(arr, num_merges):
    merges = []
    BIGBASE = 1 << 20  # > any id we'll ever see (256 + num_merges), avoids key collisions
    for i in range(num_merges):
        if len(arr) < 2:
            break
        keys = arr[:-1] * BIGBASE + arr[1:]
        uniq, counts = np.unique(keys, return_counts=True)
        best_idx = np.argmax(counts)
        if counts[best_idx] < 2:
            break
        a, b = divmod(int(uniq[best_idx]), BIGBASE)
        new_id = 256 + i
        arr = merge_all(arr, a, b, new_id)
        merges.append((a, b))
        if (i + 1) % 100 == 0:
            print(f"  merge {i+1}/{num_merges}: ({a},{b}) count={int(counts[best_idx])} "
                  f"seq_len={len(arr):,}")
    return merges, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab_size", type=int, default=768)
    ap.add_argument("--out", default="bpe_merges.json")
    args = ap.parse_args()
    num_merges = args.vocab_size - 256
    assert num_merges > 0

    text = open(args.data, encoding="utf-8").read()
    data = text.encode("utf-8")
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    print(f"training corpus: {len(data):,} bytes")

    t0 = time.time()
    merges, final_arr = train_bpe(arr, num_merges)
    print(f"trained {len(merges)} merges in {time.time()-t0:.0f}s")
    print(f"compression: {len(data):,} bytes -> {len(final_arr):,} tokens "
          f"({len(data)/len(final_arr):.3f} bytes/token)")

    import json
    with open(args.out, "w") as f:
        json.dump({"type": "bpe", "merges": merges}, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
