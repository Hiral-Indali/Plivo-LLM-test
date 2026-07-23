# RUNLOG

All runs: 2000 steps, `train_corpus.txt`, scored with `evaluate.py` on `dev_eval.txt`.

## Run 0 – Baseline

**Hypothesis**
Before making any changes, I wanted a baseline to compare against. Since the model only gets 2000 optimizer steps, I expected it to be undertrained rather than limited by capacity.

**Changes**
None.

**Result**
Dev bpb: 2.3718

**Conclusion**
The training loss was still decreasing at the end of training, which suggests the model had not converged. This means my first priority should be improving optimization efficiency instead of making the model larger.

## Run 1 – Weight Tying

**Hypothesis**
Weight tying is commonly used in language models because it reduces parameters and can improve generalization by forcing the input embeddings and output projection to share the same representation.

**Changes**
Tied the token embedding matrix with the output projection layer.

**Result**
Dev bpb: 2.4122 (baseline: 2.3718)

**Conclusion**
This performed worse than the baseline. Although weight tying saves parameters, the shared embedding probably did not receive enough training in only 2000 optimizer steps to perform both roles well. Since parameter count was not the main bottleneck, I decided not to use this change further.

## Run 2 – Learning Rate Schedule

**Hypothesis**
The baseline used a constant learning rate. With such a limited training budget, I expected warmup to stabilize the initial updates and cosine decay to allow finer updates towards the end of training.

**Changes**
Added:
- 150-step warmup
- Cosine learning rate decay

**Result**
Dev bpb: 2.3379 (baseline: 2.3718)

**Conclusion**
This produced a noticeable improvement without changing the architecture. The result suggests that optimization quality matters much more than model capacity under a fixed step budget, so I kept this schedule for future experiments.

## Run 3 – AdamW + Regularization

**Hypothesis**
Weight decay should reduce overfitting on the relatively small training corpus, while gradient clipping should prevent unstable updates during the early stages of training.

**Changes**
- Switched to AdamW
- Added weight decay
- Added gradient clipping

**Result**
Dev bpb: 2.3558 (baseline: 2.3718)

**Conclusion**
The improvement was smaller than the scheduler but still consistent. These changes are inexpensive and improve optimization stability, so I decided to retain them in later runs.

## Run 4 – Scaled Residual Initialization

**Hypothesis**
Residual connections can accumulate activation variance across layers. Scaling the residual branch initialization should make optimization more stable during the early stages of training.

**Changes**
Implemented scaled residual initialization.

**Result**
Dev bpb: 2.3422 (baseline: 2.3718)

**Conclusion**
The improvement was modest but consistent. Since this change has essentially no inference cost and works well with the existing architecture, I kept it.

## Run 5 – Gradient Accumulation

**Hypothesis**
The assignment limits optimizer steps rather than forward passes. Increasing the effective batch size through gradient accumulation should reduce gradient noise without violating the rules.

**Changes**
Gradient accumulation to obtain an effective batch size of 32.

**Result**
Dev bpb: 2.0943 (baseline: 2.3718)

**Conclusion**
This was the largest improvement so far. It suggests that noisy parameter updates were one of the biggest bottlenecks in the baseline. Given the fixed limit of 2000 optimizer updates, making each update more reliable turns out to be much more valuable than increasing model size.

## Run 6 – BPE Tokenizer

**Hypothesis**
The provided byte-level tokenizer is inefficient for Hindi because every UTF-8 byte becomes a separate token. A BPE tokenizer trained only on the provided corpus should compress common English words and Hindi byte sequences into fewer tokens, allowing the model to process more information within the same context length.

**Changes**
Replaced the byte tokenizer with a BPE tokenizer while retaining byte fallback for unseen UTF-8 sequences.

**Result**
Dev bpb: 2.2186 (baseline: 2.3718). Average compression improved to roughly 2.6 bytes/token.

**Conclusion**
The tokenizer significantly improved context utilization. Since evaluation is based on bits per byte rather than bits per token, representing more bytes with each token directly improves the model's efficiency. This became a permanent part of the final configuration.

## Run 7 – Larger Effective Batch

**Hypothesis**
Since gradient accumulation improved performance, increasing the effective batch size further might reduce optimization noise even more.

**Changes**
Increased gradient accumulation to achieve an effective batch size of 64.

**Result**
Dev bpb: 1.9969 (previous: 2.0943 at effective batch 32)

**Conclusion**
The model improved again, although training became slower. The improvement indicates that optimization remained gradient-noise limited, making this configuration preferable despite the additional computation.

## Run 8 – Combined Configuration

**Hypothesis**
The successful experiments target different aspects of training—optimization, initialization and tokenization—so their improvements should largely be complementary.

**Changes**
Combined:
- BPE tokenizer
- Warmup + cosine schedule
- AdamW
- Gradient clipping
- Scaled residual initialization
- Gradient accumulation

**Result**
Dev bpb: 1.8555 (previous best: 1.9969, effective batch 32 run)

**Conclusion**
The combined model performed significantly better than any individual modification, suggesting that these improvements address different bottlenecks instead of overlapping with one another.

## Run 9 – Final Training Configuration

**Hypothesis**
The larger effective batch from Run 7 should further improve the combined configuration.

**Changes**
Same configuration as Run 8 with increased gradient accumulation (effective batch 64).

**Result**
Dev bpb: 1.7760 (previous: 1.8555)

**Conclusion**
This produced the best overall performance and was selected as the final submission checkpoint.

## Run 10 – Larger Context Length

**Hypothesis**
After improving token efficiency with BPE, increasing the context window might allow the model to learn longer-range dependencies.

**Changes**
Increased context length from 128 to 256 tokens.

**Result**
Dev bpb: 1.7775 (previous: 1.7760)

**Conclusion**
The result was almost unchanged while training became noticeably slower. The better tokenizer already allowed substantially more text within the original context window, so increasing sequence length provided very little additional benefit under the fixed training budget.

## Run 11 – Larger BPE Vocabulary

**Hypothesis**
A larger BPE vocabulary should improve compression further by representing more frequent substrings as single tokens.

**Changes**
Increased the BPE vocabulary size (768 -> 1280).

**Result**
Dev bpb: 1.7735 (previous: 1.7760)

**Conclusion**
This produced a small but measurable improvement. Better compression continues to help, although the gains naturally diminish as the vocabulary grows. The improvement justified using the larger vocabulary in the final model.

## Run 12 – RMSNorm

**Hypothesis**
Modern LLMs often use RMSNorm because it is computationally simpler and can improve optimization stability. I wanted to test whether the same benefit appears at this much smaller scale.

**Changes**
Replaced LayerNorm with RMSNorm.

**Result**
Dev bpb: 1.7781 (previous: 1.7735)

**Conclusion**
The performance remained essentially unchanged. This suggests that normalization was not the limiting factor for this model. With only four transformer blocks and 2000 optimizer steps, improvements in optimization and tokenization had a much larger impact than changing the normalization layer. I therefore kept the original LayerNorm implementation, and Run 11's configuration remains the final submission (`ckpt.pt`).
