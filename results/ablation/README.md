# Retrieval ablation — Merck annual report, Colab T4

Produced by `notebooks/colab_ablation.ipynb` at commit `87e4f05`.

| | |
|---|---|
| Question set | `samples/eval/merck_cases.json` — 36 questions, 34 answerable (2 unanswerable are skipped) |
| Corpus | 3 sections of the Merck KGaA 2025 Annual Report, 54 pages (see `samples/eval/README.md`) |
| Hardware | Google Colab, NVIDIA T4 GPU (`EMBEDDING_DEVICE=cuda`) |
| Reranker | `BAAI/bge-reranker-large`, top 25 fused candidates → top 5 |
| Chunking | `CHUNK_MAX_CHARS=1500`, `PDF_DO_OCR=false` |
| Metric | Whether a correct page is among the 5 passages handed to the generator |
| Intervals | 95% percentile bootstrap, 10,000 resamples, seed 0; differences are paired (same questions) |

Raw reports: [`minilm.json`](minilm.json), [`bge-m3.json`](bge-m3.json).
MiniLM = `sentence-transformers/all-MiniLM-L6-v2` (English-only, reads at most 256 tokens).
bge-m3 = `BAAI/bge-m3` (multilingual, reads up to 8,192 tokens).

## Overall

| embedding | configuration | hit@1 [95% CI] | hit@5 [95% CI] | MRR@5 | median ms | p95 ms |
|---|---|---|---|---|---|---|
| MiniLM | dense | 0.412 [0.265, 0.588] | 0.765 [0.618, 0.912] | 0.546 | 12.7 | 18.8 |
| MiniLM | bm25 | 0.588 [0.412, 0.765] | 0.941 [0.853, 1.000] | 0.726 | 1.3 | 1.9 |
| MiniLM | dense+bm25 | 0.500 [0.324, 0.676] | 0.882 [0.765, 0.971] | 0.663 | 14.0 | 15.0 |
| MiniLM | dense+bm25+rerank | 0.882 [0.765, 0.971] | 0.971 [0.912, 1.000] | 0.914 | 1803.7 | 2138.2 |
| MiniLM | full | 0.882 [0.765, 0.971] | 0.971 [0.912, 1.000] | 0.914 | 1815.2 | 2157.8 |
| bge-m3 | dense | 0.676 [0.529, 0.824] | 0.912 [0.794, 1.000] | 0.780 | 43.7 | 50.1 |
| bge-m3 | bm25 | 0.588 [0.412, 0.765] | 0.941 [0.853, 1.000] | 0.726 | 1.9 | 2.8 |
| bge-m3 | dense+bm25 | 0.647 [0.471, 0.794] | 0.941 [0.853, 1.000] | 0.777 | 45.0 | 56.2 |
| bge-m3 | dense+bm25+rerank | **0.912** [0.794, 1.000] | **1.000** [1.000, 1.000] | **0.944** | 1919.3 | 2052.6 |
| bge-m3 | full | 0.912 [0.794, 1.000] | 1.000 [1.000, 1.000] | 0.944 | 2039.5 | 2284.5 |

Latency is per search, after one untimed warm-up search, so model loading is not included.

## What each step adds (paired, 95% interval; \* = interval excludes 0)

| change | embedding | Δ hit@1 | Δ hit@5 | Δ MRR@5 |
|---|---|---|---|---|
| dense → dense+bm25 | MiniLM | +0.088 [−0.059, +0.235] | +0.118 [+0.029, +0.235] \* | +0.117 [+0.018, +0.219] \* |
| dense → dense+bm25 | bge-m3 | −0.029 [−0.118, +0.059] | +0.029 [+0.000, +0.088] | −0.003 [−0.069, +0.057] |
| bm25 → dense+bm25 | MiniLM | −0.088 [−0.206, +0.029] | −0.059 [−0.147, +0.000] | −0.064 [−0.144, +0.012] |
| bm25 → dense+bm25 | bge-m3 | +0.059 [−0.088, +0.235] | +0.000 [−0.118, +0.118] | +0.050 [−0.069, +0.169] |
| dense+bm25 → + rerank | MiniLM | **+0.382 [+0.206, +0.559] \*** | +0.088 [+0.000, +0.206] | +0.251 [+0.127, +0.379] \* |
| dense+bm25 → + rerank | bge-m3 | **+0.265 [+0.088, +0.441] \*** | +0.059 [+0.000, +0.147] | +0.167 [+0.054, +0.279] \* |
| + rerank → + CLIP visual (full) | both | +0.000 | +0.000 | +0.000 |

## Embedding model: bge-m3 minus MiniLM (paired, same questions)

| configuration | Δ hit@1 | Δ hit@5 | Δ MRR@5 |
|---|---|---|---|
| dense | **+0.265 [+0.088, +0.441] \*** | +0.147 [+0.000, +0.294] | +0.234 [+0.088, +0.378] \* |
| bm25 | +0.000 (identical — BM25 does not use embeddings) | +0.000 | +0.000 |
| dense+bm25 | +0.147 [−0.029, +0.324] | +0.059 [−0.059, +0.176] | +0.114 [−0.005, +0.230] |
| dense+bm25+rerank | +0.029 [+0.000, +0.088] | +0.029 [+0.000, +0.088] | +0.029 [+0.000, +0.088] |

## By question category (hit@1 / hit@5)

**MiniLM**

| category | dense | bm25 | dense+bm25 | dense+bm25+rerank | full |
|---|---|---|---|---|---|
| table (11) | 0.27 / 0.91 | 0.55 / 1.00 | 0.27 / 0.91 | 0.91 / 1.00 | 0.91 / 1.00 |
| text (7) | 0.43 / 0.71 | 0.43 / 1.00 | 0.57 / 0.86 | 0.71 / 0.86 | 0.71 / 0.86 |
| paraphrase (12) | 0.67 / 0.83 | 0.83 / 1.00 | 0.75 / 1.00 | 0.92 / 1.00 | 0.92 / 1.00 |
| cross-language (4) | 0.00 / 0.25 | 0.25 / 0.50 | 0.25 / 0.50 | 1.00 / 1.00 | 1.00 / 1.00 |

**bge-m3**

| category | dense | bm25 | dense+bm25 | dense+bm25+rerank | full |
|---|---|---|---|---|---|
| table (11) | 0.36 / 0.91 | 0.55 / 1.00 | 0.46 / 0.91 | 0.91 / 1.00 | 0.91 / 1.00 |
| text (7) | 0.57 / 0.71 | 0.43 / 1.00 | 0.57 / 0.86 | 0.86 / 1.00 | 0.86 / 1.00 |
| paraphrase (12) | 0.92 / 1.00 | 0.83 / 1.00 | 0.92 / 1.00 | 0.92 / 1.00 | 0.92 / 1.00 |
| cross-language (4) | 1.00 / 1.00 | 0.25 / 0.50 | 0.50 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

Categories have 4–12 questions each; read them as a description of where failures happen, not as measured effects.

## Findings

1. **The cross-encoder reranker is the one component with a detectable effect in both setups.**
   It raises hit@1 by +0.38 with MiniLM and +0.27 with bge-m3, both with intervals well clear of zero.
   Every answerable question had a correct page in the top 5 with bge-m3 + reranker.
2. **For dense search alone, bge-m3 is clearly better than MiniLM** (+0.265 hit@1, detected). MiniLM is
   English-only (0/4 on German questions vs 4/4) and truncates the 1,500-character chunks at 256 tokens.
3. **With the reranker in place, the embedding model stops mattering** on this data: +0.029, one question,
   not detected. The reranker recovers MiniLM's mistakes as long as the right chunk is among the 25 candidates.
4. **Hybrid fusion's effect is mostly not resolvable here.** Adding BM25 to a weak dense model (MiniLM)
   detectably improves hit@5 (+0.118), i.e. it rescues evidence dense search missed. Every other fusion
   comparison — including MiniLM fusion scoring below BM25 alone (−0.088) — has an interval spanning zero.
5. **CLIP visual search changes nothing** on this text-only question set.
6. **The reranker's cost is real, not a measurement artefact.** After a warm-up, it still takes ≈1.8–1.9 s
   median per query on a T4 — about 40× the retrieval before it. bge-reranker-large (~560M parameters)
   scores 25 candidates of up to 512 tokens per query, which is in line with that. The quality gain is the
   largest in the table; whether it is worth ~2 s depends on the application.

## Limitations

- **Small sample.** 34 answerable questions: one question is 2.9 points of hit@1, and only large effects
  can be detected. "Not detected" does not mean "no difference".
- **One corpus, one domain.** A financial report in English with tables; results may not transfer to other
  document types.
- **Single run per configuration.** Retrieval is deterministic here (two Colab runs gave identical ranks),
  so the intervals reflect question sampling, not run-to-run noise.
- **Retrieval only.** These numbers say whether the evidence reached the generator, not whether the final
  answer was correct.

## Next experiments

- Cut reranker latency: fewer candidates (25 → 10), a smaller reranker (`bge-reranker-base`), fp16 on GPU.
- Grow the question set so smaller effects (fusion, embedding model with reranking) become measurable.
