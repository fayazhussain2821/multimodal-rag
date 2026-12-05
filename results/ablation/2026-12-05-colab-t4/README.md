# Retrieval ablation — Merck annual report, Colab T4 (2026-12-05)

Produced by `notebooks/colab_ablation.ipynb` at commit `fd0f713`.

| | |
|---|---|
| Question set | `samples/eval/merck_cases.json` — 36 questions, 34 answerable (2 unanswerable are skipped) |
| Corpus | 3 sections of the Merck KGaA 2025 Annual Report, 54 pages (see `samples/eval/README.md`) |
| Hardware | Google Colab, NVIDIA T4 GPU (`EMBEDDING_DEVICE=cuda`) |
| Reranker | `BAAI/bge-reranker-large`, top 25 fused candidates → top 5 |
| Chunking | `CHUNK_MAX_CHARS=1500`, `PDF_DO_OCR=false` |
| Metric | Whether a correct page is among the 5 passages handed to the generator |

Raw reports: [`minilm.json`](minilm.json), [`bge-m3.json`](bge-m3.json).

## Overall

| embedding | configuration | hit@1 | hit@5 | MRR@5 | mean latency (ms)\* |
|---|---|---|---|---|---|
| MiniLM | dense | 0.412 | 0.765 | 0.546 | 21.2 |
| MiniLM | bm25 | 0.588 | 0.941 | 0.726 | 2.2 |
| MiniLM | dense+bm25 | 0.500 | 0.882 | 0.663 | 21.6 |
| MiniLM | dense+bm25+rerank | 0.882 | 0.971 | 0.914 | 2640.4 |
| MiniLM | full | 0.882 | 0.971 | 0.914 | 2126.2 |
| bge-m3 | dense | 0.676 | 0.912 | 0.780 | 36.9 |
| bge-m3 | bm25 | 0.588 | 0.941 | 0.726 | 1.9 |
| bge-m3 | dense+bm25 | 0.647 | 0.941 | 0.777 | 31.8 |
| bge-m3 | dense+bm25+rerank | **0.912** | **1.000** | **0.944** | 2307.7 |
| bge-m3 | full | 0.912 | 1.000 | 0.944 | 2339.1 |

MiniLM = `sentence-transformers/all-MiniLM-L6-v2` (English-only, reads at most 256 tokens).
bge-m3 = `BAAI/bge-m3` (multilingual, reads up to 8,192 tokens).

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

## Findings

1. **The embedding model was the bottleneck for dense search.** Swapping MiniLM for bge-m3 raised
   dense hit@1 from 0.41 to 0.68 and cross-language hit@1 from 0/4 to 4/4. MiniLM is English-only and
   truncates the 1,500-character chunks at 256 tokens.
2. **Fusion is only as good as its weakest input.** With MiniLM, RRF pulled BM25 down
   (hit@1 0.59 → 0.50). With bge-m3 both retrievers are reasonable and fusion matches the best hit@5.
3. **The cross-encoder reranker is the largest single gain**: hit@1 0.65 → 0.91 with bge-m3, and every
   answerable question had a correct page in the top 5. Its effect is largest on tables (0.46 → 0.91).
4. **The reranker masks a weak embedding model**: with reranking, MiniLM reaches 0.88 against
   bge-m3's 0.91, provided the right chunk is among the 25 fused candidates.
5. **CLIP visual search adds nothing** on this text-only question set (`full` = `dense+bm25+rerank`).

## Limitations

- \***Latency is overstated for reranked configurations.** Each configuration loads a fresh reranker,
  so model loading lands in the first query's time and is averaged in. Treat these latencies as an
  upper bound; a warm-up query and median latency are the fix.
- **Small sample, no intervals.** One question is 2.9 percentage points of hit@1. Gaps such as
  0.882 vs 0.912 or 0.647 vs 0.676 are one question and should not be read as real differences.
- **One run.** A MiniLM run on a MacBook CPU earlier the same day gave dense hit@1 0.441 vs 0.412 here
  (one question), so small differences also move between environments.
- **Retrieval only.** These numbers say whether the evidence reached the generator, not whether the
  final answer was correct.
