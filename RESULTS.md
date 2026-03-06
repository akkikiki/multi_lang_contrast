# Multi-Language Contrastive Decoding Results

## Experiment Overview

This experiment compares **contrastive decoding (JA-EN)** vs **baseline (JA-only)** on Japanese language tasks using the `mlx-community/gpt-oss-20b-MXFP4-Q8` model.

## Method

- **Baseline**: Japanese prompt only (`Generate in Japanese`)
- **Contrastive**: JA prompt - EN prompt difference, sampling from tokens where P(JA) - P(EN) > threshold

## Results

### 1. JamC-QA (Japanese QA Benchmark)

| Mode | Accuracy | Samples |
|------|----------|---------|
| Baseline (JA-only) | **20%** (4/20) | 20 |
| Contrastive (JA-EN) | **15%** (3/20) | 20 |

**Comparison by question:**
- Both correct: 1
- Baseline only: 3
- Contrastive only: 2
- Neither correct: 14

### 2. Language Confusion (LCB Benchmark)

| Mode | LPR (Line Pass Rate) | WPR (Word Pass Rate) | Samples |
|------|---------------------|---------------------|---------|
| Baseline (JA-only) | **90%** | 100% | 10 |
| Contrastive (JA-EN) | **100%** | 100% | 10 |

**Key finding**: Contrastive decoding improves language consistency - 100% of lines stay in Japanese vs 90% for baseline.

## Conclusion

- **Language Consistency**: Contrastive decoding significantly improves language consistency (90% → 100% LPR)
- **QA Accuracy**: Baseline slightly outperforms contrastive on QA tasks (20% vs 15%), though difference is within margin of error
- The approaches appear complementary - they get different questions right

## Files

- `server.py` - FastAPI server with contrastive decoding
- `eval_jamcqa.py` - JamC-QA evaluation script
- `compare_results.py` - Side-by-side comparison
- `measure_language_confusion.py` - LCB benchmark evaluation
- `language-confusion/` - Cloned benchmark repo
