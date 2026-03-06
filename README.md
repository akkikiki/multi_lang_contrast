# Multi-Language Contrastive Decoding

Compare contrastive decoding (JA - EN) vs baseline JA prompt on Japanese QA benchmark (JamC-QA).

## Model

`mlx-community/gpt-oss-20b-MXFP4-Q8` (MLX-optimized)

## Commands

Start server:
```bash
source .venv/bin/activate && python server.py
```

Run evaluation:
```bash
# Baseline (JA-only)
python eval_jamcqa.py baseline <n_samples>

# Contrastive (JA - EN)
python eval_jamcqa.py contrastive <n_samples>
```

## Language Confusion Analysis

The following scripts produce language confusion CSV files:

- **`measure_language_confusion.py`** — produces both `lc_baseline.csv` and `lc_contrastive.csv`
- **`run_contrastive_lc.py`** — produces `lc_contrastive.csv`

## Results

- Baseline: 20% (4/20)
- Contrastive: 15% (3/20)
