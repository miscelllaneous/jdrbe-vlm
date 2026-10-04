# jdrbe-vlm

Evaluation code and results for open-weight vision-language models on the Japanese Diagnostic Radiology Board Examination (JDRBE).

## Repository structure

### `src/`

#### Statistical analysis

| File | Output |
|---|---|
| `metrics.py` | `metrics_per_seed.csv`, `metrics_aggregate.csv` (+ `_text` variants) |
| `stats_bootstrap.py` | `stats_paired_bootstrap.csv` (all-seed effect sizes with question-level bootstrap BCa 95% CI + sign-flip permutation + BH in 3 axis families) |
| `human_subset_2025.py` | `human_subset_2025.csv` (2025 subset accuracy + Wilson CI) |
| `year_subset.py` | `year_subset_accuracy.csv` (per-year accuracy) |
| `lang_ratio.py` | `lang_ratio.csv` (output language character-type ratios) |
| `build_tokens_aggregate.py` | `tokens_aggregate.csv` (per-model mean token counts) |

#### Reproduction without raw data

| File | Description |
|---|---|
| `reproduce_from_matrix.py` | Reproduces `metrics_per_seed` and `metrics_aggregate` from `question_correctness_matrix.csv` alone. |
| `stats_bootstrap.py` | Builds `stats_paired_bootstrap.csv` (all-seed effect sizes, BCa CI, permutation p-values, BH) from `question_correctness_matrix.csv` alone. |
| `rank_stability_2025.py` | Rank stability of model accuracy between the 2025 questions and the 2021, 2023, and 2024 questions (Spearman and Kendall correlations with bootstrap CI). |
| `sensitivity_bootstrap.py` | Sensitivity of the reported CIs to the number of runs (question-only, nested, and crossed resampling of questions and runs). |

#### GPU memory measurement

| Directory | Description |
|---|---|
| `lora_gemma_image/` | Peak GPU memory of gemma-4-31B-it (BF16) with image input on one 96-GB GPU, for inference and LoRA fine-tuning on VQA-RAD. Has its own `pyproject.toml`; measured values are in `results.jsonl`. |

### `results/`

#### Primary data

| File | Description |
|---|---|
| `question_correctness_matrix.csv` | Per-question correctness for all model x condition x seed combinations |
| `summary.csv` | Per-cell inference summary (token counts, question counts) |
| `lang_ratio.csv` | Output language distribution (kana/han/latin fractions per model x condition) |

#### Derived data 

| File | Description |
|---|---|
| `metrics_per_seed.csv` | Per-seed accuracy and valid rate |
| `metrics_aggregate.csv` | 3-seed mean/std accuracy and valid rate |
| `metrics_per_seed_text.csv` | Same as above, text-only ablation |
| `metrics_aggregate_text.csv` | Same as above, text-only ablation |
| `stats_paired_bootstrap.csv` | All-seed effect sizes with BCa 95% CIs and sign-flip permutation p-values, BH-corrected (3 axis families) |
| `human_subset_2025.csv` | 2025 exam subset accuracy with Wilson 95% CI |
| `year_subset_accuracy.csv` | Per-year accuracy breakdown |
| `tokens_aggregate.csv` | Per-model mean token counts (thinking / post-thinking / total) |
| `rank_stability_2025.csv`, `rank_stability_2025_summary.txt` | Per-model accuracy and rank on the 2025 vs 2021-2024 questions, with rank correlations |
| `sensitivity_bootstrap.csv`, `sensitivity_bootstrap_summary.txt` | CI bounds under each resampling scheme and single-run effect estimates |

### `config/`

Per-cell YAML configuration files (`{model}_{lang}_{mode}_seed{N}.yaml`) for `vision/` and `text/` inference modes.

### `prompts/`

Prompt templates for `vision/` and `text/` modes, with language variants and model-specific overrides.

## Quick start

```bash
# Install dependencies
uv sync

# Reproduce statistics from the included matrix (no raw data needed)
uv run python -m src.reproduce_from_matrix

# All-seed bootstrap/permutation significance (also from the matrix alone)
uv run python -m src.stats_bootstrap

# Additional analyses (also from the matrix alone)
uv run python -m src.rank_stability_2025
uv run python -m src.sensitivity_bootstrap
```

## License

The code and derived data in this repository are licensed under the
Creative Commons Attribution-NonCommercial 4.0 International license
(CC BY-NC 4.0). See [LICENSE](LICENSE) for the full text, or
<https://creativecommons.org/licenses/by-nc/4.0/> for a summary.

Note: this license covers only the authors' own code and derived data. The
underlying JDRBE examination questions are copyrighted by the Japan
Radiological Society and are not included in this repository. Each
evaluated model remains subject to its own upstream license.
