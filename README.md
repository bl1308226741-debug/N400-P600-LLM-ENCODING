# N400-P600-LLM-ENCODING

Code for: **"Large Language Model Representations Differentially Encode N400 and P600 ERP Components Across Processing Layers"**

## Overview

This repository contains all analysis code for the study, which investigates whether Llama-family large language models differentially encode two ERP components associated with language comprehension:
- **N400** (300–500 ms, centro-parietal): lexical-semantic prediction error
- **P600** (500–900 ms, centro-parietal): syntactic/prediction-confirmation positivity

Key findings:
1. Both N400 and P600 are encoded in Llama 3.1 8B representations, with P600 encoded more strongly (subject-level t(21) = 5.34, p = 2.7 × 10⁻⁵)
2. N400 peaks at earlier layers (L10) than P600 (L15), a **peak-layer separation** absent in smaller models
3. This peak-layer separation is a scale-dependent pattern: absent in Llama 1B/3B, present in Llama 8B
4. Results replicate across two independent datasets (Frank et al. 2015; Brennan & Hale 2019)
5. Mistral-7B (same 33-layer architecture) shows the opposite pattern, ruling out architectural confounds

## Repository Structure

```
N400-P600-LLM-ENCODING/
├── DERCo_Analysis_Pipeline.ipynb   # Self-contained reproducibility notebook
│
├── derco/                          # Main dataset: DERCo (22 participants, RSVP)
│   ├── llama_extract.py            # Extract Llama 3.1/3.2 layer activations
│   ├── erp_anova.py                # N400/P600 ~ p_cloze ANOVA + permutation
│   ├── lmm_analysis.py             # Linear mixed models (p_cloze_z, surprisal_z)
│   ├── encoding_model_n400.py      # N400 encoding model (Ridge CV, 10k permutation)
│   ├── encoding_model_p600.py      # P600 encoding model (same pipeline)
│   ├── subject_level_ttest.py      # Subject-level paired t-test (valid df=21)
│   ├── gpt2_surprisal.py           # GPT-2 medium surprisal as robustness check
│   ├── splithalf_reliability.py    # Spearman-Brown split-half reliability
│   ├── pca_sensitivity.py          # Global vs. nested PCA sensitivity
│   ├── representation_drift.py     # Layer-to-layer representation drift
│   └── manifold_dimensionality.py  # Participation ratio across layers
│
├── mistral/                        # Control: Mistral-7B (same 33 layers, different family)
│   ├── extract.py                  # Extract Mistral-7B activations
│   └── encoding.py                 # Mistral encoding model (N400 + P600)
│
├── frank/                          # Replication 1: Frank et al. (2015), RSVP
│   ├── frank_00_prepare.py         # ERP preprocessing
│   ├── frank_01_extract.py         # Activation extraction
│   ├── frank_02_encoding.py        # Encoding models (Llama 1B/3B/8B)
│   ├── frank_1b_3b_pipeline.py     # Cross-model scaling pipeline
│   ├── frank_additional.py         # ANOVA, LMM, split-half for Frank data
│   └── frank_combined_figure.py    # Cross-model figure
│
├── brennan/                        # Replication 2: Brennan & Hale (2019), natural reading
│   ├── prepare.py                  # ERP preprocessing (ICA-cleaned)
│   ├── brennan_01_extract.py       # Activation extraction
│   ├── brennan_02_encoding.py      # Encoding models
│   └── brennan_additional.py       # ANOVA, OLS, split-half for Brennan data
│
└── figures/                        # Figure generation
    ├── make_figures.py             # Main result figures
    ├── make_figure3_crossmodel.py  # Cross-model scaling figure
    └── journal_figures.py          # Publication-ready figures
```

## Data

Data are **not** included in this repository due to participant privacy restrictions.

- **DERCo**: Contact the DERCo data custodians (see paper for details)
- **Frank et al. 2015**: https://www.stefanfrank.info/data/
- **Brennan & Hale 2019**: https://deepblue.lib.umich.edu/data/concern/data_sets/8p58pd907

Expected data directory on the analysis server:
```
/root/autodl-tmp/derco_pipeline/
├── eeg_data/           # Raw EEG epochs (MNE format)
├── results_v3/
│   └── n400_p600_roi.csv   # Preprocessed ERP amplitudes + word metadata
└── llm_activations/    # Extracted layer activations (saved as .npy)
```

## Models

Analyses use locally cached model weights (no internet required at runtime):

| Model | Path on server | Used for |
|-------|---------------|---------|
| Llama 3.1 8B | `/root/autodl-tmp/llama3.1_8b` | Main DERCo analysis |
| Llama 3.2 1B | `/root/autodl-tmp/llama3.2_1b` | Scaling analysis |
| Llama 3.2 3B | `/root/autodl-tmp/llama3.2_3b` | Scaling analysis |
| Mistral-7B-v0.1 | `/root/autodl-tmp/mistral_7b` | Control analysis |
| GPT-2 medium | `/root/autodl-tmp/gpt2_medium` | Surprisal robustness check |

## Encoding Model Pipeline

All encoding models follow the same pipeline:

1. **Global PCA**: Fit on all words across all layers → 50 components
2. **RidgeCV**: 5-fold cross-validation, α ∈ {0.01, 0.1, 1, 10, 100, 1000}
3. **Permutation test**: 10,000 label-shuffled permutations, FDR-corrected
4. **Bootstrap CI**: 1,000 bootstrap resamples, 95% CI
5. **Statistical inference**: Subject-level mean R² → paired t-test (df = 21)

Token extraction: **last subword token** of each word (following Toneva et al. 2019).

## Dependencies

```
python >= 3.9
torch >= 2.0
transformers >= 4.35
mne >= 1.4
numpy, scipy, pandas, scikit-learn, statsmodels, matplotlib
```

## Quick Start

The `DERCo_Analysis_Pipeline.ipynb` notebook reproduces the main results end-to-end given the preprocessed ERP CSV and model activations.

## Citation

*Citation will be added upon publication.*

## License

MIT License — see [LICENSE](LICENSE).
