# Multi-Task Learning Aspect Based Sentiment Analysis with BERT

This repository contains the code, experiment outputs, and result snapshots behind our paper:

> **Muhammad Naufal Hakim, Syukron Abu Ishaq Alfarozi, Paulus Insap Santosa**
> *Multi-Task Learning Aspect Based Sentiment Analysis with BERT*
> 2024 16th International Conference on Information Technology and Electrical Engineering (ICITEE)
> DOI: [10.1109/ICITEE62483.2024.10808387](https://doi.org/10.1109/ICITEE62483.2024.10808387)

© 2024 IEEE. The published paper is available via IEEE Xplore through the DOI above.

📄 A slide deck summarizing the work is included in this repo: [`Conference-Presentation.pdf`](Conference-Presentation.pdf).

## What this research does

Aspect-Based Sentiment Analysis (ABSA) predicts not just *overall* sentiment, but the sentiment tied to specific aspects of a product. Prior work on the IndoNLU CASA car-review dataset (1080 reviews, 6 aspects: fuel, machine, others, part, price, service) used a **multi-label learning (MLL)** setup: one classifier per aspect, each deciding all three classes at once (positive / negative / neutral).

This study instead frames the problem as **multi-task learning (MTL)**. For every aspect, the BERT head is split into **two specialized binary classifiers**:

1. **Aspect detection** — is this aspect present? (positive vs. negative label, where "negative" means absent)
2. **Sentiment classification** — *given* the aspect is present, is it positive or negative? (triggered only when aspect detection fires)

The two losses are combined with a **weighted sum**, where the trade-off between tasks is a tunable hyperparameter α:

```
L = α · L_aspect + (1 − α) · L_sentiment
```

α is grid-searched from 0.10 to 0.90 in steps of 0.05, so the model can learn how much to emphasize aspect detection vs. sentiment classification.

## Key results

| Model | Combined F1 | Aspect F1 | Sentiment F1 |
|---|---|---|---|
| IndoBERT baseline (MLL, replicated) | 94.78% | 96.33% | 90.33% |
| **IndoBERT + MTL (ours)** | **96.16%** | **96.93%** | **94.13%** |

- Optimal loss balance found at **α = 0.55** — slightly emphasizing aspect detection improves overall accuracy, since correct sentiment prediction depends on correctly detecting the aspect first.
- All experiments use IndoBERT-large with identical fine-tuning parameters for a fair comparison (batch size 16, lr 1e-5, max sequence length 512, max epoch 75, model selected by lowest validation loss).

## Repository structure

```
├── Conference-Presentation.pdf     <- conference slide deck
├── notebooks/                      <- the 4 final notebooks that produced the paper's numbers
│   ├── [FINAL][Skripsi]CASA-baseline.ipynb      baseline training + evaluation
│   ├── [FINAL][Skripsi]CASA-MTL-Shuffle.ipynb   MTL training over the α grid
│   ├── [FINAL][FIX]MTL-unified.ipynb            MTL combined-task evaluation (Fig. 3)
│   └── [FINAL][FIX]MTL-split-fix.ipynb          MTL per-task evaluation (Figs. 4–5)
├── metrics/                        <- raw metric outputs extracted from the notebooks
└── plots/                          <- charts extracted from notebook outputs
```

### Workflow (two stages)

1. **Training** — the two `[Skripsi]` notebooks fine-tune the models. The baseline notebook replicates the IndoNLU setup and evaluates the baseline. The MTL notebook trains one model per α value and saves checkpoints to `model-MTL-shuffle/`.
2. **Evaluation** — the two `analytics` notebooks load the saved checkpoints and score every α on validation and test sets, producing the α-performance curves and the final numbers reported in the paper.

### Notebooks → paper mapping

| Paper artifact | Source |
|---|---|
| Table III (fine-tuning parameters) | `[FINAL][Skripsi]CASA-MTL-Shuffle.ipynb` |
| Table IV (combined task, 96.16 vs 94.78) | baseline cell 36; MTL `metrics/[FINAL][FIX]MTL-unified.ipyn_cell29_0.txt` (α = 0.55) |
| Table V (aspect 96.93 / sentiment 94.13) | `metrics/[FINAL][FIX]MTL-split-fix.ip_cell33_0.txt` & `..._cell34_0.txt` (α = 0.55) |
| Fig. 3 (combined metrics vs. α) | `plots/fig3-combined-metrics.png` |
| Fig. 4 (aspect detection vs. α) | `plots/fig4-aspect-detection.png` |
| Fig. 5 (sentiment classification vs. α) | `plots/fig5-sentiment-classification.png` |

The `metrics/` folder contains the verbatim notebook outputs backing every number above.

## Result plots

### Combined aspect + sentiment classification vs. loss weight α (Fig. 3)

![Fig. 3 — Combined aspect and sentiment classification performance metrics vs. loss weight](plots/fig3-combined-metrics.png)

### Aspect detection vs. loss weight α (Fig. 4)

![Fig. 4 — Aspect detection performance metrics vs. loss weight](plots/fig4-aspect-detection.png)

### Sentiment classification vs. loss weight α (Fig. 5)

![Fig. 5 — Sentiment classification performance metrics vs. loss weight](plots/fig5-sentiment-classification.png)

### Supplementary: validation-set versions (not in the paper)

| Combined | Aspect | Sentiment |
|---|---|---|
| ![Validation combined](plots/supp-combined-validation.png) | ![Validation aspect](plots/supp-aspect-validation.png) | ![Validation sentiment](plots/supp-sentiment-validation.png) |

## Implementation notes

- Loss for each task is plain cross-entropy (PyTorch); no class weighting was used — per-class weight tensors in the MTL notebook are a commented-out, abandoned experiment.
- Sentiment classifiers are masked: their loss counts only for samples where aspect detection labels the aspect as present (conditional factor `V_asp` in Eq. 2 of the paper).
- Dataset: CASA car reviews from IndoNLU — 810 train / 90 validation / 180 test.

## Citation

If you use this work, please cite:

```bibtex
@INPROCEEDINGS{hakim2024mtlabsa,
  author    = {Hakim, Muhammad Naufal and Alfarozi, Syukron Abu Ishaq and Santosa, Paulus Insap},
  title     = {Multi-Task Learning Aspect Based Sentiment Analysis with BERT},
  booktitle = {2024 16th International Conference on Information Technology and Electrical Engineering (ICITEE)},
  year      = {2024},
  pages     = {264--269},
  doi       = {10.1109/ICITEE62483.2024.10808387}
}
```
