# Group C · Shuffled-rationale ablation on e-SNLI

## Reported result

Group C reached **87.88% test exact-match accuracy (8,633/9,824)**. The answer-only baseline (A) reached 87.76% (8,622/9,824) and the original-rationale run (B) reached 89.50% (8,792/9,824). Computed from the raw counts, C gained **0.11 percentage points** over A and dropped **1.62 percentage points** from B. Recall for entailment, neutral, and contradiction was 87.29%, 84.87%, and 91.47%, respectively.

## Methods paragraph

We fine-tuned T5 v1.1 Base on 68,670 e-SNLI training examples (a 12.5% subsample) with a task-prefixed answer and rationale objective. For Group C, we permuted the non-special token IDs within each training rationale while preserving their multiset and leaving the input text and answer labels unchanged. The permutation used Python's random generator seeded with 20261210 plus the row index in the selected training data. Token order changed for 68,637 examples. We selected the checkpoint using exact-match accuracy on a fixed 512-example validation subset and evaluated it on the full 9,824-example test split. The single-seed comparison suggests that token order contributed to the gain observed with intact rationales in this setup.

## Reproduce on a CUDA machine

Requirements include Python 3.13, CUDA-enabled PyTorch (the original Colab used 2.14.1+cu130 on a T4), Git, unzip, and network access to GitHub and Hugging Face. The runner clones [the upstream Distilling Step-by-Step repository](https://github.com/google-research/distilling-step-by-step), extracts its packaged e-SNLI data from `datasets.zip`, and loads [T5 v1.1 Base](https://huggingface.co/google/t5-v1_1-base). It uses the upstream PaLM rationales and ground-truth answer labels. The original Colab setup cloned the default repository branch without pinning a commit. Set `DSS_REPO_DIR` to use a compatible checkout you already have.

From this folder, with CUDA PyTorch already installed in an active Python environment:

```bash
python3 -m pip install -r requirements.txt
bash run_group_c.sh
```

In Colab, a virtual environment with `--system-site-packages` can reuse the runtime's CUDA PyTorch. To select an interpreter, set `GROUP_C_PYTHON` to its absolute path. Use a persistent directory with enough room for the model cache and trainer checkpoints if training will span sessions.

| Setting | Value |
|---|---|
| Training seed | 42 |
| Rationale shuffle seed | 20261210 + training row index |
| Rationale loss weighting parameter | alpha = 0.5 |
| Batch size per device / gradient accumulation | 4 / 16 |
| Learning rate | 5e-5 |
| Maximum input length / generation setting | 1024 / 8 |
| Optimizer steps / validation interval | 10000 / 1000 |

The packaged runner uses `output/` by default, or `GROUP_C_OUTPUT_DIR` if set. It keeps the training and evaluation logic from Colab and uses local checkpoints instead of the original Drive-copy routine. It starts fresh with an empty output directory and resumes from a complete checkpoint when rerun with the same directory. It writes `test_predictions.csv` with zero-based `example_index`, `gold_label`, and `prediction`. The original run selected checkpoint 10000. See `observed_results.txt` for the original notebook output. The historical per-example CSV could not be retrieved for this package. The packaged runner was syntax-checked, and the reported accuracy comes from the original Colab run.

## Team submission

Add this folder to the shared repository alongside Groups A and B. Link the shared repository in the final report. If the report omits a GitHub link, upload the combined code through the Gradescope code assignment.
