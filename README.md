# Do Shuffled Teacher Explanations Still Help on NLI Challenge Sets?

DS-GA 1011 final project (Zac Zhou, Chenwei Qi). The paper is in [`report/main.pdf`](report/main.pdf).

We fine-tune Qwen3-0.6B-Base with LoRA on 6,000 e-SNLI pairs under eight training targets that
differ only in the text placed after the label (nothing, the teacher's explanation, three shuffles of
it, another example's explanation, its content words, its function words), and evaluate on SNLI test,
SNLI-hard, Breaking NLI and HANS.

Main results:

- On SNLI test and SNLI-hard all eight targets score within 0.4 points of each other.
- Students trained on locally scrambled explanations become less sensitive to the word order of
  their input and lose about one AUC point on the HANS lexical-overlap heuristic. Reordering intact
  three-word chunks has a much smaller effect.
- Content words alone give the highest Breaking NLI and the lowest HANS scores; an explanation
  borrowed from another example changes nothing.

## Layout

| Path | What it is |
|---|---|
| `src/perturb.py` | The explanation perturbations (shuffles, mismatch, content/function split) |
| `src/prepare_data.py` | Builds the 6,000-example training set and all evaluation sets |
| `src/train.py` | LoRA fine-tuning for one condition and seed, then evaluation; saves per-example label log-probabilities |
| `src/run_queue.py` | Runs groups of (condition, seed) jobs, skipping finished ones |
| `src/pick_lr.py` | Selects the learning rate from the tuning runs |
| `src/probe_expl.py` | Scores held-out explanations (intact, shuffled, borrowed) under each trained student |
| `src/analyze.py` | Tables and figures from the saved log-probabilities |
| `tests/test_perturb.py` | Unit tests for the perturbations |
| `run_all.sh` | The whole pipeline |
| `data/processed/train.jsonl` | The 6,000 training pairs with every target, as used in the paper |
| `results/analysis/` | Per-run metrics, seed-paired differences, summary |
| `results/replication_hypotheses.md` | The four predictions written down before seeds 5-9 were run |
| `results/runs/<run>/metrics.json` | Settings and headline metrics of every run (adapters and log-probabilities are not uploaded) |
| `logs/` | Logs of the tuning, training and probe runs |
| `t5_reproduction/` | The T5 reference run of Appendix H (see `T5_REPRODUCTION.md`) |
| `report/` | LaTeX source and PDF of the paper |

## Reproducing

Python 3.12, PyTorch 2.6 (CUDA 12.4), transformers 5.27, peft 0.22; see `requirements.txt`.
One run takes two to eight minutes on an RTX 4080 SUPER (16 GB); run one job at a time, since a
single training run uses most of the memory. The full study is 93 training runs, about five GPU-hours.

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # torch from the cu124 index
python -m pytest tests                      # perturbation unit tests
python src/prepare_data.py                  # needs the raw files listed below
bash run_all.sh                             # tuning, all runs (resumable), probe, tables and figures
```

`run_all.sh` calls the interpreter at `.venv/Scripts/python.exe` (Windows); on Linux or macOS change
the `PY` line to `.venv/bin/python`.

Raw data expected under `data/raw/` (not included here):

- `dsbs/datasets/esnli/`: e-SNLI splits and PaLM rationales from `datasets.zip` in
  <https://github.com/google-research/distilling-step-by-step>
- `snli_hard/snli_1.0_test_hard.jsonl`: SNLI-hard (Gururangan et al., 2018). The official host was
  unreachable when we ran, so we used the copy at <https://huggingface.co/datasets/au123/snli-hard> and
  checked it against SNLI test (3,228 of 3,261 pairs match a test pair and its label exactly).
- `breaking_nli/data/dataset.jsonl`: <https://github.com/BIU-NLP/Breaking_NLI>
- `hans/heuristics_evaluation_set.txt`: <https://github.com/tommccoy1/hans>

`train.py` sets `USE_HUB_KERNELS=NO` so that transformers uses its plain PyTorch layers.

## T5 reference run

`t5_reproduction/` holds the wrapper that reruns the task-prefix recipe of Hsieh et al. (2023) with
shuffled rationales on a Colab T4. It is independent of the pipeline above; `T5_REPRODUCTION.md` and
`t5_reproduction/README.md` describe it.
