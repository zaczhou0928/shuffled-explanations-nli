import csv
import json
import os
import random
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import train_utils
from transformers.trainer_utils import IntervalStrategy

TRAIN_SEED = 42
SHUFFLE_SEED = 20261210
VALIDATION_SIZE = 512
LABELS = ("entailment", "neutral", "contradiction")

RUN_DIR = Path(os.environ["RUN_DIR"])
CHECKPOINT_DIR = RUN_DIR / "checkpoints"
ORIGINAL_TRAIN = train_utils.train_and_evaluate
ORIGINAL_TRAINER = train_utils.TaskPrefixTrainer
active_trainer = None


STATE_FILES = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def has_weights(path):
    return any((path / name).is_file() and (path / name).stat().st_size > 0
               for name in WEIGHT_FILES)


def complete(path):
    return has_weights(path) and all(
        (path / name).is_file() and (path / name).stat().st_size > 0
        for name in STATE_FILES
    )


def checkpoint_folders(root):
    return sorted(
        (path for path in root.glob("checkpoint-*")
         if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
    )


def restore_latest():
    candidates = [path for path in checkpoint_folders(CHECKPOINT_DIR) if complete(path)]
    return candidates[-1] if candidates else None


class GroupCTrainer(ORIGINAL_TRAINER):
    def _load_rng_state(self, checkpoint):
        # Trainer saves NumPy RNG state alongside the PyTorch RNG tensors.
        numpy_rng_types = [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("uint32")),
        ]
        with torch.serialization.safe_globals(numpy_rng_types):
            return super()._load_rng_state(checkpoint)

    def __init__(self, *args, **kwargs):
        settings = kwargs["args"]
        settings.output_dir = str(CHECKPOINT_DIR)
        settings.save_strategy = IntervalStrategy.STEPS
        settings.save_steps = settings.eval_steps
        settings.save_total_limit = 2
        settings.load_best_model_at_end = True
        settings.metric_for_best_model = "eval_test_accuracy"
        settings.greater_is_better = True
        settings.logging_steps = 50
        super().__init__(*args, **kwargs)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        return super().compute_loss(model, inputs, return_outputs=return_outputs)

    def train(self, *args, **kwargs):
        global active_trainer
        active_trainer = self

        latest = restore_latest()
        if latest is not None:
            state = json.loads(
                (latest / "trainer_state.json").read_text(encoding="utf-8")
            )
            if state["global_step"] >= self.args.max_steps:
                best = state.get("best_model_checkpoint")
                if not best or not Path(best).is_dir():
                    raise RuntimeError("The best checkpoint is missing.")
                print("Training already complete. Loading:", best)
                self._load_from_checkpoint(best)
                self.state.best_model_checkpoint = best
                self.state.best_metric = state.get("best_metric")
                return None

            print("Resuming from:", latest)
            kwargs["resume_from_checkpoint"] = str(latest)
        else:
            print("Starting from the original T5-Base checkpoint.")

        return super().train(*args, **kwargs)


def train_shuffled_group(args, seed, tokenizer, datasets, compute_metrics):
    protected_ids = set(tokenizer.all_special_ids)
    original_train = datasets["train"]

    def shuffle_rationales(batch, indices):
        shuffled_labels = []
        changed = []

        for token_ids, index in zip(batch["aux_labels"], indices):
            shuffled_ids = list(token_ids)
            positions = [
                position
                for position, token_id in enumerate(token_ids)
                if token_id not in protected_ids
            ]
            values = [token_ids[position] for position in positions]
            random.Random(SHUFFLE_SEED + int(index)).shuffle(values)

            for position, token_id in zip(positions, values):
                shuffled_ids[position] = token_id

            shuffled_labels.append(shuffled_ids)
            changed.append(shuffled_ids != token_ids)

        return {
            "aux_labels": shuffled_labels,
            "rationale_changed": changed,
        }

    shuffled_train = original_train.map(
        shuffle_rationales,
        batched=True,
        with_indices=True,
        load_from_cache_file=False,
        desc="Shuffling training rationale token IDs",
    )
    changed_count = sum(shuffled_train["rationale_changed"])
    if changed_count == 0:
        raise RuntimeError("No training rationale changed.")

    print(f"Training examples: {len(shuffled_train)}")
    print(f"Rationales with changed token order: {changed_count}/{len(shuffled_train)}")
    print(f"Training seed: {TRAIN_SEED}")
    print(f"Shuffle seed: {SHUFFLE_SEED}")
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")

    full_test = datasets["test"]
    evaluation_datasets = datasets.copy()
    evaluation_datasets["train"] = shuffled_train.remove_columns(
        "rationale_changed"
    )
    evaluation_datasets["test"] = datasets["valid"].shuffle(
        seed=TRAIN_SEED
    ).select(range(VALIDATION_SIZE))

    def validation_metrics(eval_pred):
        metrics = compute_metrics(eval_pred)
        print(f"Validation exact-match accuracy: {metrics['accuracy']:.2%}")
        return metrics

    ORIGINAL_TRAIN(
        args, seed, tokenizer, evaluation_datasets, validation_metrics
    )

    trainer = active_trainer
    print("Best validation accuracy:", trainer.state.best_metric)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)

    if len(full_test) != 9824:
        raise RuntimeError(f"Unexpected test set size: {len(full_test)}")

    trainer.compute_metrics = compute_metrics
    result = trainer.predict(full_test, metric_key_prefix="test")

    predictions = tokenizer.batch_decode(
        result.predictions[0], skip_special_tokens=True
    )
    label_ids = result.label_ids[0]
    gold_labels = tokenizer.batch_decode(
        np.where(label_ids == -100, tokenizer.pad_token_id, label_ids),
        skip_special_tokens=True,
    )

    if len(predictions) != len(full_test) or len(gold_labels) != len(full_test):
        raise RuntimeError("Prediction or label count does not match test set size.")

    output_file = RUN_DIR / "test_predictions.csv"
    temporary_file = RUN_DIR / "test_predictions.tmp"
    with temporary_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["example_index", "gold_label", "prediction"])
        for index, (gold, prediction) in enumerate(zip(gold_labels, predictions)):
            writer.writerow([index, gold, prediction])
    temporary_file.replace(output_file)

    gold_counts = Counter(gold_labels)
    correct_counts = Counter(
        gold for gold, prediction in zip(gold_labels, predictions)
        if gold == prediction
    )
    correct = sum(correct_counts.values())
    total = len(full_test)
    difference_vs_b = 100 * (correct / total - 8792 / 9824)

    print(f"C test exact-match accuracy: {correct}/{total} = {correct / total:.2%}")
    print(f"C minus B: {difference_vs_b:+.2f} percentage points")
    for label in LABELS:
        count = gold_counts[label]
        print(f"Recall[{label}]: {correct_counts[label]}/{count} = {correct_counts[label] / count:.2%}")
    print("Predictions saved to:", output_file)


if not torch.cuda.is_available():
    raise RuntimeError("This experiment requires a CUDA-capable PyTorch runtime.")

print("GPU:", torch.cuda.get_device_name())
train_utils.TaskPrefixTrainer = GroupCTrainer
train_utils.train_and_evaluate = train_shuffled_group

sys.argv = [
    "run.py",
    "--from_pretrained", "google/t5-v1_1-base",
    "--dataset", "esnli",
    "--model_type", "task_prefix",
    "--label_type", "gt",
    "--llm", "palm",
    "--alpha", "0.5",
    "--subsample", "0.125",
    "--batch_size", "4",
    "--grad_steps", "16",
    "--max_input_length", "1024",
    "--gen_max_len", "8",
    "--max_steps", "10000",
    "--eval_steps", "1000",
    "--lr", "5e-5",
    "--run", str(TRAIN_SEED),
]

runpy.run_path("run.py", run_name="__main__")
