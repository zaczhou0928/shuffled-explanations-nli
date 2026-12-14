"""Build the training sample and all evaluation sets.

Inputs (data/raw):
  dsbs/datasets/esnli/       e-SNLI splits + PaLM chain-of-thought outputs
                             released with Distilling Step-by-Step (Hsieh et al., 2023)
  snli_hard/                 SNLI-hard (Gururangan et al., 2018)
  breaking_nli/data/         Breaking NLI (Glockner et al., 2018)
  hans/                      HANS (McCoy et al., 2019)

Outputs (data/processed): train.jsonl, and one jsonl per evaluation set.
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from perturb import is_function, shuffle_sentence, words  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
LABELS = ["entailment", "neutral", "contradiction"]
PER_LABEL = 2000
BATCH = 5500          # PaLM outputs are stored in batches of 5,500 training examples
N_BATCHES = 100
DATA_SEED = 0


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def parse_palm(output: str) -> tuple[str, str | None]:
    """Same parsing rule as the Distilling Step-by-Step code."""
    rationale = output.split("Answer:")[0].rstrip()
    try:
        label = output.split("Answer: ")[1].split("\n")[0].strip()
    except IndexError:
        label = None
    return rationale, label


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log: dict = collections.OrderedDict()
    es = RAW / "dsbs" / "datasets" / "esnli"

    # ---------------- evaluation sets ----------------
    dev = [dict(premise=r["premise"], hypothesis=r["hypothesis"], label=r["label"])
           for r in read_jsonl(es / "esnli_valid.json")]
    test = [dict(premise=r["premise"], hypothesis=r["hypothesis"], label=r["label"])
            for r in read_jsonl(es / "esnli_test.json")]

    hard_raw = [r for r in read_jsonl(RAW / "snli_hard" / "snli_1.0_test_hard.jsonl")
                if r["gold_label"] in LABELS]
    hard = [dict(premise=r["sentence1"], hypothesis=r["sentence2"],
                 label=LABELS.index(r["gold_label"])) for r in hard_raw]
    test_keys = {(norm(r["premise"]), norm(r["hypothesis"]), r["label"]) for r in test}
    hard_in_test = sum((norm(r["premise"]), norm(r["hypothesis"]), r["label"]) in test_keys
                       for r in hard)
    log["snli_hard_n"] = len(hard)
    log["snli_hard_found_in_snli_test"] = hard_in_test
    hard_keys = {(norm(r["premise"]), norm(r["hypothesis"])) for r in hard}
    for r in test:
        r["hard"] = (norm(r["premise"]), norm(r["hypothesis"])) in hard_keys

    bnli = [dict(premise=r["sentence1"], hypothesis=r["sentence2"],
                 label=LABELS.index(r["gold_label"]), category=r["category"])
            for r in read_jsonl(RAW / "breaking_nli" / "data" / "dataset.jsonl")
            if r["gold_label"] in LABELS]

    hans = []
    with open(RAW / "hans" / "heuristics_evaluation_set.txt", encoding="utf8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(header, line.rstrip("\n").split("\t")))
            hans.append(dict(premise=r["sentence1"], hypothesis=r["sentence2"],
                             label=0 if r["gold_label"] == "entailment" else 1,
                             heuristic=r["heuristic"], subcase=r["subcase"],
                             template=r["template"]))

    # Test-time input-order probe: same SNLI test items with words shuffled.
    rng = random.Random(DATA_SEED)
    test_hypshuf = [dict(r, hypothesis=shuffle_sentence(r["hypothesis"], rng)) for r in test]
    rng = random.Random(DATA_SEED + 1)
    test_bothshuf = [dict(r, premise=shuffle_sentence(r["premise"], rng),
                          hypothesis=shuffle_sentence(r["hypothesis"], rng)) for r in test]

    eval_sets = dict(snli_dev=dev, snli_test=test, snli_hard=hard, breaking_nli=bnli,
                     hans=hans, snli_test_hypshuf=test_hypshuf,
                     snli_test_bothshuf=test_bothshuf)
    for name, rows in eval_sets.items():
        write_jsonl(OUT / f"{name}.jsonl", rows)
        log[f"n_{name}"] = len(rows)
        log[f"labels_{name}"] = dict(sorted(collections.Counter(r["label"] for r in rows).items()))

    # ---------------- training pool ----------------
    train = read_jsonl(es / "esnli_train.json")
    palm: list[str] = []
    for i in range(N_BATCHES):
        with open(es / "llm" / f"train_CoT_{i}.json", encoding="utf8") as f:
            palm.extend(json.load(f))
    log["n_esnli_train"] = len(train)
    log["n_palm_outputs"] = len(palm)
    assert len(palm) == len(train), (len(palm), len(train))

    eval_sents: set[str] = set()
    for name in ["snli_dev", "snli_test", "snli_hard", "breaking_nli"]:
        for r in eval_sets[name]:
            eval_sents.add(norm(r["premise"]))
            eval_sents.add(norm(r["hypothesis"]))

    drop = collections.Counter()
    seen_pairs: set[tuple[str, str]] = set()
    pool: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    teacher_correct = 0
    for i, (r, out) in enumerate(zip(train, palm)):
        rationale, palm_label = parse_palm(out)
        gold = r["label"]
        if gold not in (0, 1, 2):
            drop["no_gold_label"] += 1
            continue
        if palm_label == LABELS[gold]:
            teacher_correct += 1
        else:
            drop["teacher_wrong_or_unparsed"] += 1
            continue
        p, h = norm(r["premise"]), norm(r["hypothesis"])
        if (p, h) in seen_pairs:
            drop["duplicate_pair"] += 1
            continue
        seen_pairs.add((p, h))
        if p in eval_sents or h in eval_sents:
            drop["overlaps_eval_sentence"] += 1
            continue
        ws = words(rationale)
        n_func = sum(is_function(w) for w in ws)
        if "\n" in rationale.strip() or not (6 <= len(ws) <= 40):
            drop["explanation_length_or_multiline"] += 1
            continue
        if n_func < 2 or len(ws) - n_func < 2:
            drop["too_few_content_or_function_words"] += 1
            continue
        pool[gold].append(dict(id=i, premise=r["premise"], hypothesis=r["hypothesis"],
                               label=gold, explanation=" ".join(ws),
                               human_explanation=r.get("explanation_1", "")))
    log["teacher_accuracy_on_train"] = round(teacher_correct / len(train), 4)
    log["dropped"] = dict(drop)
    log["pool_per_label"] = {LABELS[k]: len(v) for k, v in pool.items()}

    rng = random.Random(DATA_SEED)
    sample: list[dict] = []
    for lab in (0, 1, 2):
        sample.extend(rng.sample(pool[lab], PER_LABEL))
    rng.shuffle(sample)
    # `order` lets us take nested, label-balanced subsets (e.g. the first 1,000).
    per_lab_seen = collections.Counter()
    for r in sample:
        r["rank_in_label"] = per_lab_seen[r["label"]]
        per_lab_seen[r["label"]] += 1
    write_jsonl(OUT / "train.jsonl", sample)
    lens = [len(words(r["explanation"])) for r in sample]
    log["n_train"] = len(sample)
    log["train_expl_words_mean"] = round(sum(lens) / len(lens), 2)
    log["train_expl_words_min_max"] = [min(lens), max(lens)]

    with open(OUT / "prep_log.json", "w", encoding="utf8") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
