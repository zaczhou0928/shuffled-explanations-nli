"""Fine-tune Qwen3-0.6B-Base with LoRA under one explanation condition and
evaluate on every evaluation set.

The training sequence is
    Premise: ...\nHypothesis: ...\nAnswer: <label>[\nExplanation: <text><eos>]
and the loss is
    mean CE over the label tokens  +  lam * mean CE over the explanation tokens,
so the label term is identical in every condition. At test time the model is
only asked for the token after "Answer:", so explanations can influence
predictions only through what they did to the weights during training.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Use the plain PyTorch implementation of every layer: recent transformers
# versions otherwise fetch optimized "hub kernels", which need Triton (not
# available on Windows) and would add a moving part to reproduction.
os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from perturb import build_targets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODEL = "Qwen/Qwen3-0.6B-Base"
LABELS = ["entailment", "neutral", "contradiction"]
EVAL_SETS = ["snli_dev", "snli_test", "snli_hard", "breaking_nli", "hans",
             "snli_test_hypshuf", "snli_test_bothshuf"]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt(premise: str, hypothesis: str) -> str:
    return f"Premise: {premise}\nHypothesis: {hypothesis}\nAnswer:"


def load_train(n_train: int) -> list[dict]:
    rows = read_jsonl(DATA / "train.jsonl")
    if n_train < len(rows):  # nested, label-balanced subset
        per = n_train // 3
        rows = [r for r in rows if r["rank_in_label"] < per]
    return rows


def encode_train(tok, rows, targets, hyp_only=False):
    eos = tok.eos_token_id
    examples = []
    for r, t in zip(rows, targets):
        p = (f"Hypothesis: {r['hypothesis']}\nAnswer:" if hyp_only
             else prompt(r["premise"], r["hypothesis"]))
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        a_ids = tok(" " + LABELS[r["label"]], add_special_tokens=False)["input_ids"]
        e_ids = [] if t is None else tok("\nExplanation: " + t, add_special_tokens=False)["input_ids"] + [eos]
        examples.append((p_ids, a_ids, e_ids))
    return examples


def collate(batch, pad_id, device):
    n = max(len(p) + len(a) + len(e) for p, a, e in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    seg = torch.zeros((len(batch), n), dtype=torch.long)  # 1 = label, 2 = explanation
    for i, (p, a, e) in enumerate(batch):
        full = p + a + e
        ids[i, :len(full)] = torch.tensor(full)
        att[i, :len(full)] = 1
        seg[i, len(p):len(p) + len(a)] = 1
        seg[i, len(p) + len(a):len(full)] = 2
    return ids.to(device), att.to(device), seg.to(device)


def make_batches(prompt_lens, bs, rng):
    """Shuffled batches of similar prompt length (less padding, same compute
    result). Bucketing uses the prompt only, so for a given seed every
    condition sees exactly the same batches in the same order."""
    idx = list(range(len(prompt_lens)))
    rng.shuffle(idx)
    out = []
    for s in range(0, len(idx), bs * 50):
        chunk = sorted(idx[s:s + bs * 50], key=lambda i: prompt_lens[i])
        out += [chunk[k:k + bs] for k in range(0, len(chunk), bs)]
    rng.shuffle(out)
    return out


def backbone(model):
    """The transformer without the output layer (works with or without LoRA)."""
    m = model.base_model.model if hasattr(model, "peft_config") else model
    return m.model


def segment_loss(model, ids, att, seg, lam, mode="segment"):
    """Per-example mean CE on label tokens + lam * mean CE on explanation tokens.

    The vocabulary projection is applied only at supervised positions (the
    prompt carries no loss), which is equivalent to masking the full-sequence
    loss but far cheaper with a 150k-token vocabulary.
    """
    hidden = backbone(model)(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    seg_t, tgt = seg[:, 1:], ids[:, 1:]
    b_idx, t_idx = torch.nonzero(seg_t > 0, as_tuple=True)
    logits = model.get_output_embeddings()(hidden[b_idx, t_idx])
    ce_flat = F.cross_entropy(logits.float(), tgt[b_idx, t_idx], reduction="none")
    ce = torch.zeros(seg_t.shape, device=ids.device, dtype=ce_flat.dtype)
    ce[b_idx, t_idx] = ce_flat
    lab_m, exp_m = (seg_t == 1).float(), (seg_t == 2).float()
    l_lab = (ce * lab_m).sum(1) / lab_m.sum(1).clamp(min=1)
    l_exp = (ce * exp_m).sum(1) / exp_m.sum(1).clamp(min=1)
    if mode == "token":  # ordinary LM loss: one average over all target tokens
        total = (ce * (lab_m + exp_m)).sum(1) / (lab_m + exp_m).sum(1)
        return total.mean(), l_lab.mean().item(), l_exp.mean().item()
    return (l_lab + lam * l_exp).mean(), l_lab.mean().item(), l_exp.mean().item()


@torch.no_grad()
def score(model, tok, rows, label_tok_ids, device, bs=256, prefix="", hyp_only=False):
    """Log-probability of each label's first token right after 'Answer:'."""
    texts = [prefix + (f"Hypothesis: {r['hypothesis']}\nAnswer:" if hyp_only
                       else prompt(r["premise"], r["hypothesis"])) for r in rows]
    enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = np.zeros((len(enc), 3), dtype=np.float32)
    lab = torch.tensor(label_tok_ids, device=device)
    if prefix:  # in-context prompts are several times longer; keep the batch within GPU memory
        bs = min(bs, 48)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        n = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), n), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        last = torch.zeros(len(idx), dtype=torch.long)
        for k, i in enumerate(idx):
            ids[k, :len(enc[i])] = torch.tensor(enc[i])
            att[k, :len(enc[i])] = 1
            last[k] = len(enc[i]) - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone(model)(input_ids=ids.to(device),
                                     attention_mask=att.to(device)).last_hidden_state
            h = hidden[torch.arange(len(idx)), last.to(device)]
            logits = model.get_output_embeddings()(h)
        lp = torch.log_softmax(logits.float(), dim=-1)[:, lab]
        out[idx] = lp.cpu().numpy()
    return out


def accuracy(name: str, rows, logp) -> float:
    pred = logp.argmax(1)
    gold = np.array([r["label"] for r in rows])
    if name == "hans":  # neutral and contradiction both count as non-entailment
        pred = (pred != 0).astype(int)
    return float((pred == gold).mean())


@torch.no_grad()
def generate(model, tok, rows, device, max_new_tokens=40):
    tok.padding_side = "left"
    enc = tok([prompt(r["premise"], r["hypothesis"]) for r in rows], return_tensors="pt",
              padding=True, add_special_tokens=False).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    tok.padding_side = "right"
    return tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def fewshot_prefix(seed: int, k_per_label: int = 2) -> str:
    rows = read_jsonl(DATA / "train.jsonl")
    rng = random.Random(seed)
    demos = []
    for lab in range(3):
        demos += rng.sample([r for r in rows if r["label"] == lab], k_per_label)
    rng.shuffle(demos)
    return "".join(prompt(r["premise"], r["hypothesis"]) + " " + LABELS[r["label"]] + "\n\n"
                   for r in demos)


def run(cond: str, seed: int, out_dir: Path, lr: float = 2e-4, epochs: int = 3, bs: int = 32,
        n_train: int = 6000, lam: float = 1.0, rank: int = 16, eval_sets=None,
        save_adapter: bool = True, max_steps: int | None = None, hyp_only: bool = False,
        loss_mode: str = "segment") -> dict:
    eval_sets = eval_sets or EVAL_SETS
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    # Optional cap so that two workers can share one GPU without spilling into
    # (very slow) shared system memory on Windows.
    frac = float(os.environ.get("GPU_MEM_FRACTION", "0"))
    if frac > 0:
        torch.cuda.set_per_process_memory_fraction(frac)
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    label_tok_ids = [tok(" " + l, add_special_tokens=False)["input_ids"][0] for l in LABELS]
    assert len(set(label_tok_ids)) == 3, "label first tokens must be distinct"

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device)
    info = dict(cond=cond, seed=seed, lr=lr, epochs=epochs, bs=bs, n_train=n_train, lam=lam,
                rank=rank, hyp_only=hyp_only, loss_mode=loss_mode, model=MODEL)
    prefix = ""
    t0 = time.time()

    if cond in ("zeroshot", "fewshot"):
        if cond == "fewshot":
            prefix = fewshot_prefix(seed)
        model.eval()
    else:
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        rows = load_train(n_train)
        targets = build_targets(cond, [r["explanation"] for r in rows], [r["label"] for r in rows],
                                [r["premise"] for r in rows], seed)
        data = encode_train(tok, rows, targets, hyp_only=hyp_only)
        info["example_target"] = targets[0]
        info["mean_expl_tokens"] = float(np.mean([len(e) for _, _, e in data]))

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        steps_per_epoch = math.ceil(len(data) / bs)
        total = steps_per_epoch * epochs if max_steps is None else max_steps
        warm = max(1, int(0.06 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / (total - warm)))
        order_rng = random.Random(seed)
        model.train()
        step, curve = 0, []
        done = False
        for _ in range(epochs):
            for b in make_batches([len(p) for p, _, _ in data], bs, order_rng):
                ids, att, seg = collate([data[i] for i in b], tok.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, l_lab, l_exp = segment_loss(model, ids, att, seg, lam, loss_mode)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == total:
                    curve.append((step, round(l_lab, 4), round(l_exp, 4)))
                if step >= total:
                    done = True
                    break
            if done:
                break
        info["train_seconds"] = round(time.time() - t0, 1)
        info["steps"] = step
        info["loss_curve"] = curve
        model.eval()
        if save_adapter:
            model.save_pretrained(out_dir / "adapter")

    t1 = time.time()
    info["acc"] = {}
    for name in eval_sets:
        rows = read_jsonl(DATA / f"{name}.jsonl")
        logp = score(model, tok, rows, label_tok_ids, device, prefix=prefix,
                     bs=64 if prefix else 256, hyp_only=hyp_only)
        np.save(out_dir / f"logp_{name}.npy", logp)
        info["acc"][name] = round(accuracy(name, rows, logp), 4)
    info["eval_seconds"] = round(time.time() - t1, 1)

    if cond not in ("zeroshot", "fewshot") and not hyp_only:
        dev = read_jsonl(DATA / "snli_dev.jsonl")[:100]
        gens = generate(model, tok, dev, device)
        with open(out_dir / "generations.jsonl", "w", encoding="utf8") as f:
            for r, g in zip(dev, gens):
                f.write(json.dumps(dict(premise=r["premise"], hypothesis=r["hypothesis"],
                                        gold=LABELS[r["label"]], output=g), ensure_ascii=False) + "\n")

    info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    info["peak_gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    with open(out_dir / "metrics.json", "w", encoding="utf8") as f:
        json.dump(info, f, indent=1)
    del model
    torch.cuda.empty_cache()
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n_train", type=int, default=6000)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_sets", nargs="*", default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--hyp_only", action="store_true")
    a = ap.parse_args()
    info = run(a.cond, a.seed, Path(a.out), lr=a.lr, epochs=a.epochs, bs=a.bs, n_train=a.n_train,
               lam=a.lam, eval_sets=a.eval_sets, save_adapter=not a.no_save, max_steps=a.max_steps,
               hyp_only=a.hyp_only)
    print(json.dumps({k: v for k, v in info.items() if k != "loss_curve"}, indent=1))
    print("loss curve tail:", info.get("loss_curve", [])[-3:])


if __name__ == "__main__":
    main()
