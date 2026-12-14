"""What did each student learn about explanations?

For every trained adapter, score held-out teacher explanations (SNLI dev, PaLM
rationales, teacher label correct) placed after the gold label, in three forms:
intact, fully shuffled, and borrowed from another dev example with the same
label. Reports mean per-token negative log-likelihood (nats) of the explanation
tokens. A student that has learned word order assigns a much lower loss to the
intact form than to the shuffled one.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import perturb as P  # noqa: E402
from prepare_data import RAW, parse_palm, read_jsonl  # noqa: E402
from train import LABELS, MODEL, ROOT, backbone, prompt  # noqa: E402

N = 1000


def dev_examples() -> list[dict]:
    es = RAW / "dsbs" / "datasets" / "esnli"
    rows = read_jsonl(es / "esnli_valid.json")
    palm = []
    for i in range(2):
        with open(es / "llm" / f"valid_CoT_{i}.json", encoding="utf8") as f:
            palm.extend(json.load(f))
    assert len(palm) == len(rows)
    out = []
    for r, o in zip(rows, palm):
        rat, lab = parse_palm(o)
        ws = rat.split()
        if r["label"] in (0, 1, 2) and lab == LABELS[r["label"]] and 6 <= len(ws) <= 40 and "\n" not in rat.strip():
            out.append(dict(premise=r["premise"], hypothesis=r["hypothesis"], label=r["label"],
                            explanation=" ".join(ws)))
    random.Random(0).shuffle(out)
    return out[:N]


@torch.no_grad()
def expl_nll(model, tok, rows, texts, bs=100) -> np.ndarray:
    """Mean NLL per explanation token (text only, without prefix and eos)."""
    out = []
    pre_ids = tok("\nExplanation:", add_special_tokens=False)["input_ids"]
    for s in range(0, len(rows), bs):
        seqs, spans = [], []
        for r, t in zip(rows[s:s + bs], texts[s:s + bs]):
            p = tok(prompt(r["premise"], r["hypothesis"]) + " " + LABELS[r["label"]],
                    add_special_tokens=False)["input_ids"] + pre_ids
            e = tok(" " + t, add_special_tokens=False)["input_ids"]
            seqs.append(p + e)
            spans.append((len(p), len(p) + len(e)))
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
        ids, att = ids.cuda(), att.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(model)(input_ids=ids, attention_mask=att).last_hidden_state
        for i, (a, b) in enumerate(spans):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.get_output_embeddings()(h[i, a - 1:b - 1])
            out.append(F.cross_entropy(logits.float(), ids[i, a:b]).item())
    return np.array(out)


def main() -> None:
    rows = dev_examples()
    expl = [r["explanation"] for r in rows]
    rng = random.Random(0)
    variants = {
        "intact": expl,
        "shuffled": [P.full_shuffle(e, rng) for e in expl],
        "local": [P.local_shuffle(e, rng) for e in expl],
        "chunk": [P.chunk_shuffle(e, rng) for e in expl],
        "mismatch": P.mismatch(expl, [r["label"] for r in rows], [r["premise"] for r in rows], rng),
    }
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    out_path = ROOT / "results" / "analysis" / "expl_nll.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    pat = re.compile(sys.argv[1] if len(sys.argv) > 1 else r"^[A-Za-z]+_s\d+$")
    runs = sorted(p for p in (ROOT / "results" / "runs").glob("*_s*")
                  if (p / "adapter").exists() and pat.match(p.name))
    for run in ["base"] + runs:
        name = run if isinstance(run, str) else run.name
        if name in res:
            continue
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
        if name != "base":
            model = PeftModel.from_pretrained(model, run / "adapter")
        model.eval()
        res[name] = {k: float(expl_nll(model, tok, rows, v).mean()) for k, v in variants.items()}
        print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
        out_path.write_text(json.dumps(res, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
