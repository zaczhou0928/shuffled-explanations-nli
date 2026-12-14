"""Turn saved per-example label scores into tables and figures.

Reads results/runs/<cond>_s<seed>/logp_<set>.npy and writes
  results/analysis/{per_run,summary,diffs}.csv, summary.txt
  report/tables/*.tex, report/figs/*.pdf
"""
from __future__ import annotations

import collections
import json
import re
import string
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import perturb as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "analysis"
TAB = ROOT / "report" / "tables"
FIG = ROOT / "report" / "figs"
HEUR = ["lexical_overlap", "subsequence", "constituent"]
CONDS = ["A", "B", "C", "Clocal", "Cchunk", "D", "E", "F"]
NAME = {"A": "A: label only", "B": "B: intact", "C": "C: full shuffle",
        "Clocal": "C-local: within 3-word windows", "Cchunk": "C-chunk: chunks reordered",
        "D": "D: other example's", "E": "E: content words", "F": "F: function words",
        "zeroshot": "Zero-shot", "fewshot": "6-shot in-context", "A-hyponly": "Hypothesis-only (A)"}
SHORT = {"A": "A", "B": "B", "C": "C", "Clocal": "C-local", "Cchunk": "C-chunk", "D": "D",
         "E": "E", "F": "F"}
# fixed categorical order (colour follows the condition everywhere)
COLOR = {"A": "#666666", "B": "#257de0", "C": "#f47230", "Clocal": "#00b894",
         "Cchunk": "#f2a600", "D": "#ee7fac", "E": "#008a17", "F": "#6a4ce2"}
MARK = {"A": "o", "B": "s", "C": "X", "Clocal": "^", "Cchunk": "v", "D": "D", "E": "P", "F": "*"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def types(s):
    return {w.strip(string.punctuation).lower() for w in s.split()} - {""}


class Data:
    def __init__(self):
        self.rows = {n: read_jsonl(DATA / f"{n}.jsonl") for n in
                     ["snli_dev", "snli_test", "snli_hard", "breaking_nli", "hans"]}
        self.gold = {n: np.array([r["label"] for r in rows]) for n, rows in self.rows.items()}
        t = self.rows["snli_test"]
        self.hard = np.array([r["hard"] for r in t])
        ov = []
        for r in t:
            h, p = types(r["hypothesis"]), types(r["premise"])
            ov.append(len(h & p) / max(1, len(h)))
        self.overlap = np.array(ov)
        lo, hi = np.quantile(self.overlap, [1 / 3, 2 / 3])
        self.ov_lo, self.ov_hi = self.overlap <= lo, self.overlap >= hi
        self.ov_cut = (float(lo), float(hi))
        ent = self.gold["snli_test"] == 0
        # the overlap heuristic says "high overlap -> entailment"
        self.conflict = (self.ov_hi & ~ent) | (self.ov_lo & ent)
        self.aligned = (self.ov_hi & ent) | (self.ov_lo & ~ent)
        hz = self.rows["hans"]
        self.h_heur = np.array([r["heuristic"] for r in hz])
        self.h_sub = np.array([r["subcase"] for r in hz])


def run_metrics(d: Data, lp: dict) -> dict:
    m = {}
    pred = {k: v.argmax(1) for k, v in lp.items()}
    g = d.gold
    if "snli_dev" in lp:
        m["snli_dev"] = (pred["snli_dev"] == g["snli_dev"]).mean()
    ok = pred["snli_test"] == g["snli_test"]
    m["snli_test"] = ok.mean()
    m["snli_test_hardpart"] = ok[d.hard].mean()
    m["snli_test_easypart"] = ok[~d.hard].mean()
    m["snli_hard"] = (pred["snli_hard"] == g["snli_hard"]).mean()
    m["ov_conflict"] = ok[d.conflict].mean()
    m["ov_aligned"] = ok[d.aligned].mean()
    m["ov_hi_nonent"] = ok[d.ov_hi & (g["snli_test"] != 0)].mean()
    m["ov_hi_ent"] = ok[d.ov_hi & (g["snli_test"] == 0)].mean()
    m["ov_lo_ent"] = ok[d.ov_lo & (g["snli_test"] == 0)].mean()
    m["ov_lo_nonent"] = ok[d.ov_lo & (g["snli_test"] != 0)].mean()
    for lab, nm in enumerate(["ent", "neu", "con"]):
        m[f"snli_rec_{nm}"] = ok[g["snli_test"] == lab].mean()
    # Breaking NLI
    okb = pred["breaking_nli"] == g["breaking_nli"]
    m["bnli"] = okb.mean()
    recs = [okb[g["breaking_nli"] == lab].mean() for lab in range(3)]
    m["bnli_rec_ent"], m["bnli_rec_neu"], m["bnli_rec_con"] = recs
    m["bnli_macro"] = float(np.mean(recs))
    m["bnli_ent_con_mean"] = float(np.mean([recs[0], recs[2]]))
    # HANS: neutral/contradiction -> non-entailment
    hp = (pred["hans"] != 0).astype(int)
    hg = g["hans"]
    s_ent = lp["hans"][:, 0] - logsumexp(lp["hans"][:, 1:], axis=1)  # log-odds of entailment
    m["hans"] = (hp == hg).mean()
    m["hans_ent"] = (hp == hg)[hg == 0].mean()
    m["hans_nonent"] = (hp == hg)[hg == 1].mean()
    m["hans_auc"] = roc_auc_score(hg == 0, s_ent)
    for h in HEUR:
        sel = d.h_heur == h
        m[f"hans_{h}_ent"] = (hp == hg)[sel & (hg == 0)].mean()
        m[f"hans_{h}_nonent"] = (hp == hg)[sel & (hg == 1)].mean()
        m[f"hans_{h}_auc"] = roc_auc_score(hg[sel] == 0, s_ent[sel])
    for sc in sorted(set(d.h_sub)):
        m[f"sub::{sc}"] = (hp == hg)[d.h_sub == sc].mean()
    # test-time input-order probe
    for k in ["hypshuf", "bothshuf"]:
        name = f"snli_test_{k}"
        if name in lp:
            m[f"{k}_acc"] = (pred[name] == g["snli_test"]).mean()
            m[f"{k}_flip"] = (pred[name] != pred["snli_test"]).mean()
            m[f"{k}_drop"] = m["snli_test"] - m[f"{k}_acc"]
    return {k: float(v) for k, v in m.items()}


def load_all(d: Data) -> pd.DataFrame:
    recs = []
    for run in sorted(RUNS.glob("*_s*")):
        if not (run / "metrics.json").exists():
            continue
        mt = re.fullmatch(r"(.+)_s(\d+)", run.name)
        lp = {f.stem[5:]: np.load(f).astype(np.float64) for f in run.glob("logp_*.npy")}
        rec = dict(run=mt.group(1), seed=int(mt.group(2)))
        rec.update(run_metrics(d, lp))
        recs.append(rec)
    return pd.DataFrame(recs)


def paired(df: pd.DataFrame, a: str, b: str, metric: str):
    """Seed-paired difference a - b: mean, 95% t-interval, p-value, #seeds positive."""
    x = df[df.run == a].set_index("seed")[metric]
    y = df[df.run == b].set_index("seed")[metric]
    common = x.index.intersection(y.index)
    dlt = (x[common] - y[common]).values
    n = len(dlt)
    if n < 2:
        return None
    mean, se = dlt.mean(), dlt.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    p = stats.ttest_1samp(dlt, 0).pvalue if se > 0 else 1.0
    return dict(a=a, b=b, metric=metric, n=n, mean=mean, lo=mean - half, hi=mean + half, p=p,
                pos=int((dlt > 0).sum()))


def fmt(mean, sd=None, scale=100, d=1):
    if sd is None or np.isnan(sd):
        return f"{scale * mean:.{d}f}"
    return f"{scale * mean:.{d}f}$_{{\\pm {scale * sd:.{d}f}}}$"


TABNAME = {"A": "\\cA{} (label only)", "B": "\\cB{} (intact)", "C": "\\cC{} (full shuffle)",
           "Clocal": "\\cCl{} (local shuffle)", "Cchunk": "\\cCc{} (chunks reordered)",
           "D": "\\cD{} (other example's)", "E": "\\cE{} (content words)", "F": "\\cF{} (function words)",
           "zeroshot": "Zero-shot, untuned", "fewshot": "6-shot in-context, untuned",
           "A-hyponly": "\\cA{}, hypothesis only", "B-tok": "\\cB{}, token-average loss"}


def latex_table(df, runs, metrics, headers, path, header_lines=None, short=False):
    g = df.groupby("run")
    head = header_lines or [" & ".join(["Training target"] + headers) + " \\\\"]
    lines = ["\\begin{tabular}{l" + "c" * len(metrics) + "}", "\\toprule"] + head + ["\\midrule"]
    for r in runs:
        if r == "---":
            if lines[-1] != "\\midrule":
                lines.append("\\midrule")
            continue
        if r not in g.groups:
            continue
        sub = g.get_group(r)
        cells = [fmt(sub[m].mean(), sub[m].std(ddof=1) if len(sub) > 1 else None) for m in metrics]
        label = TABNAME.get(r.replace("-n999e18", "").replace("-n999", ""), r)
        if short:
            label = label.split(" (")[0]
        lines.append(" & ".join([label] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines), encoding="utf8")


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def forest(ax, rows, labels, title, xlabel):
    """rows: list of list of (cond, mean, lo, hi) per label."""
    n = len(labels)
    for i, group in enumerate(rows):
        k = len(group)
        for j, (cond, mean, lo, hi) in enumerate(group):
            y = (n - 1 - i) + (0.5 - (j + 0.5) / k) * 0.7
            ax.plot([100 * lo, 100 * hi], [y, y], color=COLOR[cond], lw=1.6, solid_capstyle="round")
            ax.plot(100 * mean, y, MARK[cond], color=COLOR[cond], ms=6, mec="white", mew=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1], fontsize=8, color=INK)
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    style(ax)


def perturbation_stats(seed=0) -> pd.DataFrame:
    rows = read_jsonl(DATA / "train.jsonl")
    ex, lab, pr = [r["explanation"] for r in rows], [r["label"] for r in rows], [r["premise"] for r in rows]
    out = []
    for c in CONDS[1:]:
        tg = P.build_targets(c, ex, lab, pr, seed)
        big, disp, uni, ln = [], [], [], []
        for o, t in zip(ex, tg):
            # compare normalised word forms so that E (which strips punctuation) is comparable
            ow = [P.core(w) or w for w in o.split()]
            tw = [P.core(w) or w for w in t.split()]
            ob = collections.Counter(zip(ow, ow[1:]))
            tb = collections.Counter(zip(tw, tw[1:]))
            big.append(sum((ob & tb).values()) / max(1, sum(ob.values())))
            oc, tc = collections.Counter(ow), collections.Counter(tw)
            uni.append(sum((oc & tc).values()) / len(ow))
            ln.append(len(tw))
            if c in ("C", "Clocal", "Cchunk"):
                pos = collections.defaultdict(list)
                for i, w in enumerate(ow):
                    pos[w].append(i)
                used = collections.Counter()
                ds = []
                for i, w in enumerate(tw):
                    cands = pos[w]
                    ds.append(abs(cands[min(used[w], len(cands) - 1)] - i))
                    used[w] += 1
                disp.append(np.mean(ds))
        out.append(dict(cond=c, words=np.mean(ln), unigram=np.mean(uni), bigram=np.mean(big),
                        displacement=np.mean(disp) if disp else np.nan))
    return pd.DataFrame(out)


def write_perturb_table() -> pd.DataFrame:
    ps = perturbation_stats()
    ps.to_csv(OUT / "perturbation_stats.csv", index=False)
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Target & Words & Words kept & Pairs kept & Move \\\\", "\\midrule",
             "\\cB & 10.4 & 100\\% & 100\\% & 0.0 \\\\"]
    tex = {"C": "\\cC", "Clocal": "\\cCl", "Cchunk": "\\cCc", "D": "\\cD", "E": "\\cE", "F": "\\cF"}
    for r in ps.itertuples():
        if r.cond == "B":
            continue
        mv = "--" if np.isnan(r.displacement) else f"{r.displacement:.1f}"
        lines.append(f"{tex[r.cond]} & {r.words:.1f} & {100 * r.unigram:.0f}\\% & "
                     f"{100 * r.bigram:.0f}\\% & {mv} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "perturb.tex").write_text("\n".join(lines), encoding="utf8")
    return ps


def main():
    for p in (OUT, TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    if "--perturb-only" in sys.argv:
        print(write_perturb_table().round(3).to_string(index=False))
        print("function words:", len(P.FUNCTION_WORDS))
        return
    d = Data()
    df_all = load_all(d)
    df_all.to_csv(OUT / "per_run.csv", index=False)
    df = df_all[df_all.seed < 5].copy()      # seeds 0-4: main (exploratory) analysis
    df_rep = df_all[df_all.seed >= 5].copy() # seeds 5-9: replication of pre-specified effects
    metric_cols = [c for c in df.columns if c not in ("run", "seed")]
    summ = df.groupby("run")[metric_cols].agg(["mean", "std", "count"])
    summ.to_csv(OUT / "summary.csv")
    txt = []
    pd.set_option("display.width", 250, "display.max_columns", 40)

    key = ["snli_test", "snli_hard", "bnli", "bnli_ent_con_mean", "hans", "hans_ent", "hans_nonent",
           "hans_auc", "hypshuf_flip"]
    txt.append(f"runs per condition:\n{df.groupby('run').size().to_string()}\n")
    txt.append("MEAN (x100)\n" + (100 * df.groupby("run")[key].mean()).round(2).to_string())
    txt.append("SD (x100)\n" + (100 * df.groupby("run")[key].std()).round(2).to_string())
    hk = [f"hans_{h}_{s}" for h in HEUR for s in ("ent", "nonent", "auc")]
    txt.append("HANS by heuristic, MEAN (x100)\n" + (100 * df.groupby("run")[hk].mean()).round(1).to_string())
    ok = ["snli_test_easypart", "snli_test_hardpart", "ov_aligned", "ov_conflict", "ov_hi_ent",
          "ov_hi_nonent", "ov_lo_ent", "ov_lo_nonent", "bnli_rec_ent", "bnli_rec_neu", "bnli_rec_con",
          "hypshuf_acc", "bothshuf_acc", "bothshuf_flip"]
    txt.append("Strata, MEAN (x100)\n" + (100 * df.groupby("run")[ok].mean()).round(1).to_string())
    txt.append(f"overlap tercile cuts: {d.ov_cut}; n conflict={int(d.conflict.sum())}, "
               f"aligned={int(d.aligned.sum())}, hard={int(d.hard.sum())}")

    # ---------- paired differences ----------
    have = set(df.run)
    diff_metrics = ["snli_test", "snli_test_easypart", "snli_hard", "ov_aligned", "ov_conflict",
                    "ov_hi_nonent", "bnli", "bnli_ent_con_mean", "bnli_rec_ent", "bnli_rec_con",
                    "hans", "hans_ent", "hans_nonent", "hans_auc"] + hk + \
                   ["hypshuf_flip", "hypshuf_acc", "bothshuf_flip"]
    recs = []
    for sfx in ["", "-n999", "-n999e18"]:
        for c in CONDS[1:]:
            for m in diff_metrics:
                if c + sfx in have and "A" + sfx in have:
                    recs.append(paired(df, c + sfx, "A" + sfx, m))
                if c != "B" and c + sfx in have and "B" + sfx in have:
                    recs.append(paired(df, "B" + sfx, c + sfx, m))
    diffs = pd.DataFrame([r for r in recs if r])
    if len(diffs):
        diffs.to_csv(OUT / "diffs.csv", index=False)
        show = diffs.copy()
        for c in ["mean", "lo", "hi"]:
            show[c] = (100 * show[c]).round(2)
        show["p"] = show["p"].round(3)
        show["cmp"] = show.a + "-" + show.b
        for m in ["snli_test", "snli_hard", "ov_conflict", "bnli", "bnli_ent_con_mean", "hans",
                  "hans_nonent", "hans_auc", "hans_lexical_overlap_nonent", "hans_lexical_overlap_auc",
                  "hans_subsequence_nonent", "hans_constituent_nonent", "hypshuf_flip"]:
            txt.append(f"PAIRED DIFFS on {m} (x100; 95% CI over seeds)\n" +
                       show[show.metric == m][["cmp", "n", "mean", "lo", "hi", "p", "pos"]].to_string(index=False))

    # ---------- tables ----------
    base = ["zeroshot", "fewshot", "A-hyponly", "---"]
    latex_table(df, base + CONDS,
                ["snli_test", "snli_hard", "bnli", "bnli_ent_con_mean", "hans", "hans_auc"],
                ["SNLI test", "SNLI-hard", "B-NLI acc.", "B-NLI E/C rec.", "HANS acc.", "HANS AUC"],
                TAB / "main.tex")
    latex_table(df, CONDS,
                [f"hans_{h}_{s}" for h in HEUR for s in ("nonent", "auc")] + ["hans_ent"],
                None, TAB / "hans.tex", header_lines=[
                    " & \\multicolumn{2}{c}{Lexical overlap} & \\multicolumn{2}{c}{Subsequence} & "
                    "\\multicolumn{2}{c}{Constituent} & Entailed \\\\",
                    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
                    "Training target & Non-ent. & AUC & Non-ent. & AUC & Non-ent. & AUC & (all) \\\\"])
    low_m = ["snli_test", "snli_hard", "bnli_ent_con_mean", "hans", "hans_auc", "hypshuf_flip"]
    low_h = ["SNLI test", "SNLI-hard", "B-NLI E/C", "HANS acc.", "HANS AUC", "Flip rate"]
    latex_table(df, [c + "-n999" for c in CONDS] + ["---"] + [c + "-n999e18" for c in CONDS], low_m, low_h,
                TAB / "lowdata.tex")
    txt.append("LOW DATA (n=999), MEAN and SD (x100)\n" + (100 * df[df.run.str.contains("n999")].groupby("run")[low_m]
               .agg(["mean", "std"])).round(2).to_string())
    # effect sizes under three training regimes
    REG = [("", "6,000 ex., 3 epochs"), ("-n999", "999 ex., 3 epochs"), ("-n999e18", "999 ex., 18 epochs")]
    EFF = [("B", "A", "snli_test", "SNLI test, \\cB$-$\\cA"), ("C", "A", "snli_test", "SNLI test, \\cC$-$\\cA"),
           ("C", "A", "hypshuf_flip", "Flip rate, \\cC$-$\\cA"),
           ("B", "C", "hans_lexical_overlap_auc", "HANS lex.\\ AUC, \\cB$-$\\cC"),
           ("C", "A", "sub::le_passive", "HANS entailed passives, \\cC$-$\\cA"),
           ("B", "A", "hans_auc", "HANS AUC, \\cB$-$\\cA"), ("C", "A", "hans_auc", "HANS AUC, \\cC$-$\\cA"),
           ("C", "A", "hans_subsequence_auc", "HANS subseq.\\ AUC, \\cC$-$\\cA")]
    regs = [(sfx, lab) for sfx, lab in REG if "A" + sfx in have]
    lines = ["\\begin{tabular}{l" + "c" * len(regs) + "}", "\\toprule",
             "Difference & " + " & ".join(lab for _, lab in regs) + " \\\\",
             "Update steps / seeds & " + " & ".join(
                 f"{dict(zip(['', '-n999', '-n999e18'], [564, 96, 576]))[sfx]} / {df[df.run == 'A' + sfx].seed.nunique()}"
                 for sfx, _ in regs) + " \\\\", "\\midrule"]
    reg_txt = []
    for a, b, m, lab in EFF:
        cells = []
        for sfx, rl in regs:
            r = paired(df, a + sfx, b + sfx, m)
            cells.append("--" if r is None else f"${100 * r['mean']:+.1f}$ $[{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]$")
            if r is not None:
                reg_txt.append(f"{rl}: {a}-{b} {m} n={r['n']} mean={100 * r['mean']:+.2f} "
                               f"[{100 * r['lo']:.2f},{100 * r['hi']:.2f}] pos={r['pos']}/{r['n']}")
        lines.append(lab + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "regimes.tex").write_text("\n".join(lines), encoding="utf8")
    txt.append("REGIMES\n" + "\n".join(reg_txt))
    txt.append("BASELINES\n" + (100 * df[df.run.isin(["zeroshot", "fewshot", "A-hyponly"])].groupby("run")[
        ["snli_test", "snli_hard", "bnli", "bnli_ent_con_mean", "hans", "hans_auc"]].agg(["mean", "std"])).round(2).to_string())
    latex_table(df, CONDS, ["snli_test", "hypshuf_acc", "hypshuf_flip", "bothshuf_acc", "bothshuf_flip"],
                ["Original", "Hyp. shuffled", "Flip rate", "Both shuffled", "Flip rate"],
                TAB / "probe.tex")
    latex_table(df, CONDS, ["snli_test", "hypshuf_acc", "hypshuf_flip"],
                ["Original", "Shuffled", "Changed"], TAB / "probe_small.tex", short=True)
    latex_table(df, CONDS, ["ov_aligned", "ov_conflict", "ov_hi_ent", "ov_hi_nonent", "ov_lo_ent",
                            "ov_lo_nonent", "snli_test_easypart", "snli_test_hardpart"],
                ["Aligned", "Conflicting", "High, ent.", "High, non-ent.", "Low, ent.", "Low, non-ent.",
                 "Easy part", "Hard part"], TAB / "strata.tex", short=True)
    subs = sorted(c for c in df.columns if c.startswith("sub::"))
    g = df.groupby("run")[subs].mean()
    lines = ["\\begin{tabular}{ll" + "c" * len(CONDS) + "}", "\\toprule",
             "Heuristic & Subcase & " + " & ".join(SHORT[c] for c in CONDS) + " \\\\", "\\midrule"]
    sub2heur = {r["subcase"]: r["heuristic"] for r in d.rows["hans"]}
    for sc in sorted(subs, key=lambda s: (HEUR.index(sub2heur[s[5:]]), s[5:6] != "l" and s[5:6] != "s" and s[5:6] != "c", s)):
        name = sc[5:]
        cells = [f"{100 * g.loc[c, sc]:.0f}" if c in g.index else "--" for c in CONDS]
        lines.append(f"{sub2heur[name].replace('_', ' ')} & {name.replace('_', ' ')} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "hans_subcases.tex").write_text("\n".join(lines), encoding="utf8")

    ps = write_perturb_table()
    txt.append("PERTURBATION STATS\n" + ps.round(3).to_string(index=False))

    # ---------- replication of the pre-specified effects ----------
    HYP = [("H1", "C", "A", "hypshuf_flip", -1, "Flip rate, \\cC$-$\\cA"),
           ("H2a", "C", "A", "hans_lexical_overlap_auc", -1, "HANS lex.\\ AUC, \\cC$-$\\cA"),
           ("H2b", "B", "C", "hans_lexical_overlap_auc", +1, "HANS lex.\\ AUC, \\cB$-$\\cC"),
           ("H3", "B", "A", "hans_auc", +1, "HANS AUC, \\cB$-$\\cA"),
           ("H4", "C", "A", "bnli_ent_con_mean", +1, "B-NLI E/C rec., \\cC$-$\\cA")]
    if len(df_rep):
        lines = ["\\begin{tabular}{llccc}", "\\toprule",
                 " & Effect (sign) & Seeds 0--4 & Seeds 5--9 & All ten \\\\", "\\midrule"]
        rep_txt = []
        for hid, a, b, m, sign, label in HYP:
            cells = []
            for part in (df, df_rep, df_all):
                r = paired(part, a, b, m)
                if r is None:
                    cells.append("--")
                    continue
                k = r["pos"] if sign > 0 else r["n"] - r["pos"]
                cells.append(f"${100 * r['mean']:+.2f}$ $[{100 * r['lo']:.2f}, {100 * r['hi']:.2f}]$ {k}/{r['n']}")
                rep_txt.append(f"{hid} {a}-{b} {m}: n={r['n']} mean={100 * r['mean']:+.2f} "
                               f"CI=[{100 * r['lo']:.2f},{100 * r['hi']:.2f}] p={r['p']:.4f} dir={k}/{r['n']}")
            lines.append(f"{hid} & {label} ({'$+$' if sign > 0 else '$-$'}) & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (TAB / "replication.tex").write_text("\n".join(lines), encoding="utf8")
        txt.append("REPLICATION (exploratory / replication / pooled)\n" + "\n".join(rep_txt))
        # pooled ten-seed differences for the key conditions on every headline metric
        pooled = [paired(df_all, a, b, m) for a, b in [("B", "A"), ("C", "A"), ("B", "C")]
                  for m in ["snli_test", "snli_hard", "bnli_ent_con_mean", "hans", "hans_auc",
                            "hans_lexical_overlap_auc", "hans_subsequence_auc", "hans_constituent_auc",
                            "hypshuf_flip", "bothshuf_flip"]]
        pooled = pd.DataFrame([r for r in pooled if r])
        pooled.to_csv(OUT / "diffs_pooled10.csv", index=False)
        sh = pooled.copy()
        for c in ["mean", "lo", "hi"]:
            sh[c] = (100 * sh[c]).round(2)
        sh["p"] = sh["p"].round(4)
        txt.append("POOLED 10-SEED DIFFS\n" + sh.to_string(index=False))

    # ---------- robustness: ordinary token-average loss ----------
    if "B-tok" in have:
        latex_table(df[df.seed < 3], ["A", "B", "B-tok"],
                    ["snli_test", "snli_hard", "bnli_ent_con_mean", "hans_auc", "hypshuf_flip"],
                    ["SNLI test", "SNLI-hard", "B-NLI E/C", "HANS AUC", "Flip rate"], TAB / "tokloss.tex")
        txt.append("TOKEN-LOSS CHECK (seeds 0-2)\n" + (100 * df[df.seed < 3].groupby("run")[
            ["snli_test", "snli_hard", "bnli_ent_con_mean", "hans_auc", "hypshuf_flip"]].mean()
            ).loc[["A", "B", "B-tok"]].round(2).to_string())

    # ---------- what the students learned about explanations ----------
    nll_path = OUT / "expl_nll.json"
    if nll_path.exists():
        nll = json.loads(nll_path.read_text())
        rows_ = []
        for name, v in nll.items():
            mt = re.fullmatch(r"(.+)_s(\d+)", name)
            rows_.append(dict(run=mt.group(1) if mt else name, seed=int(mt.group(2)) if mt else 0, **v))
        nd = pd.DataFrame(rows_)
        nd = nd[nd.seed < 5]
        g = nd.groupby("run")[["intact", "local", "chunk", "shuffled", "mismatch"]].mean()
        txt.append("EXPLANATION NLL (nats/token)\n" + g.round(3).to_string())
        lines = ["\\begin{tabular}{lccccc}", "\\toprule",
                 "Student & Intact & Local & Chunk & Shuffled & Other ex. \\\\", "\\midrule"]
        tex = {"base": "Untuned", "A": "\\cA", "B": "\\cB", "C": "\\cC", "Clocal": "\\cCl", "Cchunk": "\\cCc",
               "D": "\\cD", "E": "\\cE", "F": "\\cF"}
        for c in ["base"] + CONDS:
            if c in g.index:
                lines.append(tex[c] + " & " + " & ".join(f"{g.loc[c, k]:.2f}" for k in g.columns) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (TAB / "expl_nll.tex").write_text("\n".join(lines), encoding="utf8")

    # ---------- figures ----------
    if len(diffs):
        def get(a, b, m):
            r = diffs[(diffs.a == a) & (diffs.b == b) & (diffs.metric == m)]
            return None if r.empty else r.iloc[0]

        subsets = [("snli_test", "SNLI test"), ("snli_hard", "SNLI-hard"),
                   ("ov_conflict", "SNLI test, overlap-conflicting"),
                   ("bnli_ent_con_mean", "Breaking NLI (E/C recall)"),
                   ("hans", "HANS accuracy"), ("hans_auc", "HANS AUC"),
                   ("hans_lexical_overlap_auc", "HANS lexical overlap AUC"),
                   ("hans_subsequence_auc", "HANS subsequence AUC"),
                   ("hans_constituent_auc", "HANS constituent AUC")]
        # Figure 1: benefit over the label-only baseline
        fig, ax = plt.subplots(figsize=(6.3, 6.4))
        rows = []
        for m, _ in subsets:
            grp = []
            for c in CONDS[1:]:
                r = get(c, "A", m)
                if r is not None:
                    grp.append((c, r["mean"], r["lo"], r["hi"]))
            rows.append(grp)
        forest(ax, rows, [s for _, s in subsets], "", "Difference from A (label only), points")
        hs = [plt.Line2D([], [], color=COLOR[c], marker=MARK[c], lw=1.6, ms=6, mec="white",
                         label=NAME[c]) for c in CONDS[1:] if c in have]
        ax.legend(handles=hs, fontsize=7, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.4, -0.08), ncol=2)
        fig.savefig(FIG / "vs_A.pdf", bbox_inches="tight")
        plt.close(fig)

        # Figure 2: order effect = intact minus each shuffle
        fig, ax = plt.subplots(figsize=(6.3, 4.6))
        rows = []
        for m, _ in subsets:
            grp = []
            for c in ["C", "Clocal", "Cchunk"]:
                r = get("B", c, m)
                if r is not None:
                    grp.append((c, r["mean"], r["lo"], r["hi"]))
            rows.append(grp)
        forest(ax, rows, [s for _, s in subsets], "", "Intact (B) minus shuffled, points")
        hs = [plt.Line2D([], [], color=COLOR[c], marker=MARK[c], lw=1.6, ms=6, mec="white",
                         label="B $-$ " + NAME[c].split(":")[0] + " (" + NAME[c].split(": ")[1] + ")")
              for c in ["C", "Clocal", "Cchunk"] if c in have]
        ax.legend(handles=hs, fontsize=7, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.4, -0.12), ncol=1)
        fig.savefig(FIG / "order_effect.pdf", bbox_inches="tight")
        plt.close(fig)

    # Figure 3: the three metrics on which conditions separate, every seed shown
    present = [c for c in CONDS if c in have]
    panels = [("hypshuf_flip", "Predictions changed by\nshuffling the hypothesis (%)"),
              ("hans_lexical_overlap_auc", "HANS lexical-overlap AUC"),
              ("bnli_ent_con_mean", "Breaking NLI E/C recall (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, (m, title) in zip(axes, panels):
        base = 100 * df[df.run == "A"][m].mean()
        ax.axhline(base, color=AXIS, lw=0.8, ls=(0, (4, 3)))
        for i, c in enumerate(present):
            v = 100 * df[df.run == c].sort_values("seed")[m].values
            ax.plot(np.full(len(v), i) + np.linspace(-0.16, 0.16, len(v)), v, MARK[c], color=COLOR[c],
                    ms=4.5, mec="white", mew=0.6)
            ax.plot([i - 0.3, i + 0.3], [v.mean(), v.mean()], color=INK, lw=1.4)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([SHORT[c] for c in present], fontsize=7, rotation=45, ha="right",
                           rotation_mode="anchor", color=INK)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "seeds.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: order preference in what a student writes against order sensitivity in what it reads
    if nll_path.exists():
        nd2 = nd[nd.run.isin(CONDS)].merge(df[["run", "seed", "hypshuf_flip"]], on=["run", "seed"])
        nd2["gap"] = nd2.local - nd2.intact
        gm = nd2.groupby("run")[["gap", "hypshuf_flip"]].mean()
        rho = stats.spearmanr(gm.gap, gm.hypshuf_flip).statistic
        rho_runs = stats.spearmanr(nd2.gap, nd2.hypshuf_flip).statistic
        txt.append(f"WRITE-READ LINK: Spearman over {len(gm)} condition means = {rho:.2f}; "
                   f"over {len(nd2)} runs = {rho_runs:.2f}\n" + gm.round(3).to_string())
        fig, ax = plt.subplots(figsize=(3.3, 2.7))
        for c in present:
            sub = nd2[nd2.run == c]
            ax.plot(sub.gap, 100 * sub.hypshuf_flip, MARK[c], color=COLOR[c], ms=5.5, mec="white", mew=0.6)
            pos = {"A": (4.95, 21.3), "B": (7.05, 20.9), "C": (0.75, 16.6), "Clocal": (0.32, 17.2),
                   "Cchunk": (2.75, 20.65), "D": (6.25, 19.75), "E": (2.85, 18.45), "F": (4.85, 18.3)}[c]
            ax.annotate(SHORT[c], pos, fontsize=7, color=INK)
        ax.set_xlabel("Loss on locally shuffled minus intact\nexplanations (nats per token)", fontsize=7.5, color=INK2)
        ax.set_ylabel("Predictions changed by\nshuffling the hypothesis (%)", fontsize=7.5, color=INK2)
        style(ax)
        ax.grid(color=GRID, lw=0.6)
        fig.savefig(FIG / "mechanism.pdf", bbox_inches="tight")
    plt.close(fig)

    (OUT / "summary.txt").write_text("\n\n".join(txt), encoding="utf8")
    print("\n\n".join(txt))


if __name__ == "__main__":
    main()
