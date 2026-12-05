"""Step 4 - find candidate examples for the analysis and the defense questions.

Writes results/judgment_sheet__<model>.csv: candidates where the metrics probably
disagree with human judgment. Fill in the columns `my_score_1to5` and `my_comment`
yourself (you are the human judge) and pick at least 5 for the report.

  python 04_find_disagreements.py [--model gemma3:4b] [--temp 0.1]"""
import argparse
import re
import sys

import pandas as pd

import config
from src.metrics import tokenize
from src.pipeline import run_name

if hasattr(sys.stdout, "reconfigure"):  # not available inside Jupyter
    sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=config.MODEL)
ap.add_argument("--temp", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=config.SEED)
args = ap.parse_args()

tag = run_name(args.model, 0, 0).split("__T")[0]
all_sent = pd.read_csv(config.RESULTS_DIR / f"scores_sentence__{tag}.csv", keep_default_na=False)
df = all_sent[(all_sent.temperature == args.temp) & (all_sent.seed == args.seed)].copy()

NUM = re.compile(r"\d+(?:[.,]\d+)*")


def suffix_mismatches(hyp, ref):
    """Word pairs that share a stem (first 4+ letters) but differ in the suffix:
    correct-looking Turkish that word-level metrics count as a miss (question B1)."""
    h, r = set(tokenize(hyp)), set(tokenize(ref))
    pairs = []
    for a in h - r:
        for b in r - h:
            if len(a) >= 5 and len(b) >= 5 and a[:4] == b[:4] and a.isalpha() and b.isalpha():
                pairs.append(f"{a}~{b}")
    return pairs


df["len_ratio"] = df["hyp"].str.len() / df["ref"].str.len()
df["src_numbers_missing"] = [
    ",".join(n for n in NUM.findall(s) if n not in h) for s, h in zip(df.src, df.hyp)]
df["suffix_pairs"] = [" ".join(suffix_mismatches(h, r)) for h, r in zip(df.hyp, df.ref)]
df["n_suffix_pairs"] = df["suffix_pairs"].str.split().str.len().fillna(0)
# rank gap between BLEU and chrF (0..1): large = the two metrics disagree (question A4)
df["rank_gap_bleu_chrf"] = (df["s_chrF"].rank(pct=True) - df["sBLEU"].rank(pct=True))

flags = []
for r in df.itertuples():
    f = []
    if r.rank_gap_bleu_chrf > 0.35: f.append("chrF>>BLEU (morphology?)")
    if r.rank_gap_bleu_chrf < -0.35: f.append("BLEU>>chrF")
    if r.len_ratio < 0.7: f.append("possible OMISSION")
    if r.len_ratio > 1.4: f.append("possible ADDITION")
    if r.src_numbers_missing: f.append("number missing")
    if r.sBLEU < 15 and r.s_chrF >= 50: f.append("low BLEU, decent chrF")
    if r.sBLEU >= 40 and r.len_ratio < 0.8: f.append("high BLEU but shorter")
    flags.append("; ".join(f))
df["auto_flags"] = flags

cand = df[df["auto_flags"] != ""].copy()
cand["priority"] = cand["rank_gap_bleu_chrf"].abs() + (cand["auto_flags"].str.count(";") * 0.2)
cand = cand.sort_values("priority", ascending=False).head(20)
cand["my_score_1to5"] = ""
cand["my_comment"] = ""
cols = ["id", "src", "ref", "hyp", "sBLEU", "s_chrF", "s_METEOR"] + \
       (["s_BERTScore"] if "s_BERTScore" in cand else []) + \
       ["len_ratio", "suffix_pairs", "auto_flags", "my_score_1to5", "my_comment"]
out = config.RESULTS_DIR / f"judgment_sheet__{tag}.csv"
cand[cols].round(1).to_csv(out, index=False, encoding="utf-8-sig")   # utf-8-sig opens fine in Excel

print(f"{len(cand)} candidates -> {out}\n")
for r in cand.head(8).itertuples():
    print(f"[{r.id}] {r.auto_flags}\n  SRC: {r.src}\n  REF: {r.ref}\n  HYP: {r.hyp}\n"
          f"  sBLEU={r.sBLEU:.1f} chrF={r.s_chrF:.1f} METEOR={r.s_METEOR:.1f}  suffix: {r.suffix_pairs}\n")

best = df.sort_values("rank_gap_bleu_chrf", key=abs, ascending=False).iloc[0]
print(f"Strongest BLEU vs chrF disagreement (A4): {best.id}  "
      f"sBLEU={best.sBLEU:.1f} chrF={best.s_chrF:.1f}")
