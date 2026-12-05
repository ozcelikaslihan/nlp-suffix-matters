"""Step 3 - corpus-level BLEU / chrF / METEOR (+ optional BERTScore) for every run,
the temperature graph, speed numbers and a summary.md for the report.

  python 03_evaluate.py [--model gemma3:4b] [--bertscore]"""
import argparse
import itertools
import sys

import pandas as pd

import config
from src import metrics
from src.plots import plot_temperature
from src.pipeline import find_runs, load_outputs, run_name

if hasattr(sys.stdout, "reconfigure"):  # not available inside Jupyter
    sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=config.MODEL)
ap.add_argument("--bertscore", action="store_true")
args = ap.parse_args()

runs = find_runs(args.model)
if not runs:
    sys.exit("No outputs found - run 02_run_translation.py first.")
tag = run_name(args.model, 0, 0).split("__T")[0]

corpus_rows, sent_rows, outputs = [], [], {}
for t, seed, path in runs:
    df = load_outputs(path)
    outputs[(t, seed)] = df
    sc = metrics.corpus_scores(df["hyp"].tolist(), df["ref"].tolist(), bertscore=args.bertscore)
    speed = {"avg_output_tokens": df["output_tokens"].mean(),
             "tokens_per_sec": df["output_tokens"].sum() / max(df["gen_seconds"].sum(), 1e-9),
             "avg_seconds_per_sentence": df["wall_seconds"].mean(),
             "avg_len_ratio_hyp_ref": (df["hyp"].str.len() / df["ref"].str.len()).mean()}
    corpus_rows.append({"temperature": t, "seed": seed, "n": len(df), **sc, **speed})
    bs = metrics.bertscore_f1(df["hyp"].tolist(), df["ref"].tolist()).tolist() if args.bertscore else None
    for i, r in enumerate(df.itertuples(index=False)):
        row = {"temperature": t, "seed": seed, "id": r.id, "src": r.src, "ref": r.ref, "hyp": r.hyp,
               **metrics.sentence_scores(r.hyp, r.ref)}
        if bs:
            row["s_BERTScore"] = 100 * bs[i]
        sent_rows.append(row)
    print(f"T={t:<4} seed={seed}: " + ", ".join(f"{k}={v:.2f}" for k, v in sc.items()))

corpus = pd.DataFrame(corpus_rows).sort_values(["temperature", "seed"])
sent = pd.DataFrame(sent_rows)
corpus.to_csv(config.RESULTS_DIR / f"scores_corpus__{tag}.csv", index=False)
sent.to_csv(config.RESULTS_DIR / f"scores_sentence__{tag}.csv", index=False, encoding="utf-8")

metric_cols = [c for c in ("BLEU", "chrF", "METEOR", "BERTScore_F1") if c in corpus]
agg = corpus.groupby("temperature")[metric_cols].agg(["mean", "min", "max"])

# ---- consistency between seeds (question C2): how often is the output identical? ----
consistency = []
for t in sorted({t for t, _ in outputs}):
    seeds = sorted(s for tt, s in outputs if tt == t)
    for a, b in itertools.combinations(seeds, 2):
        A, B = outputs[(t, a)].set_index("id"), outputs[(t, b)].set_index("id")
        common = A.index.intersection(B.index)
        same = (A.loc[common, "hyp"] == B.loc[common, "hyp"]).mean()
        cross = metrics.corpus_scores(A.loc[common, "hyp"].tolist(), B.loc[common, "hyp"].tolist())["BLEU"]
        consistency.append({"temperature": t, "seed_a": a, "seed_b": b,
                            "identical_outputs_%": 100 * same, "BLEU_between_seeds": cross})
cons = pd.DataFrame(consistency)
if len(cons):
    cons.to_csv(config.RESULTS_DIR / f"seed_consistency__{tag}.csv", index=False)

# ---- temperature graph (left: metrics, right: determinism between seeds) ----
fig_path = config.FIG_DIR / f"temperature_vs_metrics__{tag}.png"
plot_temperature(corpus, cons, fig_path,
                 f"Effect of temperature on EN→TR translation ({args.model}, n={corpus['n'].iloc[0]})")
print(f"\nFigure -> {fig_path}")

# ---- summary for the report ----
md = [f"# Results summary – {args.model}\n",
      "## Metric settings",
      f"- BLEU (sacrebleu): `{metrics.signatures()['BLEU']}`",
      f"- chrF (sacrebleu): `{metrics.signatures()['chrF']}`",
      "- METEOR: NLTK `meteor_score` (alpha=0.9, beta=3, gamma=0.5), Turkish-aware lowercasing, "
      "regex word tokenizer; corpus score = mean of sentence scores ×100",
      "", "## Corpus-level scores", corpus.round(2).to_markdown(index=False), "",
      "## Mean over seeds", agg.round(2).to_markdown(), ""]
if len(cons):
    md += ["## Consistency between seeds", cons.round(2).to_markdown(index=False), ""]
(config.RESULTS_DIR / f"summary__{tag}.md").write_text("\n".join(md), encoding="utf-8")
print(corpus.round(2).to_string(index=False))
print(f"Summary -> results/summary__{tag}.md\nNext: python 04_find_disagreements.py")
