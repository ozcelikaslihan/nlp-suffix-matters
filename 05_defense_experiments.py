"""Small experiments that answer defense questions with real numbers.

  python 05_defense_experiments.py ablation_prompt   # A1: remove the 'output only' rule
  python 05_defense_experiments.py ablation_metric   # A1: remove effective_order / Turkish lowercasing
  python 05_defense_experiments.py repeat            # C2: same sentence twice at high temperature
  python 05_defense_experiments.py fewshot           # F1: 3 dev examples in the prompt
  python 05_defense_experiments.py batch             # E2: 5 sentences per prompt
  python 05_defense_experiments.py tokens            # E1: tokens of English vs Turkish
  python 05_defense_experiments.py glossary          # D3: term glossary in the prompt
Model comparison (G1/G2): python 02_run_translation.py --model gemma3:1b --temps 0.1
                          then python 03_evaluate.py --model gemma3:1b"""
import argparse
import sys

import pandas as pd
from sacrebleu.metrics import BLEU

import config
from src import metrics
from src.data import load
from src.llm import OllamaClient
from src.pipeline import run_name, translate_rows, load_outputs
from src.prompts import build_batch_messages, parse_batch_output, build_messages, clean_output

if hasattr(sys.stdout, "reconfigure"):  # not available inside Jupyter
    sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("experiment", choices=["ablation_prompt", "ablation_metric", "repeat", "fewshot",
                                        "batch", "tokens", "glossary"])
ap.add_argument("--model", default=config.MODEL)
ap.add_argument("--limit", type=int, default=30)
ap.add_argument("--temp", type=float, default=0.1)
args = ap.parse_args()
D = config.DEFENSE_DIR
T, S = args.temp, config.SEED


def baseline(rows):
    path = config.RAW_DIR / f"{run_name(args.model, T, S)}.jsonl"
    return translate_rows(OllamaClient(args.model), rows, T, S, path, verbose=False)


def report(name, base, new):
    ids = new["id"]
    b = base[base.id.isin(ids)].sort_values("id")
    a, n = metrics.corpus_scores(b.hyp.tolist(), b.ref.tolist()), \
        metrics.corpus_scores(new.hyp.tolist(), new.ref.tolist())
    tab = pd.DataFrame([a, n], index=["baseline", name]).round(2)
    print(tab.to_string())
    tab.to_csv(D / f"{name}.csv")


rows = load("test").head(args.limit)
client = OllamaClient(args.model)

if args.experiment == "ablation_prompt":
    out = D / f"{run_name(args.model, T, S)}__drop_output_only.jsonl"
    new = translate_rows(client, rows, T, S, out, drop="output_only", clean=False)
    report("drop_output_only", baseline(rows), new)
    extra = new[new.raw.str.contains(r"\n|:|\(", regex=True)]
    print(f"\n{len(extra)}/{len(new)} outputs contain extra text, e.g.:")
    for r in extra.head(3).itertuples():
        print("  ---\n ", r.raw)

elif args.experiment == "ablation_metric":
    base = baseline(rows)
    with_eo, without_eo = BLEU(effective_order=True), BLEU(effective_order=False)
    a = [with_eo.sentence_score(h, [r]).score for h, r in zip(base.hyp, base.ref)]
    b = [without_eo.sentence_score(h, [r]).score for h, r in zip(base.hyp, base.ref)]
    print(f"sentence BLEU with effective_order   : mean {sum(a)/len(a):.2f}, zeros {sum(x == 0 for x in a)}")
    print(f"sentence BLEU WITHOUT effective_order: mean {sum(b)/len(b):.2f}, zeros {sum(x == 0 for x in b)}")
    from nltk.translate.meteor_score import meteor_score
    metrics._ensure_nltk()
    m1 = [metrics.meteor(h, r) for h, r in zip(base.hyp, base.ref)]
    m2 = [meteor_score([r.split()], h.split()) for h, r in zip(base.hyp, base.ref)]
    print(f"METEOR with Turkish lowercase+tokenizer: {100*sum(m1)/len(m1):.2f}")
    print(f"METEOR with plain str.split()          : {100*sum(m2)/len(m2):.2f}")
    print(f"tr_lower('İSTANBUL IŞIK') = {metrics.tr_lower('İSTANBUL IŞIK')!r} vs "
          f"str.lower = {'İSTANBUL IŞIK'.lower()!r}")

elif args.experiment == "repeat":
    sub = rows.head(10)
    res = []
    for t in config.TEMPERATURES:
        for r in sub.itertuples():
            msgs = build_messages(r.src)
            same_seed = [clean_output(client.chat(msgs, t, S)["text"]) for _ in range(2)]
            diff_seed = [clean_output(client.chat(msgs, t, s)["text"]) for s in (101, 102, 103)]
            res.append({"temperature": t, "id": r.id,
                        "same_seed_identical": same_seed[0] == same_seed[1],
                        "distinct_outputs_3_seeds": len(set(diff_seed)), "example": diff_seed})
    df = pd.DataFrame(res)
    print(df.groupby("temperature")[["same_seed_identical", "distinct_outputs_3_seeds"]].mean())
    print("\nT=1.2 example:", df[df.temperature == max(config.TEMPERATURES)].iloc[0]["example"])
    df.to_csv(D / "repeat.csv", index=False, encoding="utf-8")

elif args.experiment == "fewshot":
    dev = load("dev").head(3)
    shots = list(zip(dev.src, dev.ref))
    out = D / f"{run_name(args.model, T, S)}__fewshot3.jsonl"
    new = translate_rows(client, rows, T, S, out, few_shot=shots)
    report("fewshot3", baseline(rows), new)

elif args.experiment == "batch":
    import time
    hyps, t0 = [], time.perf_counter()
    for i in range(0, len(rows), 5):
        chunk = rows.iloc[i:i + 5]
        text = client.chat(build_batch_messages(chunk.src.tolist()), T, S)["text"]
        parsed = parse_batch_output(text, len(chunk))
        hyps += parsed
        if "" in parsed:
            print(f"  misaligned chunk {i}: model returned\n{text}\n")
    batch_time = time.perf_counter() - t0
    new = rows.copy()
    new["hyp"] = hyps
    base = baseline(rows)
    report("batch5", base, new)
    print(f"empty/misaligned outputs: {sum(h == '' for h in hyps)}")
    print(f"time: batch {batch_time:.1f}s vs one-by-one {base[base.id.isin(rows.id)].wall_seconds.sum():.1f}s")

elif args.experiment == "tokens":
    sub = rows.head(20)
    en = [client.count_tokens(s) for s in sub.src]
    tr = [client.count_tokens(s) for s in sub.ref]
    df = pd.DataFrame({"en_tokens": en, "tr_tokens": tr,
                       "en_words": sub.src.str.split().str.len(), "tr_words": sub.ref.str.split().str.len()})
    print(df.sum().to_string())
    print(f"tokens per word: EN {df.en_tokens.sum()/df.en_words.sum():.2f} | TR {df.tr_tokens.sum()/df.tr_words.sum():.2f}")
    print(f"TR/EN token ratio: {df.tr_tokens.sum()/df.en_tokens.sum():.2f}")
    df.to_csv(D / "tokens.csv", index=False)

elif args.experiment == "glossary":
    # Build a glossary from the dev set? Here: user-defined terms found in the test sources.
    glossary = {"government": "hükümet", "president": "cumhurbaşkanı", "police": "polis",
                "prime minister": "başbakan", "election": "seçim", "attack": "saldırı"}
    hits = rows[rows.src.str.lower().str.contains("|".join(glossary))]
    if hits.empty:
        sys.exit("No glossary terms in these sentences; increase --limit.")

    def term_acc(df):
        ok = tot = 0
        for s, h in zip(df.src.str.lower(), df.hyp.map(metrics.tr_lower)):
            for en, tr in glossary.items():
                if en in s:
                    tot += 1
                    ok += tr[:5] in h      # stem match: allows Turkish suffixes
        return 100 * ok / max(tot, 1)
    note = "Use this glossary: " + "; ".join(f"{e} = {t}" for e, t in glossary.items()) + "."
    out = D / f"{run_name(args.model, T, S)}__glossary.jsonl"
    from src import prompts
    orig = prompts.SYSTEM_RULES.copy()
    prompts.SYSTEM_RULES["glossary"] = note
    new = translate_rows(client, hits, T, S, out)
    prompts.SYSTEM_RULES.clear(); prompts.SYSTEM_RULES.update(orig)
    base = baseline(hits)
    report("glossary", base, new)
    print(f"term accuracy: baseline {term_acc(base[base.id.isin(hits.id)]):.1f}% -> glossary {term_acc(new):.1f}%")
