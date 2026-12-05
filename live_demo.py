"""Live tests for the video (run without cuts).

  python live_demo.py part1                 # same 5 test sentences at T=0.1 and T=1.2, live metrics
  python live_demo.py part1 --temps 0.1 0.7
  python live_demo.py part2                 # 3 new sentences (not in the dataset)
  python live_demo.py interactive           # type your own sentence (+ optional reference)"""
import argparse
import sys
import time

import config
from src import metrics
from src.data import load
from src.llm import OllamaClient
from src.prompts import build_messages, clean_output

if hasattr(sys.stdout, "reconfigure"):  # not available inside Jupyter
    sys.stdout.reconfigure(encoding="utf-8")

# New sentences, NOT in the dataset. References are my own Turkish translations.
NEW_SENTENCES = [
    ("The committee postponed the meeting because two members were ill.",
     "Komite, iki üye hasta olduğu için toplantıyı erteledi."),
    ("Break a leg in your exam tomorrow!",                       # idiom -> expected to fail
     "Yarınki sınavında bol şans!"),
    ("The gradient vanishes when the activation function saturates.",   # technical term
     "Aktivasyon fonksiyonu doygunluğa ulaştığında gradyan kaybolur."),
]


def translate(client, src, t):
    t0 = time.perf_counter()
    hyp = clean_output(client.chat(build_messages(src), t, config.SEED)["text"])
    return hyp, time.perf_counter() - t0


def show(src, ref, hyp, secs):
    print(f"  HYP ({secs:.1f}s): {hyp}")
    if ref:
        s = metrics.sentence_scores(hyp, ref)
        print(f"  sBLEU={s['sBLEU']:.1f}  chrF={s['s_chrF']:.1f}  METEOR={s['s_METEOR']:.1f}")


ap = argparse.ArgumentParser()
ap.add_argument("part", choices=["part1", "part2", "interactive"])
ap.add_argument("--temps", type=float, nargs="+", default=[0.1, 1.2])
ap.add_argument("--model", default=config.MODEL)
args = ap.parse_args()
client = OllamaClient(args.model)
print(f"Model: {args.model} | Ollama {client.version()} | seed {config.SEED} | {config.FIXED_OPTIONS}\n")

if args.part == "part1":
    rows = load("test").head(5)
    for t in args.temps:
        print(f"================ temperature = {t} ================")
        hyps = []
        for r in rows.itertuples():
            print(f"[{r.id}] SRC: {r.src}\n  REF: {r.ref}")
            hyp, secs = translate(client, r.src, t)
            hyps.append(hyp)
            show(r.src, r.ref, hyp, secs)
        c = metrics.corpus_scores(hyps, rows.ref.tolist())
        print(f"--> corpus (5 sentences) T={t}: " + ", ".join(f"{k}={v:.2f}" for k, v in c.items()) + "\n")

elif args.part == "part2":
    for src, ref in NEW_SENTENCES:
        print(f"SRC: {src}\n  REF (mine): {ref}")
        for t in args.temps:
            hyp, secs = translate(client, src, t)
            print(f" T={t}")
            show(src, ref, hyp, secs)
        print()

else:
    while True:
        src = input("English sentence (empty = quit): ").strip()
        if not src:
            break
        ref = input("Your Turkish reference (optional): ").strip()
        for t in args.temps:
            hyp, secs = translate(client, src, t)
            print(f" T={t}")
            show(src, ref, hyp, secs)
