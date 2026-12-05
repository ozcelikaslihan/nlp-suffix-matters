"""Step 2 - translate the test set with the local LLM at every temperature.

  python 02_run_translation.py                      # T = 0.1, 0.7, 1.2 with seed 42
  python 02_run_translation.py --seeds 43 44        # optional repeats (randomness)
  python 02_run_translation.py --model gemma3:1b    # model comparison (question G1)
Outputs are cached in results/raw/*.jsonl, so an interrupted run just continues."""
import argparse
import json
import sys

import config
from src.data import load
from src.llm import OllamaClient
from src.pipeline import run_name, translate_rows
from src.prompts import build_system_prompt, USER_TEMPLATE

if hasattr(sys.stdout, "reconfigure"):  # not available inside Jupyter
    sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=config.MODEL)
ap.add_argument("--temps", type=float, nargs="+", default=config.TEMPERATURES)
ap.add_argument("--seeds", type=int, nargs="+", default=[config.SEED])
ap.add_argument("--limit", type=int, default=None, help="only the first N test sentences")
args = ap.parse_args()

client = OllamaClient(args.model)
info = {"ollama_version": client.version(), **client.model_info(),
        "fixed_options": config.FIXED_OPTIONS, "temperatures": args.temps, "seeds": args.seeds,
        "system_prompt": build_system_prompt(), "user_template": USER_TEMPLATE,
        "dataset": config.DATASET, "n_test": config.N_TEST}
print(json.dumps(info, indent=2, ensure_ascii=False))
info_path = config.RESULTS_DIR / f"run_info__{run_name(args.model, 0, 0).split('__T')[0]}.json"
info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

rows = load("test")
if args.limit:
    rows = rows.head(args.limit)
for seed in args.seeds:
    for t in args.temps:
        out = config.RAW_DIR / f"{run_name(args.model, t, seed)}.jsonl"
        print(f"\n=== {args.model} | temperature={t} | seed={seed} -> {out.name}")
        translate_rows(client, rows, t, seed, out)
print("\nDone. Next: python 03_evaluate.py")
