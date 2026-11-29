"""Central configuration. Every experiment reads its settings from here,
so the report and the video always use exactly the same values."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"          # one JSONL file per (model, temperature, seed) run
FIG_DIR = RESULTS_DIR / "figures"
DEFENSE_DIR = RESULTS_DIR / "defense"  # outputs of 05_defense_experiments.py

# ---------------- Model / Ollama ----------------
OLLAMA_HOST = "http://localhost:11434"
MODEL = "gemma3:4b"        # default Ollama tag = 4B instruction-tuned, Q4_K_M.
                           # The exact digest + quantization level is read from
                           # Ollama and saved to results/run_info.json.

# ---------------- Task ----------------
SRC_LANG, TGT_LANG = "English", "Turkish"
DATASET = "wmt/wmt16 (tr-en), newstest2016"
N_TEST = 100               # evaluation pairs (assignment: >= 100)
N_DEV = 20                 # separate pairs for prompt trials / few-shot examples (never the test set)
SAMPLE_SEED = 42
MIN_WORDS, MAX_WORDS = 6, 30   # keep sentences of normal length (speed + clean alignment)

# ---------------- Generation ----------------
TEMPERATURES = [0.1, 0.7, 1.2]
SEED = 42                  # main seed, used for every temperature
EXTRA_SEEDS = [43, 44]     # optional repeats to measure randomness at each temperature

# Everything except temperature is FIXED across all runs.
FIXED_OPTIONS = {
    "top_p": 0.95,         # Gemma 3 recommended sampling values
    "top_k": 64,
    "num_ctx": 2048,       # context length
    "num_predict": 256,    # max output tokens
    "repeat_penalty": 1.0,
}

for d in (DATA_DIR, RESULTS_DIR, RAW_DIR, FIG_DIR, DEFENSE_DIR):
    d.mkdir(parents=True, exist_ok=True)
