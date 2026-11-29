# Project II – English→Turkish Translation with a Local LLM (Ollama)

Translate 100 WMT16 news sentences (EN→TR) with a local LLM via Ollama, score them against the
reference translations with **BLEU, chrF, METEOR** (+ optional BERTScore), and analyse the effect of
**temperature (0.1 / 0.7 / 1.2)**. No cloud API is used.

## Reproducibility
| Item | Value |
|---|---|
| Model | `gemma3:4b` (Gemma 3 4B instruct, **Q4_K_M**) – exact digest in `results/run_info__*.json` |
| Ollama | 0.40.17 |
| Temperatures | 0.1, 0.7, 1.2 |
| Seed | 42, 43, 44 (all three temperatures run with each seed) |
| Fixed options | top_p 0.95, top_k 64, num_ctx 2048, num_predict 256, repeat_penalty 1.0 |
| Data | WMT16 newstest2016 en-tr, 100 test + 20 dev pairs (6–30 words, sample seed 42) |
| BLEU / chrF | sacrebleu, signatures in `results/summary__*.md` |
| METEOR | NLTK `meteor_score`, Turkish lowercasing, regex tokenizer, mean of sentence scores |

## How to run (Windows, PowerShell)
```powershell
ollama pull gemma3:4b
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
python 01_prepare_data.py          # data/test.csv, data/dev.csv
python 02_run_translation.py       # 3 temperatures x 100 sentences (cached, resumable)
python 02_run_translation.py --seeds 43 44   # optional: randomness between runs
python 03_evaluate.py              # scores, graph, summary.md   (--bertscore optional)
python 04_find_disagreements.py    # candidate examples -> judgment_sheet.csv
python live_demo.py part1          # live test for the video
```
Everything is also documented step by step in `NLP_Project2.ipynb`.

## Files
| File | Purpose |
|---|---|
| `config.py` | all settings |
| `src/data.py` | download + sample WMT16 |
| `src/prompts.py` | system prompt (named rules), output cleaning, batch prompt |
| `src/llm.py` | Ollama REST client (`/api/chat`, version, model info, token count) |
| `src/metrics.py` | BLEU, chrF, METEOR, BERTScore |
| `src/pipeline.py` | translation loop with JSONL cache |
| `05_defense_experiments.py` | ablation, repeat, few-shot, batch, tokens, glossary |
| `live_demo.py` | live tests for the video |
| `report/` | technical report (PDF) |
