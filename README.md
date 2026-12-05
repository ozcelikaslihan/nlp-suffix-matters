# Suffix Matters
### English→Turkish translation with a local LLM, and why BLEU underrates Turkish
*NLP Project II – Aslıhan Özçelik*

I translate 100 WMT16 news sentences from English into Turkish with a local LLM (Gemma 3 4B via Ollama),
score the outputs against the reference translations with **BLEU, chrF and METEOR**, and analyse the effect of
**temperature (0.1 / 0.7 / 1.2)**. No cloud API is used.

📄 **Report:** [`report/Project2_Report.pdf`](report/Project2_Report.pdf) · 📓 **Notebook:** [`NLP_Project2.ipynb`](NLP_Project2.ipynb)

## Main results (100 sentences, mean of 3 seeds)
| Temperature | BLEU | chrF | METEOR | Identical outputs between seeds |
|---|---|---|---|---|
| 0.1 | 11.35 | 49.30 | 43.50 | 77 % |
| 0.7 | 11.63 | 49.26 | 43.81 | 29 % |
| 1.2 | 11.53 | 48.77 | 43.28 | 19 % |

- Temperature hardly changes the corpus scores, but it strongly reduces reproducibility.
- chrF is higher than sentence BLEU in all 100 sentences: Turkish suffixes break whole-word matches, character n-grams still give credit.
- 20 sentences were judged by hand (`results/judgment_sheet__gemma3-4b.csv`); the metrics both punish correct translations and miss meaning errors.

![Temperature vs metrics](results/figures/temperature_vs_metrics__gemma3-4b.png)

## Reproducibility
| Item | Value |
|---|---|
| Model | `gemma3:4b` (Gemma 3 4B instruct, **Q4_K_M**), digest in `results/run_info__gemma3-4b.json` |
| Ollama | 0.40.17 for the experiments (0.40.19 during the video recording, see report) |
| Temperatures | 0.1, 0.7, 1.2 |
| Seeds | 42, 43, 44 (every temperature run with each seed) |
| Fixed options | top_p 0.95, top_k 64, num_ctx 2048, num_predict 256, repeat_penalty 1.0 |
| Data | WMT16 newstest2016 en-tr, 100 test + 20 dev pairs (6–30 words, sample seed 42) |
| BLEU | sacrebleu `nrefs:1\|case:mixed\|eff:no\|tok:13a\|smooth:exp\|version:2.6.0` |
| chrF | sacrebleu `nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:0\|space:no\|version:2.6.0` |
| METEOR | NLTK `meteor_score`, Turkish-aware lowercasing, regex tokenizer, mean of sentence scores ×100 |

## How to run (Windows, PowerShell)
```powershell
ollama pull gemma3:4b
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
python 01_prepare_data.py                       # data/test.csv, data/dev.csv
python 02_run_translation.py --seeds 42 43 44   # 3 temperatures x 3 seeds x 100 sentences (cached, resumable)
python 03_evaluate.py                           # corpus scores, figure, results/summary__*.md
python 04_find_disagreements.py                 # candidate examples -> judgment sheet
python live_demo.py part1                       # live test: 5 sentences at T=0.1 and T=1.2
python live_demo.py part2                       # live test: 3 new sentences
python 05_defense_experiments.py tokens         # extra experiments (ablation_metric, repeat, fewshot, batch, glossary)
```
`run_all.bat` runs the whole pipeline. Every step is also explained in `NLP_Project2.ipynb`.

## Files
| File | Purpose |
|---|---|
| `config.py` | all settings in one place |
| `src/data.py` | download and sample WMT16 |
| `src/prompts.py` | system prompt (named rules), output cleaning, batch prompt |
| `src/llm.py` | Ollama REST client (`/api/chat`, version, model info, token count) |
| `src/metrics.py` | BLEU, chrF, METEOR (+ optional BERTScore) |
| `src/pipeline.py` | translation loop with JSONL cache |
| `src/plots.py` | temperature figure |
| `results/raw/` | all 900 model outputs (JSONL) |
| `results/` | scores, seed consistency, judgment sheet, run info, figure |
| `report/` | technical report (PDF) and the script that builds it |
