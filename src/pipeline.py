"""Run translations and cache every model output to JSONL (resumable)."""
import json
import re
from pathlib import Path

import pandas as pd

from config import RAW_DIR
from src.prompts import build_messages, clean_output


def run_name(model: str, temperature: float, seed: int, suffix: str = "") -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", model)
    return f"{safe}__T{temperature}__s{seed}{suffix}"


def translate_rows(client, rows: pd.DataFrame, temperature: float, seed: int, out_path: Path,
                   drop=None, few_shot=None, clean=True, verbose=True):
    """Translate every row (columns id, src, ref); skip ids already in out_path."""
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l}
    todo = rows[~rows["id"].isin(done)]
    with out_path.open("a", encoding="utf-8") as f:
        for k, row in enumerate(todo.itertuples(index=False), 1):
            messages = build_messages(row.src, drop=drop, few_shot=few_shot)
            res = client.chat(messages, temperature=temperature, seed=seed)
            hyp = clean_output(res["text"]) if clean else res["text"].strip()
            rec = {"id": row.id, "src": row.src, "ref": row.ref, "raw": res["text"], "hyp": hyp,
                   "temperature": temperature, "seed": seed, **{k2: res[k2] for k2 in
                   ("prompt_tokens", "output_tokens", "gen_seconds", "wall_seconds")}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if verbose:
                print(f"  [{len(done) + k}/{len(rows)}] T={temperature} s={seed} "
                      f"{res['wall_seconds']:.1f}s | {hyp[:70]}")
    return load_outputs(out_path)


def load_outputs(path: Path) -> pd.DataFrame:
    lines = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l]
    return pd.DataFrame(lines).sort_values("id").reset_index(drop=True)


def find_runs(model: str, suffix: str = ""):
    """All cached runs of a model -> list of (temperature, seed, path)."""
    prefix = run_name(model, 0, 0).split("__T")[0]
    out = []
    for p in sorted(RAW_DIR.glob(f"{prefix}__T*__s*.jsonl")):
        m = re.match(rf"{re.escape(prefix)}__T([\d.]+)__s(\d+)(.*)\.jsonl$", p.name)
        if m and m.group(3) == suffix:
            out.append((float(m.group(1)), int(m.group(2)), p))
    return out
