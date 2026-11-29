"""Minimal client for the local Ollama REST API (no cloud API is used)."""
import time

import requests

from config import OLLAMA_HOST, MODEL, FIXED_OPTIONS


class OllamaClient:
    def __init__(self, model: str = MODEL, host: str = OLLAMA_HOST):
        self.model, self.host = model, host.rstrip("/")

    # ---- reproducibility info ----
    def version(self) -> str:
        return requests.get(f"{self.host}/api/version", timeout=10).json()["version"]

    def model_info(self) -> dict:
        tags = requests.get(f"{self.host}/api/tags", timeout=10).json()["models"]
        name = self.model if ":" in self.model else self.model + ":latest"
        match = [m for m in tags if m["name"] == name]
        if not match:
            have = ", ".join(m["name"] for m in tags) or "none"
            raise RuntimeError(f"Model '{name}' not found in Ollama. Run: ollama pull {name}\n"
                               f"Installed models: {have}")
        show = requests.post(f"{self.host}/api/show", json={"model": name}, timeout=30).json()
        d = show.get("details", {})
        return {"model": name, "digest": match[0]["digest"],
                "family": d.get("family"), "parameter_size": d.get("parameter_size"),
                "quantization_level": d.get("quantization_level"), "format": d.get("format")}

    # ---- generation ----
    def chat(self, messages, temperature: float, seed: int, options: dict = None) -> dict:
        opts = dict(FIXED_OPTIONS)
        opts.update(options or {})
        opts.update(temperature=temperature, seed=seed)
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": opts, "keep_alive": "30m"}
        t0 = time.perf_counter()
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        j = r.json()
        return {
            "text": j["message"]["content"],
            "prompt_tokens": j.get("prompt_eval_count"),
            "output_tokens": j.get("eval_count"),
            "gen_seconds": (j.get("eval_duration") or 0) / 1e9,
            "wall_seconds": time.perf_counter() - t0,
        }

    def count_tokens(self, text: str) -> int:
        """Approximate token count of `text` for this model's tokenizer
        (raw prompt, 1 output token; prompt_eval_count = tokens read)."""
        payload = {"model": self.model, "prompt": text, "raw": True, "stream": False,
                   "options": {"num_predict": 1, "temperature": 0, "seed": 0}}
        j = requests.post(f"{self.host}/api/generate", json=payload, timeout=120).json()
        return j.get("prompt_eval_count")
