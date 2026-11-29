"""Prompt building and output cleaning.

The system prompt is assembled from named rules, so a single rule can be
removed for an ablation (defense question A1): build_messages(src, drop="output_only")."""
import re

SYSTEM_RULES = {
    "role": "You are a professional English-to-Turkish translator.",
    "fluency": "Translate the user's text into natural, fluent and grammatically correct Turkish.",
    "faithful": "Preserve the complete meaning: do not add, omit or summarise anything, "
                "and keep names and numbers unchanged.",
    "output_only": "Output only the Turkish translation, with no explanations, notes, quotes or labels.",
}

USER_TEMPLATE = "Translate into Turkish:\n{src}"


def build_system_prompt(drop=None) -> str:
    return " ".join(text for key, text in SYSTEM_RULES.items() if key != drop)


def build_messages(src: str, drop=None, few_shot=None):
    """Chat messages for one source sentence.
    few_shot: optional list of (english, turkish) example pairs (taken from the DEV set)."""
    messages = [{"role": "system", "content": build_system_prompt(drop)}]
    for ex_src, ex_tgt in (few_shot or []):
        messages.append({"role": "user", "content": USER_TEMPLATE.format(src=ex_src)})
        messages.append({"role": "assistant", "content": ex_tgt})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(src=src)})
    return messages


_LABEL = re.compile(r"^\s*(turkish|türkçe|translation|çeviri|turkish translation)\s*:\s*", re.I)
_QUOTES = {'"': '"', "“": "”", "'": "'", "«": "»"}


def clean_output(text: str) -> str:
    """Remove typical chat 'wrapping' so that only the translation is scored."""
    t = text.strip()
    t = t.split("\n\n")[0].strip()              # drop notes after a blank line
    t = _LABEL.sub("", t)                        # drop a leading 'Turkish:' label
    t = t.replace("**", "")                      # drop markdown bold
    if len(t) > 1 and t[0] in _QUOTES and t[-1] == _QUOTES[t[0]]:
        t = t[1:-1].strip()                      # drop surrounding quotes
    return t


# ---------- multi-sentence (batch) prompt, used only for defense question E2 ----------
def build_batch_messages(srcs, drop=None):
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(srcs))
    user = ("Translate each numbered sentence into Turkish. Keep the numbering, "
            "one translation per line:\n" + numbered)
    return [{"role": "system", "content": build_system_prompt(drop)},
            {"role": "user", "content": user}]


def parse_batch_output(text: str, n: int):
    found = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(\d+)[.)]\s*(.+)$", line)
        if m:
            found.setdefault(int(m.group(1)), clean_output(m.group(2)))
    return [found.get(i + 1, "") for i in range(n)]
