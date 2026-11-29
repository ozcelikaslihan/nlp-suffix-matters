"""BLEU, chrF (sacrebleu) and METEOR (NLTK); optional BERTScore.

Corpus-level scores are what we report. Sentence-level scores are only
used to find examples (disagreements, errors)."""
import re

from sacrebleu.metrics import BLEU, CHRF

# sacrebleu defaults: BLEU = 13a tokenizer, exp smoothing, case-sensitive, 4-grams
#                     chrF = char n-gram order 6, beta 2, word order 0
_bleu = BLEU()
_chrf = CHRF()
_sbleu = BLEU(effective_order=True)    # sentence BLEU: ignore missing higher-order n-grams

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tr_lower(s: str) -> str:
    """Turkish-aware lowercasing (I -> ı, İ -> i). Python's str.lower() gets this wrong."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def tokenize(s: str):
    return _TOKEN_RE.findall(tr_lower(s))


def _ensure_nltk():
    import nltk
    for res in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{res}")
        except LookupError:
            nltk.download(res, quiet=True)


def meteor(hyp: str, ref: str) -> float:
    """NLTK METEOR (default alpha=0.9, beta=3, gamma=0.5; Porter stemmer + English WordNet,
    so for Turkish only exact matches really count)."""
    from nltk.translate.meteor_score import meteor_score
    return meteor_score([tokenize(ref)], tokenize(hyp))


def signatures() -> dict:
    return {"BLEU": str(_bleu.get_signature()), "chrF": str(_chrf.get_signature())}


def corpus_scores(hyps, refs, bertscore: bool = False) -> dict:
    _ensure_nltk()
    scores = {
        "BLEU": _bleu.corpus_score(hyps, [refs]).score,
        "chrF": _chrf.corpus_score(hyps, [refs]).score,
        # NLTK has no corpus METEOR -> mean of sentence scores, x100 to share the 0-100 scale
        "METEOR": 100 * sum(meteor(h, r) for h, r in zip(hyps, refs)) / len(hyps),
    }
    if bertscore:
        scores["BERTScore_F1"] = 100 * float(bertscore_f1(hyps, refs).mean())
    return scores


def sentence_scores(hyp: str, ref: str) -> dict:
    _ensure_nltk()
    return {"sBLEU": _sbleu.sentence_score(hyp, [ref]).score,
            "s_chrF": _chrf.sentence_score(hyp, [ref]).score,
            "s_METEOR": 100 * meteor(hyp, ref)}


def bertscore_f1(hyps, refs):
    """Optional semantic metric: bert-base-multilingual-cased (bert_score default for lang='tr')."""
    from bert_score import score
    _, _, f1 = score(hyps, refs, lang="tr", verbose=False)
    return f1
