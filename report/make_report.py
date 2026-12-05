"""Builds report/Project2_Report.pdf (reportlab). Numbers come from results/*.csv of the final run."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "results" / "figures" / "temperature_vs_metrics__gemma3-4b.png"
OUT = HERE / "Project2_Report.pdf"

for name, f in [("Sans", "DejaVuSans.ttf"), ("Sans-B", "DejaVuSans-Bold.ttf"), ("Sans-I", "DejaVuSans-Oblique.ttf")]:
    for d in ("/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/", ""):
        try:
            pdfmetrics.registerFont(TTFont(name, d + f)); break
        except Exception:
            continue
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-B")

body = ParagraphStyle("b", fontName="Sans", fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=4)
h1 = ParagraphStyle("h1", fontName="Sans-B", fontSize=14, leading=17, alignment=TA_CENTER, spaceAfter=2)
sub = ParagraphStyle("s", parent=body, alignment=TA_CENTER, fontSize=9, textColor=colors.HexColor("#444"))
h2 = ParagraphStyle("h2", fontName="Sans-B", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=3)
cell = ParagraphStyle("c", fontName="Sans", fontSize=7.6, leading=9.2)
cap = ParagraphStyle("cap", parent=body, fontSize=8, textColor=colors.HexColor("#444"), alignment=TA_CENTER)

P = lambda t: Paragraph(t, body)
H = lambda t: Paragraph(t, h2)


def table(rows, widths, header=True):
    data = [[Paragraph(str(x), cell) for x in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbb")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9ecef")))
    t.setStyle(TableStyle(st))
    return t


s = []
s += [Paragraph("How Well Does a Small Local LLM Translate English into Turkish?<br/>"
                "Evaluating Gemma 3 (4B) with BLEU, METEOR and chrF", h1),
      Paragraph("Aslıhan Özçelik · NLP Project II · December 2026", sub), Spacer(1, 6)]

s += [H("1. Goal"),
      P("In this project I used a local open-source LLM (through Ollama, no cloud API) to translate English news "
        "sentences into Turkish, and I evaluated the outputs against human reference translations with three standard "
        "metrics: BLEU, METEOR and chrF. I also ran the same task at three temperatures to see how sampling randomness "
        "changes quality, and I compared the metric scores with my own judgment as a native Turkish speaker. Because "
        "my target language is Turkish, a large part of the analysis is about how agglutinative morphology affects "
        "word-level and character-level metrics.")]

s += [H("2. Setup"),
      P("<b>Data.</b> I used the WMT16 English–Turkish news test set (newstest2016), downloaded from Hugging Face "
        "(<i>wmt/wmt16</i>, config <i>tr-en</i>). I kept pairs with 6–30 English words and a Turkish/English word ratio "
        "between 0.5 and 1.5 (to drop badly aligned pairs), and sampled <b>100 test pairs</b> with seed 42. I also sampled "
        "20 pairs from newsdev2016 as a separate dev set; it is only meant for prompt trials and few-shot examples, so "
        "the test set is never used for tuning."),
      P("<b>Prompt.</b> Each sentence is translated in a separate request (zero-shot). The system prompt is built from "
        "four rules: role (“professional English-to-Turkish translator”), fluency, faithfulness (“do not add, omit or "
        "summarise anything; keep names and numbers unchanged”) and output-only (“output only the Turkish translation, "
        "with no explanations, notes, quotes or labels”). The user message is <i>“Translate into Turkish:\\n&lt;sentence&gt;”</i>. "
        "A small cleaning function removes labels like “Türkçe:”, surrounding quotes and notes after a blank line, so "
        "only the translation is scored. Every output is cached in a JSONL file, so runs are reproducible and resumable."),
      table([["Item", "Value"],
             ["Model", "gemma3:4b (Gemma 3, 3.9B parameters, instruction-tuned), quantization <b>Q4_K_M</b>, GGUF, "
                       "digest 68ceab7e468a…38df7"],
             ["Runtime", "Ollama 0.40.17, local REST API /api/chat, stream=false. (Ollama auto-updated to 0.40.19 before the video was recorded; same model digest and parameters, but some live outputs differ, so seeded outputs are only reproducible with the same Ollama version.)"],
             ["Varied", "temperature ∈ {0.1, 0.7, 1.2}"],
             ["Fixed", "seed 42 (main run; full repeats with seeds 43 and 44), top_p 0.95, top_k 64, num_ctx 2048 "
                       "(context length), num_predict 256, repeat_penalty 1.0"],
             ["BLEU", "sacrebleu corpus_bleu, signature nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0"],
             ["chrF", "sacrebleu corpus_chrf, signature nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0"],
             ["METEOR", "NLTK meteor_score (α=0.9, β=3, γ=0.5), Turkish-aware lowercasing (I→ı, İ→i), regex word "
                        "tokenizer; corpus value = mean of the 100 sentence scores × 100"]],
            [2.2 * cm, 14.8 * cm]),
      Spacer(1, 4),
      P("All scores below are <b>corpus-level</b>. I use sentence-level scores (sentence BLEU with effective order) only "
        "to find examples. In total the main experiment produced 9 runs × 100 sentences = 900 translations.")]

s += [H("3. Results: the effect of temperature"),
      table([["Temperature", "BLEU", "chrF", "METEOR", "Identical outputs between seeds", "BLEU between seeds",
              "s / sentence"],
             ["0.1", "11.35 ± 0.37", "49.30 ± 0.13", "43.50 ± 0.41", "77 %", "89.4", "3.8"],
             ["0.7", "11.63 ± 0.32", "49.26 ± 0.44", "43.81 ± 0.96", "29 %", "63.0", "3.7"],
             ["1.2", "11.53 ± 0.59", "48.77 ± 0.69", "43.28 ± 0.95", "19 %", "53.5", "3.7"]],
            [2.0 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm, 3.3 * cm, 2.6 * cm, 2.2 * cm]),
      Paragraph("Table 1. Mean ± standard deviation over the three seeds (42, 43, 44). Speed: ≈25 output tokens/s, "
                "≈29 output tokens per sentence.", cap),
      KeepTogether([Image(str(FIG), width=17 * cm, height=17 * cm * 4.6 / 10), Paragraph(
          "Figure 1. Left: corpus metrics vs. temperature. Right: how often two seeds produce exactly the same "
          "translation, and BLEU of one seed's outputs against another seed's outputs.", cap)])]

s += [P("<b>Determinism vs. creativity.</b> The result that surprised me most is that the corpus scores are almost flat. "
        "From T=0.1 to T=1.2, BLEU moves by less than 0.3 points and chrF drops by only 0.5 points. These differences are "
        "about the same size as the variation between seeds, so I cannot say that one temperature is clearly better on "
        "these metrics. The right panel tells a different story: at T=0.1, 77 % of the sentences get exactly the same "
        "translation with a different seed, but at T=0.7 only 29 % and at T=1.2 only 19 %. So temperature strongly "
        "changes <i>which</i> translation I get, but not the <i>average</i> overlap with the reference."),
      P("I explain this in three ways. (1) top_p=0.95 and top_k=64 cut off the long tail of unlikely tokens, so even at "
        "T=1.2 the model mostly chooses between plausible alternatives (synonyms, different suffixes, different word "
        "order). (2) The overlap with the single reference is already low (BLEU ≈ 11), so a random synonym is as likely "
        "to match the reference as to miss it, and these changes cancel out over 100 sentences. (3) At high temperature "
        "real errors do appear, but they are rare: at T=1.2 “Twins manager” (a baseball team) became “ikizler antrenörü” "
        "(“the twins' coach”) and chrF for that sentence dropped from 54.6 to 38.5. Another point: T=0.1 is not fully "
        "deterministic either, because it is not greedy decoding; 23 % of the outputs still change with the seed. That is "
        "why I fixed the seed for every run and repeated the whole experiment with three seeds instead of trusting one run."),
      P("For translation, I would choose a low temperature (0.1): the quality is the same, but the output is reproducible "
        "and the risk of strange errors is lower. The extra “creativity” at higher temperatures does not bring any measurable "
        "benefit here. For style transfer or paraphrasing, where variety is the goal, a middle temperature such as 0.7 would "
        "make more sense.")]

s += [H("4. Turkish morphology: word-level vs. character-level metrics"),
      P("Turkish is agglutinative: one word carries a stem and a chain of suffixes (<i>ev-ler-imiz-den</i> = “from our "
        "houses”). BLEU compares whole words, so a word with the correct stem but a different suffix is a complete miss, "
        "and the error spreads, because one changed word breaks every 2-, 3- and 4-gram that contains it. chrF compares "
        "character 6-grams, so the shared stem still earns credit. In my data the gap is huge: corpus chrF is 49.3 but "
        "BLEU is only 11.4, and in <b>all 100 sentences</b> sentence-level chrF is higher than sentence BLEU (median 50.1 vs 9.7). "
        "A clear example is test-032: reference <i>“Diğer yaralılar bu miktarın yarısını alacaklar.”</i>, model "
        "<i>“Diğer yaralananlar, o miktarın yarısını alacaklardır.”</i> The meaning is identical; only a synonym "
        "(yaralananlar/yaralılar) and a formal suffix (-dır) differ. BLEU gives 13.1, chrF gives 77.0."),
      P("METEOR sits in between (43.5). It is word-based like BLEU, but it only uses unigrams and weights recall more "
        "than precision, so it does not suffer from the broken 4-grams. However, NLTK's METEOR uses an English Porter "
        "stemmer and English WordNet, so for Turkish its stem and synonym modules do practically nothing, and only exact "
        "word matches count. I also had to add Turkish-aware lowercasing, because Python's <i>str.lower()</i> turns “I” "
        "into “i” instead of “ı”. The flexible Turkish word order lowers BLEU further, since a correct but reordered "
        "sentence loses its higher-order n-grams. My conclusion is that for Turkish, chrF is the most informative of the "
        "three metrics, and BLEU differences of one point or less should not be interpreted.")]

s += [H("5. Where the metrics disagree with my judgment"),
      P("I scored 20 candidate sentences (flagged automatically by a large BLEU/chrF rank gap, a suspicious length ratio "
        "or a missing number) on a 1–5 scale myself. Table 2 shows six of them; the full sheet is in the repository "
        "(results/judgment_sheet__gemma3-4b.csv)."),
      table([["ID", "Source → model output (short)", "sBLEU", "chrF", "MET.", "My score", "Why the metrics are wrong"],
             ["032", "Others injured will receive half… → “Diğer yaralananlar, o miktarın yarısını alacaklardır.”",
              "13.1", "77.0", "44.5", "5", "Perfect meaning; only a synonym and the -dır suffix differ. BLEU is far too low."],
             ["018", "Bahçeli will take a rest today → “Bahçeli bugün dinlenecek.”", "31.9", "48.3", "46.9", "5",
              "“dinlenecek” = “istirahat edecek”; no metric gives credit for the synonym."],
             ["086", "Kılıçdaroğlu's son applauded his “father”… → “Kılıçdaroğlu'nun oğlu, “babası”nı defalarca alkışladı.”",
              "9.3", "53.4", "33.9", "5", "The model is right and the <b>reference is wrong</b> (“ba- basını”, the son is missing)."],
             ["078", "…he was blindfolded… → “…gözaltına alındığını…”", "8.8", "54.9", "46.6", "2",
              "Serious meaning error (blindfolded → detained) hidden in a long sentence; chrF and METEOR are too high."],
             ["001", "Even if Republicans rallied… → “…toplanmasına rağmen…”", "9.2", "66.3", "43.7", "3",
              "“even if” became “despite”: a hypothetical turned into a fact. chrF 66 does not see it."],
             ["008", "…high street fashion chains… → “yüksekstraat moda zincirleri”", "14.6", "50.4", "35.1", "3",
              "“yüksekstraat” is an invented, non-Turkish word, but most of the sentence still matches."]],
            [0.9 * cm, 4.7 * cm, 1.2 * cm, 1.1 * cm, 1.1 * cm, 1.1 * cm, 6.9 * cm]),
      Paragraph("Table 2. Sentence-level scores at T=0.1, seed 42.", cap),
      P("The examples show two opposite failure modes. In the first three, good translations get low scores because there "
        "is only one reference: synonyms, other suffixes, or even a faulty reference are punished. In the last three, "
        "translations with a real meaning error get decent chrF and METEOR scores, because one wrong word or one wrong "
        "connective changes few characters but the whole meaning. I also saw that my automatic “number missing” check gave "
        "a false alarm for test-022 (2.5 vs. %2,5 is just Turkish number formatting), and that a sentence flagged as an "
        "omission (test-006) was actually a case where the reference adds a name that is not in the source.")]

s += [H("6. Limitations and conclusion"),
      P("The evaluation has clear limits: one reference per sentence, 100 sentences, one model and one prompt, and the "
        "WMT references themselves are sometimes free or wrong. With these limits, my main findings are: (1) Gemma 3 4B "
        "produces mostly correct and fluent Turkish, but BLEU (≈11) strongly underestimates it, while chrF (≈49) fits my "
        "judgment better; (2) temperature hardly changes the corpus scores, but it strongly reduces reproducibility, so a "
        "low temperature with a fixed seed is the right choice for translation; (3) all three metrics measure similarity "
        "to one reference, not translation quality, so they miss meaning errors such as wrong connectives, and they punish "
        "valid Turkish morphology. A semantic metric (e.g. BERTScore) or more references would be the next steps."),
      P("<b>Code and data:</b> the repository contains the scripts (01–05), the documented notebook NLP_Project2.ipynb, "
        "all raw model outputs (results/raw/*.jsonl) and the run information with the exact model digest.")]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="NLP Project II – Aslıhan Özçelik")
doc.build(s)
print("PDF ->", OUT)
