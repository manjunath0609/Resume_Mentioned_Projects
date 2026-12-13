"""Gradio UI for the spaCy extractive summarizer and token analysis."""
from collections import Counter
from heapq import nlargest

import gradio as gr
import spacy

nlp = spacy.load("en_core_web_sm")


def is_content_word(token):
    return not (token.is_stop or token.is_punct or token.is_space)


def summarize(text, ratio):
    text = (text or "").strip()
    if not text:
        return "Please enter some text.", ""

    doc = nlp(text)
    sentences = list(doc.sents)

    # Count in lowercase so "Image" and "image" are the same word
    freq = Counter(t.lower_ for t in doc if is_content_word(t))
    if not freq:
        return "Not enough meaningful words to summarize.", ""
    max_freq = max(freq.values())

    scores = {
        i: sum(freq[t.lower_] / max_freq for t in sent if is_content_word(t))
        for i, sent in enumerate(sentences)
    }

    count = max(1, int(len(sentences) * ratio))
    best = nlargest(count, scores, key=scores.get)

    # sorted() keeps the sentences in their original order
    summary = " ".join(sentences[i].text.strip() for i in sorted(best))
    stats = (
        f"Sentences: {len(sentences)} → {len(best)} | "
        f"Words: {len(text.split())} → {len(summary.split())}"
    )
    return summary, stats


def analyze(text):
    doc = nlp((text or "").strip())
    tokens = [
        [t.text, t.lemma_, t.pos_, t.tag_, t.dep_, t.shape_, t.is_alpha, t.is_stop]
        for t in doc
        if not t.is_space
    ]
    entities = [[e.text, e.label_] for e in doc.ents]
    return tokens, entities


with gr.Blocks(title="spaCy NLP App") as demo:
    gr.Markdown("# spaCy NLP App")

    with gr.Tab("Summarizer"):
        text_in = gr.Textbox(label="Input text", lines=12, placeholder="Paste your text here")
        ratio = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Share of sentences to keep")
        summarize_btn = gr.Button("Summarize", variant="primary")
        summary_out = gr.Textbox(label="Summary", lines=8)
        stats_out = gr.Textbox(label="Stats")
        summarize_btn.click(summarize, [text_in, ratio], [summary_out, stats_out])

    with gr.Tab("Token analysis"):
        analyze_in = gr.Textbox(
            label="Input text",
            lines=4,
            value="Apple is looking at buying a UK startup for $1 billion",
        )
        analyze_btn = gr.Button("Analyze", variant="primary")
        token_out = gr.Dataframe(
            headers=["Text", "Lemma", "POS", "Tag", "Dependency", "Shape", "Alpha", "Stop word"],
            label="Tokens",
        )
        entity_out = gr.Dataframe(headers=["Entity", "Label"], label="Named entities")
        analyze_btn.click(analyze, analyze_in, [token_out, entity_out])


if __name__ == "__main__":
    demo.launch()
