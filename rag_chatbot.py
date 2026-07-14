#!/usr/bin/env python3
"""
RAG Chatbot — Retrieval-Augmented Generation demo.
Retrieves the most relevant passage from a local knowledge base, then grounds an
LLM response in it. Uses Ollama if available (local LLM on your RTX 4070 Ti), else
returns the grounded passage in demo mode.

No API keys, runs fully offline. Demonstrates the RAG pattern from my
"AI Agents Using RAG and LangChain" + IBM Generative AI Engineering certs.
"""
import argparse, os, sys, textwrap
from pathlib import Path

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    sys.exit("Missing dep: pip install -r requirements.txt")

KB = Path(__file__).parent / "knowledge" / "base.txt"

def load_kb():
    if not KB.exists():
        sys.exit(f"Knowledge base not found: {KB}")
    # split into paragraphs/chunks
    text = KB.read_text(encoding="utf-8")
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    return chunks

def retrieve(question, chunks, k=2):
    vec = TfidfVectorizer().fit(chunks + [question])
    q = vec.transform([question])
    c = vec.transform(chunks)
    sims = cosine_similarity(q, c)[0]
    order = sims.argsort()[::-1][:k]
    return [(chunks[i], float(sims[i])) for i in order]

def ollama_generate(prompt, model="llama3.2"):
    try:
        import requests
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": model, "prompt": prompt, "stream": False}, timeout=30)
        if r.ok:
            return r.json().get("response", "").strip()
    except Exception:
        pass
    return None

def answer(question, chunks):
    hits = retrieve(question, chunks, k=2)
    context = "\n\n".join(f"[source {i+1}] {t}" for i,(t,_) in enumerate(hits))
    grounded = (
        f"You are a helpful assistant. Answer the question using ONLY the context below. "
        f"If the context does not contain the answer, say you don't know.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    )
    llm = ollama_generate(grounded)
    if llm:
        return llm, hits, True
    # demo mode: return the best retrieved passage
    return hits[0][0], hits, False

def main():
    ap = argparse.ArgumentParser(description="RAG Chatbot demo")
    ap.add_argument("--question", required=True, help="Ask a question")
    ap.add_argument("--model", default="llama3.2")
    args = ap.parse_args()

    chunks = load_kb()
    ans, hits, used_llm = answer(args.question, chunks)

    print("=" * 60)
    print("QUESTION:", args.question)
    print("=" * 60)
    print("\nRETRIEVED CONTEXT (top sources):")
    for i,(t,s) in enumerate(hits, 1):
        print(f"  [{i}] (score={s:.2f}) {textwrap.shorten(t, 90)}")
    print(f"\nMODE: {'Ollama LLM ('+args.model+')' if used_llm else 'DEMO (no local LLM — showing grounded passage)'}")
    print("\nANSWER:")
    print(textwrap.fill(ans, 70))
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
