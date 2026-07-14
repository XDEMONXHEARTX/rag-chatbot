# RAG Chatbot — Portfolio Project

A Retrieval-Augmented Generation (RAG) chatbot built to demonstrate practical LLM/AI skills:
document retrieval, context grounding, and LLM response generation.

**Maps to my certifications:** IBM — Generative AI Engineering (Fine-Tuning LLMs, Foundational Models NLP),
Google — AI Professional Certificate, and the "AI Agents Using RAG and LangChain" component course.

## What it does
Given a question, it retrieves the most relevant passage from a local knowledge base, then
grounds an LLM response in that passage (RAG pattern). Falls back gracefully if no local
LLM is available so the retrieval pipeline is always demonstrable.

## Run it
```bash
pip install -r requirements.txt
# Optional: use a local LLM via Ollama (uses your RTX 4070 Ti)
#   ollama pull llama3.2
python rag_chatbot.py --question "What does my health and life license cover?"
```

## Architecture
- Retrieval: TF-IDF vectorization (scikit-learn) over the knowledge base — swappable for
  sentence-transformers or a LangChain retriever.
- Generation: Ollama `llama3.2` if running; otherwise returns the grounded passage (demo mode).
- Intent: clean, single-file, no hidden API keys — runs fully offline.

## Files
- `rag_chatbot.py` — the app
- `knowledge/base.txt` — sample knowledge base (swap for your own docs)
- `requirements.txt` — deps
