# Fieldnotes — Agentic RAG

A private, local-first document research assistant. It decides when a library
search is useful, can search again when a question has multiple parts, and
returns an answer with citations and an inspectable activity trace.

## Run it

Requires Python 3.10 or newer. No packages to install.

```bash
python3 app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), then add `.txt` or `.md`
files by dropping them into the window or using **Add documents**. Documents
are saved in `data/library.json`; uploaded files are limited to 1 MB each.

In the default offline mode, the app uses local BM25 retrieval and assembles
an extractive answer from matching passages. It works without a model server
or an API key.

## Optional language model

To enable model-driven retrieval planning and answer synthesis, configure an
OpenAI-compatible chat-completions endpoint before starting the server:

```bash
RAG_API_BASE=http://localhost:11434/v1 \
RAG_MODEL=your-model-name \
python3 app.py
```

For a hosted provider, set `RAG_API_BASE` to its compatible endpoint and provide
`RAG_MODEL`; if required, set `RAG_API_KEY` in the server environment. The key
is never sent to the browser. The endpoint receives the question and retrieved
passages, so use a trusted provider when documents are sensitive.

Optional server settings: `RAG_HOST` (defaults to `127.0.0.1`) and `RAG_PORT`
(defaults to `8000`). Keep the default loopback host unless you intentionally
want other machines to access the server.

## Checks

```bash
python3 -m unittest discover -s tests -v
```
