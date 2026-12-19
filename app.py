from __future__ import annotations

import json
import math
import os
import re
import tempfile
import uuid
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LIBRARY_PATH = DATA_DIR / "library.json"
MAX_DOCUMENT_BYTES = 1_000_000
MAX_REQUEST_BYTES = 1_500_000
MAX_ITERATIONS = 3
CHUNK_SIZE = 900
CHUNK_OVERLAP = 140
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "did", "do", "does", "for", "from", "how", "i", "in", "is", "it",
    "me", "of", "on", "or", "please", "tell", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
    "would", "you",
}


def tokenize(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if token.lower() not in STOP_WORDS and len(token) > 1
    ]


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    name: str
    number: int
    text: str


class DocumentStore:
    def __init__(self, path: Path = LIBRARY_PATH) -> None:
        self.path = path
        self.documents: dict[str, dict[str, str]] = {}
        self.chunks: list[Chunk] = []
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.documents = {
                item["id"]: {"name": item["name"], "content": item["content"]}
                for item in saved
            }
            self._rebuild_chunks()

    def add(self, name: str, content: str) -> dict[str, str]:
        name = Path(name).name.strip()
        if not name or Path(name).suffix.lower() not in {".txt", ".md"}:
            raise ValueError("Upload a .txt or .md document.")
        if not content.strip():
            raise ValueError("The document is empty.")
        if len(content.encode("utf-8")) > MAX_DOCUMENT_BYTES:
            raise ValueError("Documents must be 1 MB or smaller.")
        document_id = uuid.uuid4().hex
        self.documents[document_id] = {"name": name, "content": content}
        self._rebuild_chunks()
        self._save()
        return self.describe(document_id)

    def remove(self, document_id: str) -> bool:
        if document_id not in self.documents:
            return False
        del self.documents[document_id]
        self._rebuild_chunks()
        self._save()
        return True

    def list_documents(self) -> list[dict[str, Any]]:
        return [
            {
                "id": document_id,
                "name": item["name"],
                "characters": len(item["content"]),
                "chunks": sum(
                    chunk.document_id == document_id for chunk in self.chunks
                ),
            }
            for document_id, item in self.documents.items()
        ]

    def describe(self, document_id: str) -> dict[str, Any]:
        return next(
            item for item in self.list_documents() if item["id"] == document_id
        )

    def search(self, query: str, limit: int = 4) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []

        documents = [tokenize(chunk.text) for chunk in self.chunks]
        average_length = sum(map(len, documents)) / len(documents) or 1
        frequencies = [Counter(tokens) for tokens in documents]
        document_frequency = {
            term: sum(term in frequency for frequency in frequencies)
            for term in set(terms)
        }
        scored: list[tuple[Chunk, float]] = []
        for chunk, tokens, frequency in zip(self.chunks, documents, frequencies):
            score = 0.0
            for term in terms:
                term_frequency = frequency[term]
                if not term_frequency:
                    continue
                inverse_frequency = math.log(
                    1 + (len(self.chunks) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                length_weight = 1.2 * (
                    1 - 0.75 + 0.75 * len(tokens) / average_length
                )
                score += inverse_frequency * (
                    term_frequency * 2.2 / (term_frequency + length_weight)
                )
            if score > 0:
                scored.append((chunk, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:limit]

    def _rebuild_chunks(self) -> None:
        chunks: list[Chunk] = []
        for document_id, item in self.documents.items():
            content = item["content"]
            start = 0
            number = 1
            while start < len(content):
                end = min(start + CHUNK_SIZE, len(content))
                if end < len(content):
                    boundary = content.rfind(" ", start, end)
                    if boundary > start + CHUNK_SIZE // 2:
                        end = boundary
                text = content[start:end].strip()
                if text:
                    chunks.append(
                        Chunk(
                            id=f"{document_id}:{number}",
                            document_id=document_id,
                            name=item["name"],
                            number=number,
                            text=text,
                        )
                    )
                    number += 1
                if end >= len(content):
                    break
                start = max(start + 1, end - CHUNK_OVERLAP)
        self.chunks = chunks

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"id": key, **value} for key, value in self.documents.items()
        ]
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, delete=False
        ) as temporary:
            json.dump(payload, temporary, ensure_ascii=False)
            temporary_path = Path(temporary.name)
        temporary_path.replace(self.path)


class ModelClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("RAG_API_BASE", "").strip().rstrip("/")
        self.model = os.getenv("RAG_MODEL", "").strip()
        self.api_key = os.getenv("RAG_API_KEY", "").strip()
        if bool(self.base_url) != bool(self.model):
            raise RuntimeError(
                "Set both RAG_API_BASE and RAG_MODEL to enable the language model."
            )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)

    def complete(self, system: str, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=45) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as error:
            raise RuntimeError(f"Language model request failed: {error}") from error
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError("The language model returned an invalid response.") from error
        try:
            return result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise RuntimeError("The language model response did not contain text.") from error


class Agent:
    def __init__(self, store: DocumentStore, model: ModelClient) -> None:
        self.store = store
        self.model = model

    def run(self, question: str) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Ask a question to get started.")

        trace: list[dict[str, Any]] = []
        if not self._should_retrieve(question):
            trace.append(
                {
                    "kind": "decision",
                    "title": "No retrieval needed",
                    "detail": "This request can be handled without searching your library.",
                }
            )
            answer = (
                self.model.complete(
                    "Answer conversational or creative requests directly. Do not claim "
                    "to have searched the user's documents.",
                    question,
                )
                if self.model.enabled
                else "I can help with that. For answers grounded in your library, "
                "ask a question about one of your uploaded documents."
            )
            return self._result(answer, trace, [], "direct")

        trace.append(
            {
                "kind": "decision",
                "title": "Retrieval selected",
                "detail": (
                    "Checking your documents before answering."
                    if self.store.chunks
                    else "Your library is empty, so there is nothing to retrieve yet."
                ),
            }
        )
        if not self.store.chunks:
            return self._result(
                "I don't have any documents to search yet. Add a .txt or .md file "
                "and ask again.",
                trace,
                [],
                "grounded",
            )

        sources: list[Chunk] = []
        seen: set[str] = set()
        if self.model.enabled:
            answer = self._run_model_agent(question, trace, sources, seen)
        else:
            answer = self._run_local_agent(question, trace, sources, seen)
        return self._result(answer, trace, sources, "grounded")

    def _run_local_agent(
        self,
        question: str,
        trace: list[dict[str, Any]],
        sources: list[Chunk],
        seen: set[str],
    ) -> str:
        plan = self._search_plan(question)
        for iteration, query in enumerate(plan[:MAX_ITERATIONS], start=1):
            results = self.store.search(query)
            new_sources = [chunk for chunk, _ in results if chunk.id not in seen]
            for chunk in new_sources:
                seen.add(chunk.id)
                sources.append(chunk)
            trace.append(
                {
                    "kind": "retrieval",
                    "title": f"Search pass {iteration}",
                    "detail": (
                        f"Found {len(new_sources)} new passage"
                        f"{'' if len(new_sources) == 1 else 's'}."
                        if new_sources
                        else "No new passages matched; checking the next part of the question."
                    ),
                    "query": query,
                    "results": [
                        {
                            "name": chunk.name,
                            "number": chunk.number,
                            "preview": chunk.text[:180].strip(),
                        }
                        for chunk, _ in results
                    ],
                }
            )
        trace.append(
            {
                "kind": "synthesis",
                "title": "Synthesis complete",
                "detail": "Combining relevant passages and attaching source citations.",
            }
        )
        return self._synthesize(question, sources)

    def _run_model_agent(
        self,
        question: str,
        trace: list[dict[str, Any]],
        sources: list[Chunk],
        seen: set[str],
    ) -> str:
        controller = (
            "You are an agentic document research assistant. Decide whether to retrieve "
            "more evidence or answer now. Return exactly one JSON object: "
            '{"action":"retrieve","query":"focused search query"} OR '
            '{"action":"answer","answer":"complete answer with [S1] citations"}. '
            "Use retrieve when evidence is missing, ambiguous, or the question has "
            "unanswered parts. Use only evidence supplied below; never invent facts. "
            "If evidence is insufficient, say so. Do not retrieve the same query twice."
        )
        recent_queries: set[str] = set()
        for iteration in range(1, MAX_ITERATIONS + 1):
            evidence = self._format_sources(sources)
            response = self.model.complete(
                controller,
                f"Question: {question}\n\nEvidence so far:\n"
                f"{evidence or '(none)'}\n\nRetrievals so far: "
                f"{', '.join(sorted(recent_queries)) or '(none)'}",
            )
            decision = self._parse_decision(response)
            if decision["action"] == "answer":
                trace.append(
                    {
                        "kind": "synthesis",
                        "title": "Agent considers the answer complete",
                        "detail": f"Answered after {iteration - 1} retrieval pass(es).",
                    }
                )
                return decision["answer"]

            query = decision["query"].strip()
            normalized_query = query.lower()
            if not query or normalized_query in recent_queries:
                raise RuntimeError("The agent returned an empty or repeated search query.")
            recent_queries.add(normalized_query)
            results = self.store.search(query)
            new_sources = [chunk for chunk, _ in results if chunk.id not in seen]
            for chunk in new_sources:
                seen.add(chunk.id)
                sources.append(chunk)
            trace.append(
                {
                    "kind": "retrieval",
                    "title": f"Search pass {iteration}",
                    "detail": f"Found {len(new_sources)} new passage(s).",
                    "query": query,
                    "results": [
                        {
                            "name": chunk.name,
                            "number": chunk.number,
                            "preview": chunk.text[:180].strip(),
                        }
                        for chunk, _ in results
                    ],
                }
            )
        final = self.model.complete(
            "Synthesize a complete, concise answer to the user's question using only "
            "the supplied evidence. Cite each factual claim with [S1], [S2], etc. "
            "State clearly when the evidence is insufficient.",
            f"Question: {question}\n\nEvidence:\n{self._format_sources(sources)}",
        )
        trace.append(
            {
                "kind": "synthesis",
                "title": "Synthesis complete",
                "detail": f"Used the {MAX_ITERATIONS}-pass retrieval limit.",
            }
        )
        return final

    def _synthesize(self, question: str, sources: list[Chunk]) -> str:
        query_terms = set(tokenize(question))
        ranked: list[tuple[int, int, str]] = []
        for source_index, chunk in enumerate(sources, start=1):
            sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk.text)
            for sentence in sentences:
                sentence = sentence.strip()
                terms = set(tokenize(sentence))
                overlap = len(query_terms & terms)
                if overlap:
                    ranked.append((overlap, source_index, sentence))
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected: list[str] = []
        seen_sentences: set[str] = set()
        for _, source_index, sentence in ranked:
            normalized = sentence.casefold()
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)
            selected.append(f"{sentence} [S{source_index}]")
            if len(selected) == 4:
                break
        if not selected:
            return (
                "I couldn't find relevant passages in your documents to answer that. "
                "Try rephrasing the question or adding a document that covers it."
            )
        return "\n\n".join(selected)

    @staticmethod
    def _format_sources(sources: list[Chunk]) -> str:
        return "\n\n".join(
            f"[S{index}] {chunk.name}, passage {chunk.number}:\n{chunk.text}"
            for index, chunk in enumerate(sources, start=1)
        )

    @staticmethod
    def _parse_decision(response: str) -> dict[str, str]:
        candidate = response.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate)
        try:
            decision = json.loads(candidate)
        except json.JSONDecodeError as error:
            raise RuntimeError("The agent returned an invalid action.") from error
        if not isinstance(decision, dict) or decision.get("action") not in {
            "retrieve",
            "answer",
        }:
            raise RuntimeError("The agent returned an unsupported action.")
        key = "query" if decision["action"] == "retrieve" else "answer"
        value = decision.get(key)
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"The agent returned an empty {key}.")
        return {"action": decision["action"], key: value.strip()}

    @staticmethod
    def _search_plan(question: str) -> list[str]:
        aspects = [
            part.strip(" \t\n?.,")
            for part in re.split(
                r"\b(?:and|also|as well as|additionally)\b|[;\n]",
                question,
                flags=re.IGNORECASE,
            )
        ]
        plan = [question]
        for aspect in aspects:
            if aspect and aspect.casefold() != question.casefold() and aspect not in plan:
                plan.append(aspect)
        return plan

    @staticmethod
    def _should_retrieve(question: str) -> bool:
        normalized = re.sub(r"[^\w\s]", "", question.casefold()).strip()
        if normalized in {
            "hi", "hello", "hey", "thanks", "thank you", "good morning",
            "good afternoon", "good evening", "who are you",
        }:
            return False
        if re.match(
            r"^(?:write|create|compose|brainstorm|imagine|tell me a joke)\b",
            normalized,
        ):
            return False
        return True

    @staticmethod
    def _result(
        answer: str,
        trace: list[dict[str, Any]],
        sources: list[Chunk],
        mode: str,
    ) -> dict[str, Any]:
        return {
            "answer": answer,
            "mode": mode,
            "trace": trace,
            "sources": [
                {
                    "id": f"S{index}",
                    "name": chunk.name,
                    "number": chunk.number,
                    "text": chunk.text,
                }
                for index, chunk in enumerate(sources, start=1)
            ],
        }


STORE = DocumentStore()
MODEL = ModelClient()
AGENT = Agent(STORE, MODEL)


class Handler(BaseHTTPRequestHandler):
    server_version = "AgenticRAG/1.0"

    def do_GET(self) -> None:
        if self.path == "/":
            self._static("index.html", "text/html; charset=utf-8")
        elif self.path == "/styles.css":
            self._static("styles.css", "text/css; charset=utf-8")
        elif self.path == "/app.js":
            self._static("app.js", "text/javascript; charset=utf-8")
        elif self.path == "/api/state":
            self._json(
                200,
                {
                    "documents": STORE.list_documents(),
                    "model_enabled": MODEL.enabled,
                    "model_name": MODEL.model if MODEL.enabled else None,
                },
            )
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if self.path not in {"/api/documents", "/api/ask"}:
            self._json(404, {"error": "Not found."})
            return
        try:
            payload = self._read_json()
            if self.path == "/api/documents":
                if not isinstance(payload.get("name"), str) or not isinstance(
                    payload.get("content"), str
                ):
                    raise ValueError("Provide a document name and text content.")
                result = STORE.add(payload["name"], payload["content"])
                self._json(201, {"document": result})
            else:
                if not isinstance(payload.get("question"), str):
                    raise ValueError("Provide a question.")
                self._json(200, AGENT.run(payload["question"]))
        except ValueError as error:
            self._json(400, {"error": str(error)})
        except RuntimeError as error:
            self._json(502, {"error": str(error)})

    def do_DELETE(self) -> None:
        prefix = "/api/documents/"
        if not self.path.startswith(prefix):
            self._json(404, {"error": "Not found."})
            return
        document_id = self.path[len(prefix):]
        if not document_id or "/" in document_id or not STORE.remove(document_id):
            self._json(404, {"error": "Document not found."})
            return
        self._json(200, {"documents": STORE.list_documents()})

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid request length.") from error
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request must be between 1 byte and 1.5 MB.")
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Request body must be valid JSON.") from error
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        return payload

    def _static(self, filename: str, content_type: str) -> None:
        path = ROOT / filename
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        self.wfile.write(path.read_bytes())

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    host = os.getenv("RAG_HOST", "127.0.0.1")
    port = int(os.getenv("RAG_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Agentic RAG ready at http://{host}:{port}")
    if MODEL.enabled:
        print(f"Language model: {MODEL.model} ({MODEL.base_url})")
    else:
        print("Language model disabled; using local retrieval and extractive synthesis.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
