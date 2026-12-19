const documentList = document.querySelector("#document-list");
const emptyLibrary = document.querySelector("#empty-library");
const sourceCount = document.querySelector("#source-count");
const libraryCount = document.querySelector("#library-count");
const form = document.querySelector("#question-form");
const input = document.querySelector("#question-input");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const loading = document.querySelector("#loading");
const loadingTitle = document.querySelector("#loading-title");
const loadingDetail = document.querySelector("#loading-detail");
const sendButton = document.querySelector("#send-button");
const toast = document.querySelector("#toast");
const fileInput = document.querySelector("#file-input");

let toastTimer;
let dragDepth = 0;

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Something went wrong.");
  return payload;
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 3000);
}

function renderDocuments(documents) {
  sourceCount.textContent = documents.length;
  libraryCount.textContent = `${documents.length} document${documents.length === 1 ? "" : "s"}`;
  emptyLibrary.hidden = documents.length > 0;
  documentList.replaceChildren();
  for (const document of documents) {
    const row = document.createElement("div");
    row.className = "document-row";

    const icon = document.createElement("span");
    icon.className = "file-icon";
    icon.textContent = document.name.toLowerCase().endsWith(".md") ? "MD" : "TXT";

    const meta = document.createElement("div");
    meta.className = "document-meta";
    const name = document.createElement("strong");
    name.textContent = document.name;
    const size = document.createElement("small");
    size.textContent = `${document.chunks} passage${document.chunks === 1 ? "" : "s"} · ${formatSize(document.characters)}`;
    meta.append(name, size);

    const remove = document.createElement("button");
    remove.className = "remove-document";
    remove.type = "button";
    remove.title = `Remove ${document.name}`;
    remove.setAttribute("aria-label", `Remove ${document.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => removeDocument(document.id));
    row.append(icon, meta, remove);
    documentList.append(row);
  }
}

function formatSize(characters) {
  return characters < 1000 ? `${characters} chars` : `${(characters / 1000).toFixed(1)}k chars`;
}

async function refreshState() {
  const state = await request("/api/state");
  renderDocuments(state.documents);
  document.querySelector("#model-status").textContent = state.model_enabled
    ? `Connected · ${state.model_name}`
    : "Offline mode";
}

async function addFile(file) {
  if (!/\.(txt|md)$/i.test(file.name)) {
    showToast(`${file.name}: upload a .txt or .md file.`);
    return;
  }
  if (file.size > 1_000_000) {
    showToast(`${file.name}: files must be 1 MB or smaller.`);
    return;
  }
  try {
    const content = await file.text();
    await request("/api/documents", {
      method: "POST",
      body: JSON.stringify({ name: file.name, content }),
    });
    await refreshState();
    showToast(`${file.name} added to your library.`);
  } catch (error) {
    showToast(error.message);
  }
}

async function removeDocument(id) {
  try {
    const state = await request(`/api/documents/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
    renderDocuments(state.documents);
    showToast("Document removed.");
  } catch (error) {
    showToast(error.message);
  }
}

function addUserMessage(text) {
  const message = document.createElement("div");
  message.className = "message user-message";
  message.textContent = text;
  messages.append(message);
}

function addAnswer(result) {
  const message = document.createElement("article");
  message.className = "message assistant-message";

  const head = document.createElement("div");
  head.className = "answer-head";
  const mark = document.createElement("span");
  mark.className = "answer-mark";
  mark.textContent = "f.";
  const label = document.createElement("span");
  label.className = "answer-label";
  label.textContent = result.mode === "direct" ? "FIELDNOTES" : "FIELDNOTES · GROUNDED";
  head.append(mark, label);

  const body = document.createElement("div");
  body.className = "answer-body";
  const sourceLookup = Object.fromEntries(result.sources.map((source) => [source.id, source]));
  for (const paragraph of result.answer.split(/\n{2,}/).filter(Boolean)) {
    const line = document.createElement("p");
    const pieces = paragraph.split(/(\[S\d+\])/g);
    for (const piece of pieces) {
      const citation = piece.match(/^\[(S\d+)\]$/);
      if (citation && sourceLookup[citation[1]]) {
        const button = document.createElement("button");
        button.className = "citation";
        button.type = "button";
        button.textContent = citation[1];
        button.title = `View ${sourceLookup[citation[1]].name}`;
        button.addEventListener("click", () => {
          const target = document.querySelector(`#${CSS.escape(sourceLookup[citation[1]].id)}`);
          target?.scrollIntoView({ behavior: "smooth", block: "center" });
        });
        line.append(button);
      } else {
        line.append(document.createTextNode(piece));
      }
    }
    body.append(line);
  }
  message.append(head, body);

  if (result.trace.length) message.append(renderTrace(result.trace));
  if (result.sources.length) message.append(renderSources(result.sources));
  messages.append(message);
  message.scrollIntoView({ behavior: "smooth", block: "end" });
}

function renderTrace(trace) {
  const details = document.createElement("details");
  details.className = "agent-trace";
  const summary = document.createElement("summary");
  const symbol = document.createElement("span");
  symbol.className = "trace-symbol";
  symbol.textContent = "✳";
  const caption = document.createElement("span");
  caption.textContent = "How I worked through this";
  const count = document.createElement("span");
  count.className = "trace-count";
  count.textContent = `${trace.length} steps`;
  summary.append(symbol, caption, count);

  const items = document.createElement("div");
  items.className = "trace-items";
  for (const step of trace) {
    const item = document.createElement("div");
    item.className = "trace-item";
    const title = document.createElement("strong");
    title.textContent = step.title;
    const detail = document.createElement("p");
    detail.textContent = step.detail;
    item.append(title, detail);
    if (step.query) {
      const query = document.createElement("p");
      query.className = "trace-query";
      query.textContent = `↳ ${step.query}`;
      item.append(query);
    }
    if (step.results?.length) {
      const results = document.createElement("div");
      results.className = "trace-results";
      for (const hit of step.results) {
        const result = document.createElement("div");
        result.className = "trace-result";
        result.textContent = `${hit.name} · passage ${hit.number} — ${hit.preview}`;
        results.append(result);
      }
      item.append(results);
    }
    items.append(item);
  }
  details.append(summary, items);
  return details;
}

function renderSources(sources) {
  const section = document.createElement("div");
  section.className = "source-cards";
  const title = document.createElement("div");
  title.className = "source-title";
  title.textContent = `SOURCES · ${sources.length}`;
  section.append(title);
  for (const source of sources) {
    const card = document.createElement("div");
    card.className = "source-card";
    card.id = source.id;
    const name = document.createElement("strong");
    name.textContent = `[${source.id}] ${source.name} · passage ${source.number}`;
    const text = document.createElement("p");
    text.textContent = source.text;
    card.append(name, text);
    section.append(card);
  }
  return section;
}

async function ask(question) {
  const normalized = question.trim();
  if (!normalized || sendButton.disabled) return;
  welcome.hidden = true;
  addUserMessage(normalized);
  input.value = "";
  input.style.height = "auto";
  loading.hidden = false;
  sendButton.disabled = true;
  loadingTitle.textContent = "Thinking through your question";
  loadingDetail.textContent = "Deciding whether to search your library...";
  try {
    const result = await request("/api/ask", {
      method: "POST",
      body: JSON.stringify({ question: normalized }),
    });
    loading.hidden = true;
    addAnswer(result);
  } catch (error) {
    loading.hidden = true;
    const failure = document.createElement("p");
    failure.className = "message answer-body";
    failure.textContent = `I couldn't complete that request: ${error.message}`;
    messages.append(failure);
  } finally {
    sendButton.disabled = false;
    input.focus();
  }
}

fileInput.addEventListener("change", async (event) => {
  for (const file of event.target.files) await addFile(file);
  event.target.value = "";
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(input.value);
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => ask(button.dataset.question));
});

document.querySelector("#clear-button").addEventListener("click", () => {
  messages.replaceChildren();
  welcome.hidden = false;
  input.focus();
});

for (const eventName of ["dragenter", "dragover"]) {
  window.addEventListener(eventName, (event) => {
    if (!event.dataTransfer?.types.includes("Files")) return;
    event.preventDefault();
    dragDepth += eventName === "dragenter" ? 1 : 0;
    if (!document.querySelector(".drop-overlay")) {
      const overlay = document.createElement("div");
      overlay.className = "drop-overlay";
      overlay.textContent = "Drop your notes here to add them";
      document.body.append(overlay);
    }
  });
}
window.addEventListener("dragleave", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) document.querySelector(".drop-overlay")?.remove();
});
window.addEventListener("drop", async (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  dragDepth = 0;
  document.querySelector(".drop-overlay")?.remove();
  for (const file of event.dataTransfer.files) await addFile(file);
});

refreshState().catch((error) => showToast(error.message));
