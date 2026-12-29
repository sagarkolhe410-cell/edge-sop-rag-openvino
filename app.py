import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

import ingest
from rag_engine import EdgeRagEngine

DOCS_DIR = Path(__file__).resolve().parent / "sample_docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTS = {".pdf", ".txt"}

engine = EdgeRagEngine(top_k=3)


def list_docs() -> list[str]:
    return sorted(
        p.name for p in DOCS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
    )


def reload_index_and_engine() -> None:
    files = list_docs()
    if not files:
        engine.chunks = []
        engine.vectors = np.zeros((0, 768), dtype=np.float32)
        return
    ingest.main()
    chunks_path = engine.chunks_path
    vectors_path = engine.vectors_path
    engine.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    vectors = np.load(vectors_path).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    engine.vectors = vectors / norms


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Offline SOP & Manual Assistant</title>
  <style>
    :root {
      --bg: #f4f6fb;
      --card: #ffffff;
      --text: #141824;
      --muted: #5c6578;
      --border: #e2e7f0;
      --accent: #1d4ed8;
      --accent-hover: #1e40af;
      --user-bg: #1d4ed8;
      --bot-bg: #f7f9fc;
      --danger-bg: #fef2f2;
      --danger: #b91c1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .wrap {
      max-width: 1140px;
      margin: 22px auto;
      padding: 0 16px 32px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }
    h1 { margin: 0; font-size: 21px; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 3px; }
    .badge {
      background: #e8eefc;
      color: var(--accent);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 999px;
      border: 1px solid #cddaf8;
    }
    .grid {
      display: grid;
      grid-template-columns: 310px 1fr;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 880px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
    }
    .card h2 { margin: 0; font-size: 15px; }
    .count {
      font-size: 12px;
      color: var(--muted);
      background: #f1f4f9;
      padding: 2px 8px;
      border-radius: 999px;
    }
    .dropzone {
      border: 1.5px dashed #c5cfe3;
      border-radius: 10px;
      padding: 13px;
      text-align: center;
      background: #fafbfe;
      cursor: pointer;
    }
    .dropzone.drag { border-color: var(--accent); background: #eff6ff; }
    .dropzone p { margin: 0; font-size: 13px; color: var(--muted); }
    button {
      border: 0;
      border-radius: 9px;
      padding: 9px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      background: var(--accent);
      color: #fff;
    }
    button:hover:not(:disabled) { background: var(--accent-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-ghost {
      background: #eef2f8;
      color: var(--text);
    }
    .btn-ghost:hover:not(:disabled) { background: #e2e8f2; }
    .btn-del {
      background: var(--danger-bg);
      color: var(--danger);
      padding: 5px 9px;
      font-size: 12px;
      border-radius: 7px;
    }
    .status { margin-top: 10px; font-size: 12.5px; color: var(--muted); min-height: 18px; }
    ul.files {
      list-style: none;
      margin: 12px 0 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    ul.files li {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 9px;
      font-size: 13px;
      word-break: break-all;
    }
    .chat-card {
      display: flex;
      flex-direction: column;
      min-height: 620px;
    }
    .chat-feed {
      flex: 1;
      max-height: 460px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding: 4px 2px 10px;
    }
    .msg {
      max-width: 86%;
      border-radius: 13px;
      padding: 11px 14px;
      line-height: 1.55;
      font-size: 14px;
      white-space: pre-wrap;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--user-bg);
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .msg.bot {
      align-self: flex-start;
      background: var(--bot-bg);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
      width: 100%;
      max-width: 94%;
    }
    .meta-box {
      margin-top: 10px;
      padding-top: 8px;
      border-top: 1px dashed var(--border);
      font-size: 12px;
      color: var(--muted);
    }
    .pills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }
    .pill {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 3px 8px;
      font-size: 11.5px;
      color: var(--text);
    }
    .composer {
      border-top: 1px solid var(--border);
      padding-top: 12px;
      margin-top: 8px;
      display: grid;
      gap: 10px;
    }
    textarea {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 10px 12px;
      font-size: 14px;
      font-family: inherit;
      resize: vertical;
    }
    .composer-foot {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }
    .token-wrap {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12.5px;
      color: var(--muted);
    }
    input[type=number] {
      width: 84px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 8px;
      font-size: 13px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Offline SOP &amp; Manual Assistant</h1>
        <div class="sub">ChatGPT/Gemini-style history &bull; Local OpenVINO GenAI &bull; Grounded citations</div>
      </div>
      <div class="badge">127.0.0.1:7860 &bull; Offline</div>
    </header>

    <div class="grid">
      <section class="card">
        <div class="card-head">
          <h2>Manuals</h2>
          <span class="count" id="fileCount">0 files</span>
        </div>

        <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
          <p><strong>Click to choose</strong> or drag &amp; drop <strong>.pdf</strong> / <strong>.txt</strong></p>
          <p id="chosenName" style="margin-top:6px;"></p>
        </div>
        <input id="fileInput" type="file" accept=".pdf,.txt" hidden />

        <div style="margin-top:10px;">
          <button id="uploadBtn" onclick="uploadFile()" style="width:100%;">Upload &amp; Re-index</button>
        </div>
        <div class="status" id="status"></div>
        <ul class="files" id="fileList"></ul>
      </section>

      <section class="card chat-card">
        <div class="card-head">
          <h2>Conversation</h2>
          <button class="btn-ghost" onclick="clearChat()">Clear Chat</button>
        </div>

        <div class="chat-feed" id="chatFeed">
          <div class="msg bot">Upload a manual on the left (or use existing ones) and ask a question. Previous answers stay visible here.</div>
        </div>

        <div class="composer">
          <textarea id="q" rows="2" placeholder="Ask a question... (Enter to send, Shift+Enter for new line)"></textarea>
          <div class="composer-foot">
            <div class="token-wrap">
              <label for="tokens">Max new tokens</label>
              <input id="tokens" type="number" value="256" min="32" max="512" />
            </div>
            <button id="askBtn" onclick="ask()">Send</button>
          </div>
        </div>
      </section>
    </div>
  </div>

  <script>
    let selectedFile = null;
    const fileInput = document.getElementById("fileInput");
    const dropzone = document.getElementById("dropzone");
    const chatFeed = document.getElementById("chatFeed");
    const qInput = document.getElementById("q");

    qInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        ask();
      }
    });

    fileInput.addEventListener("change", () => {
      selectedFile = fileInput.files[0] || null;
      document.getElementById("chosenName").textContent = selectedFile ? "Selected: " + selectedFile.name : "";
    });

    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag");
      const f = e.dataTransfer.files[0];
      if (f) {
        selectedFile = f;
        document.getElementById("chosenName").textContent = "Selected: " + f.name;
      }
    });

    function clearChat() {
      chatFeed.innerHTML = '<div class="msg bot">Chat cleared. Ask your next question.</div>';
    }

    function appendUserMessage(text) {
      const div = document.createElement("div");
      div.className = "msg user";
      div.textContent = text;
      chatFeed.appendChild(div);
      chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function createBotMessage(initialText = "Thinking...") {
      const div = document.createElement("div");
      div.className = "msg bot";
      const body = document.createElement("div");
      body.textContent = initialText;
      div.appendChild(body);
      chatFeed.appendChild(div);
      chatFeed.scrollTop = chatFeed.scrollHeight;
      return { card: div, body };
    }

    function renderBotResult(target, data) {
      target.body.textContent = data.answer || "No answer returned.";
      const meta = document.createElement("div");
      meta.className = "meta-box";

      const sources = data.sources || [];
      const srcLine = document.createElement("div");
      srcLine.textContent = sources.length
        ? "Sources: " + sources.map(s => `${s.doc} (Page ${s.page}, score=${s.score})`).join(" | ")
        : "Sources: None";
      meta.appendChild(srcLine);

      const l = data.latency_ms || {};
      if (l.total !== undefined) {
        const pills = document.createElement("div");
        pills.className = "pills";
        pills.innerHTML =
          `<span class="pill">Retrieval: <strong>${l.retrieval} ms</strong></span>` +
          `<span class="pill">Generation: <strong>${l.generation} ms</strong></span>` +
          `<span class="pill">Total: <strong>${l.total} ms</strong></span>`;
        meta.appendChild(pills);
      }
      target.card.appendChild(meta);
      chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    async function loadFiles() {
      const res = await fetch("/api/files");
      const data = await res.json();
      const files = data.files || [];
      document.getElementById("fileCount").textContent = files.length + (files.length === 1 ? " file" : " files");
      const ul = document.getElementById("fileList");
      ul.innerHTML = "";
      if (!files.length) {
        ul.innerHTML = "<li><span style='color:var(--muted)'>No manuals uploaded yet.</span></li>";
        return;
      }
      for (const name of files) {
        const li = document.createElement("li");
        const span = document.createElement("span");
        span.textContent = name;
        const b = document.createElement("button");
        b.textContent = "Delete";
        b.className = "btn-del";
        b.onclick = () => deleteFile(name);
        li.appendChild(span);
        li.appendChild(b);
        ul.appendChild(li);
      }
    }

    async function uploadFile() {
      const status = document.getElementById("status");
      const btn = document.getElementById("uploadBtn");
      if (!selectedFile) {
        status.textContent = "Choose a .pdf or .txt file first.";
        return;
      }
      btn.disabled = true;
      status.textContent = "Uploading & indexing " + selectedFile.name + "...";
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const b64 = reader.result.split(",")[1];
          const res = await fetch("/api/upload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: selectedFile.name, content_b64: b64 })
          });
          const data = await res.json();
          status.textContent = data.message || data.error || "Done.";
          selectedFile = null;
          fileInput.value = "";
          document.getElementById("chosenName").textContent = "";
          await loadFiles();
        } catch (e) {
          status.textContent = "Upload error: " + e;
        } finally {
          btn.disabled = false;
        }
      };
      reader.readAsDataURL(selectedFile);
    }

    async function deleteFile(name) {
      const status = document.getElementById("status");
      status.textContent = "Deleting " + name + " & updating index...";
      const res = await fetch("/api/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: name })
      });
      const data = await res.json();
      status.textContent = data.message || data.error || "Deleted.";
      await loadFiles();
    }

    async function ask() {
      const btn = document.getElementById("askBtn");
      const q = qInput.value.trim();
      const max_new_tokens = parseInt(document.getElementById("tokens").value || "256", 10);
      if (!q) return;

      appendUserMessage(q);
      qInput.value = "";
      const botTarget = createBotMessage("Thinking...");
      btn.disabled = true;

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q, max_new_tokens })
        });
        const data = await res.json();
        renderBotResult(botTarget, data);
      } catch (e) {
        botTarget.body.textContent = "Error: " + e;
      } finally {
        btn.disabled = false;
      }
    }

    loadFiles();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/files":
            self._send_json({"files": list_docs()})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8", errors="ignore")
        try:
            payload = json.loads(raw or "{}")
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body."}, 400)
            return

        if self.path == "/api/upload":
            filename = Path(payload.get("filename", "")).name
            ext = Path(filename).suffix.lower()
            if not filename or ext not in ALLOWED_EXTS:
                self._send_json({"error": "Only .pdf and .txt files are allowed."}, 400)
                return
            try:
                content = base64.b64decode(payload.get("content_b64", ""))
                (DOCS_DIR / filename).write_bytes(content)
                reload_index_and_engine()
                self._send_json({"message": f"Uploaded and indexed {filename}."})
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        if self.path == "/api/delete":
            filename = Path(payload.get("filename", "")).name
            target = DOCS_DIR / filename
            if not filename or not target.exists() or target.parent != DOCS_DIR:
                self._send_json({"error": "File not found."}, 404)
                return
            try:
                target.unlink()
                reload_index_and_engine()
                self._send_json({"message": f"Deleted {filename} and updated index."})
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        if self.path == "/api/ask":
            question = (payload.get("question") or "").strip()
            max_tokens = int(payload.get("max_new_tokens") or 256)
            if not question:
                self._send_json({"answer": "Please enter a question.", "sources": [], "latency_ms": {}})
                return
            if not engine.chunks:
                self._send_json({
                    "answer": "No manuals are indexed yet. Please upload a .pdf or .txt file first.",
                    "sources": [],
                    "latency_ms": {},
                })
                return
            out = engine.ask(question, max_new_tokens=max_tokens)
            self._send_json(out)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 7860), Handler)
    print("Serving on http://127.0.0.1:7860")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
