import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rag_engine import EdgeRagEngine

engine = EdgeRagEngine(top_k=3)

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Offline SOP & Manual Assistant</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 32px auto; padding: 0 16px; }
    textarea, input { width: 100%; box-sizing: border-box; padding: 8px; margin-top: 6px; }
    button { margin-top: 12px; padding: 10px 18px; cursor: pointer; }
    pre { background: #f4f4f6; padding: 12px; white-space: pre-wrap; border-radius: 6px; }
  </style>
</head>
<body>
  <h2>Offline SOP & Manual Assistant (OpenVINO GenAI)</h2>
  <label>Question</label>
  <textarea id="q" rows="3" placeholder="e.g. What should I check before restarting the pump after cleaning?"></textarea>
  <label>Max new tokens</label>
  <input id="tokens" type="number" value="256" min="32" max="512" />
  <button id="btn" onclick="ask()">Ask</button>

  <h3>Answer</h3>
  <pre id="ans">-</pre>
  <h3>Sources</h3>
  <pre id="src">-</pre>
  <h3>Latency</h3>
  <pre id="lat">-</pre>

  <script>
    async function ask() {
      const btn = document.getElementById("btn");
      const q = document.getElementById("q").value.trim();
      const max_new_tokens = parseInt(document.getElementById("tokens").value || "256", 10);
      if (!q) { document.getElementById("ans").textContent = "Please enter a question."; return; }
      btn.disabled = true;
      document.getElementById("ans").textContent = "Thinking...";
      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q, max_new_tokens })
        });
        const data = await res.json();
        document.getElementById("ans").textContent = data.answer || "";
        const srcs = (data.sources || []).map(s => `- ${s.doc} (Page ${s.page}, score=${s.score})`).join("\\n");
        document.getElementById("src").textContent = srcs || "No sources.";
        const l = data.latency_ms || {};
        document.getElementById("lat").textContent = `Retrieval: ${l.retrieval} ms | Generation: ${l.generation} ms | Total: ${l.total} ms`;
      } catch (e) {
        document.getElementById("ans").textContent = "Error: " + e;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/api/ask":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8", errors="ignore")
        payload = json.loads(raw or "{}")
        question = (payload.get("question") or "").strip()
        max_tokens = int(payload.get("max_new_tokens") or 256)

        if not question:
            out = {"answer": "Please enter a question.", "sources": [], "latency_ms": {}}
        else:
            out = engine.ask(question, max_new_tokens=max_tokens)

        body = json.dumps(out, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
