"""Static server for the face witness on Railway: serves /srv on $PORT.

`/` without a query string redirects to `/?models=/models`, so the page loads
the bundled models; any other request is a plain static file. Nothing is
logged beyond the request line, and nothing is received from the page.
"""
import http.server
import os
from urllib.parse import urlsplit


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "text/javascript",
        ".tflite": "application/octet-stream",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=os.environ.get("SERVE_DIR", "/srv"), **kwargs)

    def do_GET(self):
        parts = urlsplit(self.path)
        if parts.path in ("", "/") and not parts.query:
            self.send_response(302)
            self.send_header("Location", "/?models=/models")
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
