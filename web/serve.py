"""Serve the prepared browser spike on this machine's loopback interface."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from build import BUILD, REPLICATION_DATA, REPLICATION_PAGE, replication_page

CSP = (
    "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; "
    "font-src 'self'; img-src 'self' blob:; worker-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
# x-histogram.html is a script-free text alternative with an inline <style> and data: fonts.
# It alone may use them; default-src 'none' still blocks every script. A public host sends the same.
STANDALONE_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; font-src data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
STANDALONE = {"/x-histogram.html"}


class WorkspaceHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, research=False, **kwargs):
        self.research = research
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        if self.research:
            route = unquote(urlsplit(path).path)
            if route in ("/", "/index.html"):
                return str(REPLICATION_PAGE)
            if route == "/examples/final.dta":
                return str(REPLICATION_DATA)
        resolved = super().translate_path(path)
        # Judge the decoded filesystem path, so /%65xamples/ or //examples/ cannot reach
        # author files left by an earlier opt-in build.
        if not self.research and Path(resolved).is_relative_to(BUILD / "examples"):
            return str(BUILD / "examples-not-served")
        return resolved

    def end_headers(self):
        standalone = unquote(urlsplit(self.path).path) in STANDALONE
        self.send_header("Content-Security-Policy", STANDALONE_CSP if standalone else CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.send_error(403)
            return None
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8560)
    parser.add_argument("--with-replication-data", action="store_true",
                        help="serve the locally fetched data for personal replication")
    args = parser.parse_args()
    if not (BUILD / "ose.zip").is_file():
        parser.error("Run python3 web/build.py first.")
    if args.with_replication_data:
        examples = BUILD / "examples"
        inputs = (REPLICATION_DATA, REPLICATION_PAGE, examples / "figure-a1.do",
                  examples / "table-2.do", examples / "workspace.json",
                  examples / "HNPXO1-LICENSE.txt")
        if not all(path.is_file() for path in inputs):
            parser.error("Run python3 web/build.py --with-replication-data first.")
        try:
            current = REPLICATION_PAGE.read_text(encoding="utf-8") == replication_page(
                (BUILD / "index.html").read_text(encoding="utf-8"))
        except ValueError as error:
            parser.error(str(error))
        if not current:
            parser.error("The replication page is out of date. "
                         "Run python3 web/build.py --with-replication-data again.")
    handler = partial(WorkspaceHandler, directory=str(BUILD), research=args.with_replication_data)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
