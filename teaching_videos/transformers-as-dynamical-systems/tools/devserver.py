#!/usr/bin/env python3
"""Static server with caching turned off — so a reload always shows the edit.

Threaded on purpose: the page pulls ~25 ES modules plus a 1.3 MB library,
and a single-threaded handler serialises them into a visible stall.
"""
import functools, http.server, os, socketserver, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
    with Server(("127.0.0.1", port), functools.partial(Handler, directory=ROOT)) as httpd:
        print(f"→ http://127.0.0.1:{port}/")
        httpd.serve_forever()
