"""Quiet, read-only loopback access to training dashboards and their evidence."""
import argparse
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8878)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    with HTTPServer(("127.0.0.1", args.port), partial(QuietHandler, directory=str(root))) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
