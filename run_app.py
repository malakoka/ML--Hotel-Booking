"""Start the Hotel Intelligence Console: python run_app.py [--port 8000] [--dev]."""

import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

DIST = Path(__file__).resolve().parent / "app" / "frontend" / "dist" / "index.html"


def free_port(host: str, wanted: int) -> int:
    """First free port at or after `wanted`, so a leftover server never blocks startup."""
    for port in range(wanted, wanted + 20):
        with socket.socket() as probe:
            if probe.connect_ex((host, port)) != 0:
                return port
    sys.exit(f"No free port found between {wanted} and {wanted + 19}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--dev", action="store_true", help="auto-reload the backend on changes")
    parser.add_argument("--check", action="store_true", help="test every feature and artifact, then exit")
    args = parser.parse_args()

    if args.check:
        from app.backend.selfcheck import run

        sys.exit(run())

    if not DIST.exists():
        print("The web interface is not built yet. Run once: cd app\\frontend; npm install; npm run build\n")

    port = free_port(args.host, args.port)
    if port != args.port:
        print(f"Port {args.port} is busy, using {port} instead.")

    url = f"http://{args.host}:{port}"
    print(f"Hotel Intelligence Console: {url}")

    if not args.no_browser and not args.dev:
        threading.Timer(1.5, webbrowser.open, args=[url]).start()

    uvicorn.run("app.backend.main:app", host=args.host, port=port, reload=args.dev)


if __name__ == "__main__":
    main()
